"""Incrementally detect every configured target in quality-approved originals, then export their crops."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import stat

from PIL import Image

from .. import records
from ..assessment import Thresholds
from ..focus import FocusCheck
from ..plugins.registry import open_plugins
from ..cropping import crop_result, prune_invalid_sources
from ..images import original_frame
from ..pipeline import DB_NAME, PROCESS, QUALITY_CONFIG, exclusive_run, initialize, signature
from .agent import Basalt, VERSION, locate
from .outputs import annotation_names, destinations, oriented_image, publish
from .targets import folder_name, target_map
from .tools import VisualTools
from .workspace import Workspace


def digest(parts):
    return hashlib.sha256(records.encode(parts).encode()).hexdigest()[:24]


def images(directory, scan_errors):
    def record_error(exc):
        scan_errors.append({"path": exc.filename, "error": str(exc)})
    for parent, dirs, names in os.walk(directory, onerror=record_error):
        dirs[:] = sorted(d for d in dirs if not (Path(parent)/d).is_symlink())
        labels = annotation_names(names, dirs)
        occupied_stems = set(labels.values()) | set(dirs)
        for name in sorted(names):
            source = Path(parent) / name
            try:
                is_file = stat.S_ISREG(source.lstat().st_mode)
            except OSError as exc:
                record_error(exc)
                continue
            if is_file:
                yield source, labels[name], occupied_stems


def save_error(db, key, target, exc):
    with db:
        db.execute("""INSERT INTO grounding_results(relative_path,sha256,task,target,status,error)
            VALUES (?,?,?,?,'error',?) ON CONFLICT(relative_path,sha256,task)
            DO UPDATE SET status='error',error=excluded.error""", (*key,target,str(exc)[:800]))


def detect_targets(root, targets=None, chat=None, bench=None, *, focus=None):
    initialize(root)
    if focus is None:
        _, focus = Thresholds.read_config(root / QUALITY_CONFIG)
    targets = target_map(root, targets)
    base = root / PROCESS / "detect"
    counts = {target: dict(detected=0, absent=0, reused=0, crops=0, focus_rejected=0, focus_uncertain=0, errors=0,
                           directory=str(base/folder_name(target))) for target in targets}
    errors = 0
    source_dir = root / "input"
    with exclusive_run(root), records.database(root / DB_NAME) as db, ExitStack() as resources:
        prune_invalid_sources(db, root)
        if not counts:
            return {"targets": counts, "errors": 0}
        profile = Workspace(root)
        plugins = resources.enter_context(open_plugins(profile.path, profile=profile, bench=bench))
        revision = plugins.revision(digest([profile.fingerprint(db), []]))
        model = profile.config["model"]
        # An unchanged legacy target can reuse its existing detections.
        tasks = {name: digest([name if name == desc else [name, desc], model, VERSION, revision])
                 for name, desc in targets.items()}
        scan_errors = []
        for source, label_stem, occupied in images(source_dir, scan_errors):
            rel = str(source.relative_to(source_dir))
            quality = db.execute("""SELECT state,sha256,signature FROM processing_records WHERE relative_path=?
                                    ORDER BY id DESC LIMIT 1""", (rel,)).fetchone()
            if not quality or quality["state"] != "kept":
                continue
            try:
                fd = os.open(source, os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK)
            except OSError as exc:
                scan_errors.append({"path": rel, "error": str(exc)})
                continue
            with os.fdopen(fd, "rb") as stream:
                try:
                    initial = os.fstat(fd)
                    if records.encode(signature(initial)) != quality["signature"] or not stat.S_ISREG(initial.st_mode):
                        continue
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
                except (OSError, Image.DecompressionBombError, ValueError, EOFError, SyntaxError) as exc:
                    scan_errors.append({"path": rel, "error": str(exc)})
                    continue
                if sha != quality["sha256"]:
                    continue
                crop_frame = None
                def get_crop_frame():
                    nonlocal crop_frame
                    if crop_frame is None:
                        crop_frame = original_frame(stream, result["source_size"])
                        if signature(initial) != signature(source.lstat()):
                            raise ValueError("input changed during cropping")
                    return crop_frame
                image = None
                def get_image():
                    nonlocal image
                    if image is None:
                        image = oriented_image(stream)
                    return image
                check = FocusCheck(root, focus, get_image)
                for target, task in tasks.items():
                    key = (rel, sha, task)
                    stats = counts[target]
                    try:
                        if signature(initial) != signature(source.lstat()):
                            raise ValueError("input changed during detection")
                        annotation, preview = destinations(base,folder_name(target),rel,label_stem)
                        cached = db.execute("""SELECT result,status FROM grounding_results
                            WHERE relative_path=? AND sha256=? AND task=?""",key).fetchone()
                        if cached and cached[0]:
                            result = json.loads(cached[0])
                            counter = "reused"
                        else:
                            # A changed image or agent revision supersedes the previous public pair.
                            annotation.unlink(missing_ok=True)
                            preview.unlink(missing_ok=True)
                            view = get_image()
                            if chat is None:
                                chat = Basalt(profile.config)
                            visual = VisualTools(view.frame, None, db, profile, task, digest([rel,sha]),
                                                 source_size=view.source_size)
                            found = locate(target,visual,chat,profile,targets[target],plugins)
                            counter = "detected" if found["boxes"] else "absent"
                            result = {"source":rel, "sha256":sha, "target":target, "model":model,
                                      "agent_revision":revision, "version":VERSION, "source_size":list(view.source_size),
                                      "coordinates":"oriented_source_xyxy_half_open", "status":counter, **found}
                        result["target_description"] = targets[target]
                        if signature(initial) != signature(source.lstat()):
                            raise ValueError("input changed during detection")
                        # Persist inference before publishing. Retrying a failed write needs no model call.
                        if not cached or cached["status"] != result["status"] or not cached["result"]:
                            with db:
                                db.execute("""INSERT INTO grounding_results VALUES (?,?,?,?,?,?,NULL)
                                    ON CONFLICT(relative_path,sha256,task) DO UPDATE SET status=excluded.status,
                                    result=excluded.result,error=NULL""", (*key,target,result["status"],records.encode(result)))
                        publish(result,annotation,preview,get_image)
                        stats[counter] += 1
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, Image.DecompressionBombError, EOFError, SyntaxError) as exc:
                        save_error(db,key,target,exc)
                        stats["errors"] += 1
                        errors += 1
                        continue
                    try:
                        stage = "focus"
                        decisions = check.check(db, result, label_stem)
                        rejected = {i for i, box in enumerate(decisions, 1) if box["status"] == "reject"}
                        stage = "crop"
                        stats["crops"] += crop_result(db, root / "output", result, label_stem, occupied,
                                                      get_crop_frame, rejected=rejected)
                        check.finish(db, result)
                        stats["focus_rejected"] += len(rejected)
                        stats["focus_uncertain"] += sum(box["status"] == "uncertain" for box in decisions)
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        stats["errors"] += 1
                        scan_errors.append({"path": rel, "target": target, "stage": stage, "error": str(exc)})
    return {"targets": counts, "errors": errors + len(scan_errors), "scan_errors": scan_errors}
