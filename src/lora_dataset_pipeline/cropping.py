"""Write original-resolution, lossless object crops and reconcile the files owned by this node."""
import hashlib
import json
from pathlib import Path

from . import records
from .images import save_crop
from .focus import discard_focus
from .detection.outputs import atomic_file, discard_detection
from .detection.targets import folder_name
from .pipeline import existing_signature, slot


def remove_caption(db, crop, key):
    record = db.execute("SELECT caption FROM crop_captions WHERE path=?", (key,)).fetchone()
    if record and record["caption"]:
        sidecar = crop.with_suffix(".txt")
        if sidecar.is_symlink() or (sidecar.exists() and sidecar.read_bytes() != (record["caption"]+"\n").encode()):
            raise ValueError(f"裁剪标注已被外部修改：{sidecar}")
        sidecar.unlink(missing_ok=True)


def crop_base(output, bucket):
    return output.parent / "process/clear" if bucket == "clear" else output


def discard(db, output, row):
    path = slot(crop_base(output, row["bucket"]), row["path"])
    if path.is_symlink():
        raise ValueError(f"裁剪路径为符号链接：{path}")
    if path.exists() and row["signature"] and records.encode(existing_signature(path)) != row["signature"]:
        raise ValueError(f"裁剪文件已被外部修改：{path}")
    remove_caption(db, path, row["path"])
    path.unlink(missing_ok=True)
    with db:
        db.execute("DELETE FROM crop_files WHERE path=?", (row["path"],))


def discard_source_results(db, root, relative):
    """Remove generated results for every target, even ones no longer configured."""
    for row in db.execute("SELECT * FROM crop_files WHERE source=?", (relative,)).fetchall():
        discard(db, root / "output", row)
    for target, in db.execute("SELECT target FROM focus_results WHERE source=?", (relative,)).fetchall():
        discard_focus(db, root, relative, target)
    targets = db.execute("""SELECT DISTINCT target FROM grounding_results
                            WHERE relative_path=? AND result IS NOT NULL""", (relative,)).fetchall()
    for target, in targets:
        discard_detection(root / "process/detect", folder_name(target), relative)
    with db:
        db.execute("""DELETE FROM detections WHERE record_id IN
                   (SELECT id FROM processing_records WHERE relative_path=?)""", (relative,))
        db.execute("DELETE FROM grounding_results WHERE relative_path=?", (relative,))


def prune_invalid_sources(db, root):
    groups = db.execute("""SELECT source FROM crop_files UNION SELECT source FROM focus_results""").fetchall()
    for group in groups:
        rel = group["source"]
        latest = db.execute("""SELECT state, signature, sha256 FROM processing_records WHERE relative_path=?
                               ORDER BY id DESC LIMIT 1""", (rel,)).fetchone()
        if latest and latest["state"] in {"pending", "error"}:
            # A conflicting original or interrupted move still needs reconciliation.
            continue
        valid = (latest and latest["state"] == "kept" and
                 latest["signature"] == records.encode(existing_signature(slot(root / "input", rel))))
        for focus in db.execute("SELECT target,fingerprint FROM focus_results WHERE source=?", (rel,)).fetchall():
            if not valid or json.loads(focus["fingerprint"])[1] != latest["sha256"]:
                discard_focus(db, root, rel, focus["target"])
        rows = db.execute("SELECT * FROM crop_files WHERE source=?", (rel,)).fetchall()
        for row in rows:
            if not valid or not row["fingerprint"].startswith(latest["sha256"] + ":"):
                discard(db, root / "output", row)


def crop_result(db, output, result, stem, occupied_stems, get_frame, *, rejected=()):
    rel, target = result["source"], result["target"]
    parent = Path(folder_name(target)) / Path(rel).parent
    description = result.get("target_description", target)
    boxes = result["boxes"]
    produced = set()
    rows = db.execute("SELECT * FROM crop_files WHERE source=? AND target=?", (rel,target)).fetchall()
    for index, item in enumerate(boxes, 1):
        box = item["bbox_px"]
        w, h = result["source_size"]
        if not (len(box) == 4 and all(type(n) is int for n in box)
                and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            raise ValueError(f"裁剪框超出原图范围：{box}")
        suffix = f"_{index}" if len(boxes) > 1 else ""
        name = stem + suffix
        if (suffix and name in occupied_stems) or len(name.encode()) > 248 or name + ".png" in occupied_stems:
            key = hashlib.sha256(rel.encode()).hexdigest()[:12]
            name = stem.encode()[:208].decode(errors="ignore") + "~" + key + suffix
        key = str(parent / (name + ".png"))
        bucket = "clear" if index in rejected else "output"
        path = slot(crop_base(output, bucket), key)
        row = db.execute("SELECT * FROM crop_files WHERE path=?", (key,)).fetchone()
        if path.is_symlink() or (row and (row["source"],row["target"]) != (rel,target)):
            raise ValueError(f"裁剪路径冲突：{path}")
        signature = existing_signature(path)
        if signature and (not row or row["bucket"] != bucket):
            raise FileExistsError(f"裁剪输出已存在：{path}")
        fingerprint = result["sha256"] + ":" + records.encode(box)
        produced.add(key)
        switching = row and row["bucket"] != bucket
        if row and not switching and row["signature"] and signature:
            if row["signature"] != records.encode(signature):
                raise ValueError(f"裁剪文件已被外部修改：{path}")
            if row["fingerprint"] == fingerprint:
                if (row["target_description"] or target) != description:
                    with db:
                        db.execute("UPDATE crop_files SET target_description=? WHERE path=?", (description,key))
                continue
        frame = get_frame()
        if (frame.width, frame.height) != (w,h):
            raise ValueError("裁剪原图尺寸与检测坐标不一致")
        # A pending entry allows an interrupted group to resume after an atomic file replacement.
        if switching:
            discard(db, output, row)
        elif row and row["fingerprint"] != fingerprint:
            remove_caption(db, path, key)
            with db:
                db.execute("DELETE FROM crop_captions WHERE path=?", (key,))
        with db:
            db.execute("""INSERT INTO crop_files(path,source,target,fingerprint,signature,target_description,bucket) VALUES (?,?,?,?,NULL,?,?)
                ON CONFLICT(path) DO UPDATE SET fingerprint=excluded.fingerprint,signature=NULL,target_description=excluded.target_description""",
                       (key, rel, target, fingerprint, description, bucket))
        with atomic_file(path) as stream:
            save_crop(frame, box, stream)
        with db:
            db.execute("UPDATE crop_files SET signature=? WHERE path=?",
                       (records.encode(existing_signature(path)), key))
    for row in rows:
        if row["path"] not in produced:
            discard(db, output, row)
    return len(produced) - len(rejected)
