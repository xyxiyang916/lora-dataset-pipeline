"""Bidirectional quality routing with no-overwrite moves and crash recovery."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager, nullcontext
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
from tempfile import TemporaryDirectory

from PIL import Image

from .assessment import Thresholds, assess, rejection_reasons
from . import records
from .deployment import path_setting


DB_NAME = "database/processing.sqlite3"
PROCESS = "process"
BUCKETS = {"output": "output", "quality": f"{PROCESS}/quality"}


def default_root():
    if configured := path_setting("LORA_ROOT"):
        return Path(configured).expanduser()
    existing = Path.home() / "share/lora"
    return existing if (existing / DB_NAME).is_file() else Path.home() / "lora-data"


ROOT = default_root()
QUALITY_CONFIG = "quality.toml"
QUALITY_REASONS = ("low_detail", "high_noise", "too_dark", "too_bright", "low_contrast")
INVALID_REASONS = ("too_small", "multiple_frames", "decode_error")
QUALITY_FOLDERS = (*QUALITY_REASONS, "invalid")
LEGACY_SIZE_BUCKET = "pixel_limit"
LEGACY_FOLDERS = (*INVALID_REASONS, LEGACY_SIZE_BUCKET)
DATA_DIRS = ("input", PROCESS, *BUCKETS.values(), f"{PROCESS}/detect", f"{PROCESS}/focus",
             f"{PROCESS}/clear", "database", *(f"{BUCKETS['quality']}/{folder}" for folder in QUALITY_FOLDERS))
NON_IMAGE = object()


def create_text(path, text):
    # Fully write the new file before publishing it without overwriting other writers.
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / "new"
        pending.write_text(text, encoding="utf-8")
        rename_new(pending, path)


def check_layout(root):
    for name in DATA_DIRS:
        directory = root / name
        if directory.is_symlink():
            raise ValueError(f"数据目录不能是符号链接：{directory}")
        if directory.exists() and not directory.is_dir():
            raise NotADirectoryError(str(directory))
    if (root / QUALITY_CONFIG).is_symlink():
        raise ValueError("quality.toml 不能是符号链接")
    if (root / DB_NAME).is_symlink():
        raise ValueError("数据库不能是符号链接")


def initialize(root):
    check_layout(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in DATA_DIRS:
        (root / name).mkdir(exist_ok=True)
    config = root / QUALITY_CONFIG
    if not config.exists():
        try:
            create_text(config, Path(__file__).with_name("defaults.toml").read_text(encoding="utf-8"))
        except FileExistsError:
            pass


@contextmanager
def exclusive_run(root):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("此数据目录已有处理任务") from exc
        yield
    finally:
        os.close(fd)


def signature(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def existing_signature(path):
    try:
        return signature(path.lstat())
    except FileNotFoundError:
        return None


def slot(base, relative):
    parts = Path(relative).parts
    if not parts or Path(relative).is_absolute() or ".." in parts:
        raise ValueError("非法相对路径")
    parent = base
    for part in parts[:-1]:
        parent = parent / part
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            raise FileExistsError(f"目录结构冲突：{parent}")
    return base / relative


def rename_new(source, target):
    # Linux renameat2 is atomic and cannot replace an existing destination.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_move(root, source, target):
    sync_dir(source.parent)
    for parent in target.parents:
        sync_dir(parent)
        if parent == root:
            break


def destinations(relative, reasons):
    if any(reason not in (*QUALITY_REASONS, *INVALID_REASONS) for reason in reasons):
        raise ValueError("未知的质量筛选原因")
    if reasons:
        folders = dict.fromkeys("invalid" if reason in INVALID_REASONS else reason for reason in reasons)
        return [Path(BUCKETS["quality"]) / folder / relative for folder in folders]
    return [Path("input") / relative]


def move_record(root, row):
    rel = row["relative_path"]
    expected = json.loads(row["signature"])
    reasons = json.loads(row["reasons"])
    wanted = [slot(root, path) for path in destinations(rel, reasons)]
    if row["source_paths"]:
        origins = [slot(root, path) for path in json.loads(row["source_paths"])]
    else:
        # An interrupted move from the old, flat quality directory can be on either side.
        origins = [slot(root / "input", rel), slot(root / BUCKETS["quality"], rel)]
    # A pre-upgrade rename may have finished before SQLite committed the move.
    for reason in reasons:
        if reason in INVALID_REASONS:
            old = slot(root / BUCKETS["quality"], Path(reason) / rel)
            if existing_signature(old) == expected and old not in origins:
                origins.append(old)
    present = []
    for path in dict.fromkeys(origins + wanted):
        sig = existing_signature(path)
        if sig is None:
            continue
        if sig != expected or not stat.S_ISREG(path.lstat().st_mode):
            raise FileExistsError(f"原图已更改或路径冲突：{path}")
        present.append(path)
    if not present:
        raise ValueError(f"找不到待分流原图：{rel}")
    anchor = present[0]
    if not any(path in origins for path in present):
        with anchor.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"恢复时原图内容已改变：{rel}")
    primary = wanted[0]
    if primary not in present:
        primary.parent.mkdir(parents=True, exist_ok=True)
        rename_new(anchor, primary)
        sync_move(root, anchor, primary)
    for path in wanted[1:]:
        if existing_signature(path) is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(primary, path, follow_symlinks=False)
            sync_move(root, primary, path)
    # Publish every new link before removing obsolete ones, including during recovery.
    for path in origins:
        if path not in wanted and existing_signature(path) == expected:
            if existing_signature(primary) != expected:
                raise ValueError(f"分流期间原图发生变化：{rel}")
            path.unlink()
            sync_dir(path.parent)


def apply_intent(db, root, row, counts):
    from .cropping import discard_source_results

    try:
        move_record(root, row)
        if row["destination"] == "quality":
            discard_source_results(db, root, row["relative_path"])
    except (FileExistsError, ValueError) as exc:
        records.finish(db, row["id"], str(exc))
        counts["errors"] += 1
    except OSError as exc:
        # Keep uncertain I/O outcomes pending for reconciliation on restart.
        if exc.errno == errno.EXDEV:
            records.finish(db, row["id"], "原图分流要求 input 和 quality 位于同一文件系统")
        else:
            with db:
                db.execute("UPDATE processing_records SET error=? WHERE id=?", (str(exc), row["id"]))
        counts["errors"] += 1
    else:
        records.finish(db, row["id"])
        counts["kept" if row["destination"] == "input" else "quality"] += 1


def image_candidate(path, stream):
    """Preserve sidecars. Still surface damaged images and sniff unexpected suffixes."""
    suffix = path.suffix.lower()
    if suffix in Image.registered_extensions() or suffix in {".heif", ".heic", ".avif", ".jxl", ".raw"}:
        return True
    try:
        with Image.open(stream):
            return True
    except Image.DecompressionBombError:
        # The normal analysis path uses a bounded libvips view for huge images.
        return True
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        return False
    finally:
        stream.seek(0)


def evaluate_file(path, rules, previous, policy, compatible, locations):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        initial = os.fstat(fd)
        if not stat.S_ISREG(initial.st_mode):
            raise ValueError("只处理普通文件")
        if not image_candidate(path, stream):
            return NON_IMAGE
        sig = signature(initial)
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        same = (previous and previous["state"] in ("moved", "kept") and previous["sha256"] == sha
                and previous["signature"] == records.encode(sig))
        if same and previous["policy_id"] in compatible:
            reasons = json.loads(previous["reasons"])
            if (previous["policy_id"] == policy
                    and set(locations) == set(destinations(previous["relative_path"], reasons))
                    and signature(os.fstat(fd)) == sig):
                return None
            metrics = json.loads(previous["metrics"])
            if "sharpness" in metrics:
                reasons = rejection_reasons(metrics, rules)
        else:
            stream.seek(0)
            metrics, reasons = assess(stream, rules)
        if signature(os.fstat(fd)) != sig:
            raise ValueError("文件仍在写入，下次运行时重试")
    return sha, sig, metrics, reasons


def legacy_outputs(root, db):
    # Only restore originals identifiable by the previous router's inode and hash.
    rows = db.execute("""SELECT * FROM processing_records WHERE destination='output'
                         AND state IN ('pending','moved') ORDER BY id DESC""").fetchall()
    for row in rows:
        rel = row["relative_path"]
        old = slot(root / "output", rel)
        source = slot(root / "input", rel)
        expected = json.loads(row["signature"])
        if existing_signature(old) == expected:
            with old.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"旧原图内容与记录不同：{old}")
            if existing_signature(source) is not None:
                raise FileExistsError(f"旧原图迁移时路径冲突：{source}")
            yield row, old, source
        elif existing_signature(source) == expected:
            yield row, None, source


def restore_legacy_inputs(root, db):
    for row, old, source in legacy_outputs(root, db):
        if old is not None:
            source.parent.mkdir(parents=True, exist_ok=True)
            rename_new(old, source)
            sync_move(root, old, source)
            parent = old.parent
            while parent != root / "output":
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        if existing_signature(source) == json.loads(row["signature"]):
            with db:
                db.execute("UPDATE processing_records SET state='kept',destination='input' WHERE id=?", (row["id"],))


def walk_files(directory):
    def walk_error(exc):
        raise exc

    if not directory.exists():
        return
    for parent, dirs, names in os.walk(directory, onerror=walk_error):
        parent = Path(parent)
        dirs.sort()
        for name in list(dirs):
            if (parent / name).is_symlink():
                dirs.remove(name)
                names.append(name)
        for name in sorted(names):
            yield (parent / name).relative_to(directory)


def inventory(root, db, old_sources=None):
    # Index only rejected paths. A logical original may have several reason links.
    quality = root / BUCKETS["quality"]
    rejected = defaultdict(list)
    for path in walk_files(quality):
        rel = path
        if len(path.parts) > 1 and path.parts[0] in (*QUALITY_FOLDERS, *LEGACY_FOLDERS):
            # An old input album could itself have been named after a reason.
            legacy = db.execute("""SELECT signature FROM processing_records WHERE relative_path=?
                AND destination='quality' AND source_paths IS NULL ORDER BY id DESC LIMIT 1""",
                (str(path),)).fetchone()
            if not legacy or legacy["signature"] != records.encode(existing_signature(quality / path)):
                rel = Path(*path.parts[1:])
        rejected[str(rel)].append(Path(BUCKETS["quality"]) / path)
    for rel, old in (old_sources or {}).items():
        yield rel, [old.relative_to(root), *rejected.pop(rel, [])]
    for path in walk_files(root / "input"):
        yield str(path), [Path("input") / path, *rejected.pop(str(path), [])]
    yield from rejected.items()


def remove_empty_tree(legacy):
    if legacy.is_symlink():
        return
    for directory, _, _ in os.walk(legacy, topdown=False):
        try:
            Path(directory).rmdir()
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.ENOENT):
                raise


def compatible_policies(db, rules):
    # Reuse measurements only across pure threshold changes.
    settings = rules.policy()
    settings.pop("thresholds")
    compatible = set()
    for row in db.execute("SELECT id,settings FROM policies"):
        previous = json.loads(row["settings"])
        previous.pop("thresholds", None)
        if previous == settings:
            compatible.add(row["id"])
    return compatible


def assess_original(root, db, relative, locations, rules, policy, compatible):
    source = slot(root, locations[0])
    if len(locations) > 1:
        sig = existing_signature(source)
        if any(existing_signature(slot(root, other)) != sig for other in locations[1:]):
            raise FileExistsError(f"同一路径存在多个不同原图：{relative}")
    prior = db.execute("""SELECT * FROM processing_records
        WHERE relative_path=? ORDER BY id DESC LIMIT 1""", (relative,)).fetchone()
    result = evaluate_file(source, rules, prior, policy, compatible, locations)
    return prior, result


@contextmanager
def preview_database(root):
    """Avoid WAL/SHM creation and schema upgrades in the original data directory."""
    path = root / DB_NAME
    if not path.exists():
        with records.database(":memory:") as db:
            yield db
        return
    journals = [path.with_name(path.name + suffix) for suffix in ("-wal", "-journal")]
    for file in (path, *journals):
        if file.is_symlink() or (file.exists() and not file.is_file()):
            raise ValueError(f"非法数据库路径：{file}")
    # Under the dataset lock a checkpointed DB can be queried directly without side effects.
    if not any(p.exists() and p.stat().st_size for p in journals):
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            if "source_paths" in {row["name"] for row in db.execute("PRAGMA table_info(processing_records)")}:
                yield db
                return
    # An immutable connection ignores WAL contents. Recover journals and migrate old
    # schemas on private copies to include the latest commits without touching the source.
    with TemporaryDirectory() as temporary:
        for file in (path, *journals):
            if file.exists():
                shutil.copyfile(file, Path(temporary) / file.name)
        with records.database(Path(temporary) / path.name) as db:
            yield db


def dry_run(root, *, config=None):
    """Preview whole-image routing only. No initialization, model loading or dataset writes."""
    check_layout(root)
    active = root / QUALITY_CONFIG
    rules = Thresholds.read(config or (active if active.exists() else None))
    policy = hashlib.sha256(records.encode(rules.policy()).encode()).hexdigest()
    counts = Counter(kept=0, quality=0, unchanged=0, skipped=0, errors=0)
    plans, errors = [], []
    lock = exclusive_run(root) if root.exists() else nullcontext()
    with lock, preview_database(root) as db:
        compatible = compatible_policies(db, rules)
        legacy = {row["relative_path"]: old for row, old, _ in legacy_outputs(root, db) if old is not None}
        pending = db.execute("SELECT COUNT(*) FROM processing_records WHERE state='pending'").fetchone()[0]
        for relative, locations in inventory(root, db, legacy):
            try:
                prior, result = assess_original(root, db, relative, locations, rules, policy, compatible)
                if result is NON_IMAGE:
                    action, wanted, reasons = "skip", locations, []
                    counts["skipped"] += 1
                elif result is None:
                    action, wanted, reasons = "unchanged", locations, json.loads(prior["reasons"])
                    counts["unchanged"] += 1
                else:
                    _, sig, _, reasons = result
                    wanted = destinations(relative, reasons)
                    for target in wanted:
                        path = slot(root, target)
                        if existing_signature(path) not in (None, sig):
                            raise FileExistsError(f"原图已更改或路径冲突：{path}")
                    if set(wanted) == set(locations):
                        action = "keep"
                    elif not reasons:
                        action = "restore"
                    elif locations[0].parts[0] == "input":
                        action = "move"
                    else:
                        action = "relink"
                    counts["quality" if reasons else "kept"] += 1
                plans.append(dict(relative_path=relative, action=action, reasons=reasons,
                                  source_paths=list(map(str, locations)), destinations=list(map(str, wanted)),
                                  discard_generated=bool(reasons and action != "unchanged")))
            except (OSError, ValueError) as exc:
                errors.append({"path": relative, "error": str(exc)})
                counts["errors"] += 1
    return dict(dry_run=True, **counts, pending_recovery=pending, plans=plans, scan_errors=errors)


def run(root, rules=None, *, only_if_changed=False):
    initialize(root)
    counts = Counter(kept=0, quality=0, errors=0)
    with exclusive_run(root), records.database(root / DB_NAME) as db:
        rules = rules or Thresholds.read(root / QUALITY_CONFIG)
        policy = records.register_policy(db, rules)
        if only_if_changed:
            scan = db.execute("SELECT policy_id FROM quality_scan WHERE id=1").fetchone()
            if scan is None:
                # Preserve the existing detect/caption scope for pre-upgrade datasets.
                scan = db.execute("SELECT policy_id FROM processing_records ORDER BY id DESC LIMIT 1").fetchone()
            needs_migration = any((root / BUCKETS["quality"] / name).is_dir() for name in LEGACY_FOLDERS)
            if (scan is None or scan["policy_id"] == policy) and not needs_migration:
                return None
        # NULL means an interrupted scan must resume even if settings have since reverted.
        with db:
            db.execute("INSERT OR REPLACE INTO quality_scan VALUES (1,NULL)")
        restore_legacy_inputs(root, db)
        compatible = compatible_policies(db, rules)
        skipped = set()
        for row in db.execute("SELECT * FROM processing_records WHERE state='pending' AND destination IN ('quality','input') ORDER BY id").fetchall():
            if LEGACY_SIZE_BUCKET in json.loads(row["reasons"]):
                # Reassess in place on either side of a pre-upgrade interrupted move.
                records.finish(db, row["id"], "旧像素上限已取消，重新评价原图")
                continue
            before = counts["errors"]
            apply_intent(db, root, row, counts)
            if counts["errors"] > before:
                skipped.add(row["relative_path"])
        for relative, locations in inventory(root, db):
            if relative in skipped:
                continue
            try:
                _, result = assess_original(root, db, relative, locations, rules, policy, compatible)
                if result is NON_IMAGE:
                    counts["skipped"] += 1
                    continue
                if result is None:
                    continue
                sha, sig, metrics, reasons = result
            except (OSError, ValueError) as exc:
                records.input_error(db, relative, policy, str(exc))
                counts["errors"] += 1
                continue
            destination = "quality" if reasons else "input"
            record_id = records.intent(db, relative, sha, sig, policy, destination, metrics, reasons,
                                       [str(path) for path in locations])
            row = db.execute("SELECT * FROM processing_records WHERE id=?", (record_id,)).fetchone()
            apply_intent(db, root, row, counts)
        for name in LEGACY_FOLDERS:
            remove_empty_tree(root / BUCKETS["quality"] / name)
        if not counts["errors"]:
            with db:
                db.execute("UPDATE quality_scan SET policy_id=? WHERE id=1", (policy,))
    return dict(counts)
