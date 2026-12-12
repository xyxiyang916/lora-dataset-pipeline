"""Opt-in copy from a read-only source tree into a managed dataset."""
import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
import stat
from tempfile import TemporaryDirectory

from . import records
from .pipeline import (DB_NAME, exclusive_run, existing_signature, image_candidate, initialize,
                       inventory, rename_new, signature, slot, sync_dir, walk_files)


def import_photos(root, source):
    """Never move, hard-link, delete or overwrite any original in the supplied source."""
    source = source.expanduser().resolve(strict=True)
    root = root.expanduser().resolve()
    if not source.is_dir() or source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("The source and dataset must be separate, non-overlapping directories.")
    initialize(root)
    result = dict(copied=0, unchanged=0, skipped=0, errors=0, conflicts=[])
    with exclusive_run(root), records.database(root / DB_NAME) as db:
        known = dict(inventory(root, db))
        for rel in walk_files(source):
            try:
                path = slot(source, rel)
                if not stat.S_ISREG(path.lstat().st_mode):
                    result["skipped"] += 1
                    continue
                with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
                    before = os.fstat(stream.fileno())
                    if not stat.S_ISREG(before.st_mode) or not image_candidate(path, stream):
                        result["skipped"] += 1
                        continue
                    if locations := known.get(str(rel)):
                        sigs = [existing_signature(slot(root, item)) for item in locations]
                        if any(sig != sigs[0] for sig in sigs) or not stat.S_ISREG((root / locations[0]).lstat().st_mode):
                            raise ValueError("Conflicting destination paths")
                        with (root / locations[0]).open("rb") as other:
                            if hashlib.file_digest(other, "sha256").digest() != hashlib.file_digest(stream, "sha256").digest():
                                raise ValueError("Existing file has different contents")
                        result["unchanged"] += 1
                        continue
                    dest = slot(root / "input", rel)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=root) as temp:
                        staged = Path(temp) / "image"
                        with staged.open("xb") as copy:
                            copyfileobj(stream, copy)
                            copy.flush()
                            os.fsync(copy.fileno())
                        if signature(before) != existing_signature(path):
                            raise ValueError("Source changed during import")
                        rename_new(staged, dest)
                        sync_dir(dest.parent)
                    result["copied"] += 1
            except (OSError, ValueError) as exc:
                result["errors"] += 1
                result["conflicts"].append({"path": str(rel), "error": str(exc)})
    return result
