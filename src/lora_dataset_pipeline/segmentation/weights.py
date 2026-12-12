"""Read the pinned checkpoint manifest or verify downloaded files locally."""
import argparse
import hashlib
import json
from pathlib import Path


def manifest():
    return json.loads(Path(__file__).with_name("models.lock.json").read_text(encoding="utf-8"))


def problems(folder, spec, checksum=False):
    errors = []
    for item in spec["files"]:
        path = folder / item["name"]
        try:
            if path.stat().st_size != item["size"] or not path.is_file():
                errors.append(f"{path.name}: size mismatch")
            elif checksum:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                        errors.append(f"{path.name}: SHA-256 mismatch")
        except OSError as exc:
            errors.append(f"{path.name}: {exc.strerror}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="parent of model directories")
    parser.add_argument("models", nargs="*", help="model IDs (default: verify both)")
    args = parser.parse_args()
    specs = manifest()
    failed = False
    for name in args.models or specs:
        if name not in specs:
            parser.error(f"unknown model: {name}")
        errors = problems(args.directory / name, specs[name], checksum=True)
        print(name, ", ".join(errors) if errors else "OK")
        failed |= bool(errors)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
