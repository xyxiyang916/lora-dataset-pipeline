"""Package the checked sdist's source files plus the repository-only files."""
from pathlib import Path, PurePosixPath
import sys
import tarfile
from tempfile import TemporaryDirectory
import zipfile

from check_dist import BASE, GITHUB_ZIP, NAME, check, check_zip, read_public

EXTRA_FILES = (".gitignore", ".github/workflows/checks.yml", "adapters/m2fp/README.md", "adapters/m2fp/pyproject.toml")
ADAPTER_FILES = (
    "LICENSE", "LICENSE-M2FP", "LICENSE-Mask2Former", "NOTICE.md",
    "__init__.py", "backbone.py", "decoder.py", "encoder.py", "image_list.py",
    "maskdino_encoder.py", "ms_deform_attn.py", "net.py", "position_encoding.py",
    "predictor.py", "transformer_utils.py", "utils.py",
)


def github_zip(folder):
    archive = check(folder)
    files = {}
    with tarfile.open(archive) as tar:
        for entry in tar:
            rel = PurePosixPath(entry.name).relative_to(BASE)
            if not entry.isfile() or rel.name in {"PKG-INFO", "setup.cfg"} or any(
                part.endswith(".egg-info") for part in rel.parts
            ):
                continue
            data = tar.extractfile(entry).read()
            if data != read_public(rel):
                raise ValueError(f"Outdated sdist, rebuild before releasing: {rel}")
            files[str(rel)] = data
    for rel in EXTRA_FILES:
        files[rel] = read_public(rel)
    for name in ADAPTER_FILES:
        rel = "adapters/m2fp/src/lora_dataset_m2fp/" + name
        files[rel] = read_public(rel)
    with TemporaryDirectory(dir=folder) as temporary:
        path = Path(temporary) / GITHUB_ZIP
        with zipfile.ZipFile(path, "x") as output:
            for rel, data in sorted(files.items()):
                item = zipfile.ZipInfo(f"{NAME}/{rel}")
                item.external_attr = 0o100644 << 16
                output.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED)
        check_zip(path)
        path.replace(folder / GITHUB_ZIP)


if __name__ == "__main__":
    github_zip(Path(sys.argv[1]))
