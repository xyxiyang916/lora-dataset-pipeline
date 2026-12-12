"""Verify wheel, sdist and optional source ZIP without extracting their contents."""
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
NAME = PROJECT["name"]
VERSION = PROJECT["version"]
PACKAGE = NAME.replace("-", "_")
BASE = f"{PACKAGE}-{VERSION}"
GITHUB_ZIP = f"{NAME}-{VERSION}-github.zip"
TEMPLATE = ".env.example"
BUILTINS = {
    "color-analysis": ("plugin.toml", "tools.json", "handler.py"),
    "image-ops": ("plugin.toml", "tools.json"),
    "segmentation": ("plugin.toml", "tools.json", TEMPLATE),
    "vision-review": ("plugin.toml", "tools.json", "prompt.md", TEMPLATE),
}
PRIVATE_DIRS = {"input", "output", "process", "database", "agent", "api-key", "__pycache__", "models", "secrets"}
PRIVATE_SUFFIXES = (".pt", ".safetensors", ".sqlite3", ".gguf", ".png", ".jpg", ".key", ".pem", ".db")


def read_public(path):
    file = ROOT / path
    if file.resolve() != file or not file.is_file():
        raise ValueError(f"Expected a regular project file: {path}")
    return file.read_bytes()


def template_bytes(path):
    raw = read_public(path)
    keys = set()
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if (not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or key in keys or value.strip() not in ("", "''", '""')):
            raise ValueError(f"Shared template fields must be unique and blank: {path}")
        keys.add(key)
    if not keys:
        raise ValueError(f"Empty deployment template: {path}")
    return raw


def verify(entries, read, *, source=None, github=False):
    package = f"{source}/src/{PACKAGE}" if source else PACKAGE
    template = template_bytes(TEMPLATE)
    if template != read_public(f"src/{PACKAGE}/{TEMPLATE}"):
        raise ValueError("The two main .env.example templates must match")
    expected = {f"{package}/{TEMPLATE}": template}
    if source:
        expected[f"{source}/{TEMPLATE}"] = template
    root = f"{package}/plugins/builtin"
    directories = {f"{root}/{name}" for name in BUILTINS}
    for name, files in BUILTINS.items():
        for filename in files:
            path = f"src/{PACKAGE}/plugins/builtin/{name}/{filename}"
            expected[f"{root}/{name}/{filename}"] = (
                template_bytes(path) if filename == TEMPLATE else read_public(path))

    seen = set()
    for item in entries:
        path = PurePosixPath(item)
        parts = set(path.parts)
        env = any(part.startswith(".env") for part in parts)
        if (path.is_absolute() or ".." in parts or "\\" in item or item in seen
                or parts & PRIVATE_DIRS or item.endswith(PRIVATE_SUFFIXES)
                or (env and item not in expected)
                or (item.startswith(root + "/") and item not in directories and item not in expected)
                or (not github and parts & {"adapters", "m2fp", "lora_dataset_m2fp"})):
            raise ValueError(f"Unexpected archive entry: {item}")
        seen.add(item)
    for item, data in expected.items():
        if item not in seen or read(item) != data:
            raise ValueError(f"Missing or changed packaged file: {item}")
    for required in ("LICENSE", "defaults.toml", "detection/defaults/system.md", "caption/defaults/system.md",
                     "detection/defaults/agent.toml", "caption/defaults/tools.json", "segmentation/models.lock.json",
                     "plugins/vision.py", "plugins/requirements.py",
                     "plugins/context.py", "plugins/segmentation.py", "plugins/catalog.py",
                     "plugins/operations.py", "plugins/protocol.py", "plugins/pool.py",
                     "plugins/function_runner.py", "plugins/transports.py", "plugins/providers.py",
                     "detection/defaults/plugins.toml", "caption/defaults/plugins.toml"):
        if not any(item.endswith("/" + required) for item in seen):
            raise ValueError(f"Missing {required} in archive")


def check(folder):
    wheel = folder / (BASE + "-py3-none-any.whl")
    archive = folder / (BASE + ".tar.gz")
    with zipfile.ZipFile(wheel) as whl:
        verify(whl.namelist(), whl.read)
    with tarfile.open(archive) as tar:
        for entry in tar:
            if not (entry.isfile() or entry.isdir()) or PurePosixPath(entry.name).parts[0] != BASE:
                raise ValueError(f"Invalid source entry: {entry.name}")
        verify(tar.getnames(), lambda name: tar.extractfile(name).read(), source=BASE)
    print(wheel.name, archive.name, "OK")
    return archive


def check_zip(path):
    with zipfile.ZipFile(path) as source:
        verify(source.namelist(), source.read, source=NAME, github=True)
        if source.testzip() is not None:
            raise ValueError("Invalid GitHub source ZIP")
    print(path.name, "OK")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    check(folder)
    if (folder / GITHUB_ZIP).exists():
        check_zip(folder / GITHUB_ZIP)
