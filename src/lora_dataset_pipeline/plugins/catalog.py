"""Discover per-node plugins without running code or reading deployment values."""
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import tomllib

from ..pipeline import rename_new


BUILTIN = Path(__file__).with_name("builtin")
PACKAGES = ("segmentation", "vision-review", "color-analysis", "image-ops")
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]+")


def _directory(path):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"Expected a directory without symlinks: {path}")
    return path


def _read(path, *, optional=False):
    if path.is_symlink():
        raise ValueError(f"{path} cannot be a symlink")
    if optional and not path.exists():
        return {}
    if not path.is_file():
        raise ValueError(f"{path} must be a regular file")
    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


def dataset_root(path):
    """Find the dataset from a node's plugins.toml, including legacy agent/."""
    node = Path(path).parent
    if node.name in ("detect", "caption") and node.parent.name == "agent":
        node = node.parent
    return node.parent if node.name == "agent" else node


def _ignore(directory, names):
    return {name for name in names if name == "__pycache__" or name.endswith((".pyc", ".pyo"))
            or (name.startswith(".") and name != ".env.example")
            or (Path(directory) / name).is_symlink()}


def install_plugins(root):
    """Install complete missing packages without replacing local edits or racing writers."""
    folder = _directory(_directory(Path(root)) / "plugins")
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
    for name in PACKAGES:
        target = _directory(folder / name)
        if target.exists():
            continue
        package = _directory(_directory(BUILTIN) / name)
        _read(package / "plugin.toml")
        with TemporaryDirectory(dir=folder) as temporary:
            staged = Path(temporary) / name
            shutil.copytree(package, staged, ignore=_ignore)
            try:
                rename_new(staged, target)
            except FileExistsError:
                _directory(target)


def _enabled(config, location):
    if not isinstance(config, dict) or type(config.get("enabled", True)) is not bool:
        raise ValueError(f"{location}: expected a table with an optional boolean enabled flag")
    return config.get("enabled", True)


def _selection(path):
    root = dataset_root(path)
    _directory(root)
    if root != path.parent:
        _directory(root / "agent")
    _directory(path.parent)
    entries = _read(path, optional=True).get("plugins", {})
    if not isinstance(entries, dict):
        raise ValueError(f"{path} must contain a plugins table")
    names = entries.pop("enabled", None)
    if names is not None:
        if not isinstance(names, list) or not all(
            isinstance(name, str) and IDENTIFIER.fullmatch(name) for name in names
        ):
            raise ValueError(f"{path}: plugins.enabled must be a list of plugin identifiers")
        if len(names) != len(set(names)):
            raise ValueError(f"{path}: duplicate plugin identifier")
    else:
        names = ["segmentation"] if "segmentation" not in entries and _legacy_segmentation(path) else []
    inline = [(alias, config) for alias, config in entries.items() if _enabled(config, f"{path} [{alias}]")]
    return names, inline


def inline_plugins(path):
    """Yield enabled legacy inline tables, without resolving directory packages."""
    _, entries = _selection(Path(path))
    yield from entries


def _legacy_segmentation(path):
    node = path.parent
    if node.name != "agent" and not (node.name == "detect" and node.parent.name == "agent"):
        return False
    marker = node / "agent.toml"
    if not marker.exists() and not marker.is_symlink():
        return False
    return _enabled(_read(marker).get("segmentation", {}), f"{marker} [segmentation]")


def _package(root, name):
    directory = _directory(_directory(root / "plugins") / name)
    if not directory.exists() and name in PACKAGES:
        directory = _directory(_directory(BUILTIN) / name)
    manifest = directory / "plugin.toml"
    config = _read(manifest)
    if not _enabled(config, manifest):
        return None
    alias = config.pop("alias", "second_opinion" if name == "vision-review" else name)
    if not isinstance(alias, str) or not IDENTIFIER.fullmatch(alias):
        raise ValueError(f"{manifest}: invalid plugin alias")
    if not isinstance(config.get("kind"), str) or not config["kind"].strip():
        raise ValueError(f"{manifest}: expected a plugin kind")
    return alias, config, directory


def load_plugins(path):
    """Resolve the selected packages and inline providers before any can be started."""
    path = Path(path)
    names, entries = _selection(path)
    root = dataset_root(path)
    providers = [plugin for name in names if (plugin := _package(root, name)) is not None]
    providers.extend((alias, config, path.parent) for alias, config in entries)
    if len({alias for alias, _, _ in providers}) != len(providers):
        raise ValueError(f"{path}: duplicate plugin alias")
    yield from providers
