"""Scoped deployment settings. Never export a dotenv file to child processes."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import os

from dotenv.parser import parse_stream


_active = ContextVar("lora_deployment", default=(None, {}))
TEMPLATE = Path(__file__).with_name(".env.example")


def _location(explicit):
    selected = explicit or os.environ.get("LORA_ENV_FILE")
    if selected:
        return Path(selected).expanduser().absolute()
    local = Path.cwd() / ".env"
    if local.exists() or local.is_symlink():
        return local
    # Only fall back to the source checkout for an editable installation.
    package = Path(__file__).resolve().parent
    project = package.parent.parent
    if package.parent.name == "src" and (project / "pyproject.toml").is_file():
        candidate = project / ".env"
        if candidate.exists() or candidate.is_symlink():
            return candidate
    return None


@contextmanager
def deployment(env_file=None):
    """Read exactly one file per invocation, without shell expansion or global changes."""
    path = _location(env_file)
    values = {}
    if path:
        if not path.is_file():
            raise ValueError("Deployment file missing or not a regular file")
        with path.open(encoding="utf-8-sig") as stream:
            for entry in parse_stream(stream):
                if entry.error or (entry.key and (entry.value is None or entry.key in values)):
                    raise ValueError(f"Invalid or duplicate .env setting on line {entry.original.line}")
                if entry.key:
                    values[entry.key] = entry.value
    token = _active.set((path, values))
    try:
        yield
    finally:
        _active.reset(token)


def file_setting(name):
    return _active.get()[1].get(name) or None


def setting(name):
    return os.environ.get(name, file_setting(name)) or None


def path_setting(name):
    value = setting(name)
    if not value:
        return None
    path = Path(value).expanduser()
    source = _active.get()[0]
    if source and name not in os.environ:
        path = source.parent / path
    return str(path)


def flag(name):
    value = setting(name)
    if not value:
        return None
    if value.lower() not in ("true", "false", "0", "1"):
        raise ValueError(f"{name} must be true or false")
    return value.lower() in ("true", "1")
