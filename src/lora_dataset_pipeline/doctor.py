"""Read-only preflight. Only an explicit probe sends generated pixels to the chat API."""
from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path

from PIL import Image

from .assessment import Thresholds
from .plugins.registry import Registry
from .plugins.catalog import load_plugins
from .plugins.providers import activate
from .plugins.requirements import MissingPluginSettings, require_plugin_settings
from .caption.agent import CaptionWorkspace
from .detection.agent import Basalt, function, picture
from .detection.targets import read_targets
from .detection.tools import jpeg
from .detection.workspace import Workspace
from .pipeline import QUALITY_CONFIG, check_layout


def _probe(chat):
    """Exercise required and named tool choice, including an image after a tool result."""
    messages = []
    for name, color in (("inspect_color", "blue"), ("submit_color", "red")):
        tool = function(name, "Report the dominant color in the most recent image.",
                        {"color": {"type": "string", "enum": ["red", "green", "blue"]}}, ["color"])
        encoded, _ = jpeg(Image.new("RGB", (128, 128), color))
        messages.append({"role": "user", "content": [
            {"type": "text", "text": f"Call {name} once with the color of this image."},
            picture(encoded)]})
        message = chat(messages, [tool], False if name == "inspect_color" else name)
        try:
            (call,) = message["tool_calls"]
            args = json.loads(call["function"]["arguments"])
            if (call["function"]["name"] != name or not isinstance(call["id"], str)
                    or not call["id"] or args != {"color": color}):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise RuntimeError(f"Check vision and tool calling support ({name})") from None
        messages.extend([{"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"], "content": '{"ok":true}'}])


def _layout(root):
    if not hasattr(ctypes.CDLL(None), "renameat2"):
        raise ValueError("This pipeline requires Linux renameat2")
    check_layout(root)
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError("Data root or its parent is not writable")
    source, rejected = root / "input", root / "process/quality"
    if source.exists() and rejected.exists() and source.stat().st_dev != rejected.stat().st_dev:
        raise ValueError("input and process/quality must share a filesystem")
    return {"exists": root.is_dir()}


def _node(root, node):
    profile = (Workspace if node == "detect" else CaptionWorkspace)(root, read_only=True)
    vision = Registry()
    providers = list(load_plugins(profile.path / "plugins.toml"))
    require_plugin_settings(providers)
    with ExitStack() as resources:
        for alias, config, directory in providers:
            activate(vision, resources, alias, config, directory, root, profile=profile,
                     inline=directory == profile.path, offline=True)
    return profile.config, vision, [alias for alias, _, _ in providers]


def _probe_observer(vision, name):
    # An OCR or other specialist may decline to describe a blank image.
    # Check multimodal transport and the text response format only.
    frame = Image.new("RGB", (128, 128), "blue")
    prompt = "Briefly describe this color sample."
    args = ({"images":[vision.pool.put("Image", frame)], "prompt":prompt}
            if vision.calls[name].spec else {"question":prompt})
    vision.execute(name, args, frame, "source")
    return {}


def doctor(root, *, probe=False, config=None):
    """Report static checks without creating directories, opening SQLite or reading input."""
    root = Path(root)
    checks = {}

    def check(name, test, hint):
        try:
            checks[name] = {"ok": True, **test()}
        except MissingPluginSettings as exc:
            checks[name] = {"ok": False, "error": str(exc), "type": type(exc).__name__}
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            # Never include config contents, paths, target text or a model's raw response.
            checks[name] = {"ok": False, "error": hint, "type": type(exc).__name__}

    def quality():
        path = root / QUALITY_CONFIG
        if path.is_symlink():
            raise ValueError
        _, focus = Thresholds.read_config(config or (path if path.exists() else None))
        return {"focus": focus.enabled}

    clients, observers = {}, {}

    def agent(node):
        settings, vision, plugins = _node(root, node)
        observers[node] = vision
        if vision.tools:
            checks[f"{node}_vision"] = {"ok": True, "tools": list(vision.tools)}
        if not (settings["base_url"] or settings["model"]) and not probe and not checks["targets"].get("count"):
            return {"configured": False, "authentication": False, "plugins": plugins}
        client = Basalt(settings)
        clients[node] = client
        return {"configured": True, "model": client.config["model"],
                "authentication": bool(client.token), "plugins": plugins}

    check("layout", lambda: _layout(root), "Check Linux renameat2, data paths, permissions and filesystem")
    check("quality", quality, "Check quality.toml or --config")
    check("targets", lambda: {"count": len(read_targets(root, read_only=True))}, "Check targets.yaml")
    for node in ("detect", "caption"):
        check(node, lambda: agent(node), f"Check primary LLM_BASE_URL, LLM_MODEL, authentication and agent/{node} including plugins")
    if probe:
        results = {}
        for node, client in clients.items():
            # Share the probe only for identical request settings and credentials.
            key = (client.url, client.config["model"], client.config.get("enable_thinking"),
                   client.config["temperature"], client.config["max_tokens"], client.token)
            if key not in results:
                try:
                    _probe(client)
                    results[key] = {"ok": True}
                except RuntimeError as exc:
                    results[key] = {"ok": False, "error": str(exc)}
            checks[f"{node}_probe"] = results[key]
        for node, vision in observers.items():
            for name in vision.tools:
                check(f"{node}_{name}_probe", lambda: _probe_observer(vision, name),
                      "Check auxiliary vision endpoint, credentials and image support")

    return {"probe": probe, "checks": checks, "errors": sum(not c["ok"] for c in checks.values())}
