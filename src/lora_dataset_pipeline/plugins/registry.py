"""Expose configured auxiliary functions to a single node's agent."""
import base64
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import os
import re
import subprocess
import sys

from PIL import Image

from ..deployment import path_setting, setting
from ..detection.tools import jpeg
from ..images import read_view
from .catalog import dataset_root, inline_plugins as enabled_plugins, load_plugins
from .context import AFTER_DESCRIPTION, IMAGES, ToolContext, public_schema, tool_bindings
from .transports import TransportUnavailable
from .pool import DataPool
from .protocol import Signature


_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}")
_CREDENTIAL = re.compile(r"(?:^|_)(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|AUTH|AUTHORIZATION|CREDENTIALS?)(?:_|$)", re.I)


def plugin_env_names(config):
    """Validate the opt-in mapping without reading any variable's value."""
    if "env" not in config:
        return {}
    if config.get("kind") not in ("function", "mcp-stdio"):
        raise ValueError("env is supported only for function and mcp-stdio plugins")
    names = config["env"]
    if not isinstance(names, dict) or not all(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name)
        for pair in names.items() for name in pair
    ):
        raise ValueError("env must map subprocess variable names to deployment variable names")
    return names.copy()


def plugin_env(config):
    """Read only the explicitly named values for the local child process."""
    values = {}
    for child, source in plugin_env_names(config).items():
        value = setting(source)
        if not value or "\0" in value:
            raise ValueError(f"Missing or invalid plugin environment variable {source}")
        values[child] = value
    return values


def resolve_plugin(config, *, references=None):
    """Resolve connection fields, or collect names without reading values for plugin-env."""
    child_vars = plugin_env_names(config)
    headers = config.get("headers_env", {})
    if not isinstance(headers, dict) or not all(isinstance(var, str) and
            re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", var) for var in headers.values()):
        raise ValueError("headers_env must map header names to variable names")
    if references is not None:
        references.update(headers.values())
        references.update(child_vars.values())

    def expand(text, field):
        if not isinstance(text, str):
            raise ValueError(f"{field} must contain strings")

        def replace(match):
            name = match[1]
            if _CREDENTIAL.search(name) or name in headers.values() or name in child_vars.values():
                raise ValueError("Use env or headers_env for credentials, never command arguments or URLs")
            if references is not None:
                references.add(name)
                return match[0]
            value = setting(name)
            if not value:
                raise ValueError(f"Missing deployment variable {name}")
            if field == "script" or (field == "command" and "/" in value):
                return path_setting(name)
            if field == "args" and (value.startswith(("~/", "./", "../"))
                                    or name.endswith(("_PATH", "_FILE", "_ROOT", "_DIR", "_PYTHON"))):
                return path_setting(name)
            return value
        return _VARIABLE.sub(replace, text)

    result = config.copy()
    for key in ("script", "command", "url"):
        if key in result:
            result[key] = expand(result[key], key)
    if "args" in result:
        if not isinstance(result["args"], list):
            raise ValueError("args must be an array of strings")
        result["args"] = [expand(item, "args") for item in result["args"]]
    return result


def invoke_script(script, timeout, method, name=None, arguments=None, *, child_env=None):
    req = {"method": method, "name": name, "arguments": arguments}
    basics = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TMP", "TEMP")
    env = {key: os.environ[key] for key in basics if key in os.environ}
    env.update(child_env or {})
    proc = subprocess.run([sys.executable, "-I", "-m", "lora_dataset_pipeline.plugins.function_runner", str(script)],
                          input=json.dumps(req), capture_output=True, text=True, timeout=timeout, cwd=script.parent,
                          env=env)
    if proc.returncode:
        raise RuntimeError(f"function exited {proc.returncode}")
    response = json.loads(proc.stdout)
    if child_env and isinstance(response, dict) and response.get("isError"):
        raise RuntimeError("Function plugin rejected the request")
    return response


def normalize(response):
    if not isinstance(response, dict):
        raise ValueError("plugin result must be a tool result object")
    if response.get("isError"):
        text = next((b["text"] for b in response.get("content", []) if b.get("type") == "text"), "tool failed")
        raise ValueError(text[:400])
    result = {}
    if response.get("structuredContent") is not None:
        result["data"] = response["structuredContent"]
    image = None
    for block in response.get("content", []):
        if block["type"] == "text":
            value = block["text"]
            # MCP servers often repeat structured output as serialized JSON.
            if "data" in result:
                try:
                    if json.loads(value) == result["data"]:
                        continue
                except json.JSONDecodeError:
                    pass
            result.setdefault("text", []).append(value)
        elif block["type"] in {"image", "mask"}:
            if image is not None or len(block["data"]) > 12_000_000:
                raise ValueError("return at most one image, up to 9 MB")
            raw = BytesIO(base64.b64decode(block["data"], validate=True))
            if block["type"] == "mask":
                with Image.open(raw, formats=["PNG"]) as mask:
                    if mask.mode not in ("1", "L") or mask.width * mask.height > 16_000_000:
                        raise ValueError("Use a binary or grayscale PNG mask up to 16 MP")
                    binary = mask.convert("L").point(lambda n: 255 if n else 0)
                    result["mask"] = {"size": mask.size, "bbox_px": binary.getbbox(),
                                      "foreground_pixels": binary.histogram()[255]}
                    image, _ = jpeg(binary.convert("RGB"))
            else:
                returned = read_view(raw)
                image, _ = jpeg(returned.frame.convert("RGB"))
            result["returned_image"] = True
    if not result or len(json.dumps(result, ensure_ascii=False).encode()) > 32768:
        raise ValueError("expected text, structured data or an image; text and data must fit in 32 KiB")
    return result, image


@dataclass
class RegisteredTool:
    provider: object
    original: str
    fields: dict
    validator: object
    native: bool = False
    spec: Signature | None = None


class Registry:
    """Batch providers share connections. Budgets and dynamic tools belong to one task."""

    def __init__(self):
        self.tools = {}
        self.calls = {}
        self.signature = []
        self.remaining = {}
        self.sessions = []
        self.pool = DataPool()

    @property
    def typed(self):
        return any(tool.spec is not None for tool in self.calls.values())

    def for_task(self, visual=None):
        task = copy(self)
        task.tools = self.tools.copy()
        task.calls = self.calls.copy()
        task.remaining = self.remaining.copy()
        task.pool = DataPool()
        if visual is not None:
            for provider in self.sessions:
                task._discover_native(provider.for_task(visual))
        return task

    def _discover_native(self, provider):
        # Trusted first-party providers can retain native names and create constrained recipes.
        for definition in provider.list_tools():
            fn = definition["function"]
            name = fn["name"]
            if name in self.calls and self.calls[name].provider is provider:
                continue
            self._register(name, fn, provider, {}, native=True)

    def offered(self, view):
        tools = {}
        for name, tool in self.tools.items():
            fields = self.calls[name].fields.values()
            if self.remaining.get(name) == 0 or (view == "source" and AFTER_DESCRIPTION.intersection(fields)):
                continue
            if name in self.remaining or "selected" in fields:
                tool = deepcopy(tool)
                fn = tool["function"]
                if name in self.remaining:
                    fn["description"] = fn.get("description", "") + f" Calls left: {self.remaining[name]}."
                if "selected" in fields:
                    selection = fn["parameters"]["properties"]["view"]
                    selection["description"] = f"Defaults to the entire {view}. For a zoom, specify box again."
                    if view == "source":
                        selection["enum"] = ["source"]
            tools[name] = tool
        return tools

    def list_tools(self, view="source"):
        return list(self.offered(view).values())

    def _register(self, public, fn, provider, fields, *, native=False, spec=None):
        from jsonschema import Draft202012Validator
        from referencing import Registry as ReferenceRegistry

        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", public):
            suffix = hashlib.sha256(public.encode()).hexdigest()[:10]
            public = re.sub(r"[^a-zA-Z0-9_-]", "_", public)[:53] + "_" + suffix
        if public in self.tools:
            raise ValueError(f"duplicate tool name: {public}")
        fn = deepcopy(fn)
        original, fn["name"] = fn["name"], public
        public_schema(fn, fields)
        schema = fn["parameters"]
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema, registry=ReferenceRegistry())
        self.tools[public] = {"type": "function", "function": fn}
        self.calls[public] = RegisteredTool(provider, original, fields, validator, native, spec)
        return public

    def add(self, alias, provider):
        config = provider.config
        allowed = config["tools"]
        if not isinstance(allowed, list) or not allowed or not all(isinstance(x, str) for x in allowed):
            raise ValueError("tools must list the function names to expose")
        by_name = {t.get("function", t)["name"]: t for t in provider.list_tools()}
        bindings = tool_bindings(config, allowed)
        limit = config.get("max_calls")
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 32):
            raise ValueError("max_calls must be between 1 and 32")
        for name in allowed:
            if name not in by_name:
                raise ValueError(f"Requested tool {name} is not available")
            entry = by_name[name]
            spec = Signature.read(entry) if "inputs" in entry else None
            fields = bindings.get(name, {})
            if spec and fields:
                raise ValueError("Typed tools take explicit inputs. Remove context_arguments and image_arguments.")
            fn = spec.function() if spec else entry["function"]
            public = self._register(f"aux_{alias}_{name}", fn, provider, fields, spec=spec)
            if limit is not None:
                self.remaining[public] = limit
        self.signature.append([alias, config, provider.revision])

    def uses_image(self, name, result=None):
        tool = self.calls[name]
        if tool.spec:
            return tool.spec.uses_image if result is None else bool(result.get("input_images"))
        if tool.native:
            return tool.provider.uses_image(tool.original)
        return bool(IMAGES.intersection(tool.fields.values()))

    def call_tool(self, name, arguments, context=None):
        tool = self.calls[name]
        try:
            error = next(tool.validator.iter_errors(arguments), None)
            if error:
                # jsonschema's default message can echo binary data supplied in error.
                key = next(iter(error.path), None)
                field = key if key in tool.validator.schema.get("properties", {}) else "arguments"
                raise ValueError(f"Invalid {field} ({error.validator}). Check the tool schema and use task IDs for images.")
            if self.remaining.get(name) == 0:
                raise ValueError("No calls left for this tool")
            if tool.spec:
                fields = arguments.get("return_fields", list(tool.spec.outputs))
                payload, images = self.pool.inputs(tool.spec, arguments, tool.provider)
                metadata = {"input_images":images} if images else {}
            else:
                payload, metadata = context.inject(tool.fields, arguments)
            if name in self.remaining:
                self.remaining[name] -= 1
                metadata["remaining_calls"] = self.remaining[name]
            if tool.spec:
                selected = getattr(tool.provider, "call_selected", None)
                if selected is not None:
                    raw = selected(tool.original, payload, fields)
                else:
                    raw = tool.provider.call_tool(tool.original, payload)
                result, image = self.pool.publish(tool.spec, raw, fields)
            else:
                result, image = normalize(tool.provider.call_tool(tool.original, payload))
            if tool.native:
                result = result["data"]
                if "registered" in result:
                    self._discover_native(tool.provider)
            return {**result, **metadata}, image
        except Exception as exc:
            raise ValueError(f"{name}: {str(exc)[:350]}") from exc

    def execute(self, name, arguments, frame, view, original_size=None, *, source=None, metadata=None):
        context = ToolContext(frame, view, original_size, source, metadata or {})
        return self.call_tool(name, arguments, context)

    def revision(self, previous):
        if not self.signature:
            return previous
        data = json.dumps([previous, self.signature, self.tools], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(data.encode()).hexdigest()


@contextmanager
def open_plugins(directory, *, profile=None, bench=None):
    from .providers import activate

    registry = Registry()
    path = directory / "plugins.toml"
    with ExitStack() as resources:
        for alias, config, folder in load_plugins(path):
            try:
                activate(registry, resources, alias, config, folder, dataset_root(path),
                         profile=profile, bench=bench, inline=folder == directory)
            except TransportUnavailable as exc:
                print(f"{path} [{alias}]: {exc}; skipping", file=sys.stderr)
            except Exception as exc:
                detail = exc
                while isinstance(detail, BaseExceptionGroup):
                    detail = detail.exceptions[0]
                raise ValueError(f"{path} [{alias}]: {detail}") from exc
        yield registry
