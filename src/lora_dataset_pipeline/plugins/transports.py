"""Adapt Python, MCP and simple HTTP providers to one batch-scoped tool interface."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import hashlib
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
from pathlib import Path
import re
from typing import Callable
from urllib.parse import urlsplit

from ..deployment import setting
from .protocol import Signature


CATALOG_LIMIT = 1024 * 1024
RESULT_LIMIT = 12 * 1024 * 1024


class TransportUnavailable(RuntimeError):
    """An optional endpoint is unavailable or does not speak the requested protocol."""


@dataclass(repr=False)
class Provider:
    config: dict
    revision: str
    _definitions: list
    _call: Callable

    def list_tools(self):
        return deepcopy(self._definitions)

    def call_tool(self, name, arguments):
        return self._call(name, arguments)


def _tools(document):
    tools = document.get("tools") if isinstance(document, dict) else document
    if not isinstance(tools, list):
        raise ValueError("Expected a list of typed tools or OpenAI functions")
    names = set()
    for entry in tools:
        if isinstance(entry, dict) and "inputs" in entry:
            spec = Signature.read(entry)
            if spec.name in names or "function" in entry:
                raise ValueError("Invalid or duplicate typed tool")
            names.add(spec.name)
            continue
        fn = entry.get("function") if isinstance(entry, dict) else None
        if (not isinstance(fn, dict) or entry.get("type") != "function"
                or not isinstance(fn.get("name"), str) or not fn["name"].strip()
                or not isinstance(fn.get("parameters"), dict) or fn["name"] in names):
            raise ValueError("Invalid or duplicate function definition")
        names.add(fn["name"])
    return tools


def read_catalog(directory, name):
    """Only regular catalog files under the provider directory are valid."""
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("catalog must be a relative file in the plugin directory")
    path = Path(directory)
    for part in Path(name).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("catalog path cannot contain a symlink")
    if not path.is_file():
        raise ValueError("catalog must be a regular file")
    with path.open("rb") as stream:
        content = stream.read(CATALOG_LIMIT + 1)
    if len(content) > CATALOG_LIMIT:
        raise ValueError("catalog exceeds 1 MiB")
    try:
        return _tools(json.loads(content))
    except (ValueError, RecursionError):
        raise ValueError("Invalid plugin catalog") from None


def _endpoint(url):
    try:
        parts = urlsplit(url)
        if (parts.scheme in {"http", "https"} and parts.hostname and parts.port != 0
                and parts.username is None and not parts.query and not parts.fragment
                and url.isprintable() and not any(ch.isspace() for ch in url)):
            return parts
    except (ValueError, TypeError, AttributeError):
        pass
    raise ValueError("Use an HTTP(S) endpoint without embedded credentials, query or fragment")


def _headers(config):
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    for key, variable in config.get("headers_env", {}).items():
        value = setting(variable)
        if (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key.lower() in
                {"host", "content-length", "transfer-encoding", "connection", "content-type"}
                or not value or not value.isascii() or not value.isprintable()):
            raise ValueError("Invalid HTTP header or missing credential")
        headers[key] = value
    return headers


def _post(endpoint, headers, timeout, payload, limit):
    # A direct connection makes a single POST. No redirect target receives the request.
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    client = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    connection = client(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        connection.request("POST", endpoint.path or "/", body=body, headers=headers)
        with connection.getresponse() as response:
            if not 200 <= response.status < 300:
                raise TransportUnavailable(f"HTTP plugin returned status {response.status}")
            data = response.read(limit + 1)
        if len(data) > limit:
            raise TransportUnavailable("HTTP plugin response exceeds the size limit")
        result = json.loads(data)
    except (OSError, HTTPException, ValueError, RecursionError) as exc:
        raise TransportUnavailable(f"HTTP plugin request failed ({type(exc).__name__})") from None
    finally:
        connection.close()
    if not isinstance(result, dict) or result.get("isError") or "error" in result:
        raise TransportUnavailable("HTTP plugin rejected the request")
    return result


def _http_call(post, typed, name, arguments):
    result = post({"method": "call_tool", "name": name, "arguments": arguments}, RESULT_LIMIT)
    if name not in typed and not ("structuredContent" in result or isinstance(result.get("content"), list)):
        raise TransportUnavailable("Invalid HTTP plugin tool result")
    return result


def check_transport(directory, config, *, inline=False):
    """Check a directory package without executing plugin code or sending a request."""
    from .context import tool_bindings

    kind = config["kind"]
    if kind in ("http", "mcp-http"):
        _endpoint(config.get("url"))
        if kind == "http":
            _headers(config)
    if inline:
        return
    allowed = config.get("tools")
    if (not isinstance(allowed, list) or not allowed or not all(isinstance(n, str) and n for n in allowed)
            or len(set(allowed)) != len(allowed)):
        raise ValueError("Expected a non-empty list of unique tool names")
    tool_bindings(config, allowed)
    timeout = config.get("timeout", 30)
    if type(timeout) is not int or timeout <= 0:
        raise ValueError("timeout must be positive seconds")
    if kind == "function" and not (directory / config["script"]).is_file():
        raise ValueError("Missing Python plugin script")
    if kind == "mcp-stdio" and not (isinstance(config.get("command"), str) and config["command"].strip()):
        raise ValueError("Missing MCP command")
    if "catalog" in config:
        tools = read_catalog(directory, config["catalog"])
        if set(allowed) - {entry.get("function", entry)["name"] for entry in tools}:
            raise ValueError("Unknown tool in local catalog")


@contextmanager
def open_transport(directory: Path, config: dict):
    """Discover once per batch. The registry owns allowlisting and input validation."""
    from .registry import invoke_script, plugin_env, resolve_plugin

    config = resolve_plugin(config)
    child_env = plugin_env(config)
    timeout = config.get("timeout", 30)
    if type(timeout) is not int or timeout <= 0:
        raise ValueError("timeout must be positive seconds")
    kind = config.get("kind")
    revision = str(config.get("version", ""))
    with ExitStack() as resources:
        if kind == "function":
            script = (directory / config.get("script", "")).resolve()
            if not script.is_file():
                raise ValueError("script must be a regular file")
            revision = hashlib.sha256(script.read_bytes()).hexdigest()
            run = partial(invoke_script, script, timeout, child_env=child_env)
            definitions, call = run("list"), partial(run, "call")
        elif kind in {"mcp-stdio", "mcp-http"}:
            if kind == "mcp-http":
                _endpoint(config.get("url"))
                _headers(config)
            elif not isinstance(config.get("command"), str) or not config["command"].strip():
                raise ValueError("command must be a program name or path")
            try:
                from .mcp_client import connect
                definitions, call = resources.enter_context(
                    connect(config, directory, timeout, child_env=child_env))
            except Exception as exc:
                while isinstance(exc, BaseExceptionGroup):
                    exc = exc.exceptions[0]
                raise TransportUnavailable(f"MCP unavailable ({type(exc).__name__})") from None
        elif kind == "http":
            post = partial(_post, _endpoint(config.get("url")), _headers(config), timeout)
            if "catalog" in config:
                definitions = read_catalog(directory, config["catalog"])
            else:
                try:
                    definitions = _tools(post({"method": "list_tools"}, CATALOG_LIMIT))
                except ValueError:
                    raise TransportUnavailable("Invalid HTTP plugin tool list") from None
            typed = {t["name"] for t in definitions if "inputs" in t}
            call = partial(_http_call, post, typed)
        else:
            raise ValueError(f"unknown kind {kind}")
        if kind != "http":
            definitions = _tools(definitions)
            if "catalog" in config:
                local = read_catalog(directory, config["catalog"])
                discovered = {t.get("function", t)["name"] for t in definitions}
                if not all(t.get("function", t)["name"] in discovered for t in local):
                    raise ValueError("Local catalog refers to a tool the provider does not offer")
                definitions = local
        yield Provider(config, revision, definitions, call)
