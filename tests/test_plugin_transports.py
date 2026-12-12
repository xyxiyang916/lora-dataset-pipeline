import base64
from contextlib import contextmanager
import hashlib
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from lora_dataset_pipeline.deployment import deployment
from lora_dataset_pipeline.plugins import transports
from lora_dataset_pipeline.plugins.transports import TransportUnavailable, open_transport, read_catalog


TOOLS = [{"type": "function", "function": {"name": "check", "parameters": {"type": "object"}}}]
HTTP = {"kind": "http", "url": "${PUBLIC_ENDPOINT}/tools", "tools": ["check"],
        "headers_env": {"Authorization": "VERIFICATION_HEADER"}, "timeout": 5, "version": "demo"}


def response(payload, status=200):
    data = MagicMock()
    data.status = status
    data.__enter__.return_value = data
    data.read.return_value = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return data


class PluginTransportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        config = self.root / ".env"
        config.write_text('PUBLIC_ENDPOINT=https://example.invalid:8888\nVERIFICATION_HEADER="Bearer fixture-key"\n')
        self.enterContext(patch.dict(os.environ, {"PATH": os.defpath}, clear=True))
        self.enterContext(deployment(config))
        self.http = self.enterContext(patch.object(transports, "HTTPSConnection"))
        self.client = self.http.return_value

    def test_packaged_python_example_and_legacy(self):
        folder = Path(transports.__file__).parent / "builtin" / "color-analysis"
        config = tomllib.loads((folder / "plugin.toml").read_text())
        buf = BytesIO()
        Image.new("RGB", (32, 16), "green").save(buf, format="PNG")
        args = {"count": 1, "image": base64.b64encode(buf.getvalue()).decode()}
        with open_transport(folder, config) as provider:
            self.assertEqual(provider.revision, hashlib.sha256((folder / "handler.py").read_bytes()).hexdigest())
            self.assertEqual(provider.list_tools(), read_catalog(folder, "tools.json"))
            result = provider.call_tool("palette", args)["structuredContent"]
            self.assertEqual(result["colors"], [{"rgb": [0, 128, 0], "pixels": 512}])
        (self.root / "old.py").write_text(
            f"TOOLS = {TOOLS!r}\ndef call(name, arguments):\n    return dict(structuredContent=arguments)\n")
        with open_transport(self.root, {"kind": "function", "script": "old.py", "tools": ["check"]}) as provider:
            self.assertEqual(provider.list_tools(), TOOLS)
            self.assertEqual(provider.call_tool("check", {"ok": True}), {"structuredContent": {"ok": True}})

    def test_http_discovery_post_and_call(self):
        result = {"structuredContent": {"found": True}}
        self.client.getresponse.side_effect = [response({"tools": TOOLS}), response(result)]
        with open_transport(self.root, HTTP) as provider:
            self.assertEqual(provider.list_tools(), TOOLS)
            self.assertEqual(provider.revision, "demo")
            self.assertEqual(provider.config["url"], "https://example.invalid:8888/tools")
            self.assertNotIn("fixture-key", json.dumps(provider.config))
            self.assertEqual(provider.call_tool("check", {"x": 5}), result)
        self.http.assert_called_with("example.invalid", 8888, timeout=5)
        self.assertEqual(self.client.close.call_count, 2)
        first, second = self.client.request.call_args_list
        self.assertEqual(first.args, ("POST", "/tools"))
        self.assertEqual(first.kwargs["headers"]["Authorization"], "Bearer fixture-key")
        self.assertEqual(json.loads(first.kwargs["body"]), {"method": "list_tools"})
        self.assertEqual(json.loads(second.kwargs["body"]),
                         {"method": "call_tool", "name": "check", "arguments": {"x": 5}})

    def test_local_catalog_avoids_discovery_and_rejects_unsafe_paths(self):
        catalog = self.root / "tools.json"
        catalog.write_text(json.dumps(TOOLS))
        with open_transport(self.root, dict(HTTP, catalog=catalog.name)) as provider:
            self.assertEqual(provider.list_tools(), TOOLS)
            self.http.assert_not_called()
            self.client.getresponse.return_value = response({"content": [{"type": "text", "text": "done"}]})
            self.assertEqual(provider.call_tool("check", {})["content"][0]["text"], "done")
            self.assertEqual(self.http.call_count, 1)
        (self.root / "link").symlink_to(catalog)
        (self.root / "folder").symlink_to(self.root)
        for name in ("", ".", "link", "folder/tools.json", str(catalog), "../tools.json", "missing.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_catalog(self.root, name)
        catalog.write_text(json.dumps(TOOLS * 2))
        with self.assertRaises(ValueError):
            read_catalog(self.root, catalog.name)

    def test_http_rejects_redirects_errors_large_bodies_and_invalid_json(self):
        (self.root / "tools.json").write_text(json.dumps(TOOLS))
        secret = "fixture-key"
        for reply in (response(secret, 307), response(secret, 403),
                      response({"isError": True, "content": [{"type": "text", "text": secret}]}),
                      response(b"fixture-key"), response(b"x" * 33), TimeoutError(secret)):
            with self.subTest(), patch.object(transports, "RESULT_LIMIT", 32):
                self.client.reset_mock()
                self.client.getresponse.side_effect = [reply]
                with open_transport(self.root, dict(HTTP, catalog="tools.json")) as provider:
                    with self.assertRaises(RuntimeError) as caught:
                        provider.call_tool("check", {})
                self.assertEqual(self.client.request.call_count, 1)
                self.client.close.assert_called_once()
                self.assertNotIn(secret, str(caught.exception))
                if not isinstance(reply, Exception) and reply.status != 200:
                    reply.read.assert_not_called()

    def test_http_unavailable_on_failed_discovery(self):
        for reply in (response({"unexpected": "fixture-key"}), response(b"fixture-key", 500),
                      TimeoutError("fixture-key")):
            self.client.getresponse.side_effect = [reply]
            with self.assertRaises(TransportUnavailable) as caught:
                with open_transport(self.root, HTTP):
                    self.fail("No usable tools were returned")
            self.assertNotIn("fixture-key", str(caught.exception))

    def test_bad_connection_settings_block_requests(self):
        for changes in ({"url": "ftp://example.test"}, {"url": "https://user:fixture-key@host"},
                        {"timeout": False}, {"timeout": 0}, {"headers_env": {"Authorization": "MISSING"}},
                        {"kind": "mcp-http", "headers_env": {"Authorization": "MISSING"}},
                        {"kind": "function", "script": "missing.py"}):
            with self.subTest(), self.assertRaises(ValueError) as caught:
                with open_transport(self.root, dict(HTTP, **changes)):
                    self.fail("Unexpected successful connection")
            self.assertNotIn("fixture-key", str(caught.exception))
        self.http.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "install the mcp extra")
    def test_mcp_batch_scope_and_error_redaction(self):
        events = []

        @contextmanager
        def connect(*args, **kwargs):
            events.append("start")
            try:
                yield TOOLS, lambda name, arguments: {"structuredContent": arguments}
            finally:
                events.append("stop")

        cfg = dict(HTTP, kind="mcp-http")
        with patch("lora_dataset_pipeline.plugins.mcp_client.connect", connect):
            with open_transport(self.root, cfg) as provider:
                self.assertEqual(provider.list_tools(), TOOLS)
                self.assertEqual(provider.call_tool("check", {"x": 1}), {"structuredContent": {"x": 1}})
                self.assertEqual(events, ["start"])
            self.assertEqual(events, ["start", "stop"])
        with patch("lora_dataset_pipeline.plugins.mcp_client.connect", side_effect=RuntimeError("fixture-key")):
            with self.assertRaises(TransportUnavailable) as caught:
                with open_transport(self.root, cfg):
                    self.fail("MCP could not connect")
        self.assertNotIn("fixture-key", str(caught.exception))
