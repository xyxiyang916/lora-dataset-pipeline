import base64
import importlib.util
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from lora_dataset_pipeline.caption.agent import CaptionWorkspace, describe_crop
from lora_dataset_pipeline.deployment import deployment
from lora_dataset_pipeline.detection.agent import locate
from lora_dataset_pipeline.detection.tools import VisualTools
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.plugins.registry import normalize, open_plugins, resolve_plugin


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/palette_tool.py"
CONFIG = """
[plugins.color]
kind = "function"
script = "palette_tool.py"
tools = ["palette"]
image_arguments = { palette = "image" }
"""
SERVER = """
from mcp.server.fastmcp import FastMCP
server = FastMCP("fixture")
@server.tool()
def palette(image: str, count: int = 2) -> str:
    return f"{count} colors; JPEG starts with {image[:4]}"
@server.tool()
def excluded() -> str:
    return "outside allowlist"
if __name__ == "__main__":
    server.run()
"""


def response(name, **args):
    return {"tool_calls": [{"id": "test", "function": {"name": name, "arguments": json.dumps(args)}}]}


class PluginTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = Image.new("RGB", (150, 120), "red")
        self.crop = self.source.crop((0, 0, 30, 60))

    def install(self, directory):
        shutil.copy(EXAMPLE, directory / EXAMPLE.name)
        (directory / "plugins.toml").write_text(CONFIG)

    def test_function_in_both_agents_and_cache_revision(self):
        detect = Workspace(self.root)
        self.install(detect.path)
        bench = Mock(available=())
        visual = VisualTools(self.source, bench, None, detect, "task", 1)
        def ground(messages, tools, final):
            if len(messages) == 2:
                return response("aux_color_palette", count=2)
            result = json.loads(messages[-1]["content"])
            self.assertEqual(result["input_image"]["view"], "source")
            self.assertGreater(result["data"]["colors"][0]["rgb"][0], 245)
            return response("submit_boxes", ids=[], boxes=[[0, 0, 200, 500]])
        with open_plugins(detect.path) as plugins:
            rev = plugins.revision("old")
            found = locate("red", visual, ground, detect, plugins=plugins)
            self.assertEqual(found["boxes"][0]["bbox_px"], [0, 0, 30, 60])
            self.assertNotIn("image", plugins.tools["aux_color_palette"]["function"]["parameters"]["properties"])
            with self.assertRaises(ValueError):
                plugins.execute("aux_color_palette", {"count": 0}, self.source, "source")
        script = detect.path / EXAMPLE.name
        script.write_text(script.read_text() + "\n# new implementation\n")
        with open_plugins(detect.path) as plugins:
            self.assertNotEqual(rev, plugins.revision("old"))
        caption = CaptionWorkspace(self.root)
        self.install(caption.path)
        def describe(messages, tools, final):
            responses = [m for m in messages if m["role"] == "tool"]
            if len(responses) in (0, 2):
                return response("aux_color_palette", count=1)
            if len(responses) == 1:
                return response("describe_source", description="A red rectangle fills the image.")
            return response("submit_caption", caption="The entire crop is red.")
        with open_plugins(caption.path) as plugins:
            _, trace = describe_crop(caption, describe, self.source, self.crop, "red", [0,0,30,60], 1, plugins=plugins)
            views = [a["result"]["input_image"] for a in trace["actions"] if a["tool"] == "aux_color_palette"]
            self.assertEqual([(v["view"], v["original_size"]) for v in views],
                             [("source", self.source.size), ("crop", self.crop.size)])
            self.assertNotIn("/9j/", json.dumps(trace))

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "install the mcp extra")
    def test_real_mcp_stdio_discovery_and_image_injection(self):
        server = self.root / "server.py"
        server.write_text(SERVER)
        (self.root / "plugins.toml").write_text(CONFIG.replace('kind = "function"', 'kind = "mcp-stdio"')
            .replace('script = "palette_tool.py"', f'command = "{sys.executable}"\nargs = ["server.py"]'))
        with open_plugins(self.root) as plugins:
            self.assertEqual(list(plugins.tools), ["aux_color_palette"])
            for count in [1, 3]:
                result, image = plugins.execute("aux_color_palette", {"count": count}, self.crop, "crop")
                self.assertIsNone(image)
                self.assertIn(f"{count} colors; JPEG starts with /9j/", result["text"])

    def test_deployment_variables_for_function_and_stdio(self):
        folder = self.root / "plugins"
        folder.mkdir()
        config = CONFIG.replace("palette_tool.py", "${PALETTE_SCRIPT}")
        (folder / "plugins.toml").write_text(config)
        with patch.dict(os.environ, {"PALETTE_SCRIPT": str(EXAMPLE), "HELPER": sys.executable,
                                     "PALETTE_MODE": "mode with spaces", "HELPER_PORT": "7734"}):
            with open_plugins(folder) as tools:
                self.assertIn("aux_color_palette", tools.tools)
            launch = resolve_plugin({"command": "${HELPER}", "args": ["--mode", "${PALETTE_MODE}"],
                                     "url": "http://localhost:${HELPER_PORT}/mcp", "tools": ["${UNCHANGED}"]})
            self.assertEqual(launch["command"], sys.executable)
            self.assertEqual(launch["args"], ["--mode", "mode with spaces"])
            self.assertEqual(launch["url"], "http://localhost:7734/mcp")
            self.assertEqual(launch["tools"], ["${UNCHANGED}"])

    def test_paths_in_deployment_file_are_relative_to_its_parent(self):
        env = self.root / ".env"
        env.write_text("TOOL_SCRIPT=tools/palette.py\nLORA_ROOT=photos\nPALETTE_PYTHON=.venv/bin/python\n")
        with patch.dict(os.environ, {}, clear=True), deployment(env):
            plugin = resolve_plugin({"script": "${TOOL_SCRIPT}", "args": ["--root", "${LORA_ROOT}"],
                                     "command": "${PALETTE_PYTHON}"})
            self.assertEqual(plugin["script"], str(self.root / "tools/palette.py"))
            self.assertEqual(plugin["command"], str(self.root / ".venv/bin/python"))
            self.assertEqual(plugin["args"], ["--root", str(self.root / "photos")])

    def test_private_variables_are_excluded_from_plugin_arguments(self):
        with patch.dict(os.environ, {"LLM_API_KEY": "private", "MY_HEADER": "private"}):
            for config in [{"url": "http://localhost/${LLM_API_KEY}"},
                           {"args": ["--token=${LLM_API_KEY}"]},
                           {"command": "${MY_HEADER}", "headers_env": {"Authorization": "MY_HEADER"}}]:
                with self.assertRaisesRegex(ValueError, "headers_env") as caught:
                    resolve_plugin(config)
                self.assertNotIn("private", str(caught.exception))
            with self.assertRaisesRegex(ValueError, "MISSING_PALETTE_PORT"):
                resolve_plugin({"url": "${MISSING_PALETTE_PORT}"})

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "install the mcp extra")
    def test_header_secrets_only_reach_http_client(self):
        from anyio.from_thread import start_blocking_portal
        from lora_dataset_pipeline.plugins.mcp_client import transport

        config = {"kind": "mcp-http", "url": "${PALETTE_URL}", "headers_env": {"Authorization": "MY_HEADER"}}
        async def run():
            async with transport(resolve_plugin(config), self.root, 5):
                self.fail("unexpected connection")
        env = self.root / ".env"
        env.write_text('MY_HEADER="Bearer sample"\nPALETTE_URL=http://example.test/mcp\n')
        with patch.dict(os.environ, {}, clear=True), deployment(env), start_blocking_portal() as portal, \
             patch("lora_dataset_pipeline.plugins.mcp_client.httpx.AsyncClient", side_effect=RuntimeError) as client:
            with self.assertRaises(RuntimeError):
                portal.call(run)
            self.assertNotIn("MY_HEADER", os.environ)
            client.assert_called_once_with(headers={"Authorization": "Bearer sample"}, timeout=5)
            self.assertNotIn("Bearer sample", json.dumps(resolve_plugin(config)))
            (self.root / "plugins.toml").write_text(
                '[plugins.color]\nkind = "mcp-http"\nurl = "${PALETTE_URL}"\n'
                'tools = ["palette"]\nheaders_env = { Authorization = "MY_HEADER" }\n')
            with patch("lora_dataset_pipeline.plugins.mcp_client.connect",
                       side_effect=RuntimeError("Bearer sample")), patch("sys.stderr", new_callable=StringIO) as log:
                with open_plugins(self.root) as plugins:
                    self.assertEqual(plugins.tools, {})
                self.assertNotIn("Bearer sample", log.getvalue())

    def test_result_image_and_errors(self):
        png = BytesIO()
        self.crop.save(png, "PNG")
        info, image = normalize({"content":[{"type":"image","mimeType":"image/png",
                                             "data":base64.b64encode(png.getvalue()).decode()}]})
        self.assertTrue(info["returned_image"])
        self.assertTrue(image.startswith("/9j/"))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            normalize({"isError": True, "content":[{"type":"text","text":"unavailable"}]})
