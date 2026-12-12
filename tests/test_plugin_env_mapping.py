from contextlib import redirect_stderr
from io import StringIO
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lora_dataset_pipeline.deployment import deployment
from lora_dataset_pipeline.plugins.registry import (
    enabled_plugins, open_plugins, plugin_env, plugin_env_names, resolve_plugin,
)


MAPPING = 'env = { WEIGHTS = "MY_SEG_WEIGHTS", DEVICE = "MY_DEVICE" }\n'
FUNCTION = '[plugins.local]\nkind = "function"\nscript = "test.py"\ntools = ["ready"]\n' + MAPPING
CODE = """
import os
assert os.environ["WEIGHTS"] == "raw ${value} # file"
assert os.environ["DEVICE"] in {"cpu", "gpu"}
assert "UNRELATED_PRIVATE" not in os.environ
assert "MY_SEG_WEIGHTS" not in os.environ
"""
TOOL = """
assert os.environ["PATH"]
TOOLS = [{"type": "function", "function": {"name": "ready", "parameters": {"type": "object"}}}]
def call(name, arguments):
    return {"structuredContent": {"ready": os.environ["DEVICE"] == "cpu"}}
"""
STDIO = """
from mcp.server.fastmcp import FastMCP
server = FastMCP("fixture")
@server.tool()
def ready() -> str:
    return "ok" if os.environ["DEVICE"] == "cpu" else "error"
server.run()
"""


class PluginDeploymentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "plugins.toml"
        self.env = self.root / ".env"
        self.env.write_text('MY_SEG_WEIGHTS="raw ${value} # file"\nMY_DEVICE=cpu\nUNRELATED_PRIVATE=private\n')
        self.enterContext(patch.dict(os.environ, {"PATH": os.defpath}, clear=True))
        self.enterContext(deployment(self.env))

    def test_enabled_entries_are_read_only(self):
        self.assertEqual(list(enabled_plugins(self.path)), [])
        self.path.write_text(FUNCTION + '[plugins.disabled]\nenabled=false\n')
        self.assertEqual([alias for alias, _ in enabled_plugins(self.path)], ["local"])
        for text in ('plugins = []', '[plugins]\nbad = 1', '[plugins.bad]\nenabled = "true"'):
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                list(enabled_plugins(self.path))
        self.path.unlink()
        self.path.symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "symlink"):
            list(enabled_plugins(self.path))

    def test_reject_invalid_names_kinds_and_literal_values(self):
        self.assertEqual(plugin_env_names({"kind": "mcp-http"}), {})
        for kind in ("vision", "mcp-http", "other"):
            with self.assertRaises(ValueError):
                plugin_env_names({"kind": kind, "env": {}})
        for mapping in (None, [], {1: "G"}, {"KEY": "${SECRET}"}, {"": "VAR"},
                        {"DEVICE": "direct value"}, {"ABC": 1}, {"1BAD": "VAR"}, {"A": "A-B"}):
            with self.assertRaises(ValueError):
                plugin_env_names({"kind": "function", "env": mapping})

    def test_raw_values_are_selected_without_global_changes(self):
        config = {"kind": "function", "env": {"WEIGHTS": "MY_SEG_WEIGHTS", "DEVICE": "MY_DEVICE"}}
        self.assertEqual(resolve_plugin(config)["env"], config["env"])
        self.assertEqual(plugin_env(config), {"WEIGHTS": "raw ${value} # file", "DEVICE": "cpu"})
        self.assertNotIn("WEIGHTS", os.environ)
        with patch.dict(os.environ, MY_DEVICE="gpu"):
            self.assertEqual(plugin_env(config)["DEVICE"], "gpu")

    def test_function_cache_omits_mapped_values(self):
        self.path.write_text(FUNCTION)
        (self.root / "test.py").write_text(CODE + TOOL)
        with open_plugins(self.root) as plugins:
            result, _ = plugins.execute("aux_local_ready", {}, None, "source")
            self.assertTrue(result["data"]["ready"])
            revision = plugins.revision("initial")
            self.assertNotIn("raw", json.dumps(plugins.signature))
        with patch.dict(os.environ, MY_DEVICE="gpu"), open_plugins(self.root) as plugins:
            self.assertEqual(revision, plugins.revision("initial"))
            result, _ = plugins.execute("aux_local_ready", {}, None, "source")
            self.assertFalse(result["data"]["ready"])
        self.path.write_text(FUNCTION + 'version="2"\n')
        with open_plugins(self.root) as plugins:
            self.assertNotEqual(revision, plugins.revision("initial"))

    def test_function_error_does_not_echo_child_settings(self):
        self.path.write_text(FUNCTION)
        (self.root / "test.py").write_text(CODE + TOOL + """
def call(name, arguments):
    return {"isError": True, "content": [{"type": "text", "text": os.environ["WEIGHTS"]}]}
""")
        with open_plugins(self.root) as plugins:
            with self.assertRaisesRegex(ValueError, "rejected") as caught:
                plugins.execute("aux_local_ready", {}, None, "source")
            self.assertNotIn("raw", str(caught.exception))

    def test_missing_mapping_never_launches_any_provider(self):
        errors = StringIO()
        for kind in ("function", "mcp-stdio"):
            self.path.write_text(FUNCTION.replace('"function"', json.dumps(kind)).replace("MY_DEVICE", "ABSENT"))
            with patch("subprocess.Popen") as launch, redirect_stderr(errors):
                with self.assertRaisesRegex(ValueError, "ABSENT") as caught:
                    with open_plugins(self.root):
                        self.fail("provider should not be started")
                launch.assert_not_called()
                self.assertNotIn("raw", str(caught.exception))
        self.assertEqual(errors.getvalue(), "")

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "install the mcp extra")
    def test_mcp_child_receives_only_opted_in_dotenv_values(self):
        server = self.root / "server.py"
        server.write_text(CODE + STDIO)
        self.path.write_text(FUNCTION.replace('"function"', '"mcp-stdio"').replace(
            'script = "test.py"', 'command = ' + json.dumps(sys.executable) + '\nargs = ["server.py"]'))
        with open_plugins(self.root) as plugins:
            result, _ = plugins.execute("aux_local_ready", {}, None, "source")
            self.assertEqual(result["text"], ["ok"])
            self.assertNotIn("raw", json.dumps(plugins.signature))
