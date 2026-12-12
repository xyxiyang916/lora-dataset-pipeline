from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lora_dataset_pipeline import records
from lora_dataset_pipeline.caption.agent import CaptionWorkspace
from lora_dataset_pipeline.cli import main
from lora_dataset_pipeline.deployment import deployment, TEMPLATE
from lora_dataset_pipeline.detection.agent import Basalt
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.pipeline import DB_NAME, initialize
from lora_dataset_pipeline.segmentation.runtime import Segmenter


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.dir))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.dir)}, clear=True))
        self.env = self.dir / ".env"
        self.data = self.dir / "data"
        self.base = "LORA_ROOT=data\nLLM_BASE_URL=http://localhost:9200/v1\nLLM_MODEL=vision\n"

    def cli(self, *args, code=0):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as error:
            self.assertEqual(main(list(args)), code, error.getvalue())
        for value in (output.getvalue(), error.getvalue()):
            self.assertNotIn("private-value", value)
        return output.getvalue()

    def test_env_example_ignores_even_a_broken_private_file(self):
        self.env.write_text("LLM_API_KEY='private-value\n")
        self.assertEqual(self.cli("env-example"), TEMPLATE.read_text())
        self.cli("init", code=1)
        self.assertFalse(self.data.exists())

    def test_file_selection_and_cli_root_take_precedence_without_leaks(self):
        self.env.write_text(self.base)
        self.assertEqual(json.loads(self.cli("init"))["root"], str(self.data))
        other = self.dir / "config" / "deployment.env"
        other.parent.mkdir()
        other.write_text("LORA_ROOT=other\n")
        os.environ["LORA_ENV_FILE"] = str(other)
        self.assertEqual(json.loads(self.cli("init"))["root"], str(other.parent / "other"))
        check = json.loads(self.cli("doctor"))["checks"]
        self.assertFalse(check["detect"]["configured"])
        check = json.loads(self.cli("doctor", "--env-file", str(self.env)))["checks"]
        self.assertEqual(check["caption"]["model"], "vision")
        os.environ["LORA_ROOT"] = "~/shell"
        self.assertEqual(json.loads(self.cli("init"))["root"], str(self.dir / "shell"))
        self.assertEqual(json.loads(self.cli("init", "--root", "cli"))["root"], str(self.dir / "cli"))
        self.cli("init", "--env-file", "missing", code=1)
        self.assertNotIn("LLM_MODEL", os.environ)

    def test_nodes_credentials_cache_and_relative_worker_paths(self):
        initialize(self.data)
        (self.dir / "key file").write_text("private-value")
        self.env.write_text(self.base + """
LLM_API_KEY_FILE="key file"
LLM_ENABLE_THINKING=false
DETECT_MODEL=grounding
CAPTION_BASE_URL=https://caption.invalid/v1
CAPTION_ENABLE_THINKING=true
SEGMENTATION_PYTHON=workers/bin/python
SEGMENTATION_MODELS_DIR=weights
""")
        with records.database(self.data / DB_NAME) as db:
            with deployment():
                det = Workspace(self.data)
                cap = CaptionWorkspace(self.data)
                before = det.fingerprint(db), cap.revision
                self.assertEqual(Basalt(det.config).token, "private-value")
                self.assertFalse(det.config["enable_thinking"])
                self.assertTrue(cap.config["enable_thinking"])
                self.assertEqual(det.config["model"], "grounding")
                self.assertIsNone(Basalt(cap.config).token)
                self.assertEqual(cap.config["model"], "vision")
                self.assertNotIn("key file", json.dumps(det.config))
                worker = Segmenter(self.data, det.config)
                self.assertEqual(worker.folder, self.dir / "weights")
                self.assertEqual(worker.python, str(self.dir / "workers/bin/python"))
            self.env.write_text(self.env.read_text() + "CAPTION_API_KEY='private-value#with$symbols'\n")
            with deployment():
                cap = CaptionWorkspace(self.data)
                self.assertEqual(Basalt(cap.config).token, "private-value#with$symbols")
                self.assertEqual(before, (Workspace(self.data).fingerprint(db), cap.revision))
                self.assertNotIn("private-value", json.dumps(cap.config))
                self.assertNotIn("CAPTION_API_KEY", os.environ)
                os.environ["CAPTION_MODEL"] = "different"
                self.assertNotEqual(before[1], CaptionWorkspace(self.data).revision)
                self.assertEqual(before[0], Workspace(self.data).fingerprint(db))
        for file in (self.data / "agent").rglob("agent.toml"):
            self.assertNotIn("base_url", file.read_text())
            self.assertNotIn("model =", file.read_text())
            self.assertNotIn("private-value", file.read_text())

    def test_server_overrides_cannot_inherit_the_other_endpoint_key(self):
        initialize(self.data)
        self.env.write_text(self.base + "LLM_API_KEY=private-value\nCAPTION_API_KEY=private-value-2\n")
        with deployment():
            os.environ["LLM_BASE_URL"] = "https://new.invalid/v1"
            for profile in (Workspace, CaptionWorkspace):
                self.assertIsNone(Basalt(profile(self.data).config).token)
            os.environ["LLM_API_KEY"] = "new-key"
            self.assertEqual(Basalt(Workspace(self.data).config).token, "new-key")
            os.environ["CAPTION_BASE_URL"] = "https://third.invalid/v1"
            self.assertIsNone(Basalt(CaptionWorkspace(self.data).config).token)

    def test_no_model_for_quality_but_required_before_routing_with_targets(self):
        self.env.write_text("LORA_ROOT=data\n")
        self.cli("init")
        self.cli("run")
        (self.data / "targets.yaml").write_text("targets: [{name: x, description: x}]")
        inp = self.data / "input" / "invalid.jpg"
        inp.write_bytes(b"broken")
        self.cli("run", code=1)
        self.assertTrue(inp.exists())
        self.cli("run", "--dry-run")
        self.assertTrue(inp.exists())

    def test_doctor_errors_do_not_disclose_credentials(self):
        self.env.write_text(self.base + "LLM_API_KEY=private-value\nLLM_API_KEY_FILE=some-file\n")
        self.cli("doctor", code=1)
        self.env.write_text(self.base + "LLM_API_KEY=private-value\n")
        self.cli("init")
        plugin = self.data / "agent/detect/plugins.toml"
        plugin.write_text('[plugins.ocr]\nkind="mcp-http"\nurl="${OCR_URL}"\n')
        self.cli("doctor", code=1)
        self.env.write_text(self.env.read_text() + "OCR_URL=https://ocr.invalid/mcp\n")
        self.cli("doctor")

    def test_base_template_and_disabled_plugins_need_no_extension_variables(self):
        template = self.cli("env-example")
        self.assertEqual({line.split("=", 1)[0] for line in template.splitlines() if line and not line.startswith("#")},
                         {"LORA_ROOT", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY",
                          "LLM_API_KEY_FILE", "LLM_ENABLE_THINKING"})
        self.assertNotIn("VISION_AUX", template)
        self.env.write_text(self.base)
        self.assertEqual(self.cli("plugin-env"), "")
        self.assertFalse(self.data.exists())
        self.cli("init")
        self.assertEqual(self.cli("plugin-env").splitlines()[1:],
                         ["SEGMENTATION_MODELS_DIR=", "SEGMENTATION_PYTHON="])
        (self.data / "agent/detect/plugins.toml").write_text("[plugins]\nenabled=[]\n")
        self.assertEqual(self.cli("plugin-env"), "")
        (self.data / "agent/caption/plugins.toml").write_text(
            '[plugins.disabled]\nkind="vision"\nenabled=false\nenv_prefix="ignored!"\n'
            '[plugins.palette]\nkind="function"\nscript="palette.py"\ntools=["sample"]\n')
        self.assertEqual(self.cli("plugin-env"), "")
        self.assertEqual(json.loads(self.cli("doctor"))["errors"], 0)

    def test_plugin_env_lists_names_across_nodes_without_executing_or_echoing(self):
        self.env.write_text(self.base + 'OCR_HEADER="private-value"\nDEVICE_NAME=gpu\n')
        self.cli("init")
        source = self.data / "agent/detect/plugins.toml"
        dest = self.data / "agent/caption/plugins.toml"
        source.write_text('''
[plugins]
enabled = []
[plugins.parts]
kind = "mcp-stdio"
command = "${SEG_INTERPRETER}"
args = ["--weights", "${WEIGHT_FILE}"]
env = { DEVICE = "DEVICE_NAME" }
tools = ["segment"]
[plugins.ocr]
kind = "mcp-http"
url = "${OCR_ENDPOINT}/mcp"
headers_env = { Authorization = "OCR_HEADER" }
tools = ["read"]
''')
        dest.write_text('''
[plugins.colors]
kind = "function"
script = "${COLOR_SCRIPT}"
env = { CUDA_DEVICE = "DEVICE_NAME" }
tools = ["palette"]
[plugins.ignored]
kind = "vision"
enabled = false
''')
        before = self.env.read_bytes()
        with patch("subprocess.Popen", side_effect=AssertionError("launched a plugin")), \
             patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            output = self.cli("plugin-env")
            self.assertEqual([line for line in output.splitlines() if line and not line.startswith("#")],
                             ["COLOR_SCRIPT=", "DEVICE_NAME=", "OCR_ENDPOINT=", "OCR_HEADER=",
                              "SEG_INTERPRETER=", "WEIGHT_FILE="])
            self.assertNotIn("gpu", output)
            self.assertEqual(before, self.env.read_bytes())
            result = json.loads(self.cli("doctor", code=1))
            self.assertIn("WEIGHT_FILE", result["checks"]["detect"]["error"])
            self.assertIn("COLOR_SCRIPT", result["checks"]["caption"]["error"])
            self.assertNotIn("DEVICE_NAME", result["checks"]["detect"]["error"])

    def test_custom_vision_prefix_and_no_substitution_for_primary_agent(self):
        self.env.write_text("LORA_ROOT=data\n")
        self.cli("init")
        entry = '[plugins]\nenabled=[]\n[plugins.review]\nkind="vision"\nenv_prefix="FINE_DETAIL"\n'
        for node in ("caption", "detect"):
            (self.data / "agent" / node / "plugins.toml").write_text(entry)
        required, optional = self.cli("plugin-env").strip().split("\n\n")
        self.assertEqual(required.splitlines()[1:], ["FINE_DETAIL_BASE_URL=", "FINE_DETAIL_MODEL="])
        self.assertEqual(optional.splitlines()[1:], ["FINE_DETAIL_API_KEY=", "FINE_DETAIL_API_KEY_FILE=",
                                                     "FINE_DETAIL_ENABLE_THINKING="])
        self.env.write_text("LORA_ROOT=data\nFINE_DETAIL_BASE_URL=http://example.invalid/v1\n"
                            "FINE_DETAIL_MODEL=detail\n")
        (self.data / "targets.yaml").write_text("targets: [{name: tag, description: tag}]")
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            self.cli("run", code=1)
            checks = json.loads(self.cli("doctor", code=1))["checks"]
            self.assertIn("LLM_BASE_URL", checks["caption"]["error"])
            self.env.write_text(self.base + 'FINE_DETAIL_BASE_URL=http://example.invalid/v1\nFINE_DETAIL_MODEL=detail\n')
            self.assertEqual(json.loads(self.cli("doctor"))["errors"], 0)

    def test_plugin_settings_checked_before_routing_with_targets(self):
        self.env.write_text(self.base)
        self.cli("init")
        (self.data / "targets.yaml").write_text("targets: [{name: tag, description: tag}]")
        (self.data / "agent/caption/plugins.toml").write_text(
            '[plugins.x]\nkind="function"\nscript="demo.py"\nenv={MODEL_DIR="MY_MODEL_PATH"}\ntools=["x"]')
        source = self.data / "input" / "test.jpg"
        source.write_bytes(b"invalid")
        self.cli("run", code=1)
        self.assertTrue(source.exists())
        self.assertIn("MY_MODEL_PATH", self.cli("plugin-env"))
