from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from lora_dataset_pipeline.caption.agent import CaptionWorkspace
from lora_dataset_pipeline.detection.agent import Basalt
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.doctor import doctor
from lora_dataset_pipeline.pipeline import DB_NAME, initialize
from lora_dataset_pipeline import records


def response(name, color):
    tool = {"id": "1", "type": "function", "function": {
        "name": name, "arguments": json.dumps({"color": color})}}
    result = {"choices": [{"message": {"tool_calls": [tool]}}], "usage": {"total_tokens": 123}}
    return BytesIO(json.dumps(result).encode())


class DoctorTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "new"
        env = patch.dict(os.environ, {"HOME": temporary.name}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.config = {"model": "fixture-vision", "base_url": "http://localhost:8099/v1", "max_tokens": 256, "temperature": 0.0}

    def test_offline_doctor_never_creates_files_or_reaches_network(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            result = doctor(self.root)
            self.assertEqual(result["errors"], 0, result)
            self.assertFalse(self.root.exists())
            initialize(self.root)
            (self.root / "targets.yaml").write_text("targets: invalid")
            (self.root / "input/ignore.jpg").write_bytes(b"fake")
            before = list(self.root.rglob("*"))
            result = doctor(self.root, config=self.root / "missing.toml")
            self.assertEqual(result["errors"], 2, result)
            self.assertFalse(result["checks"]["quality"]["ok"])
            self.assertFalse(result["checks"]["targets"]["ok"])
            self.assertEqual(list(self.root.rglob("*")), before)

    def test_portable_probe_no_user_data(self):
        os.environ.update(OPENAI_BASE_URL="http://127.0.0.1:9000/v1/", OPENAI_API_KEY="secret",
                          LORA_MODEL="custom-vision")
        initialize(self.root)
        (self.root / "targets.yaml").write_text("targets: [{name: PRIVATE, description: PRIVATE}]")
        (self.root / "input/PRIVATE.jpg").write_bytes(b"private")
        replies = [response("inspect_color", "blue"), response("submit_color", "red")]
        with patch("urllib.request.urlopen", side_effect=replies) as post:
            result = doctor(self.root, probe=True)
        self.assertEqual(result["errors"], 0, result)
        self.assertEqual(post.call_count, 2)
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("PRIVATE", json.dumps(result))
        for i, sent in enumerate(post.call_args_list):
            req = sent.args[0]
            self.assertEqual(req.full_url, "http://127.0.0.1:9000/v1/chat/completions")
            self.assertEqual(req.get_header("Authorization"), "Bearer secret")
            self.assertNotIn(b"PRIVATE", req.data)
            payload = json.loads(req.data)
            self.assertNotIn("chat_template_kwargs", payload)
            self.assertEqual(payload["model"], "custom-vision")
            self.assertEqual(payload["messages"][-1]["content"][-1]["type"], "image_url")
            if i:
                self.assertEqual(payload["tool_choice"]["function"]["name"], "submit_color")
                self.assertEqual(payload["messages"][-2]["role"], "tool")
            else:
                self.assertEqual(payload["tool_choice"], "required")

    def test_failure_does_not_echo_auth_or_remote_data(self):
        os.environ.update(BASALT_API_KEY="secret", BASALT_BASE_URL="http://localhost:8099/v1", LORA_MODEL="fixture")
        error = HTTPError("http://example.invalid", 401, "secret", {}, BytesIO(b"secret"))
        with patch("urllib.request.urlopen", side_effect=error) as post:
            result = doctor(self.root, probe=True)
        self.assertEqual(result["errors"], 2)
        self.assertEqual(post.call_count, 1)
        self.assertNotIn("secret", json.dumps(result))
        self.assertIn("401", json.dumps(result))
        with patch("urllib.request.urlopen", return_value=response("inspect_color", "red")):
            self.assertGreater(doctor(self.root, probe=True)["errors"], 0)
        os.environ["BASALT_API_KEY_FILE"] = str(self.root / "private-filename")
        del os.environ["BASALT_API_KEY"]
        result = doctor(self.root)
        self.assertGreater(result["errors"], 0)
        self.assertNotIn("private-filename", json.dumps(result))

    def test_legacy_and_per_node_auth_keep_cache_stable(self):
        initialize(self.root)
        for node in ("detect", "caption"):
            config = self.root / "agent" / node / "agent.toml"
            (Workspace if node == "detect" else CaptionWorkspace)(self.root)
            config.write_text('base_url="http://localhost:8099/v1"\nmodel="fixture"\n' + config.read_text())
        with records.database(self.root / DB_NAME) as db:
            old = Workspace(self.root).fingerprint(db), CaptionWorkspace(self.root).revision
            for node in ["detect", "caption"]:
                folder = self.root / "agent" / node
                config = folder / "agent.toml"
                config.write_text('api_key_file = "private-file"\n' + config.read_text())
                (folder / "private-file").write_text("token-value\n")
            detect, caption = Workspace(self.root), CaptionWorkspace(self.root)
            self.assertEqual(old, (detect.fingerprint(db), caption.revision))
            self.assertEqual(Basalt(detect.config).token, "token-value")
            os.environ["OPENAI_API_KEY"] = "unrelated"
            self.assertEqual(Basalt(caption.config).token, "token-value")
            os.environ["OPENAI_BASE_URL"] = "http://localhost:1234/v1"
            detect, caption = Workspace(self.root), CaptionWorkspace(self.root)
            self.assertEqual(Basalt(caption.config).token, "unrelated")
            self.assertNotEqual(old[0], detect.fingerprint(db))
            self.assertNotEqual(old[1], caption.revision)
            del os.environ["OPENAI_API_KEY"]
            self.assertIsNone(Basalt(detect.config).token)
            os.environ["LORA_MODEL"] = "new-model"
            self.assertNotEqual(Workspace(self.root).fingerprint(db), detect.fingerprint(db))
            self.assertNotEqual(CaptionWorkspace(self.root).revision, caption.revision)

    def test_both_auth_families_and_usage(self):
        for prefix in ["OPENAI", "BASALT"]:
            with self.subTest(prefix=prefix), patch.dict(os.environ, {}, clear=True):
                key = self.root.parent / "key"
                key.write_text("abc")
                os.environ[prefix + "_BASE_URL"] = "http://127.0.0.1:8888/v1"
                os.environ[prefix + "_API_KEY_FILE"] = str(key)
                client = Basalt(self.config)
                self.assertEqual(client.token, "abc")
                with patch("urllib.request.urlopen", return_value=response("inspect_color", "red")) as post:
                    client([], [], False)
                self.assertEqual(client.last_usage, {"total_tokens": 123})
                payload = json.loads(post.call_args.args[0].data)
                self.assertEqual("chat_template_kwargs" in payload, prefix == "BASALT")
                os.environ[prefix + "_API_KEY"] = "precedence"
                self.assertEqual(Basalt(self.config).token, "precedence")
        self.assertIsNone(Basalt(self.config).token)
        with patch("urllib.request.urlopen", return_value=response("inspect_color", "blue")) as post:
            Basalt(dict(self.config, enable_thinking=False))([], [], False)
            self.assertEqual(json.loads(post.call_args.args[0].data)["chat_template_kwargs"], {"enable_thinking": False})
        with self.assertRaises(ValueError):
            Basalt(dict(self.config, base_url="http://user:secret@server/v1"))
