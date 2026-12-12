from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from lora_dataset_pipeline.deployment import deployment
from lora_dataset_pipeline.plugins.vision import VisionObserver


def reply(answer, **extra):
    message = {"content": answer, **extra}
    return BytesIO(json.dumps({"choices": [{"message": message}]}).encode())


class TestVisionObserver(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VISION_AUX_BASE_URL": "http://example.invalid/v1/",
            "VISION_AUX_MODEL": "observer",
            "LLM_BASE_URL": "http://example.invalid/v1",
            "LLM_MODEL": "primary",
            "LLM_API_KEY": "primary-secret",
            "LLM_ENABLE_THINKING": "1",
        }, clear=True))
        self.open = self.enterContext(patch("lora_dataset_pipeline.plugins.vision.request.urlopen"))

    def test_single_image_no_tools_no_shared_auth(self):
        model = VisionObserver({"kind": "vision"})
        self.assertEqual(model.max_calls, 2)
        self.open.return_value = BytesIO(json.dumps({
            "model": "server-provided name",
            "choices": [{"message": {"content": "  Blue. ", "reasoning_content": "internal"}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": False, "total_tokens": -1,
                      "other": "unsafe"},
        }).encode())
        observed = model.ask("Which color?", "/9j/fake", "crop")
        self.assertEqual(observed, {"answer": "Blue.", "model": "observer", "usage": {"prompt_tokens": 15}})
        self.open.assert_called_once()
        req, = self.open.call_args.args
        self.assertEqual(self.open.call_args.kwargs, {"timeout": 60})
        self.assertEqual(req.full_url, "http://example.invalid/v1/chat/completions")
        self.assertFalse(req.has_header("Authorization"))
        body = json.loads(req.data)
        messages = body.pop("messages")
        self.assertEqual(body, {"model": "observer", "max_tokens": 256, "temperature": 0.0})
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        text, image = messages[1]["content"]
        self.assertIn("crop", text["text"])
        self.assertIn("Which color?", text["text"])
        self.assertEqual(image, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/fake"}})

    def test_dedicated_deployment_and_shell_endpoint_override(self):
        with TemporaryDirectory() as temp:
            env = Path(temp) / "deployment.env"
            (env.parent / "secret").write_text("local-secret\n")
            env.write_text("OTHER_BASE_URL=https://observer.invalid/api\nOTHER_MODEL=ocr\n"
                           "OTHER_API_KEY_FILE=secret\nOTHER_ENABLE_THINKING=false\n")
            config = {"kind": "vision", "env_prefix": "OTHER", "timeout": 10, "temperature": 0.2,
                      "max_tokens": 64, "system_prompt": "Read visible text.", "max_calls": 3}
            self.open.side_effect = [reply("ABC"), reply("123")]
            with deployment(env):
                model = VisionObserver(config)
                self.assertEqual(model.max_calls, 3)
                model.ask("Read", "/9j/fake", "source")
                req, = self.open.call_args.args
                self.assertEqual(req.get_header("Authorization"), "Bearer local-secret")
                self.assertNotIn("Authorization", req.headers)
                self.assertEqual(self.open.call_args.kwargs, {"timeout": 10})
                body = json.loads(req.data)
                self.assertEqual(body["model"], "ocr")
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
                self.assertEqual(body["messages"][0]["content"], "Read visible text.")
                self.assertEqual(body["max_tokens"], 64)
                self.assertEqual(body["temperature"], 0.2)
                os.environ["OTHER_BASE_URL"] = "https://replacement.invalid/v1"
                other = VisionObserver(config)
                self.assertNotEqual(model.revision, other.revision)
                other.ask("Read", "/9j/new", "crop")
                self.assertFalse(self.open.call_args.args[0].has_header("Authorization"))

    def test_revision_tracks_effective_model_not_secrets(self):
        config = {"kind": "vision"}
        original = VisionObserver(config).revision
        os.environ["VISION_AUX_API_KEY"] = "new-secret"
        self.assertEqual(original, VisionObserver(config).revision)
        for key, value in (("version", "v2"), ("system_prompt", "Look closely."), ("temperature", 0.7),
                           ("max_calls", 5), ("max_tokens", 150), ("description", "OCR")):
            self.assertNotEqual(original, VisionObserver({**config, key: value}).revision)
        for key, value in (("VISION_AUX_MODEL", "other"), ("VISION_AUX_ENABLE_THINKING", "0")):
            with patch.dict(os.environ, {key: value}):
                self.assertNotEqual(original, VisionObserver(config).revision)

    def test_invalid_settings_and_no_fallback(self):
        for key, value in (("base_url", "https://example.invalid"), ("model", "local"), ("api_key", "oops"),
                           ("api_key_file", "file"), ("headers_env", {}), ("env_prefix", "LLM"),
                           ("env_prefix", "OPENAI"), ("env_prefix", "DETECT"), ("env_prefix", "CAPTION"),
                           ("env_prefix", "A-B"), ("max_calls", 0), ("max_tokens", True), ("description", ""),
                           ("temperature", float("nan")), ("system_prompt", 1), ("timeout", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                VisionObserver({"kind": "vision", key: value})
        for key, value in (("BASE_URL", ""), ("MODEL", ""), ("ENABLE_THINKING", "invalid"),
                           ("BASE_URL", "https://user:secret@example.invalid/v1"),
                           ("BASE_URL", "https://example.invalid/v1?api_key=secret")):
            with patch.dict(os.environ, {"VISION_AUX_" + key: value}), self.assertRaises(ValueError):
                VisionObserver({"kind": "vision"})
        self.open.assert_not_called()

    def test_no_tool_requests_or_response_leaks(self):
        os.environ["VISION_AUX_API_KEY"] = "aux-secret"
        model = VisionObserver({"kind": "vision"})
        responses = [
            HTTPError("https://example.invalid", 404, "aux-secret", None, None),
            OSError("aux-secret"), BytesIO(b"aux-secret"), reply(None), reply(" "),
            reply("/9j/fake"), reply("aux-secret"), reply("data:image/jpeg;base64,other"),
            reply("unsafe", tool_calls=[{"name": "exec"}]), reply([{"text": "aux-secret"}]),
        ]
        self.open.side_effect = responses
        for _ in responses:
            with self.assertRaises(RuntimeError) as caught:
                model.ask("What?", "/9j/fake", "source")
            self.assertNotIn("aux-secret", str(caught.exception))
            self.assertNotIn("/9j/fake", str(caught.exception))
        self.assertEqual(self.open.call_args.args[0].get_header("Authorization"), "Bearer aux-secret")
        self.assertEqual(self.open.call_count, len(responses))

    def test_short_placeholder_key_is_not_a_word_filter(self):
        os.environ["VISION_AUX_API_KEY"] = "x"
        self.open.return_value = reply("A fox.")
        model = VisionObserver({"kind": "vision"})
        self.assertEqual(model.ask("Which animal?", "/9j/fake", "source")["answer"], "A fox.")
