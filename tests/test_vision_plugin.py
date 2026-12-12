"""Exercise whole-image and crop requests with generated pixels and a simulated service."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from lora_dataset_pipeline.caption.agent import CaptionWorkspace, describe_crop
from lora_dataset_pipeline.detection.agent import locate
from lora_dataset_pipeline.detection.tools import VisualTools
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.doctor import doctor
from lora_dataset_pipeline.plugins.registry import open_plugins


ASK = "aux_second_opinion_ask"
CONFIG = '[plugins.second_opinion]\nkind = "vision"\n'


def response(name, **args):
    return {"tool_calls": [{"id": "test", "function": {"name": name, "arguments": json.dumps(args)}}]}


def reply(answer="Blue."):
    return BytesIO(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())


class TestVisionPlugin(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "VISION_AUX_BASE_URL": "http://observer.invalid/v1", "VISION_AUX_MODEL": "second",
            "VISION_AUX_API_KEY": "observer-secret", "LLM_BASE_URL": "http://main.invalid/v1",
            "LLM_MODEL": "main", "LLM_API_KEY": "primary-secret",
        }, clear=True))
        self.post = self.enterContext(patch("urllib.request.urlopen"))
        self.profile = CaptionWorkspace(self.root)
        self.config = self.profile.path / "plugins.toml"
        self.source = Image.new("RGB", (1600, 800), "red")
        self.source.paste("blue", (800, 0, 1600, 800))
        self.source.info["comment"] = b"private-metadata"
        self.crop = self.source.crop((800, 0, 1600, 800))

    def caption(self, plugins, chat):
        return describe_crop(self.profile, chat, self.source, self.crop, "blue", [800, 0, 1600, 800], 1,
                             plugins=plugins, source_size=(3200, 1600))

    def test_views_region_and_separate_budgets_per_crop(self):
        self.config.write_text(CONFIG + "max_calls=3\n")
        self.post.side_effect = [reply(message) for message in ("Two colors.", "Blue.", "Red.") * 2]

        def chat(messages, tools, final):
            allowed = {t["function"]["name"]: t["function"] for t in tools}
            results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            if not results:
                self.assertEqual(allowed[ASK]["parameters"]["properties"]["view"]["enum"], ["source"])
                return response(ASK, question="How many colors?")
            if len(results) == 1:
                self.assertEqual(results[-1]["data"]["answer"], "Two colors.")
                return response("describe_source", description="The image contains two colored squares.")
            if len(results) == 2:
                self.assertIn("crop", allowed[ASK]["parameters"]["properties"]["view"]["enum"])
                return response(ASK, question="Which color?", box=[0, 0, 500, 500])
            if len(results) == 3:
                self.assertEqual(results[-1]["input_image"]["view"], "crop")
                return response(ASK, question="Which color?", view="source", box=[0, 0, 500, 1000])
            self.assertNotIn(ASK, allowed)
            self.assertEqual(results[-1]["input_image"]["window_px"], [0, 0, 1600, 1600])
            self.assertEqual(results[-1]["remaining_calls"], 0)
            return response("submit_caption", caption="A blue square fills the frame.")

        with open_plugins(self.profile.path) as plugins:
            for _ in range(2):
                caption, trace = self.caption(plugins, chat)
                self.assertEqual(caption, "A blue square fills the frame.")
                for marker in ("secret", "base64", "/9j/", "observer.invalid"):
                    self.assertNotIn(marker, json.dumps(trace))
        self.assertEqual(self.post.call_count, 6)
        for i, (call, size) in enumerate(zip(self.post.call_args_list, [(896, 448), (400, 400), (800, 800)] * 2)):
            req = call.args[0]
            body = json.loads(req.data)
            self.assertEqual(req.get_header("Authorization"), "Bearer observer-secret")
            self.assertEqual(len(body["messages"]), 2)
            self.assertNotIn("tools", body)
            data = base64.b64decode(body["messages"][1]["content"][1]["image_url"]["url"].split(",")[1])
            self.assertNotIn(b"private-metadata", data)
            with Image.open(BytesIO(data)) as sent:
                self.assertEqual(sent.size, size)
                self.assertGreater(sent.getpixel((5, 5))[2 if i % 3 == 1 else 0], 240)

    def test_early_crop_and_attempts_to_inject_images_are_blocked(self):
        self.config.write_text(CONFIG)
        with open_plugins(self.profile.path) as plugins:
            for bad in ({"image": "base64"}, {"url": "external"}, {"model": "other"},
                        {"box": [500, 0, 499, 1]}, {"box": [0, 0, 500, 1001]}):
                with self.assertRaises(ValueError):
                    plugins.execute(ASK, {"question": "Check", **bad}, self.source, "source")
            parallel = response("describe_source", description="The image has two colors.")
            parallel["tool_calls"] += response(ASK, question="Check", view="crop")["tool_calls"]
            _, trace = self.caption(plugins, Mock(side_effect=[
                parallel, response("submit_caption", caption="The image is blue.")]))
            self.assertIn("error", trace["actions"][1]["result"])
        self.post.assert_not_called()

    def test_failed_request_counts_but_does_not_prevent_caption(self):
        self.config.write_text(CONFIG + "max_calls=1\n")
        self.post.side_effect = TimeoutError("private detail")
        multiple = response(ASK, question="Check the color.")
        multiple["tool_calls"] += response(ASK, question="Check again.")["tool_calls"]
        with open_plugins(self.profile.path) as plugins:
            caption, trace = self.caption(plugins, Mock(side_effect=[
                response("describe_source", description="A scene with two colors."), multiple,
                response("submit_caption", caption="The image is blue.")]))
        self.assertEqual(caption, "The image is blue.")
        self.assertEqual(self.post.call_count, 1)
        self.assertNotIn("private detail", json.dumps(trace))
        self.assertIn("No calls left", trace["actions"][2]["result"]["error"])

    def test_detect_source_and_no_false_negative_on_failure(self):
        profile = Workspace(self.root)
        (profile.path / "plugins.toml").write_text(CONFIG + "max_calls=1\n")
        visual = VisualTools(self.source, Mock(available=()), None, profile, "task", 1)
        self.post.side_effect = [reply("Blue on the right."), TimeoutError()]
        with open_plugins(profile.path) as plugins:
            chat = Mock(side_effect=[response(ASK, question="Which side is blue?"),
                                     response("submit_boxes", ids=[], boxes=[[500, 0, 1000, 1000]])])
            result = locate("blue", visual, chat, profile, plugins=plugins)
            self.assertEqual(result["boxes"][0]["bbox_px"], [800, 0, 1600, 800])
            profile.tools = {"submit_boxes": profile.tools["submit_boxes"]}
            chat = Mock(return_value=response(ASK, question="Check"))
            with self.assertRaisesRegex(RuntimeError, "without evidence"):
                locate("blue", visual, chat, profile, plugins=plugins)
            self.assertEqual(chat.call_count, 1)

    def test_disabled_cache_revision_and_independent_observers(self):
        self.config.write_text('[plugins]\nenabled = []\n')
        with open_plugins(self.profile.path) as plugins:
            self.assertFalse(plugins.tools)
            self.assertEqual(plugins.revision("prior"), "prior")
        self.config.write_text(CONFIG + 'max_calls=1\n[plugins.ocr]\nkind="vision"\nenv_prefix="READER"\n')
        os.environ.update(READER_BASE_URL="http://reader.invalid/v1", READER_MODEL="reader")
        self.post.side_effect = [reply(), reply("Label")]
        with open_plugins(self.profile.path) as plugins:
            revision = plugins.revision("prior")
            self.assertNotEqual(revision, "prior")
            for name in [ASK, "aux_ocr_ask"]:
                plugins.execute(name, {"question": "What is visible?"}, self.source, "source")
            self.assertEqual(list(plugins.offered("source")), ["aux_ocr_ask"])
            self.assertFalse(self.post.call_args.args[0].has_header("Authorization"))
        os.environ["VISION_AUX_API_KEY"] = "rotated"
        with open_plugins(self.profile.path) as plugins:
            self.assertEqual(revision, plugins.revision("prior"))
        os.environ["READER_MODEL"] = "another"
        with open_plugins(self.profile.path) as plugins:
            self.assertNotEqual(revision, plugins.revision("prior"))

    def test_offline_doctor_and_optional_observer_probe(self):
        self.config.write_text(CONFIG)
        model = os.environ.pop("VISION_AUX_MODEL")
        self.assertFalse(doctor(self.root)["checks"]["caption"]["ok"])
        os.environ["VISION_AUX_MODEL"] = model
        self.assertEqual(doctor(self.root)["checks"]["caption_vision"]["tools"], [ASK])
        self.post.assert_not_called()
        self.post.return_value = reply()
        with patch("lora_dataset_pipeline.doctor._probe"):
            result = doctor(self.root, probe=True)
        self.assertTrue(result["checks"][f"caption_{ASK}_probe"]["ok"])
        self.assertEqual(self.post.call_count, 1)
        self.assertNotIn("secret", json.dumps(result))
