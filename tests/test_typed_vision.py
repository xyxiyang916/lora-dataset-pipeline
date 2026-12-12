"""Vision review package contract using synthetic images and a mocked HTTP client."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from PIL import Image

from lora_dataset_pipeline.plugins.catalog import BUILTIN
from lora_dataset_pipeline.plugins.vision import VisionProvider


PACKAGE = BUILTIN / "vision-review"
CONFIG = tomllib.loads((PACKAGE / "plugin.toml").read_text(encoding="utf-8"))
CONFIG.pop("alias")


def sample(fmt, color):
    data = BytesIO()
    Image.new("RGB", (20, 12), color).save(data, format=fmt)
    return base64.b64encode(data.getvalue()).decode("ascii")


def reply(text):
    return BytesIO(json.dumps({
        "choices": [{"message": {"content": text, "reasoning_content": "hidden"}}],
        "usage": {"prompt_tokens": 10},
    }).encode())


class TypedVisionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VISION_AUX_MODEL": "observer",
            "VISION_AUX_BASE_URL": "https://observer.invalid/v1",
            "VISION_AUX_API_KEY": "observer-secret",
        }, clear=True))
        self.post = self.enterContext(patch("urllib.request.urlopen"))
        self.provider = VisionProvider(PACKAGE, CONFIG)
        self.images = [sample("JPEG", "red"), sample("PNG", "blue")]

    def test_package_declares_only_typed_arguments(self):
        self.assertTrue(self.provider.typed)
        self.assertEqual(self.provider.image_format, "jpeg")
        self.assertEqual(self.provider.config, {"tools": ["ask"], "max_calls": 2})
        definition, = self.provider.list_tools()
        self.assertEqual(definition["name"], "ask")
        self.assertEqual(definition["inputs"], {"images": "Array<Image>", "prompt": "String"})
        self.assertEqual(definition["outputs"], {"answer": "String"})
        definition.clear()
        self.assertTrue(self.provider.list_tools()[0])
        self.post.assert_not_called()

    def test_comparison_uses_one_ordered_multimodal_request(self):
        self.post.return_value = reply("  The second is blue.  ")
        images = self.images * 2
        prompt = "Which image is blue?"
        result = self.provider.call_tool("ask", {"prompt": prompt, "images": images})
        self.assertEqual(result, {"answer": "The second is blue."})
        self.post.assert_called_once()
        request, = self.post.call_args.args
        self.assertEqual(request.full_url, "https://observer.invalid/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer observer-secret")
        body = json.loads(request.data)
        self.assertNotIn("tools", body)
        system, user = body["messages"]
        self.assertEqual(system["content"], (PACKAGE / "prompt.md").read_text(encoding="utf-8").strip())
        text, *parts = user["content"]
        self.assertEqual(text, {"type": "text", "text": prompt})
        self.assertEqual(len(parts), 4)
        for part, fmt, data in zip(parts, ["jpeg", "png"] * 2, images, strict=True):
            self.assertEqual(part["image_url"]["url"], f"data:image/{fmt};base64,{data}")

    def test_invalid_inputs_are_rejected_locally(self):
        for images in ([], self.images * 3, self.images[0], ["file.png"], ["https://example.invalid/"],
                       [self.images[0], "data:image/jpeg;base64," + self.images[0]], [sample("GIF", "green")]):
            with self.assertRaises(ValueError):
                self.provider.call_tool("ask", {"prompt": "What?", "images": images})
        for args in ({"prompt": " "}, {"prompt": "What?", "url": "https://example.invalid"}, {"question": "?"}):
            with self.assertRaises(ValueError):
                self.provider.call_tool("ask", {"images": self.images, **args})
        self.post.assert_not_called()

    def test_neither_image_may_be_echoed(self):
        self.post.side_effect = [reply(data) for data in self.images]
        for data in self.images:
            with self.assertRaises(RuntimeError) as caught:
                self.provider.call_tool("ask", {"prompt": "What colors?", "images": self.images})
            self.assertNotIn(data, str(caught.exception))

    def test_inline_and_installed_legacy_catalogs_keep_view_arguments(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        inline = VisionProvider(None, CONFIG)
        (directory / "tools.json").write_text(json.dumps(inline.list_tools()))
        installed = VisionProvider(directory, CONFIG)
        self.post.side_effect = [reply("Red."), reply("Red.")]
        for provider in (inline, installed):
            self.assertFalse(provider.typed)
            self.assertEqual(provider.config["context_arguments"]["ask"]["image"], "selected")
            observed = provider.call_tool("ask", {"question": "Color?", "image": self.images[0], "image_view": "crop"})
            self.assertEqual(observed["structuredContent"]["answer"], "Red.")
            content = json.loads(self.post.call_args.args[0].data)["messages"][-1]["content"]
            self.assertIn("crop", content[0]["text"])

    def test_catalog_contract_mismatch_is_rejected(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        definition, = self.provider.list_tools()
        definition["inputs"]["images"] = "String"
        (directory / "tools.json").write_text(json.dumps([definition]))
        with self.assertRaises(ValueError):
            VisionProvider(directory, CONFIG)
        self.post.assert_not_called()
