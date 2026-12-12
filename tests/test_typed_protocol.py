"""End-to-end checks with temporary plugin catalogs and synthetic images only."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from lora_dataset_pipeline.caption.agent import CaptionWorkspace, describe_crop
from lora_dataset_pipeline.detection.agent import locate
from lora_dataset_pipeline.detection.tools import VisualTools
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.plugins.catalog import install_plugins
from lora_dataset_pipeline.plugins.pool import DataPool, _wire
from lora_dataset_pipeline.plugins.protocol import Signature
from lora_dataset_pipeline.plugins.registry import Registry, open_plugins
from lora_dataset_pipeline.plugins.transports import Provider, read_catalog


def call(name, **kwargs):
    return {"tool_calls": [{"id": "call", "function": {"name": name, "arguments": json.dumps(kwargs)}}]}


class TypedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        install_plugins(self.root)
        self.frame = Image.new("RGB", (48, 24), "black")
        self.frame.paste("white", (12, 6, 36, 18))

    def plugins(self, node, *extra):
        enabled = json.dumps(["image-ops", *extra])
        (node.path / "plugins.toml").write_text(f"[plugins]\nenabled = {enabled}\n")
        return self.enterContext(open_plugins(node.path, profile=node))

    def test_selected_fields_to_crop_to_dimensions_and_fresh_task(self):
        plugins = self.plugins(CaptionWorkspace(self.root))
        task = plugins.for_task()
        source = task.pool.put("Image", self.frame)
        result, preview = task.call_tool("aux_image-ops_threshold_mask", {
            "image": source, "return_fields": ["box", "coverage"]})
        self.assertIsNone(preview)
        self.assertEqual(result["data"], {"box": [250, 250, 750, 750], "coverage": 0.25})
        self.assertNotIn("mask", result["refs"])
        cropped, preview = task.call_tool("aux_image-ops_crop", {
            "image": {"$ref": source}, "box": {"$ref": result["refs"]["box"]}})
        self.assertTrue(preview)
        self.assertNotIn(preview, json.dumps(cropped))
        args = {"image": cropped["preview_ref"], "return_fields": ["width", "height"]}
        sizes, preview = task.call_tool("aux_image-ops_inspect", args)
        self.assertIsNone(preview)
        self.assertEqual(sizes["data"], {"width": 24, "height": 12})
        with self.assertRaisesRegex(ValueError, "Unknown reference"):
            plugins.for_task().call_tool("aux_image-ops_inspect", args)

    def test_json_data_and_references_cannot_inject_more_references(self):
        spec = {"name": "echo", "inputs": {"flag": "Boolean", "points": "Array<Number>",
                "note": "String", "meta": "Object", "values": "Array"}, "outputs": {"record": "Object"}}
        task = Registry()
        task.add("test", Provider({"tools": ["echo"]}, "1", [spec], lambda _, args: {"record": args}))
        refs = task.pool.references(data={"numbers": [4, 2.5]}, text="visible", flag=False)
        hidden = task.pool.put("String", "unrequested")
        literal = {"plugin_data": {"$ref": hidden}}
        incoming = task.pool.put("Object", literal)
        args = {"flag": {"$ref": refs["flag"]}, "points": {"$ref": refs["data"], "path": ["numbers"]},
                "note": {"$ref": refs["text"]}, "meta": {"$ref": incoming},
                "values": [{"$ref": refs["data"], "path": ["numbers", 1]}]}
        result, _ = task.call_tool("aux_test_echo", args)
        self.assertEqual(result["data"]["record"], {"flag": False, "points": [4, 2.5],
                         "note": "visible", "meta": literal, "values": [2.5]})
        for change in ({"flag": 0}, {"points": [True]}, {"points": [float("nan")]},
                       {"points": {"$ref": refs["data"], "path": ["numbers", -1]}},
                       {"note": {"$ref": refs["flag"]}}, {"return_fields": ["wrong"]},
                       {"return_fields": []}, {"return_fields": ["record", "record"]}, {"extra": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                task.call_tool("aux_test_echo", {**args, **change})

    def test_invalid_output_is_atomic_and_invalid_catalog_fails_offline(self):
        pool = DataPool()
        spec = Signature.read({"name": "sample", "inputs": {}, "outputs": {"image": "Image", "n": "Number"}})
        with self.assertRaises(ValueError):
            pool.publish(spec, {"image": self.frame, "n": False}, ["image", "n"])
        self.assertEqual(pool._pixels, 0)
        self.assertEqual(pool._values, {})
        for value in ("File", "Array<URL>", "Number"):
            bad = {"name": "sample", "inputs": {"return_fields": value} if value == "Number" else {},
                   "outputs": {"value": value}}
            (self.root / "tools.json").write_text(json.dumps([bad]))
            with self.assertRaises(ValueError):
                read_catalog(self.root, "tools.json")

    def test_masked_pixels_are_erased_and_ignored_by_function_tool(self):
        task = self.plugins(CaptionWorkspace(self.root), "color-analysis").for_task()
        image = task.pool.put("Image", self.frame)
        mask, _ = task.call_tool("aux_image-ops_threshold_mask", {"image": image})
        cut, _ = task.call_tool("aux_image-ops_apply_mask", {"image": image, "mask": mask["data"]["mask"]})
        colors, _ = task.call_tool("aux_color-analysis_palette", {"image": cut["preview_ref"]})
        self.assertEqual(colors["data"]["colors"], [{"pixels": 288, "rgb": [255, 255, 255]}])
        hidden = Image.new("RGBA", (2, 1), (233, 82, 9, 0))
        hidden.putpixel((1, 0), (57, 61, 22, 127))
        with Image.open(BytesIO(base64.b64decode(_wire(hidden, "png")))) as decoded:
            self.assertEqual(decoded.getpixel((0, 0)), (0, 0, 0, 0))
            self.assertEqual(decoded.getpixel((1, 0)), (57, 61, 22, 127))
        self.assertEqual(hidden.getpixel((0, 0)), (233, 82, 9, 0))

    def test_detection_rejects_bytes_then_accepts_image_reference(self):
        node = Workspace(self.root)
        plugins = self.plugins(node)
        encoded = _wire(self.frame, "png")
        def chat(messages, tools, final):
            refs = json.loads(messages[1]["content"][0]["text"])["references"]
            if len(messages) == 2:
                return call("aux_image-ops_inspect", image=encoded)
            result = json.loads(messages[-1]["content"])
            if "error" in result:
                self.assertNotIn(encoded, result["error"])
                return call("aux_image-ops_threshold_mask", image=refs["source"], return_fields=["box"])
            return call("submit_boxes", ids=[], boxes=[result["data"]["box"]])
        visual = VisualTools(self.frame, None, None, node, "task", 1)
        result = locate("square", visual, chat, node, plugins=plugins)
        self.assertEqual(result["boxes"][0]["bbox_px"], [12, 6, 36, 18])
        self.assertNotIn(encoded, json.dumps(result))
        for invalid in ("/tmp/photo.png", "https://example.invalid/img.png", "image_123456_001"):
            with self.assertRaises(ValueError):
                plugins.call_tool("aux_image-ops_inspect", {"image": invalid})

    def test_caption_opens_crop_then_compares_two_chosen_inputs(self):
        self.enterContext(patch.dict(os.environ, {"VISION_AUX_MODEL": "fixture",
                          "VISION_AUX_BASE_URL": "https://example.invalid/v1"}, clear=True))
        post = self.enterContext(patch("urllib.request.urlopen"))
        post.return_value = BytesIO(json.dumps({"choices": [{"message": {"content": "White."}}]}).encode())
        node = CaptionWorkspace(self.root)
        plugins = self.plugins(node, "vision-review")
        encoded = _wire(self.frame, "png")
        description = "A white rectangle is centered against a black background."
        def chat(messages, tools, final):
            results = [json.loads(msg["content"]) for msg in messages if msg["role"] == "tool"]
            if not results:
                first = messages[1]["content"][0]["text"]
                self.assertNotIn('"crop":', first)
                return call("aux_image-ops_inspect", image=encoded)
            if len(results) == 1:
                return call("describe_source", description=description)
            refs = results[1]["references"]
            if len(results) == 2:
                return call("aux_image-ops_resize", image=refs["crop"], width=12, height=6)
            if len(results) == 3:
                return call("aux_second_opinion_ask", images=[refs["source"], results[2]["data"]["image"]],
                            prompt={"$ref": refs["annotations"], "path": ["source_description"]})
            self.assertEqual(results[-1]["data"], {"answer": "White."})
            return call("submit_caption", caption="The rectangle is white.")
        box = [12, 6, 36, 18]
        _, trace = describe_crop(node, chat, self.frame, self.frame.crop(box), "rectangle", box, "t", plugins=plugins)
        self.assertNotIn(encoded, json.dumps(trace))
        self.assertNotIn("data:image", json.dumps(trace))
        content = json.loads(post.call_args.args[0].data)["messages"][-1]["content"]
        self.assertEqual(content[0]["text"], description)
        sizes = []
        for item in content[1:]:
            with Image.open(BytesIO(base64.b64decode(item["image_url"]["url"].split(",")[1]))) as frame:
                sizes.append(frame.size)
        self.assertEqual(sizes, [(48, 24), (12, 6)])
