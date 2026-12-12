import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from lora_dataset_pipeline import records
from lora_dataset_pipeline.detection.tools import VisualTools, jpeg, parse_script
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.plugins import segmentation
from lora_dataset_pipeline.plugins.segmentation import SegmentationProvider


DIRECTORY = Path(segmentation.__file__).with_name("builtin") / "segmentation"
CONFIG = tomllib.loads((DIRECTORY / "plugin.toml").read_text(encoding="utf-8"))


def functions(provider):
    return {tool["function"]["name"]: tool["function"] for tool in provider.list_tools()}


class SegmentationPluginTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {}, clear=True))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = Workspace(self.root)
        self.db = self.enterContext(records.database(self.root / "test.sqlite"))
        self.bench = Mock(available=("sam3", "m2fp-r101-cihp"))
        self.bench.segment.return_value = {
            "revision": "test-model",
            "boxes": [{"bbox": [2, 3, 11, 14], "score": 0.8}],
        }
        self.frame = Image.new("RGB", (30, 20), "red")
        self.visual = VisualTools(self.frame, self.bench, self.db, self.workspace, "task", "1", (120, 60))
        self.plugin = SegmentationProvider(DIRECTORY, self.root, CONFIG, profile=self.workspace, bench=self.bench)

    def test_offline_construction_and_model_filtering(self):
        self.assertEqual(CONFIG["provider"], "segmentation")
        self.assertEqual(segmentation.env_fields(CONFIG), (set(), {"SEGMENTATION_MODELS_DIR", "SEGMENTATION_PYTHON"}))
        with patch("lora_dataset_pipeline.segmentation.runtime.manifest", side_effect=AssertionError):
            offline = SegmentationProvider(DIRECTORY, self.root, CONFIG)
            offline.close()
        tool = functions(self.plugin)["segment"]
        self.workspace.tools["segment"] = {"type": "function", "function": tool}
        self.workspace.tools.pop("define_tool", None)
        tool["parameters"]["properties"]["model"]["enum"] = ["sam3"]
        filtered = SegmentationProvider(DIRECTORY, self.root, CONFIG, profile=self.workspace, bench=self.bench)
        self.assertEqual(filtered.available, ("sam3",))
        self.assertEqual([name for name, _ in filtered.checkpoint_revisions], ["sam3"])
        self.assertNotEqual(filtered.revision, self.plugin.revision)
        self.assertNotIn("define_tool", functions(filtered.for_task(self.visual)))
        self.assertNotIn("recipe_face_m2fp", functions(filtered.for_task(self.visual)))
        self.bench.available = ()
        self.assertEqual(filtered.list_tools(), [])
        self.assertEqual(filtered.for_task(self.visual).list_tools(), [])
        self.plugin.close()
        self.bench.close.assert_called_once()

    def test_only_supported_manifest_options_and_valid_catalog(self):
        with self.assertRaises(ValueError):
            segmentation.env_fields({**CONFIG, "python": "/invalid"})
        revised = SegmentationProvider(DIRECTORY, self.root, {**CONFIG, "version": "v2"}, bench=self.bench)
        self.assertNotEqual(revised.revision, self.plugin.revision)
        disabled = SegmentationProvider(DIRECTORY, self.root, {**CONFIG, "enabled": False}, bench=self.bench)
        self.assertEqual(disabled.list_tools(), [])
        catalog = self.root / "tools.json"
        catalog.write_text("[]")
        with self.assertRaises(ValueError):
            SegmentationProvider(self.root, self.root, CONFIG)
        catalog.unlink()
        catalog.symlink_to(DIRECTORY / "tools.json")
        with self.assertRaises(ValueError):
            SegmentationProvider(self.root, self.root, CONFIG)

    def test_unbound_image_is_per_call_with_no_detection_state(self):
        offered = functions(self.plugin)
        self.assertEqual(list(offered), ["segment"])
        self.assertIn("image", offered["segment"]["parameters"]["required"])
        for size in [(30, 20), (60, 40)]:
            image, _ = jpeg(Image.new("RGB", size))
            args = {"image": image, "concept": "Face", "model": "m2fp-r101-cihp"}
            data = self.plugin.call_tool("segment", args)["structuredContent"]
            self.assertEqual(data["boxes"][0]["xyxy_1000"][0], 2000 // size[0])
            self.assertNotIn("candidates", data)
            self.assertNotIn(image, json.dumps(data))
        self.assertEqual(self.bench.segment.call_count, 2)
        with self.assertRaises(ValueError):
            self.plugin.call_tool("define_tool", {})
        with self.assertRaises(ValueError):
            self.plugin.call_tool("segment", {**args, "concept": "apple"})

    def test_dynamic_recipes_reuse_per_image_proposals_and_preserve_revision(self):
        task = self.plugin.for_task(self.visual)
        self.assertNotIn("image", functions(task)["segment"]["parameters"]["properties"])
        self.assertIn("image", functions(self.plugin)["segment"]["parameters"]["properties"])
        original = (task.revision, self.workspace.fingerprint(self.db))
        recipe = {"name": "recipe_close", "script": "sam3(apple)\nzoom_best()"}
        result = task.call_tool("define_tool", recipe)["structuredContent"]
        self.assertEqual(result["registered"], "recipe_close")
        self.assertIn("recipe_close", functions(task))
        props = task.call_tool("segment", {"model": "sam3", "concept": "apple"})["structuredContent"]
        self.assertEqual(props["candidates"], [{"id": "b1", "box": [66, 150, 367, 700], "score": 0.8}])
        self.assertEqual(self.visual.candidates, {"b1": [8, 9, 44, 42]})
        for name in ["recipe_close", "recipe_object_overlay"]:
            reply = task.call_tool(name, {"concept": "apple"})
            with Image.open(BytesIO(base64.b64decode(reply["content"][0]["data"]))) as preview:
                self.assertEqual(preview.format, "JPEG")
            self.assertEqual(reply["structuredContent"]["candidates"], props["candidates"])
        self.assertNotIn("window", props)
        self.bench.segment.assert_called_once_with("sam3", "apple", self.visual.base)
        self.assertEqual((task.revision, Workspace(self.root).fingerprint(self.db)), original)
        other = VisualTools(self.frame, self.bench, self.db, self.workspace, "task", "2")
        self.plugin.for_task(other).call_tool("recipe_close", {"concept": "apple"})
        self.assertEqual(self.bench.segment.call_count, 2)
        self.assertEqual(other.candidates, {"b1": [2, 3, 11, 14]})

    def test_invalid_inputs_do_not_mutate_candidates_or_expose_paths(self):
        self.assertIs(parse_script, segmentation.parse_script)
        task = self.plugin.for_task(self.visual)
        with self.assertRaises(ValueError):
            task.call_tool("define_tool", {"name": "recipe_bad", "script": "sam3(concept)\nopen('file')"})
        args = {"model": "sam3", "concept": "apple"}
        with self.assertRaises(ValueError):
            task.call_tool("segment", {**args, "image": "unexpected"})
        with self.assertRaises(ValueError):
            self.visual.execute("segment", args)
        self.bench.segment.assert_not_called()
        self.bench.segment.return_value["boxes"].append({"bbox": [1, 0, 100, 20], "score": 0.6})
        with self.assertRaises(ValueError):
            task.call_tool("segment", args)
        self.assertFalse(self.visual.candidates)
        self.bench.segment.side_effect = RuntimeError("/private/checkpoint")
        with self.assertRaises(RuntimeError) as caught:
            task.call_tool("segment", args)
        self.assertNotIn("private", str(caught.exception))
