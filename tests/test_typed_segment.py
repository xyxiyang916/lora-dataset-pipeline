"""Exercise segmentation and real mask plumbing using synthetic tensors only."""
import base64
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from lora_dataset_pipeline.plugins.catalog import BUILTIN
from lora_dataset_pipeline.plugins.operations import ImageOpsProvider
from lora_dataset_pipeline.plugins.pool import DataPool
from lora_dataset_pipeline.plugins.protocol import Signature
from lora_dataset_pipeline.plugins.segmentation import SegmentationProvider, TypedSegmentationProvider
from lora_dataset_pipeline.segmentation import worker
from lora_dataset_pipeline.segmentation.runtime import Segmenter


def encode(image, fmt="JPEG"):
    data = BytesIO()
    image.save(data, format=fmt)
    return base64.b64encode(data.getvalue()).decode("ascii")


class TypedSegmentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {}, clear=True))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.image = Image.new("RGB", (20, 10), "blue")
        self.args = {"image": encode(self.image), "model": "sam3", "concept": "apple"}
        self.mask = Image.new("L", self.image.size)
        self.mask.paste(255, (1, 2, 5, 8))
        self.mask.putpixel((2, 3), 0)
        self.item = {"bbox": [1, 2, 5, 8], "score": 0.83, "mask": encode(self.mask, "PNG")}
        self.bench = Mock(available=("sam3", "m2fp-r101-cihp"))
        self.bench.segment.return_value = {"boxes": [self.item], "revision": "test"}
        self.legacy = SegmentationProvider(BUILTIN / "segmentation", self.root,
                                           {"kind": "builtin", "provider": "segmentation"}, bench=self.bench)
        self.typed = TypedSegmentationProvider(self.legacy)

    def test_contract_and_mask_preserve_holes_and_order(self):
        self.assertEqual(self.typed.image_format, "jpeg")
        self.assertEqual(self.typed.config, {"tools": ["segment"]})
        self.assertIsInstance(self.typed.revision, str)
        tool, = self.typed.list_tools()
        self.assertEqual(tool["name"], "segment")
        self.assertEqual(tool["inputs"], {"image": "Image", "model": "String", "concept": "String"})
        self.assertEqual(tool["outputs"], {"boxes": "Array<Array<Number>>", "scores": "Array<Number>",
                                           "masks": "Array<Image>"})
        second = Image.new("L", self.image.size)
        second.paste(255, (15, 5, 20, 10))
        self.bench.segment.return_value["boxes"].append(
            {"bbox": [15, 5, 20, 10], "score": 0.6, "mask": encode(second, "PNG")})
        reply = self.typed.call_tool("segment", self.args)
        self.bench.segment.assert_called_once_with("sam3", "apple", self.args["image"], include_masks=True)
        self.assertEqual(reply["boxes"], [[50, 200, 250, 800], [750, 500, 1000, 1000]])
        self.assertEqual(reply["scores"], [0.83, 0.6])
        for payload, expected in zip(reply["masks"], [self.mask, second], strict=True):
            with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as mask:
                self.assertEqual((mask.format, mask.mode), ("PNG", "L"))
                self.assertEqual(mask.tobytes(), expected.tobytes())
        self.bench.available = ()
        self.assertEqual(self.typed.list_tools(), [])

    def test_unrequested_masks_and_legacy_calls_never_return_image_data(self):
        selected = self.typed.call_selected("segment", self.args, ["boxes"])
        self.assertEqual(selected, {"boxes": [[50, 200, 250, 800]]})
        self.bench.segment.assert_called_once_with("sam3", "apple", self.args["image"])
        legacy = self.legacy.call_tool("segment", self.args)
        self.assertNotIn(self.item["mask"], json.dumps(legacy))
        self.assertNotIn(self.args["image"], json.dumps(legacy))
        self.assertEqual(legacy["structuredContent"]["boxes"][0]["score"], 0.83)

    def test_reference_chain_crops_and_applies_mask_without_exposing_image_data(self):
        pool = DataPool()
        source = pool.put("Image", self.image)
        segment = Signature.read(self.typed.list_tools()[0])
        payload, _ = pool.inputs(segment, {**self.args, "image": source}, self.typed)
        selected = ["boxes", "masks"]
        raw = self.typed.call_selected("segment", payload, selected)
        output, _ = pool.publish(segment, raw, selected)
        self.assertNotIn(self.item["mask"], json.dumps(output))
        self.assertNotIn(self.args["image"], json.dumps(output))
        ops = ImageOpsProvider(BUILTIN / "image-ops", {"kind": "builtin", "provider": "image-ops"})
        specs = {tool["name"]: Signature.read(tool) for tool in ops.list_tools()}
        for action, field in [("crop", "boxes"), ("apply_mask", "masks")]:
            key = "box" if action == "crop" else "mask"
            args = {"image": source, key: {"$ref": output["refs"][field], "path": [0]}}
            payload, _ = pool.inputs(specs[action], args, ops)
            frame = ops.call_tool(action, payload)["image"]
            if action == "crop":
                self.assertEqual(frame.size, (4, 6))
            else:
                self.assertEqual(frame.getchannel("A").tobytes(), self.mask.tobytes())

    def test_missing_data_never_shifts_indices_or_invents_masks(self):
        self.bench.segment = lambda model, concept, image: {"boxes": [self.item, {"bbox": [4, 2, 6, 5]}]}
        result = self.typed.call_tool("segment", self.args)
        self.assertEqual(len(result["boxes"]), 2)
        self.assertEqual((result["masks"], result["scores"]), ([], []))
        self.bench.segment = lambda model, concept, image: {"boxes": []}
        self.assertEqual(self.typed.call_tool("segment", self.args), {"boxes": [], "masks": [], "scores": []})

    def test_invalid_inputs_and_outputs_fail_locally(self):
        for changes in ({"image": "bad"}, {"image": encode(self.image, "PNG")}, {"concept": ""},
                        {"model": "unknown"}, {"image": encode(Image.new("RGB", (897, 2)))},
                        {"model": "m2fp-r101-cihp", "concept": "unrecognized"}):
            with self.assertRaises(ValueError):
                self.typed.call_tool("segment", {**self.args, **changes})
        with self.assertRaises(ValueError):
            self.typed.call_selected("segment", self.args, ["unknown"])
        self.bench.segment.assert_not_called()
        for bad_mask in (encode(self.image, "PNG"), encode(self.mask.crop((0, 0, 3, 4)), "PNG"), "bad"):
            self.item["mask"] = bad_mask
            with self.assertRaises(ValueError):
                self.typed.call_tool("segment", self.args)
        self.item["score"] = float("nan")
        with self.assertRaises(ValueError):
            self.typed.call_selected("segment", self.args, ["scores"])

    def test_transport_flag_is_opt_in_and_worker_supports_old_adapters(self):
        runtime = Segmenter(self.root, {})
        runtime._available = ("sam3",)
        runtime.process = Mock(stdin=StringIO())
        with patch.object(runtime, "read_reply", return_value={"boxes": []}):
            runtime.segment("sam3", "apple", self.args["image"])
            runtime.segment("sam3", "apple", self.args["image"], include_masks=True)
        original, typed = map(json.loads, runtime.process.stdin.getvalue().splitlines())
        self.assertNotIn("include_masks", original)
        self.assertEqual(typed, {**original, "include_masks": True})
        def old(image, concept):
            return [{"bbox": [1, 2, 5, 8]}]

        self.assertEqual(worker._predict(old, self.image, "Face", True), old(self.image, "Face"))

    def test_both_adapter_mask_extractors_encode_only_when_requested(self):
        m2fp = Path(__file__).resolve().parents[1] / "adapters/m2fp/src/lora_dataset_m2fp/predictor.py"
        sam3 = Path(worker.__file__).with_name("adapters.py")
        tensor = Mock()
        tensor.cpu.return_value.numpy.return_value = np.asarray(self.mask) != 0
        stubs = {"torchvision.transforms.functional": Mock(), "synthetic.net": Mock(), "transformers": Mock()}
        for path in (sam3, m2fp):
            with self.subTest(path=path), patch.dict(sys.modules, stubs):
                if path == m2fp and not path.is_file():
                    self.skipTest("The optional M2FP adapter is distributed separately from the core sdist")
                spec = spec_from_file_location("synthetic.predictor", path)
                adapter = module_from_spec(spec)
                spec.loader.exec_module(adapter)

                def predict(image, concept, *, encode_mask=None):
                    return [adapter.box_from_mask(tensor, 0.8, encode_mask=encode_mask)]

                box, = worker._predict(predict, self.image, "Face", False)
                self.assertEqual(box, {"bbox": [1, 2, 5, 8], "score": 0.8})
                encoded, = worker._predict(predict, self.image, "Face", True)
                with Image.open(BytesIO(base64.b64decode(encoded["mask"]))) as mask:
                    self.assertEqual((mask.mode, mask.size, mask.tobytes()), ("L", self.mask.size, self.mask.tobytes()))
                with patch.object(worker, "MASK_LIMIT", 5), self.assertRaises(ValueError):
                    worker._predict(predict, self.image, "Face", True)
