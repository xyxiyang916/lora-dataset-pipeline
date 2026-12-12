from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest

from PIL import Image

from lora_dataset_pipeline.plugins import operations
from lora_dataset_pipeline.plugins.operations import ImageOpsProvider


DIRECTORY = Path(operations.__file__).with_name("builtin") / "image-ops"
CONFIG = tomllib.loads((DIRECTORY / "plugin.toml").read_text(encoding="utf-8"))


class ImageOperationTests(unittest.TestCase):
    def setUp(self):
        self.provider = ImageOpsProvider(DIRECTORY, CONFIG)
        self.image = Image.new("RGB", (8, 4), "blue")
        self.image.info["comment"] = "local-only"

    def call(self, name, **args):
        result = self.provider.call_tool(name, args)
        tool = next(t for t in self.provider.list_tools() if t["name"] == name)
        self.assertEqual(result.keys(), tool["outputs"].keys())
        for value in result.values():
            if isinstance(value, Image.Image):
                self.assertNotIn("comment", value.info)
        return result

    def test_typed_catalog_and_allowlist(self):
        self.assertTrue(self.provider.native_images)
        self.assertEqual(self.provider.env_fields(CONFIG), (set(), set()))
        definitions = self.provider.list_tools()
        self.assertEqual([t["name"] for t in definitions], CONFIG["tools"])
        self.assertTrue(all("Image" in t["inputs"].values() for t in definitions))
        definitions[0]["inputs"].clear()
        self.assertTrue(self.provider.list_tools()[0]["inputs"])
        single = ImageOpsProvider(DIRECTORY, {**CONFIG, "tools": ["inspect"], "version": 2})
        self.assertEqual(single.config["tools"], ["inspect"])
        self.assertEqual(len(single.list_tools()), 1)
        self.assertNotEqual(single.revision, self.provider.revision)
        with self.assertRaises(ValueError):
            single.call_tool("crop", {"image": self.image, "box": [0, 0, 500, 500]})
        with TemporaryDirectory() as temporary:
            (Path(temporary) / "tools.json").write_text("[]")
            with self.assertRaises(ValueError):
                ImageOpsProvider(Path(temporary), CONFIG)
        for invalid in ({"tools": ["open"]}, {"tools": ["crop", "crop"]}, {"path": "/none"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ImageOpsProvider(DIRECTORY, {**CONFIG, **invalid})

    def test_inspect_crop_draw_and_resize_without_mutation(self):
        info = self.call("inspect", image=self.image)
        self.assertEqual((info["width"], info["height"]), self.image.size)
        self.assertEqual(info["image"].tobytes(), self.image.tobytes())
        self.assertIsNot(info["image"], self.image)
        box = [250, 250, 750, 750]
        marked = self.call("draw_boxes", image=self.image, boxes=[box, [875, 0, 1000, 250]])["image"]
        self.assertEqual(marked.getpixel((7, 0)), (255, 0, 0))
        self.assertEqual(marked.getpixel((6, 1)), (0, 0, 255))
        region = self.call("crop", image=marked, box=box)["image"]
        self.assertEqual(region.size, (4, 2))
        self.assertEqual(region.getcolors(), [(8, (255, 0, 0))])
        resized = self.call("resize", image=region, width=6, height=8)["image"]
        self.assertEqual(resized.size, (6, 8))
        self.assertEqual(self.image.getcolors(), [(32, (0, 0, 255))])
        self.assertEqual(self.image.info["comment"], "local-only")

    def test_mask_statistics_and_lossless_grayscale_chain(self):
        source = Image.frombytes("L", (4, 1), bytes([0, 127, 128, 255]))
        result = self.call("threshold_mask", image=source)
        self.assertEqual(result["mask"].mode, "L")
        self.assertEqual(result["mask"].tobytes(), bytes([0, 0, 255, 255]))
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["box"], [500, 0, 1000, 1000])
        inverted = self.call("invert_mask", mask=source)
        self.assertEqual(inverted["mask"].tobytes(), bytes([255, 128, 127, 0]))
        self.assertEqual(inverted["coverage"], 0.75)
        enlarged = self.call("resize", image=inverted["mask"], width=8, height=4)["image"]
        self.assertEqual(enlarged.mode, "L")
        self.assertEqual(enlarged.tobytes(), bytes([255, 255, 128, 128, 127, 127, 0, 0]) * 4)
        self.assertEqual(source.tobytes(), bytes([0, 127, 128, 255]))

    def test_empty_and_fractional_mask_bounds(self):
        mask = Image.new("L", (3, 3))
        empty = self.call("threshold_mask", image=mask)
        self.assertEqual((empty["box"], empty["coverage"]), ([], 0))
        mask.putpixel((1, 1), 127)
        selected = self.call("threshold_mask", image=mask, threshold=127)
        self.assertEqual(selected["box"], [333, 333, 667, 667])
        self.assertEqual(selected["coverage"], 1 / 9)
        self.assertEqual(self.call("threshold_mask", image=mask, threshold=0)["coverage"], 1)

    def test_mask_overlay_respects_opacity_and_existing_alpha(self):
        mask = Image.new("L", self.image.size)
        mask.paste(255, (0, 0, 4, 4))
        top = Image.new("RGBA", self.image.size, (255, 0, 0, 128))
        cutout = self.call("apply_mask", image=top, mask=mask)["image"]
        self.assertEqual(cutout.getpixel((0, 0))[3], 128)
        self.assertEqual(cutout.getpixel((7, 0))[3], 0)
        over = self.call("overlay", image=self.image, layer=cutout)["image"]
        self.assertEqual(over.getpixel((0, 0)), (64, 0, 191))
        self.assertEqual(over.getpixel((7, 0)), (0, 0, 255))
        self.assertEqual(cutout.getpixel((0, 0))[3], 128)
        self.assertEqual(top.getpixel((7, 0))[3], 128)

    def test_composite_and_cutout_on_opaque_or_transparent_sources(self):
        red = Image.new("RGB", self.image.size, "red")
        blended = self.call("overlay", image=self.image, layer=red)["image"]
        self.assertEqual(blended.getpixel((0, 0)), (128, 0, 127))
        mask = Image.new("L", self.image.size, 127)
        cutout = self.call("apply_mask", image=self.image, mask=mask)["image"]
        self.assertEqual(cutout.getpixel((0, 0)), (0, 0, 255, 127))
        composite = self.call("overlay", image=cutout, layer=cutout, opacity=1)["image"]
        self.assertEqual(composite.getpixel((0, 0)), (0, 0, 255, 191))
        self.assertEqual(cutout.getpixel((0, 0)), (0, 0, 255, 127))

    def test_palette_transparency_survives_metadata_removal(self):
        layer = Image.new("P", self.image.size)
        layer.putpalette([255, 0, 0, 0, 255, 0])
        layer.putpixel((0, 0), 1)
        layer.info.update(transparency=0, comment="local-only")
        inspected = self.call("inspect", image=layer)["image"]
        self.assertEqual(inspected.getpixel((0, 0)), (0, 255, 0, 255))
        self.assertEqual(inspected.getpixel((1, 0))[3], 0)
        over = self.call("overlay", image=self.image, layer=layer, opacity=1)["image"]
        self.assertEqual(over.getpixel((0, 0)), (0, 255, 0))
        self.assertEqual(over.getpixel((1, 0)), (0, 0, 255))
        self.assertEqual(layer.info, {"transparency": 0, "comment": "local-only"})

    def test_invalid_requests_rejected_before_processing(self):
        other = Image.new("L", (2, 2))
        for name, args in (
            ("crop", {"box": [0, 0, 1, 1001]}), ("crop", {"box": [100, 0, 0, 1]}),
            ("inspect", {"image": "/not/an/image"}), ("inspect", {"extra": 4}),
            ("resize", {"width": 4097, "height": 1}), ("resize", {"width": 4096, "height": 4096}),
            ("resize", {"width": True, "height": 1}), ("resize", {"width": 1, "height": 0}),
            ("overlay", {"layer": self.image, "opacity": float("nan")}), ("overlay", {"layer": other}),
            ("apply_mask", {"mask": other}), ("threshold_mask", {"threshold": 256}),
            ("draw_boxes", {"boxes": [[0, 0, 10, 10]] * 101}), ("draw_boxes", {"boxes": []}),
        ):
            with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                self.provider.call_tool(name, {"image": self.image, **args})
