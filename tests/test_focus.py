import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter

from lora_dataset_pipeline import records
from lora_dataset_pipeline.assessment import FocusRules, Thresholds
from lora_dataset_pipeline.cli import main
from lora_dataset_pipeline.focus import judge
from lora_dataset_pipeline.pipeline import DB_NAME, initialize


def reply(name, **args):
    return {"tool_calls": [{"id": "f", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}


class FocusTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = self.root / "test.env"
        self.env.write_text("LLM_BASE_URL=http://localhost:8123/v1\nLLM_MODEL=fixture-vision\n")
        initialize(self.root)
        self.config = self.root / "quality.toml"
        self.defaults = self.config.read_text()
        self.source = self.root / "input/相册/片场/图.png"
        self.source.parent.mkdir(parents=True)
        y, x = np.indices((256, 256))
        sharp = Image.fromarray(np.uint8(32 + 180*((x//16 + y//16) % 2)))
        self.blurred = sharp.filter(ImageFilter.GaussianBlur(4))
        image = Image.new("L", (512, 256))
        image.paste(sharp)
        image.paste(self.blurred, (256, 0))
        image.save(self.source)
        (self.root / "targets.yaml").write_text("targets:\n  - name: 方格\n    description: 方格\n")
        folder = "方格/相册/片场"
        self.output = self.root / "output" / folder
        self.clear = self.root / "process/clear" / folder
        self.focus = self.root / "process/focus" / folder

    def detect(self, messages, tools, final):
        if len(messages) == 2:
            return reply("inspect_region", box=[0, 0, 1000, 1000])
        return reply("submit_boxes", ids=[], boxes=[[0, 0, 500, 1000], [500, 0, 1000, 1000]])

    def caption(self, messages, tools, final):
        if len(messages) == 2:
            return reply("describe_source", description="The image shows two checkerboards side by side.")
        return reply("submit_caption", caption="Light and dark squares form a checkerboard.")

    def process(self, command="run", expect=0):
        with patch("sys.stdout", new_callable=io.StringIO) as stream, \
                patch("lora_dataset_pipeline.detection.dataset.Basalt", return_value=self.detect) as model, \
                patch("lora_dataset_pipeline.caption.dataset.Basalt", return_value=self.caption):
            self.assertEqual(main([command, "--root", str(self.root), "--env-file", str(self.env)]), expect, stream.getvalue())
            self.calls = model.call_count
            return json.loads(stream.getvalue())

    def test_mixed_boxes_preserve_tree_and_reuse_scores_across_threshold_changes(self):
        source_bytes = self.source.read_bytes()
        result = self.process()
        stats = result["detection"]["targets"]["方格"]
        self.assertEqual((stats["crops"], stats["focus_rejected"], result["caption"]["written"]), (1, 1, 1))
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.source.read_bytes(), source_bytes)
        self.assertEqual(sorted(p.name for p in self.output.iterdir()), ["图_1.png", "图_1.txt"])
        self.assertEqual([p.name for p in self.clear.iterdir()], ["图_2.png"])
        with Image.open(self.clear / "图_2.png") as crop:
            np.testing.assert_array_equal(crop, self.blurred)
        report = json.loads((self.focus / "图.json").read_text())
        self.assertEqual([b["status"] for b in report["boxes"]], ["pass", "reject"])
        with Image.open(self.focus / "图.png") as preview:
            self.assertEqual(preview.getpixel((0, 50)), (0, 255, 0))
            self.assertEqual(preview.getpixel((383, 50)), (255, 0, 0))
        status = self.process("status")
        self.assertEqual(status["crop_destinations"], {"output": 1, "clear": 1})
        self.assertEqual(status["captions"], {"ready": 1})
        with patch("lora_dataset_pipeline.focus.FocusMap", side_effect=AssertionError("cache missed")):
            self.config.write_text(self.defaults.replace("min_relative_sharpness = 0.5", "min_relative_sharpness = 0"))
            result = self.process("caption")
            self.assertEqual(self.calls, 0)
            self.assertEqual((result["caption"]["written"], result["caption"]["reused"]), (1, 1))
            self.assertFalse((self.clear / "图_2.png").exists())
            self.assertTrue((self.output / "图_2.txt").is_file())
            self.config.write_text(self.defaults)
            result = self.process("detect")
            self.assertEqual(self.calls, 0)
            self.assertEqual(result["caption"]["written"], 0)
            self.assertFalse((self.output / "图_2.txt").exists())
            self.assertFalse((self.output / "图_2.png").exists())
            self.assertTrue((self.clear / "图_2.png").is_file())
            (self.clear / "图_2.png").unlink()
            (self.focus / "图.png").unlink()
            self.process()
            self.assertTrue((self.clear / "图_2.png").is_file())
            self.assertTrue((self.focus / "图.png").is_file())
        self.config.write_text(self.defaults.replace("min_edge_detail = 2.5", "min_edge_detail = 999", 1))
        self.process()
        for directory in [self.focus, self.clear, self.output]:
            self.assertFalse(list(directory.iterdir()))
        with records.database(self.root / DB_NAME) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM focus_results").fetchone()[0], 0)

    def test_all_rejected_then_disabled(self):
        self.config.write_text(self.defaults.split("[focus]")[0] + "[focus]\nmin_edge_detail = 999\n")
        result = self.process()
        self.assertEqual(result["caption"]["written"], 0)
        self.assertEqual(len(list(self.clear.iterdir())), 2)
        self.config.write_text(self.defaults.replace("enabled = true", "enabled = false"))
        result = self.process("caption")
        self.assertEqual(result["caption"]["written"], 2)
        self.assertEqual(self.calls, 0)
        self.assertFalse(list(self.focus.iterdir()))
        self.assertFalse(list(self.clear.iterdir()))

    def test_config_validation_and_decision_boundaries(self):
        self.config.write_text(self.defaults.split("[focus]")[0])
        rules = Thresholds.read_config(self.config)[1]
        self.assertEqual(rules, FocusRules())
        for field in ["enabled = 0", "min_clear_coverage = 2", "min_edge_detail = -1", "foo = 1"]:
            self.config.write_text(self.defaults.split("[focus]")[0] + "[focus]\n" + field)
            with self.assertRaises(ValueError):
                Thresholds.read(self.config)
        box = [0, 0, 40, 40]
        self.assertEqual(judge(box, [], 10, rules)["status"], "uncertain")
        self.assertEqual(judge(box, [2], 2, rules)["reason"], "low_detail")
        self.assertEqual(judge(box, [3, 3, 3, 5, 5], 10, rules)["status"], "pass")
        self.assertEqual(judge(box, [3, 3, 3, 3, 5], 10, rules)["status"], "reject")
