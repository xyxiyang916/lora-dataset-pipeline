import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import yaml
import numpy as np
from PIL import Image, ImageOps

from lora_dataset_pipeline import records
from lora_dataset_pipeline.assessment import Thresholds
from lora_dataset_pipeline.detection.dataset import detect_targets
from lora_dataset_pipeline.detection.tools import parse_script
from lora_dataset_pipeline.pipeline import run


def call(name, args):
    return {"tool_calls": [{"id":"c", "type":"function",
            "function":{"name":name,"arguments":json.dumps(args)}}]}


class DetectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = self.root / "test.env"
        self.env.write_text("LLM_BASE_URL=http://localhost:8123/v1\nLLM_MODEL=fixture-vision\n")
        nested = self.root / "input/a"
        nested.mkdir(parents=True)
        y,x = np.indices((128,192))
        Image.fromarray(np.uint8(32+180*((x//12+y//12)%2))).save(nested/"fruit.png")
        Image.new("RGB",(80,80),"black").save(nested/"dark.png")
        run(self.root, Thresholds.read())
        self.bench = Mock()
        self.bench.available = ("sam3", "m2fp-r101-cihp")
        self.bench.segment.return_value = {"boxes":[{"bbox":[24,16,144,100],"score":0.92}],
                                           "model":"sam3", "revision":"fixture"}

    def write_targets(self, *pairs):
        rows = [{"name": name, "description": description} for name, description in pairs]
        (self.root / "targets.yaml").write_text(yaml.safe_dump({"targets": rows}, allow_unicode=True))

    def detect_one(self, target, chat):
        run(self.root, Thresholds.read())
        self.write_targets((target, target))
        return detect_targets(self.root, chat=chat, bench=self.bench)["targets"][target]

    def test_quality_gate_recipe_reuse_geometry_and_sidecar_repair(self):
        script = "sam3(concept)\nzoom_best()"
        def first(messages, tools, final):
            names = [t["function"]["name"] for t in tools]
            if len(messages) == 2:
                return call("define_tool", {"name":"recipe_instances","script":script})
            self.assertIn("recipe_instances", names)
            if "submit_boxes" not in names:
                return call("recipe_instances",{"concept":"apple"})
            return call("submit_boxes",{"ids":["b1"],"boxes":[[125,125,750,782]]})
        out = self.detect_one("苹果",first)
        self.assertEqual(out["detected"], 1)
        path = Path(out["directory"])/"a/fruit.json"
        record = json.loads(path.read_text())
        self.assertEqual(record["boxes"][0]["bbox_px"], [24,16,144,100])
        self.assertEqual(len(record["boxes"]),1)
        self.assertEqual(record["turns"],3)
        self.assertEqual(len(list((self.root/"process/detect").rglob("*.json"))),1)
        preview = Path(out["directory"])/"a/fruit.png"
        self.assertTrue(preview.is_file())
        preview.unlink()
        path.unlink()
        chat = Mock(side_effect=AssertionError("unexpected re-inference"))
        self.assertEqual(self.detect_one("苹果",chat)["reused"],1)
        self.assertTrue(path.is_file())
        self.assertTrue(preview.is_file())

        def second(messages, tools, final):
            self.assertIn("recipe_instances",[t["function"]["name"] for t in tools])
            if len(messages) == 2:
                return call("inspect_region",{"box":[0,0,500,500]})
            return call("submit_boxes",{"ids":[],"boxes":[]})
        self.assertEqual(self.detect_one("香蕉",second)["absent"],1)
        self.assertTrue(path.is_file())
        self.assertTrue((self.root/"input/a/fruit.png").is_file())
        self.assertTrue((self.root/"process/quality/too_dark/a/dark.png").is_file())

    def test_available_models_filter_tools_and_refresh_cached_detections(self):
        def chat(messages, tools, final):
            offered = {tool["function"]["name"]: tool["function"] for tool in tools}
            available = self.bench.available
            self.assertEqual("recipe_object_overlay" in offered, "sam3" in available)
            self.assertEqual("recipe_face_m2fp" in offered, "m2fp-r101-cihp" in available)
            self.assertEqual("define_tool" in offered, bool(available))
            self.assertEqual("segment" in offered, bool(available))
            if available:
                prop = offered["segment"]["parameters"]["properties"]["model"]
                self.assertEqual(prop["enum"], list(available))
            if len(messages) == 2:
                return call("inspect_region", {"box": [0, 0, 1000, 1000]})
            return call("submit_boxes", {"ids": [], "boxes": []})

        for available in [(), ("m2fp-r101-cihp",), ("sam3",)]:
            self.bench.available = available
            self.assertEqual(self.detect_one("苹果", chat)["absent"], 1)
            self.assertEqual(self.detect_one("苹果", Mock(side_effect=AssertionError()))["reused"], 1)

    def test_invalid_model_answers_and_external_file_changes_are_errors(self):
        never_valid = lambda *args: call("submit_boxes",{"ids":[],"boxes":[]})
        self.assertEqual(self.detect_one("苹果",never_valid)["errors"],1)
        self.assertFalse(list((self.root/"process/detect").rglob("*.json")))
        (self.root/"input/a/fruit.png").write_bytes(b"changed")
        self.assertEqual(self.detect_one("苹果",Mock(side_effect=AssertionError()))["errors"],0)
        self.assertTrue((self.root/"process/quality/invalid/a/fruit.png").is_file())
        with records.database(self.root/"database/processing.sqlite3") as db:
            self.assertEqual(db.execute("SELECT count(*) FROM grounding_results").fetchone()[0], 0)

    def test_only_supported_instructions_in_persistent_recipes(self):
        with self.assertRaises(ValueError):
            parse_script("sam3(concept)\nopen('/etc/passwd')")

    def test_workspace_files_and_manual_changes_survive_init(self):
        from lora_dataset_pipeline.cli import main
        from lora_dataset_pipeline.detection.workspace import Workspace
        workspace = Workspace(self.root)
        prompt = workspace.path / "system.md"
        prompt.write_text("custom grounding instructions")
        def capture(messages, tools, final):
            self.assertEqual(messages[0]["content"], "custom grounding instructions")
            calls = [msg for msg in messages if msg["role"] == "tool"]
            if not calls:
                return call("workspace_file", {"action":"write","name":"notes.json","content":"{}"})
            if len(calls) == 1:
                self.assertNotIn("submit_boxes",[t["function"]["name"] for t in tools])
                return call("inspect_region", {"box":[0,0,500,500]})
            return call("submit_boxes", {"ids":[],"boxes":[]})
        first = self.detect_one("苹果",capture)
        self.assertEqual(first["absent"],1)
        artifact = next(workspace.files.rglob("notes.json"))
        self.assertEqual(artifact.read_text(),"{}")
        task, record, _ = artifact.relative_to(workspace.files).parts
        self.assertEqual(workspace.artifact(task,record,"read","notes.json")["content"],"{}")
        with self.assertRaises(ValueError):
            workspace.artifact(task,record,"write","../system.md","overwrite")
        with self.assertRaises(FileExistsError):
            workspace.artifact(task,record,"write","notes.json","{}")
        (workspace.scripts / "recipe_custom.recipe").write_text("sam3(concept)")
        with unittest.mock.patch("sys.stdout"):
            self.assertEqual(main(["init","--root",str(self.root)]),0)
        second = self.detect_one("苹果",capture)
        self.assertEqual(second["directory"],first["directory"])
        self.assertEqual(second["absent"],1)
        self.assertTrue((self.root / "database/processing.sqlite3").is_file())
        self.assertFalse((self.root / "processing.sqlite3").exists())

    def test_configured_matrix_refreshes_changed_images_and_remembers_misses(self):
        self.write_targets(("盘子", "盘子"), ("没有的东西", "没有的东西"), ("盘子", "盘子"))
        folder = self.root / "input/a"
        with Image.open(folder/"fruit.png") as im:
            large = im.resize((800,400)).convert("RGB")
        large.save(folder/"fruit.jpg")
        run(self.root, Thresholds.read())
        was_replaced = False
        def chat(messages, tools, final):
            request = json.loads(messages[1]["content"][0]["text"])
            if len(messages) == 2:
                return call("inspect_region", {"box":[100,100,800,800]})
            exists = request["target"] == "盘子" and not was_replaced
            return call("submit_boxes", {"ids":[],"boxes":[[100,100,800,800]] if exists else []})
        summary = detect_targets(self.root,chat=chat,bench=self.bench)
        self.assertEqual(summary["targets"]["盘子"]["detected"],2)
        self.assertEqual(summary["targets"]["没有的东西"]["absent"],2)
        base = self.root/"process/detect"
        absent_label = base/"没有的东西/a/fruit.png.json"
        absent_preview = base/"没有的东西/a/fruit.png"
        miss = json.loads(absent_label.read_text())
        self.assertEqual((miss["status"],miss["note"],miss["boxes"]),("absent","未命中",[]))
        with Image.open(absent_preview) as thumb, Image.open(folder/"fruit.png") as original:
            for x in (0, thumb.width//2, thumb.width-1):
                for y in (0, thumb.height-1):
                    self.assertEqual(thumb.getpixel((x,y)),(0,255,0))
            self.assertEqual(thumb.getpixel((0,thumb.height//2)),(0,255,0))
            self.assertEqual(thumb.getpixel((thumb.width-1,thumb.height//2)),(0,255,0))
            for x in range(5):
                self.assertEqual(thumb.getpixel((x,thumb.height//2)),(0,255,0))
            self.assertEqual(thumb.getpixel((32,32)),original.convert("RGB").getpixel((32,32)))
        with Image.open(base/"盘子/a/fruit.png") as thumb:
            for y in range(12,17):
                self.assertEqual(thumb.getpixel((75,y)),(255,0,0))
        absent_label.unlink()
        absent_preview.unlink()
        for name in ("fruit.png","fruit.jpg"):
            self.assertTrue((base/"盘子/a"/(name+".json")).exists())
        with Image.open(base/"盘子/a/fruit.jpg") as thumb:
            self.assertEqual(thumb.size,(384,192))
        cached = detect_targets(self.root,chat=Mock(side_effect=AssertionError()),bench=self.bench)
        self.assertEqual([v["reused"] for v in cached["targets"].values()],[2,2])
        self.assertTrue(absent_label.is_file() and absent_preview.is_file())
        was_replaced = True
        large.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(folder/"fruit.jpg")
        run(self.root, Thresholds.read())
        self.write_targets(("盘子", "盘子"), ("没有的东西", "没有的东西"), ("新目标", "新目标"))
        updated = detect_targets(self.root,chat=chat,bench=self.bench)["targets"]
        self.assertEqual(updated["盘子"]["reused"],1)
        self.assertEqual(updated["盘子"]["absent"],1)
        self.assertEqual(updated["新目标"]["absent"],2)
        self.assertTrue((base/"盘子/a/fruit.jpg").is_file())
        latest = json.loads((base/"盘子/a/fruit.jpg.json").read_text())
        self.assertEqual((latest["status"],latest["boxes"]),("absent",[]))
        self.assertTrue((base/"盘子/a/fruit.png").exists())

    def test_label_name_changes_when_duplicate_appears_and_disappears(self):
        target = "只框出盘子边沿 / 不要杯子"
        def chat(messages, tools, final):
            if len(messages) == 2:
                return call("inspect_region", {"box":[0,0,900,900]})
            return call("submit_boxes", {"ids":[],"boxes":[[30,30,960,960]]})
        first = self.detect_one(target, chat)
        base = Path(first["directory"])
        self.assertEqual(base.parent,self.root/"process/detect")
        label = base/"a/fruit.json"
        self.assertTrue(label.is_file())
        duplicate = self.root/"input/a/fruit.jpg"
        with Image.open(self.root/"input/a/fruit.png") as im:
            im.save(duplicate)
        self.assertEqual(self.detect_one(target,chat)["reused"],1)
        self.assertFalse(label.exists())
        for name in ("fruit.jpg.json","fruit.png.json"):
            self.assertTrue((label.parent/name).is_file())
        duplicate.unlink()
        self.assertEqual(self.detect_one(target,chat)["reused"],1)
        self.assertTrue(label.is_file())
        self.assertFalse((label.parent/"fruit.png.json").exists())

    def test_text_targets_and_shared_preview_label_directory(self):
        from lora_dataset_pipeline.detection.targets import read_targets
        old_txt = self.root / "targets.txt"
        old_txt.write_bytes(b"\xff")  # Reading this as UTF-8 would fail even before parsing.
        self.assertEqual(read_targets(self.root), {})
        self.assertTrue((self.root / "targets.yaml").is_file())
        old_txt.unlink()
        (self.root / "targets.yaml").unlink()
        legacy = self.root / "targets.toml"
        legacy.write_text('targets = ["苹果", "站在树下的人"]')
        self.assertEqual(read_targets(self.root), {"苹果": "苹果", "站在树下的人": "站在树下的人"})
        self.assertFalse(old_txt.exists())
        (self.root/"input/a/fruit.json").mkdir()
        disguised = self.root/"input/a/test.json"
        with Image.open(self.root/"input/a/fruit.png") as im:
            im.save(disguised, format="PNG")
        def chat(messages, tools, final):
            if len(messages) == 2:
                return call("inspect_region", {"box":[0,0,500,500]})
            return call("submit_boxes", {"ids":[],"boxes":[]})
        out = self.detect_one("苹果",chat)
        self.assertEqual(out["absent"],2)
        base = Path(out["directory"])
        self.assertEqual({p.name for p in base.iterdir()},{"a"})
        self.assertEqual({p.name for p in (base/"a").iterdir()},
                         {"fruit.png","fruit.json.json","test.json","test.json.json"})
        with Image.open(base/"a/test.json") as preview:
            self.assertEqual(preview.size,(192,128))

    def test_crops_reconcile_multiple_single_absent_and_reject(self):
        source = self.root/"input/a/fruit.png"
        folder = self.root/"output/苹果/a"
        normalized = [[100,100,500,500], [600,200,900,900]]
        def chat(messages, tools, final):
            if len(messages) == 2:
                return call("inspect_region", {"box":[0,0,900,900]})
            return call("submit_boxes", {"ids":[],"boxes":normalized})
        self.assertEqual(self.detect_one("苹果",chat)["crops"],2)
        label = self.root/"process/detect/苹果/a/fruit.json"
        boxes = json.loads(label.read_bytes())["boxes"]
        with Image.open(source) as original:
            for index, box in enumerate(boxes,1):
                with Image.open(folder/f"fruit_{index}.png") as crop:
                    np.testing.assert_array_equal(np.asarray(crop), np.asarray(original.crop(box["bbox_px"])))
        (folder/"fruit_2.png").unlink()
        first_time = (folder/"fruit_1.png").stat().st_mtime_ns
        self.assertEqual(self.detect_one("苹果",Mock(side_effect=AssertionError()))["reused"],1)
        self.assertEqual(first_time,(folder/"fruit_1.png").stat().st_mtime_ns)
        self.assertTrue((folder/"fruit_2.png").is_file())
        prompt = self.root/"agent/detect/system.md"
        normalized.pop()
        prompt.write_text(prompt.read_text()+"\nSelect only one match.")
        self.assertEqual(self.detect_one("苹果",chat)["crops"],1)
        self.assertEqual([p.name for p in folder.iterdir()],["fruit.png"])
        normalized.clear()
        prompt.write_text(prompt.read_text()+"\nCheck again.")
        self.assertEqual(self.detect_one("苹果",chat)["absent"],1)
        self.assertEqual(list(folder.iterdir()),[])
        self.assertTrue(label.exists())
        normalized.append([100,100,500,500])
        prompt.write_text(prompt.read_text()+"\nSelect matches.")
        self.assertEqual(self.detect_one("苹果",chat)["crops"],1)
        Image.new("RGB",(90,90),"black").save(source)
        self.assertEqual(self.detect_one("苹果",Mock(side_effect=AssertionError()))["crops"],0)
        self.assertTrue((self.root/"process/quality/too_dark/a/fruit.png").is_file())
        self.assertFalse(source.exists())
        self.assertEqual(list(folder.iterdir()),[])

    def test_cli_threshold_changes_purge_all_targets_and_rebuild_after_readmission(self):
        from lora_dataset_pipeline.cli import main

        self.write_targets(("方格", "方格"), ("远景", "无命中"))
        config = self.root / "quality.toml"
        initial = config.read_text()
        def detect(messages, tools, final):
            if len(messages) == 2:
                return call("inspect_region", {"box": [0, 0, 1000, 1000]})
            target = json.loads(messages[1]["content"][0]["text"])["target"]
            boxes = [[0, 0, 400, 400], [500, 500, 900, 900]] if target == "方格" else []
            return call("submit_boxes", {"ids": [], "boxes": boxes})
        def caption(messages, tools, final):
            if len(messages) == 2:
                return call("describe_source", {"description": "A checkerboard fills the image."})
            return call("submit_caption", {"caption": "The image shows alternating squares."})
        def process(command):
            with patch("sys.stdout"), patch("lora_dataset_pipeline.detection.dataset.Basalt", return_value=detect), \
                    patch("lora_dataset_pipeline.caption.dataset.Basalt", return_value=caption):
                self.assertEqual(main([command, "--root", str(self.root), "--env-file", str(self.env)]), 0)
        process("run")
        output = self.root / "output"
        labels = self.root / "process/detect"
        self.assertEqual(len(list(output.rglob("*.txt"))), 2)
        self.assertEqual(len(list(labels.rglob("*.json"))), 2)
        self.write_targets(("方格", "方格"))
        config.write_text(initial.replace("min_edge_detail = 2.5", "min_edge_detail = 999"))
        process("detect")
        self.assertTrue((self.root / "process/quality/low_detail/a/fruit.png").exists())
        for directory in [labels, output]:
            self.assertFalse([p for p in directory.rglob("*") if p.is_file()])
        with records.database(self.root / "database/processing.sqlite3") as db:
            for table in ("grounding_results", "crop_files", "crop_captions"):
                self.assertEqual(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0)
        config.write_text(initial)
        process("caption")
        self.assertTrue((self.root / "input/a/fruit.png").exists())
        self.assertEqual(len(list(output.rglob("*.txt"))), 2)
        self.assertEqual(len(list(labels.rglob("*.json"))), 1)
        self.assertFalse((self.root / "process/quality/low_detail/a/fruit.png").exists())

    @patch("lora_dataset_pipeline.images.SCALE_ABOVE_PIXELS", 5000)
    @patch("lora_dataset_pipeline.images.VIEW_EDGE", 96)
    def test_oversize_legacy_image_keeps_original_coordinates_through_caption(self):
        from lora_dataset_pipeline.caption.dataset import caption_crops

        source = self.root / "input/a/fruit.png"
        legacy = self.root / "process/quality/pixel_limit"
        old = legacy / "a/fruit.png"
        old.parent.mkdir(parents=True)
        exif = Image.Exif()
        exif[274] = 6
        with Image.open(source) as image:
            image.save(old, exif=exif)
        source.unlink()
        original_bytes = old.read_bytes()
        self.write_targets(("格子", "格子"))
        self.assertEqual(run(self.root)["errors"], 0)
        self.assertFalse(legacy.exists())
        self.assertEqual(source.read_bytes(), original_bytes)
        self.bench.segment.return_value["boxes"][0]["bbox"] = [8, 16, 56, 80]

        def detect(messages, tools, final):
            if len(messages) == 2:
                self.assertEqual(json.loads(messages[1]["content"][0]["text"])["source_size"], [128, 192])
                return call("segment", {"model":"sam3", "concept":"checkerboard"})
            return call("submit_boxes", {"ids":["b1"], "boxes":[[250,250,750,750]]})

        summary = detect_targets(self.root, chat=detect, bench=self.bench)
        self.assertEqual(summary["targets"]["格子"]["crops"], 2)
        detect_dir = self.root / "process/detect/格子/a"
        annotation = json.loads((detect_dir / "fruit.json").read_text())
        self.assertEqual(annotation["source_size"], [128, 192])
        boxes = [item["bbox_px"] for item in annotation["boxes"]]
        self.assertEqual(boxes, [[16,32,112,160], [32,48,96,144]])
        with Image.open(detect_dir / "fruit.png") as preview:
            self.assertEqual(preview.size, (64, 96))
            for point in [(8, 50), (55, 50), (40, 16), (40, 79)]:
                self.assertEqual(preview.getpixel(point), (255,0,0))
        with Image.open(source) as frame:
            original = ImageOps.exif_transpose(frame)
            for index, box in enumerate(boxes, 1):
                with Image.open(self.root / f"output/格子/a/fruit_{index}.png") as crop:
                    np.testing.assert_array_equal(np.asarray(crop), np.asarray(original.crop(box)))

        def caption(messages, tools, final):
            if len(messages) == 2:
                return call("describe_source", {"description":"The source is a grid of squares."})
            context = json.loads(messages[-2]["content"])
            self.assertEqual(context["source_size"], [128,192])
            self.assertIn(context["crop_size"], [[96,128],[64,96]])
            return call("submit_caption", {"caption":"The crop shows a grid of gray squares."})

        self.assertEqual(caption_crops(self.root, chat=caption)["written"], 2)
        self.assertEqual(run(self.root), {"kept":0, "quality":0, "errors":0})
        self.assertFalse(legacy.exists())

    def test_named_target_updates_only_the_changed_description(self):
        self.write_targets(("格子", "只框左侧:一整格"), ("背景", "远处物体"))
        def chat(messages,tools,final):
            params=json.loads(messages[1]["content"][0]["text"])
            if len(messages)==2:
                return call("inspect_region",{"box":[0,0,500,500]})
            exists=params["target"]=="格子" and params["target_description"]=="只框左侧:一整格"
            return call("submit_boxes",{"ids":[],"boxes":[[0,0,500,500]] if exists else []})
        first=detect_targets(self.root,chat=chat,bench=self.bench)
        self.assertEqual(first["targets"]["格子"]["crops"],1)
        reused = detect_targets(self.root, chat=Mock(side_effect=AssertionError()), bench=self.bench)
        self.assertEqual(reused["targets"]["格子"]["reused"], 1)
        description = "只框右侧\n" + "保留边界: #" * 250
        self.write_targets(("格子", description), ("背景", "远处物体"))
        second=detect_targets(self.root,chat=chat,bench=self.bench)
        self.assertEqual(second["targets"]["背景"]["reused"],1)
        self.assertEqual(second["targets"]["格子"]["absent"],1)
        result=json.loads((self.root/"process/detect/格子/a/fruit.json").read_text())
        self.assertEqual(result["target_description"], description)
        self.assertFalse((self.root/"output/格子/a/fruit.png").exists())
        self.write_targets(("格子", "左侧"), ("格子", "右侧"))
        with self.assertRaisesRegex(ValueError,"多个描述"):
            detect_targets(self.root)
