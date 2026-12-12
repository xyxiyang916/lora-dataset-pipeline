from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from lora_dataset_pipeline.cli import main


class PortableWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset = Path(tmp.name) / "data"
        self.photos = Path(tmp.name) / "archive"
        self.photos.mkdir()

    def command(self, *args, code=0):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([*args, "--root", str(self.dataset)]), code)
        return json.loads(output.getvalue())

    def test_import_preserves_original_and_caption_and_finds_prior_rejections(self):
        nested = self.photos / "sub"
        nested.mkdir()
        source = nested / "frame.png"
        Image.new("RGB", (100, 100), "black").save(source)
        source.with_suffix(".txt").write_text("Keep this caption.")
        (nested / "link.png").symlink_to(source)
        result = self.command("import", "--source", str(self.photos))
        self.assertEqual((result["copied"], result["skipped"]), (1, 2))
        copy = self.dataset / "input/sub/frame.png"
        self.assertFalse(copy.samefile(source))
        self.assertEqual(copy.read_bytes(), source.read_bytes())
        self.assertEqual(self.command("run")["quality"], 1)
        self.assertFalse(copy.exists())
        self.assertEqual(self.command("import", "--source", str(self.photos))["unchanged"], 1)
        Image.new("RGB", (100, 100), "white").save(source)
        self.assertEqual(self.command("import", "--source", str(self.photos), code=1)["errors"], 1)
        self.assertFalse(copy.exists())
        self.assertEqual(source.with_suffix(".txt").read_text(), "Keep this caption.")

    def test_no_dataset_created_during_preview(self):
        self.assertTrue(self.command("run", "--dry-run")["dry_run"])
        self.assertFalse(self.dataset.exists())
        (self.dataset / "input").mkdir(parents=True)
        (self.dataset / "input/photo.txt").write_text("untouched")
        (self.dataset / "input/broken.jpg").write_bytes(b"broken")
        plan = self.command("run", "--dry-run")
        self.assertEqual((plan["quality"], plan["skipped"]), (1, 1))
        self.assertEqual(list(self.dataset.iterdir()), [self.dataset / "input"])
        self.assertTrue((self.dataset / "input/broken.jpg").exists())

    def test_overlap_rejected_before_creation(self):
        self.dataset = self.photos / "unsafe"
        from lora_dataset_pipeline.ingest import import_photos
        with self.assertRaises(ValueError):
            import_photos(self.dataset, self.photos)
        self.assertFalse(self.dataset.exists())
