from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from lora_dataset_pipeline import pipeline, records
from lora_dataset_pipeline.assessment import Thresholds


def fixture(array, fmt="PNG", **options):
    data = BytesIO()
    Image.fromarray(array).save(data, format=fmt, **options)
    return data.getvalue()


def inventory(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*") if p.is_file()}


class QualityPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        pipeline.initialize(self.root)
        self.rules = Thresholds.read()
        self.original = self.root / "input"
        y, x = np.indices((128, 192))
        self.sharp = np.uint8(48 + 150 * ((x // 12 + y // 12) % 2))

    def put(self, name, data):
        dest = self.original / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest

    def run_batch(self):
        return pipeline.run(self.root, self.rules)

    def rows(self):
        with records.database(self.root / pipeline.DB_NAME) as db:
            return [dict(row) for row in db.execute("SELECT * FROM processing_records ORDER BY id")]

    def test_portable_default_root_preserves_initialized_share(self):
        with patch.dict(os.environ, {"HOME": str(self.root), "LORA_ROOT": ""}):
            self.assertEqual(pipeline.default_root(), self.root / "lora-data")
            legacy = self.root / "share/lora"
            (legacy / "database").mkdir(parents=True)
            (legacy / pipeline.DB_NAME).touch()
            self.assertEqual(pipeline.default_root(), legacy)
            os.environ["LORA_ROOT"] = "~/custom"
            self.assertEqual(pipeline.default_root(), self.root / "custom")

    def test_non_images_stay_in_place_while_renamed_images_still_work(self):
        originals = ["a.txt", "a.json", "metadata.yaml", ".DS_Store", "nested/clip.mp4", "labels.csv"]
        for name in originals:
            self.put(name, b"sample sidecar")
        self.put("b.json", fixture(self.sharp))
        self.put("unknown", fixture(self.sharp))
        self.put("invalid.JPG", b"broken")
        summary = self.run_batch()
        self.assertEqual(summary, {"kept": 2, "quality": 1, "errors": 0, "skipped": len(originals)})
        self.assertEqual({row["relative_path"] for row in self.rows()}, {"b.json", "unknown", "invalid.JPG"})
        for name in originals:
            self.assertEqual((self.original / name).read_bytes(), b"sample sidecar")
        self.assertTrue((self.root / "process/quality/invalid/invalid.JPG").is_file())

    def test_dry_run_requires_no_initialization_and_never_writes(self):
        fresh = self.root / "fresh"
        self.assertEqual(pipeline.dry_run(fresh)["plans"], [])
        self.assertFalse(fresh.exists())
        incoming = fresh / "input/相册"
        incoming.mkdir(parents=True)
        (incoming / "clean").write_bytes(fixture(self.sharp))
        (incoming / "dark.png").write_bytes(fixture(self.sharp * 0))
        (incoming / "clean.txt").write_text("A caption.")
        before = sorted(fresh.rglob("*")), inventory(fresh)
        report = pipeline.dry_run(fresh)
        json.dumps(report, allow_nan=False)
        self.assertEqual(before, (sorted(fresh.rglob("*")), inventory(fresh)))
        self.assertEqual((report["kept"], report["quality"], report["skipped"]), (1, 1, 1))
        actions = {p["relative_path"]: p for p in report["plans"]}
        self.assertEqual(actions["相册/clean"]["action"], "keep")
        self.assertEqual(actions["相册/clean.txt"]["action"], "skip")
        excluded = actions["相册/dark.png"]
        self.assertEqual(excluded["action"], "move")
        self.assertEqual(excluded["source_paths"], ["input/相册/dark.png"])
        self.assertIn("process/quality/too_dark/相册/dark.png", excluded["destinations"])
        self.assertTrue(excluded["discard_generated"])
        self.assertEqual(pipeline.run(fresh), {k: report[k] for k in ("kept", "quality", "skipped", "errors")})
        self.assertTrue(all((fresh / file).exists() for file in excluded["destinations"]))

    def test_dry_run_reuses_scores_and_does_not_modify_database_or_quality_links(self):
        self.put("sample.png", fixture(np.full_like(self.sharp, 120)))
        self.run_batch()
        settings = (self.root / "quality.toml").read_text()
        config = self.root / "custom.toml"
        config.write_text(settings.replace("min_edge_detail = 2.5", "min_edge_detail = 0", 1)
                          .replace("min_percentile_span = 30", "min_percentile_span = 0"))
        before = inventory(self.root)
        with patch("lora_dataset_pipeline.pipeline.assess", side_effect=AssertionError("redundant decode")):
            cached = pipeline.dry_run(self.root)
            self.assertEqual(cached["unchanged"], 1)
            self.assertFalse(cached["plans"][0]["discard_generated"])
            preview = pipeline.dry_run(self.root, config=config)
        self.assertEqual(before, inventory(self.root))
        self.assertEqual(len(preview["plans"]), 1)
        plan = preview["plans"][0]
        self.assertEqual(plan["action"], "restore")
        self.assertEqual(len(plan["source_paths"]), 2)
        self.assertEqual(plan["destinations"], ["input/sample.png"])
        self.assertEqual(pipeline.run(self.root, Thresholds.read(config))["kept"], 1)
        self.assertTrue((self.original / "sample.png").exists())

    def test_dry_run_wal_and_pending_transactions_are_never_recovered_in_place(self):
        self.put("dark.png", fixture(self.sharp * 0))
        with records.database(self.root / pipeline.DB_NAME) as db:
            with patch("lora_dataset_pipeline.pipeline.rename_new", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_batch()
            before = inventory(self.root)
            preview = pipeline.dry_run(self.root)
            self.assertEqual(before, inventory(self.root))
            self.assertEqual(preview["pending_recovery"], 1)
            self.assertEqual(preview["plans"][0]["action"], "move")
            self.assertEqual(db.execute("SELECT state FROM processing_records").fetchone()[0], "pending")
        self.assertEqual(self.run_batch()["quality"], 1)

    def test_dry_run_reports_existing_conflicts_and_rejects_symlink_directories(self):
        self.put("image.png", fixture(self.sharp))
        other = self.root / "process/quality/invalid/image.png"
        other.write_bytes(b"different")
        preview = pipeline.dry_run(self.root)
        self.assertEqual(preview["errors"], 1)
        self.assertEqual(preview["scan_errors"][0]["path"], "image.png")
        bad = self.root / "unsafe"
        bad.mkdir()
        (bad / "input").symlink_to(self.original, target_is_directory=True)
        with self.assertRaises(ValueError):
            pipeline.dry_run(bad)

    @patch("lora_dataset_pipeline.images.SCALE_ABOVE_PIXELS", 5000)
    @patch("lora_dataset_pipeline.images.VIEW_EDGE", 96)
    def test_dry_run_predicts_restoring_a_legacy_oversized_original(self):
        source = self.put("frame.json", fixture(self.sharp))
        self.assertEqual(self.run_batch()["kept"], 1)
        old = self.root / "output/frame.json"
        source.rename(old)
        with records.database(self.root / pipeline.DB_NAME) as db, db:
            db.execute("UPDATE processing_records SET destination='output', state='moved'")
        before = inventory(self.root)
        plan = pipeline.dry_run(self.root)["plans"][0]
        self.assertEqual(plan["action"], "restore")
        self.assertEqual(plan["source_paths"], ["output/frame.json"])
        self.assertEqual(plan["destinations"], ["input/frame.json"])
        self.assertEqual(before, inventory(self.root))
        self.assertEqual(self.run_batch()["errors"], 0)
        self.assertEqual(source.read_bytes(), fixture(self.sharp))
        self.assertFalse(old.exists())

    def test_merged_paths_and_bytes_reconstruct_entire_input(self):
        exif = Image.Exif()
        exif[274] = 6
        self.put("相册/a.JPG", fixture(self.sharp, "JPEG", exif=exif))
        self.put("other/a.JPG", fixture(self.sharp, "JPEG", exif=exif))
        self.put("相册/b.png", fixture(np.full_like(self.sharp, 255)))
        self.put("dark.png", fixture(np.zeros_like(self.sharp)))
        self.put("lowcontrast.png", fixture(np.full_like(self.sharp, 119)))
        noise = np.random.default_rng(7).normal(128, 28, self.sharp.shape)
        self.put("grain.png", fixture(noise.clip(0, 255).astype(np.uint8)))
        self.put("damaged.jpg", b"not decodable")
        self.put("too-small.png", fixture(self.sharp[:10, :10]))
        self.put("duplicate/extensionless", fixture(self.sharp))
        (self.original / "empty/nested").mkdir(parents=True)
        original = inventory(self.original)
        summary = self.run_batch()
        self.assertEqual(summary, {"kept": 3, "quality": 6, "errors": 0})
        passed = inventory(self.original)
        reason_files = inventory(self.root / "process/quality")
        failed = {name.split("/", 1)[1]: digest for name, digest in reason_files.items()}
        self.assertFalse(passed.keys() & failed.keys())
        self.assertEqual(original, passed | failed)
        self.assertFalse(inventory(self.root / "output"))
        self.assertTrue((self.original / "empty/nested").is_dir())
        rows = {r["relative_path"]: r for r in self.rows()}
        self.assertEqual(original, {k: r["sha256"] for k, r in rows.items()})
        for name, reason in (("相册/b.png", "too_bright"), ("dark.png", "too_dark"),
                             ("lowcontrast.png", "low_contrast"), ("grain.png", "high_noise"),
                             ("too-small.png", "too_small"), ("damaged.jpg", "decode_error")):
            self.assertIn(reason, json.loads(rows[name]["reasons"]))
            folder = "invalid" if reason in ("too_small", "decode_error") else reason
            self.assertEqual(reason_files[folder + "/" + name], original[name])
        metrics = json.loads(rows["相册/a.JPG"]["metrics"])
        self.assertEqual(metrics["image"]["width"], self.sharp.shape[0])
        self.assertIn("focus", metrics)
        self.assertEqual(self.run_batch(), {"kept": 0, "quality": 0, "errors": 0})
        self.assertEqual(len(self.rows()), len(original))

    def test_invalid_files_share_one_directory_and_retain_reasons_after_migration(self):
        quality = self.root / "process/quality"
        animation = BytesIO()
        Image.new("L", (64, 64), 0).save(animation, "GIF", save_all=True,
                                        append_images=[Image.new("L", (64, 64), 255)])
        samples = {"小图.png": ("too_small", fixture(self.sharp[:10])),
                   "动画.gif": ("multiple_frames", animation.getvalue()),
                   "损坏.jpg": ("decode_error", b"bad image")}
        for filename, (_, data) in samples.items():
            self.put("相册/" + filename, data)
        self.assertEqual(self.run_batch(), {"kept": 0, "quality": 3, "errors": 0})
        rows = {r["relative_path"]: json.loads(r["reasons"]) for r in self.rows()}
        for filename, (reason, data) in samples.items():
            rel = "相册/" + filename
            self.assertEqual(rows[rel], [reason])
            path = quality / "invalid" / rel
            self.assertEqual(path.read_bytes(), data)
            old = quality / reason / rel
            old.parent.mkdir(parents=True)
            path.rename(old)
        result = pipeline.run(self.root, self.rules, only_if_changed=True)
        self.assertEqual(result, {"kept": 0, "quality": 3, "errors": 0})
        for filename, (reason, data) in samples.items():
            self.assertFalse((quality / reason).exists())
            self.assertEqual((quality / "invalid/相册" / filename).read_bytes(), data)
        self.assertEqual(self.run_batch(), {"kept": 0, "quality": 0, "errors": 0})

    def test_threshold_changes_reconcile_reason_links_and_restore_one_original(self):
        rel = "旅行/第一天/照片.png"
        source = self.put(rel, fixture(np.full_like(self.sharp, 120)))
        original = source.stat().st_ino
        quality = self.root / "process/quality"
        detail = quality / "low_detail" / rel
        contrast = quality / "low_contrast" / rel
        self.assertEqual(self.run_batch()["quality"], 1)
        self.assertTrue(detail.samefile(contrast))
        self.assertEqual(detail.stat().st_ino, original)
        self.assertFalse(source.exists())
        self.rules = replace(self.rules, min_edge_detail=0)
        with patch("lora_dataset_pipeline.pipeline.assess", side_effect=AssertionError("redundant decode")):
            self.assertEqual(self.run_batch()["quality"], 1)
            self.assertFalse(detail.exists())
            self.assertEqual(contrast.stat().st_ino, original)
            self.rules = replace(self.rules, min_percentile_span=0)
            with patch("lora_dataset_pipeline.pipeline.records.finish", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_batch()
            self.assertTrue(source.exists())
            self.assertEqual(self.run_batch()["kept"], 1)
        self.assertEqual(source.stat().st_ino, original)
        self.assertEqual(source.stat().st_nlink, 1)
        self.assertFalse(inventory(quality))
        self.assertEqual(self.rows()[-1]["state"], "kept")
        self.assertEqual(self.run_batch(), {"kept": 0, "quality": 0, "errors": 0})

    def test_flat_quality_migration_and_interrupted_link_creation(self):
        rel = "相册/a.png"
        source = self.root / "process/quality" / rel
        source.parent.mkdir()
        source.write_bytes(fixture(np.zeros_like(self.sharp)))
        with patch("lora_dataset_pipeline.pipeline.os.link", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_batch()
        self.assertEqual(self.run_batch(), {"kept": 0, "quality": 1, "errors": 0})
        self.assertFalse(source.exists())
        paths = [self.root / "process/quality" / reason / rel
                 for reason in ("too_dark", "low_detail", "low_contrast")]
        self.assertEqual(len({path.stat().st_ino for path in paths}), 1)
        self.assertEqual(len(self.rows()), 1)

    def test_existing_reject_is_preserved_and_retryable(self):
        dest = self.root / "process/quality/folder/reject.png"
        dest.parent.mkdir()
        dest.write_bytes(b"existing")
        source = self.put("folder/reject.png", fixture(np.zeros_like(self.sharp)))
        self.assertEqual(self.run_batch()["errors"], 1)
        self.assertTrue(source.is_file())
        self.assertEqual(dest.read_bytes(), b"existing")
        self.assertEqual(self.rows()[-1]["state"], "error")
        dest.unlink()
        self.assertEqual(self.run_batch()["quality"], 1)
        self.assertFalse(source.exists())

    def test_recovery_before_or_after_atomic_move(self):
        for index, target in enumerate(("rename_new", "records.finish")):
            name = f"nested/frame{index}.png"
            source = self.put(name, fixture(np.zeros_like(self.sharp)))
            with patch("lora_dataset_pipeline.pipeline." + target, side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_batch()
            self.assertEqual(self.rows()[-1]["state"], "pending")
            self.assertEqual(source.is_file(), index == 0)
            self.assertEqual(self.run_batch(), {"kept": 0, "quality": 1, "errors": 0})
            self.assertEqual(self.rows()[-1]["state"], "moved")
            self.assertEqual(len(self.rows()), index + 1)

    def test_changed_source_during_retry_is_evaluated_again(self):
        src = self.put("item.png", fixture(np.zeros_like(self.sharp)))
        with patch("lora_dataset_pipeline.pipeline.rename_new", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_batch()
        src.write_bytes(fixture(self.sharp))
        self.assertEqual(self.run_batch()["errors"], 1)
        self.assertTrue(src.is_file())
        self.assertEqual(self.run_batch()["kept"], 1)

    def test_run_lock_prevents_competing_workers(self):
        self.put("original.png", fixture(self.sharp))
        with pipeline.exclusive_run(self.root), self.assertRaisesRegex(RuntimeError, "已有处理任务"):
            self.run_batch()
        self.assertTrue((self.original / "original.png").exists())

    def test_symlink_is_never_followed(self):
        external = self.root / "outside"
        external.write_bytes(fixture(self.sharp))
        (self.original / "link").symlink_to(external)
        self.assertEqual(self.run_batch()["errors"], 1)
        self.assertTrue(external.is_file())
        self.assertTrue((self.original / "link").is_symlink())
