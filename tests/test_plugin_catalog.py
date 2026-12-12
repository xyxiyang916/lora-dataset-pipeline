import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lora_dataset_pipeline.plugins import catalog


class PluginCatalogTests(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(TemporaryDirectory()))
        self.root = temp / "dataset"
        self.node = self.root / "agent" / "detect"
        self.node.mkdir(parents=True)
        self.path = self.node / "plugins.toml"
        self.plugins = self.root / "plugins"
        builtin = temp / "builtin"
        self.enterContext(patch.object(catalog, "BUILTIN", builtin))
        self.make_package(builtin / "segmentation", 'kind = "builtin"\nprovider = "segmentation"')
        self.make_package(builtin / "vision-review", 'kind = "vision"\nalias = "second_opinion"')
        self.make_package(builtin / "color-analysis", 'kind = "function"\nscript = "handler.py"')
        self.make_package(builtin / "image-ops", 'kind = "builtin"\nprovider = "image-ops"')

    @staticmethod
    def make_package(folder, manifest):
        folder.mkdir(parents=True)
        (folder / "plugin.toml").write_text(manifest)

    def select(self, names, inline=""):
        self.path.write_text("[plugins]\nenabled = " + json.dumps(names) + "\n" + inline)
        return list(catalog.load_plugins(self.path))

    def test_install_missing_only_and_skip_cache_private_and_symlinked_files(self):
        source = catalog.BUILTIN / "color-analysis"
        (source / ".env.example").write_text("KEY=\n")
        (source / ".env").write_text("not for copying")
        (source / "handler.py").write_text("raise AssertionError")
        (source / "test.pyc").touch()
        (source / "__pycache__").mkdir()
        (source / "link").symlink_to(source / ".env")
        catalog.install_plugins(self.root)
        self.assertEqual({p.name for p in self.plugins.iterdir()}, set(catalog.PACKAGES))
        target = self.plugins / "color-analysis"
        self.assertEqual({p.name for p in target.iterdir()}, {"plugin.toml", ".env.example", "handler.py"})
        (target / "handler.py").write_text("local edit")
        (target / ".env.example").unlink()
        with patch.object(catalog, "TemporaryDirectory") as stage:
            catalog.install_plugins(self.root)
            stage.assert_not_called()
        self.assertEqual((target / "handler.py").read_text(), "local edit")
        self.assertFalse((target / ".env.example").exists())

    def test_concurrent_install_preserves_earlier_writer(self):
        def race(staged, target):
            self.assertTrue((staged / "plugin.toml").is_file())
            target.mkdir()
            (target / "plugin.toml").write_text("earlier")
            raise FileExistsError

        with patch.object(catalog, "rename_new", side_effect=race):
            catalog.install_plugins(self.root)
        self.assertEqual({p.name for p in self.plugins.iterdir()}, set(catalog.PACKAGES))
        self.assertTrue(all((p / "plugin.toml").read_text() == "earlier" for p in self.plugins.iterdir()))

    def test_discovery_is_read_only_and_prefers_installed_packages(self):
        names = ["color-analysis", "vision-review"]
        providers = self.select(names)
        self.assertFalse(self.plugins.exists())
        self.assertEqual(providers[0][2], catalog.BUILTIN / names[0])
        self.assertEqual(providers[1][:2], ("second_opinion", {"kind": "vision"}))
        self.make_package(self.plugins / "color-analysis", 'kind = "function"\nscript = "mine.py"')
        self.make_package(self.plugins / "custom", 'kind = "mcp-stdio"')
        inline = '[plugins."自定义"]\nkind = "function"\n[plugins.off]\nenabled = false'
        providers = self.select(names + ["custom"], inline)
        self.assertEqual(providers[0][1]["script"], "mine.py")
        self.assertEqual(providers[2], ("custom", {"kind": "mcp-stdio"}, self.plugins / "custom"))
        self.assertEqual(providers[3], ("自定义", {"kind": "function"}, self.node))
        self.assertEqual(list(catalog.inline_plugins(self.path)), [providers[3][:2]])

    def test_legacy_segmentation_only_in_detection_workspace(self):
        for folder in (self.node, self.root / "agent", self.root / "agent" / "caption", self.root):
            folder.mkdir(exist_ok=True)
            path = folder / "plugins.toml"
            marker = folder / "agent.toml"
            self.assertEqual(catalog.dataset_root(path), self.root)
            self.assertEqual(list(catalog.load_plugins(path)), [])
            marker.write_text("max_turns = 5")
            detected = folder in (self.node, self.node.parent)
            self.assertEqual([a for a, _, _ in catalog.load_plugins(path)], ["segmentation"] if detected else [])
            path.write_text('[plugins.other]\nkind = "function"')
            self.assertEqual([a for a, _, _ in catalog.load_plugins(path)],
                             ["segmentation", "other"] if detected else ["other"])
            marker.write_text("[segmentation]\nenabled = false")
            self.assertEqual([a for a, _, _ in catalog.load_plugins(path)], ["other"])

    def test_explicit_segmentation_control(self):
        (self.node / "agent.toml").write_text("[segmentation]\nenabled = true")
        self.assertEqual(self.select([]), [])
        self.path.write_text("[plugins.segmentation]\nenabled = false")
        self.assertEqual(list(catalog.load_plugins(self.path)), [])
        self.path.write_text('[plugins.segmentation]\nkind = "function"')
        self.assertEqual(list(catalog.load_plugins(self.path)), [("segmentation", {"kind": "function"}, self.node)])

    def test_package_enable_switch_is_boolean_and_can_disable_a_selected_provider(self):
        package = self.plugins / "vision-review"
        self.make_package(package, 'kind = "vision"\nenabled = false')
        self.assertEqual(self.select(["vision-review"]), [])
        (package / "plugin.toml").write_text('kind = "vision"\nenabled = "false"')
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.select(["vision-review"])

    def test_invalid_entries_and_duplicates_fail_before_first_yield(self):
        for value in (True, "test", [1], [""], ["."], [".."], ["a/b"], ["/missing"], ["中文"],
                      ["unknown"], ["segmentation", "segmentation"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.select(value)
        for text in ("plugins = []", "[plugins.x]\nenabled = 1", "[plugins]\nx = true"):
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                list(catalog.inline_plugins(self.path))
        self.path.write_text('[plugins]\nenabled = ["vision-review"]\n[plugins.second_opinion]\nkind = "vision"')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            next(catalog.load_plugins(self.path))

    def test_symlinks_and_partial_local_packages_do_not_fall_back(self):
        self.plugins.symlink_to(catalog.BUILTIN)
        with self.assertRaisesRegex(ValueError, "symlink"):
            catalog.install_plugins(self.root)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.select(["segmentation"])
        self.plugins.unlink()
        self.plugins.mkdir()
        package = self.plugins / "segmentation"
        package.symlink_to(catalog.BUILTIN / "segmentation")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.select(["segmentation"])
        package.unlink()
        package.mkdir()
        with self.assertRaisesRegex(ValueError, "plugin.toml"):
            self.select(["segmentation"])
        (package / "plugin.toml").symlink_to(catalog.BUILTIN / "segmentation" / "plugin.toml")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.select(["segmentation"])
        self.path.unlink()
        self.path.symlink_to(self.node / "missing")
        with self.assertRaisesRegex(ValueError, "symlink"):
            list(catalog.load_plugins(self.path))
