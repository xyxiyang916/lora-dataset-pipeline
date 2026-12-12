import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from . import records
from .deployment import TEMPLATE, deployment
from .caption.agent import CaptionWorkspace
from .caption.dataset import caption_crops
from .detection.dataset import detect_targets
from .detection.targets import config_file, read_targets
from .detection.workspace import Workspace
from .assessment import Thresholds
from .focus import needs_focus
from .doctor import doctor
from .model_config import require_model
from .plugins.catalog import install_plugins, load_plugins
from .plugins.requirements import plugin_template, require_plugin_settings
from .ingest import import_photos
from .pipeline import DB_NAME, QUALITY_CONFIG, default_root, dry_run, exclusive_run, initialize, run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare LoRA datasets from text-guided image regions.")
    parser.add_argument("command", choices=("init", "env-example", "plugin-env", "doctor", "import",
                                             "run", "detect", "caption", "status"),
                        help="env-example prints the base template. plugin-env lists enabled plugins' variables.")
    parser.add_argument("--env-file", type=Path, help="Select a deployment file instead of automatic .env lookup")
    parser.add_argument("--root", type=Path, help="Dataset root (default: LORA_ROOT or ~/lora-data)")
    parser.add_argument("--config", type=Path, help="Use this quality.toml for this invocation")
    parser.add_argument("--dry-run", action="store_true", help="Preview whole-image quality routing without writing files or calling a model")
    parser.add_argument("--probe", action="store_true", help="Test configured endpoints with synthetic pixels and tool calls")
    parser.add_argument("--source", type=Path, help="External directory for import. Source files are read only.")
    args = parser.parse_args(argv)
    if bool(args.source) != (args.command == "import"):
        parser.error("use import --source DIRECTORY")
    if args.probe and args.command != "doctor":
        parser.error("--probe requires doctor")
    if args.dry_run and args.command != "run":
        parser.error("--dry-run requires run")
    try:
        if args.command == "env-example":
            sys.stdout.write(TEMPLATE.read_text(encoding="utf-8"))
            return 0
        with deployment(args.env_file):
            return execute(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1


def execute(args):
    root = (args.root or default_root()).expanduser().resolve()
    if args.command == "plugin-env":
        sys.stdout.write(plugin_template(root))
        return 0
    if args.command == "doctor":
        result = doctor(root, probe=args.probe, config=args.config)
    elif args.command == "import":
        result = import_photos(root, args.source)
    elif args.dry_run:
        targets = read_targets(root, read_only=True)
        result = dry_run(root, config=args.config)
        result["targets"] = list(targets)
    elif args.command in {"run", "detect", "caption"}:
        initialize(root)
        targets = read_targets(root)
        rules, focus = Thresholds.read_config(args.config or root / QUALITY_CONFIG)
        if targets:
            nodes = (CaptionWorkspace,) if args.command == "caption" else (Workspace, CaptionWorkspace)
            for workspace in nodes:
                profile = workspace(root, read_only=True)
                require_model(profile.config)
                require_plugin_settings(load_plugins(profile.path / "plugins.toml"))
        quality = run(root, rules, only_if_changed=args.command != "run")
        if quality is not None:
            result = quality
            result["detection"] = detect_targets(root, targets, focus=focus)
            result["caption"] = caption_crops(root, targets)
        elif args.command == "detect" or needs_focus(root, targets, focus):
            result = detect_targets(root, targets, focus=focus)
            result["caption"] = caption_crops(root, targets)
        else:
            result = caption_crops(root, targets)
    elif args.command == "init":
        initialize(root)
        install_plugins(root)
        with exclusive_run(root), records.database(root / DB_NAME) as db:
            Workspace(root).fingerprint(db)
            CaptionWorkspace(root)
        result = {"root": str(root), "database": str(root / DB_NAME), "targets_file": str(config_file(root)),
                  "quality_file": str(root / QUALITY_CONFIG)}
    else:
        uri = (root / DB_NAME).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            rows = db.execute("""SELECT state,destination,count(*) FROM processing_records
                                 GROUP BY state,destination ORDER BY state,destination""")
            result = {"records": [dict(state=state, destination=dest, count=n) for state, dest, n in rows]}
            table = "grounding_results" if db.execute("SELECT 1 FROM sqlite_schema WHERE name='grounding_results'").fetchone() else "detections"
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name=?", (table,)).fetchone():
                result["detections"] = [dict(target=t, status=s, count=n) for t,s,n in db.execute(
                    f"SELECT target,status,count(*) FROM {table} GROUP BY target,status ORDER BY target,status")]
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='crop_captions'").fetchone():
                buckets = "bucket" in {r[1] for r in db.execute("PRAGMA table_info(crop_files)")}
                if buckets:
                    result["crop_destinations"] = dict(db.execute("SELECT bucket,count(*) FROM crop_files WHERE signature IS NOT NULL GROUP BY bucket"))
                eligible = "WHERE f.bucket='output'" if buckets else ""
                result["captions"] = dict(db.execute(f"""SELECT CASE WHEN c.error IS NOT NULL THEN 'error'
                    WHEN c.caption IS NULL THEN 'pending' ELSE 'ready' END, count(*)
                    FROM crop_files f LEFT JOIN crop_captions c ON c.path=f.path {eligible} GROUP BY 1"""))
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result.get("errors") or result.get("detection", {}).get("errors") or result.get("caption", {}).get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
