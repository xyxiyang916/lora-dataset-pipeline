# Development

Use Python 3.11+ on Linux. Keep the working dataset outside the checkout. Tests build fixtures in temporary directories and use simulated chat calls. The MCP extra enables an additional stdio integration test.

```bash
python -m pip install -e '.[mcp]' build
python -m unittest discover -s tests -v
python -m build
python scripts/github_zip.py dist
python scripts/check_dist.py dist
```

The CLI orchestrates `pipeline.py` (quality and file routing), `detection/` (vision tools), `focus.py`, `cropping.py` and `caption/`. SQLite state lives in `records.py`. Introduce schema changes with backward-compatible migrations, and update the relevant cache version when changing an algorithm. Keep heavy backends optional. Include a test for reruns, restore and conflict behavior when changing file ownership.

Use the [public cases](benchmarks/README.md) for experiments. Keep expected boxes fixed during an experiment and disclose tuning on these cases. Share only sanitized outputs derived from redistributable data. Changes to existing workspace templates must preserve user overrides.


The root and package copies of `.env.example` must be identical and all active values blank. Build from a clean checkout with `.env` excluded. The archive checks run before a GitHub ZIP is created. To reuse deployment settings in Python, wrap your entry point in `with deployment(path):` using `lora_dataset_pipeline.deployment.deployment`. Omit the path for CLI-style discovery. Configuration is scoped to that block and is never exported to the process.
