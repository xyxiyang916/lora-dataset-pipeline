"""Discover optional local checkpoints and run predictors in an isolated interpreter."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys

from .weights import manifest, problems
from ..deployment import path_setting


MASK_LIMIT = 12_000_000  # Total base64 characters per worker reply.


class Segmenter:
    def __init__(self, root, config):
        config = config.get("segmentation", {})
        if not isinstance(config, dict):
            raise ValueError("agent.toml: segmentation 需要是表")
        self.enabled = config.get("enabled", True)
        if type(self.enabled) is not bool:
            raise ValueError("agent.toml: segmentation.enabled 需要是布尔值")
        for field in ("models_dir", "python"):
            if field in config and not (isinstance(config[field], str) and config[field].strip()):
                raise ValueError(f"agent.toml: segmentation.{field} 需要是路径")
        self.folder = root / Path(path_setting("SEGMENTATION_MODELS_DIR") or path_setting("LORA_SEGMENTATION_MODELS")
                                  or config.get("models_dir", "models/segmentation")).expanduser()
        self.python = (path_setting("SEGMENTATION_PYTHON") or path_setting("LORA_SEGMENTATION_PYTHON")
                       or config.get("python", sys.executable))
        self.process = None
        self._available = None

    def close(self):
        p, self.process = self.process, None
        self._available = None
        if p is not None:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()

    def read_reply(self):
        if not select.select([self.process.stdout], [], [], 180)[0]:
            raise RuntimeError("segmentation worker timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("segmentation worker exited")
        return json.loads(line)

    @property
    def available(self):
        if self._available is not None:
            return self._available
        candidates = []
        errors = {}
        for name, spec in manifest().items():
            folder = self.folder / name
            if self.enabled and folder.is_dir():
                missing = problems(folder, spec)
                if missing:
                    errors[name] = ", ".join(missing)
                else:
                    candidates.append(name)
        available = ()
        if candidates:
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
            try:
                self.process = subprocess.Popen(
                    [self.python, "-I", "-u", "-m", "lora_dataset_pipeline.segmentation.worker",
                     str(self.folder), *candidates], env=env, text=True,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                result = self.read_reply()
                available = tuple(result["available"])
                errors.update(result["errors"])
                if not available:
                    self.close()
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self.close()
                errors["worker"] = str(exc)
        for name, error in errors.items():
            print(f"分割工具不可用 {name}: {error}", file=sys.stderr)
        self._available = available
        return available

    def segment(self, model, concept, data, *, include_masks=False):
        if model not in self.available:
            raise ValueError(f"unavailable segmentation model: {model}")
        request = {"model": model, "concept": concept, "jpeg": data}
        if include_masks:
            request["include_masks"] = True
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            result = self.read_reply()
        except (OSError, ValueError, RuntimeError):
            self.close()
            raise
        if "error" in result:
            raise RuntimeError(result["error"])
        return result
