"""Run the installed pipeline on a fixed, hash-checked public corpus. Never scan user files."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time
from urllib.request import Request, urlopen

from PIL import Image, ImageFilter, __version__ as pillow
import yaml

from lora_dataset_pipeline.caption.agent import CaptionWorkspace
from lora_dataset_pipeline.caption.dataset import caption_crops
from lora_dataset_pipeline.detection.agent import Basalt
from lora_dataset_pipeline.detection.dataset import detect_targets
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.pipeline import initialize, run
from lora_dataset_pipeline.deployment import deployment
from lora_dataset_pipeline.segmentation.runtime import Segmenter

CASES = Path(__file__).with_name("cases.json")
SKIMAGE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/"
APPLE = "https://upload.wikimedia.org/wikipedia/commons/1/15/Red_Apple.jpg"


def fetch(folder, assets):
    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in assets.items():
        path = folder / name
        if not path.exists():
            url = APPLE if name == "apple.jpg" else SKIMAGE + name
            request = Request(url, headers={"User-Agent": "LoRA-Dataset-Pipeline/0.1 public-evaluation (Python urllib)"})
            with urlopen(request, timeout=60) as stream:
                data = stream.read(8_000_000)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected public asset checksum for {name}")
            with path.open("xb") as stream:
                stream.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Asset checksum mismatch: {name}")


def prepare(folder, assets, spec):
    initialize(folder)
    src = assets / spec["asset"]
    dest = folder / "input" / "photos"
    dest.mkdir()
    transform = spec.get("transform")
    if not transform:
        shutil.copyfile(src, dest / src.name)
        return
    with Image.open(src) as im:
        if transform == "blur":
            canvas = im.filter(ImageFilter.GaussianBlur(10))
        else:
            if transform == "pair":
                im = im.resize((384, 348), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (im.width * 2, im.height))
            canvas.paste(im)
            canvas.paste(im.filter(ImageFilter.GaussianBlur(6)) if transform == "mixed" else im, (im.width, 0))
        canvas.save(dest / "test.png")


class Meter:
    def __init__(self, config):
        self.client = Basalt(config)
        self.calls = []

    def __call__(self, messages, tools, final):
        start = time.perf_counter()
        try:
            return self.client(messages, tools, final)
        finally:
            usage = self.client.last_usage
            self.calls.append({"seconds": round(time.perf_counter() - start, 3),
                               "input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens")})


def execute(folder):
    det = Workspace(folder)
    cap = CaptionWorkspace(folder)
    tracker = [Meter(det.config), Meter(cap.config)]
    start = time.perf_counter()
    quality = run(folder)
    # Always isolate the chat baseline from the operator's optional checkpoints.
    disabled = Segmenter(folder, {"segmentation": {"enabled": False}})
    detect = detect_targets(folder, chat=tracker[0], bench=disabled)
    caption = caption_crops(folder, chat=tracker[1])
    return {"seconds": round(time.perf_counter()-start, 3), "quality": quality,
            "errors": quality["errors"] + detect["errors"] + caption["errors"],
            "detections_reused": sum(x["reused"] for x in detect["targets"].values()),
            "captions": caption, "detect_calls": tracker[0].calls, "caption_calls": tracker[1].calls,
            "models": [det.config["model"], cap.config["model"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="New output directory, must not exist")
    parser.add_argument("--assets", type=Path, help="Optional cache for the five pinned public photos")
    parser.add_argument("--zh", action="store_true", help="Use the descriptive Chinese folder names instead of short IDs")
    parser.add_argument("--baseline", action="store_true", help="Use the archived pre-release system prompts")
    parser.add_argument("--prepare-only", action="store_true", help="Download and prepare inputs without a model")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    with deployment(args.env_file):
        verify(args)


def verify(args):
    args.work.mkdir(parents=True, exist_ok=False)
    suite = json.loads(CASES.read_text())
    names = json.loads(CASES.with_name("names.zh.json").read_text()) if args.zh else {}
    assets = args.assets or (args.work / "assets")
    fetch(assets, suite["assets"])
    info = {"python": platform.python_version(), "pillow": pillow,
            "cases_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(), "scenes": {}}
    for name, spec in suite["scenes"].items():
        folder = args.work / name
        prepare(folder, assets, spec)
        targets = [{"name": names.get(t, t), "description": suite["targets"][t]} for t in spec["boxes"]]
        (folder / "targets.yaml").write_text(yaml.safe_dump({"targets": targets}, allow_unicode=True))
        if args.prepare_only:
            continue
        if args.baseline:
            for node in ("detect", "caption"):
                (Workspace if node == "detect" else CaptionWorkspace)(folder)
                shutil.copyfile(CASES.parent / "baseline" / (node + ".md"), folder / "agent" / node / "system.md")
        cold = execute(folder)
        warm = execute(folder)
        info["scenes"][name] = {"cold": cold, "warm": warm}
        print(name, cold["seconds"], "seconds,", len(cold["detect_calls"]), "detection requests,",
              cold["captions"]["written"], "captions,", cold["errors"], "errors", flush=True)
        (args.work / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    if any(result[phase]["errors"] for result in info["scenes"].values() for phase in ("cold", "warm")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
