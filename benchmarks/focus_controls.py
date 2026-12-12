"""Paired focus stress test. Vary only the pixels inside a fixed reference rectangle."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageFilter

from lora_dataset_pipeline.assessment import Thresholds
from lora_dataset_pipeline.focus import FocusMap, judge
from lora_dataset_pipeline.images import ImageView
from verify import CASES, fetch


def controls(assets):
    suite = json.loads(CASES.read_text())
    fetch(assets, suite["assets"])
    _, rules = Thresholds.read_config()
    rows = []
    for name, spec in suite["scenes"].items():
        if "transform" in spec:
            continue
        with Image.open(assets / spec["asset"]) as source:
            frame = source.convert("RGB")
        for target, boxes in spec["boxes"].items():
            for box in boxes:
                for radius in (0, 2, 6):
                    test = frame.copy()
                    if radius:
                        test.paste(frame.crop(box).filter(ImageFilter.GaussianBlur(radius)), box)
                    analysis = FocusMap(ImageView(test, "RGB", test.size, test.size))
                    decision = judge(box, analysis.measure(box), analysis.p95, rules)
                    rows.append(dict(scene=name, target=target, radius=radius, **decision))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(controls(args.assets), indent=2))
