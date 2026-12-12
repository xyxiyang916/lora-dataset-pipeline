"""Exercise optional local workers directly on two public images, without any chat calls."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from PIL import Image

from lora_dataset_pipeline.detection.tools import jpeg
from lora_dataset_pipeline.deployment import deployment
from lora_dataset_pipeline.pipeline import default_root
from lora_dataset_pipeline.segmentation.runtime import Segmenter
from lora_dataset_pipeline.segmentation.weights import manifest, problems
from verify import CASES, fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="Directory containing models/segmentation")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    with deployment(args.env_file):
        args.root = args.root or default_root()
        run(args)


def run(args):
    suite = json.loads(CASES.read_text())
    fetch(args.assets, suite["assets"])
    results = []
    for model, scene, concept in (("m2fp-r101-cihp", "astronaut", "Face"), ("sam3", "coffee", "coffee cup")):
        with closing(Segmenter(args.root.resolve(), {})) as worker:
            if model not in worker.available:
                results.append({"model": model, "status": "unavailable"})
                continue
            if problems(worker.folder / model, manifest()[model], checksum=True):
                raise ValueError(f"Checkpoint verification failed for {model}")
            with Image.open(args.assets / suite["scenes"][scene]["asset"]) as frame:
                payload, _ = jpeg(frame)
            start = time.perf_counter()
            result = worker.segment(model, concept, payload)
            results.append(dict(scene=scene, concept=concept, seconds=round(time.perf_counter()-start, 3),
                                status="hit" if result["boxes"] else "empty", **result))
    print(json.dumps(results, indent=2))
    if any(r["status"] != "hit" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
