"""ModelScope CIHP CPU inference with half-open, input-pixel bounding boxes."""
import json

import numpy as np
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from .net import M2FP


def box_from_mask(mask, score, *, encode_mask=None):
    pixels = mask.cpu().numpy()
    ys, xs = np.nonzero(pixels)
    if not xs.size:
        return None
    item = {"bbox": [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
            "score": float(score)}
    if encode_mask is not None:
        item["mask"] = encode_mask(pixels)
    return item


def load(folder):
    config = json.loads((folder / "configuration.json").read_text())["model"]
    model = M2FP(folder, **config).eval()

    def predict(image, concept, *, encode_mask=None):
        w, h = image.size
        scale = min(640 / min(w,h), 1333 / max(w,h))
        resized = image.resize((max(1,round(w*scale)), max(1,round(h*scale))), Image.Resampling.BILINEAR)
        output = model({"batched_inputs": [{"image":pil_to_tensor(resized).float(), "width":w, "height":h}]})
        parsing = model.postprocess(output)["eval_result"][0]["parsing"]
        boxes = []
        for group in ("human_outputs", "part_outputs"):
            for item in sorted(parsing[group], key=lambda part: part["score"]):
                if config["classes"][item["category_id"]] == concept:
                    box = box_from_mask(item["mask"] > 0, item["score"], encode_mask=encode_mask)
                    if box:
                        boxes.append(box)
        return boxes
    return predict
