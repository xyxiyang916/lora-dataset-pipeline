"""SAM3 CPU predictor. Imported only by the isolated worker."""
import numpy as np
from transformers import Sam3Model, Sam3Processor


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


def sam3(folder):
    model = Sam3Model.from_pretrained(folder, local_files_only=True).eval()
    processor = Sam3Processor.from_pretrained(folder, local_files_only=True)

    def predict(image, concept, *, encode_mask=None):
        inputs = processor(images=image, text=concept, return_tensors="pt")
        result = processor.post_process_instance_segmentation(model(**inputs), target_sizes=[image.size[::-1]])[0]
        return [box for mask, score in zip(result["masks"], result["scores"], strict=True)
                if (box := box_from_mask(mask, score, encode_mask=encode_mask))]
    return predict
