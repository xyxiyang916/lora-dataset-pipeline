"""Local JSON-lines service. Each process loads each requested model at most once."""
import base64
from contextlib import redirect_stdout
from inspect import signature
import io
import json
from pathlib import Path
import sys

from .runtime import MASK_LIMIT


def predictor_factory(name):
    """Import only the requested backend, so each optional package can fail independently."""
    if name == "sam3":
        from .adapters import sam3
        return sam3
    if name == "m2fp-r101-cihp":
        try:
            from lora_dataset_m2fp.predictor import load
        except ModuleNotFoundError as exc:
            if exc.name not in {"lora_dataset_m2fp", "lora_dataset_m2fp.predictor"}:
                raise
            raise ImportError("Install ./adapters/m2fp in the segmentation environment to use M2FP") from exc
        return load
    raise ValueError(f"unknown segmentation backend: {name}")


def _predict(predict, image, concept, include_masks):
    # Earlier adapters only accept (image, concept). Preserve their proposals.
    if not include_masks or "encode_mask" not in signature(predict).parameters:
        return predict(image, concept)
    from PIL import Image

    remaining = MASK_LIMIT

    def encode_mask(pixels):
        nonlocal remaining
        if pixels.shape != image.size[::-1]:
            raise ValueError("Mask dimensions must match the segmentation input")
        buffer = io.BytesIO()
        Image.fromarray(pixels != 0).convert("L").save(buffer, format="PNG", compress_level=1)
        encoded = base64.b64encode(buffer.getbuffer()).decode("ascii")
        remaining -= len(encoded)
        if remaining < 0:
            raise ValueError("Segmentation masks exceed the response limit")
        return encoded

    return predict(image, concept, encode_mask=encode_mask)


def main():
    folder = Path(sys.argv[1])
    specs = json.loads(Path(__file__).with_name("models.lock.json").read_text())
    loaded = {}
    available = {}
    errors = {}
    with redirect_stdout(sys.stderr):
        for name in sys.argv[2:]:
            try:
                available[name] = predictor_factory(name)
                import torch
                from PIL import Image
                torch.set_num_threads(4)
            except Exception as exc:
                available.pop(name, None)
                errors[name] = f"{type(exc).__name__}: {exc}"
    print(json.dumps({"available":list(available),"errors":errors}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            name, concept = req["model"], req["concept"]
            if name not in available or not isinstance(concept,str) or not 0 < len(concept) <= 100:
                raise ValueError("invalid segmentation request")
            with redirect_stdout(sys.stderr), torch.inference_mode():
                if name not in loaded:
                    loaded[name] = available[name](folder / name)
                with Image.open(io.BytesIO(base64.b64decode(req["jpeg"],validate=True))) as image:
                    boxes = _predict(loaded[name], image.convert("RGB"), concept, req.get("include_masks") is True)
            result = {"boxes":boxes,"model":name,"revision":specs[name]["revision"]}
        except Exception as exc:
            result = {"error":f"{type(exc).__name__}: {str(exc)[:300]}"}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
