"""Offer installed local segmenters to either agent as a standard MCP stdio server."""
import argparse
import base64
from io import BytesIO
import math
from pathlib import Path
from threading import Lock
from typing import Any

from ..images import read_view
from ..detection.tools import jpeg
from .runtime import Segmenter


def main():
    from mcp.server.fastmcp import FastMCP

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="dataset root")
    parser.add_argument("--python", help="interpreter for the local segmentation worker")
    parser.add_argument("--models-dir", help="checkpoint directory")
    args = parser.parse_args()
    config = {key: value for key, value in {"python": args.python, "models_dir": args.models_dir}.items() if value}
    segmenter = Segmenter(args.root.resolve(), {"segmentation": config})
    lock = Lock()
    server = FastMCP("lora-segmentation")

    @server.tool()
    def segment(image: str, model: str, concept: str) -> dict[str, Any]:
        """Get instance boxes in normalized xyxy (0..1000) for this image.
        Use sam3 with an English noun or m2fp-r101-cihp with a parsing class such as Face or Human.
        """
        if not isinstance(concept, str) or not 0 < len(concept.strip()) <= 100 or len(image) > 12_000_000:
            raise ValueError("invalid concept or image size")
        view = read_view(BytesIO(base64.b64decode(image, validate=True)))
        width, height = view.stored_size
        if view.frame.size != view.source_size or view.source_size != view.stored_size:
            image, (width, height) = jpeg(view.frame.convert("RGB"))
        with lock:
            if model not in segmenter.available:
                raise ValueError(f"available models: {', '.join(segmenter.available)}")
            reply = segmenter.segment(model, concept.strip(), image)
        boxes = []
        for item in reply["boxes"]:
            left, top, right, bottom = item["bbox"]
            bounds = [left * 1000 // width, top * 1000 // height,
                      math.ceil(right * 1000 / width), math.ceil(bottom * 1000 / height)]
            boxes.append({"xyxy_1000": bounds, "score": item["score"]})
        return {"model": model, "revision": reply["revision"], "concept": concept, "boxes": boxes}

    try:
        server.run(transport="stdio")
    finally:
        segmenter.close()


if __name__ == "__main__":
    main()
