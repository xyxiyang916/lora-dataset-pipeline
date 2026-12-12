"""Minimal image-aware tool provider using the local Python transport."""
import base64
from io import BytesIO
import json
from pathlib import Path

from PIL import Image


def list_tools():
    return json.loads(Path(__file__).with_name("tools.json").read_text(encoding="utf-8"))


def call_tool(name, arguments):
    if name != "palette":
        raise ValueError("Unknown tool")
    count = arguments.get("count", 3)
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("count must be between 1 and 8")
    with Image.open(BytesIO(base64.b64decode(arguments["image"], validate=True))) as image:
        image.thumbnail((160, 160))
        size = list(image.size)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA").tobytes()
            visible = b"".join(rgba[i:i+3] for i in range(0, len(rgba), 4) if rgba[i+3])
            if not visible:
                return {"structuredContent": {"colors": [], "sample_size": size}}
            sample = Image.frombytes("RGB", (len(visible) // 3, 1), visible)
        else:
            sample = image.convert("RGB")
        small = sample.quantize(colors=count)
    palette = small.getpalette()
    colors = [{"rgb": palette[3 * index:3 * index + 3], "pixels": pixels}
              for pixels, index in sorted(small.getcolors(), reverse=True)]
    return {"structuredContent": {"colors": colors, "sample_size": size}}
