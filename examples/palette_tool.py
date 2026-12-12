"""Example local function plugin. Its argument and result also fit an MCP tool."""
import base64
from io import BytesIO

from PIL import Image

TOOLS = [{
    "type": "function",
    "function": {
        "name": "palette",
        "description": "Measure the most common RGB colors when color accuracy matters.",
        "parameters": {
            "type": "object",
            "properties": {"image": {"type": "string"}, "count": {"type": "integer", "minimum": 1, "maximum": 8}},
            "required": ["image"], "additionalProperties": False,
        },
    },
}]


def call(name, arguments):
    if name != "palette":
        raise ValueError("unknown tool")
    with Image.open(BytesIO(base64.b64decode(arguments["image"]))) as frame:
        frame.thumbnail((160, 160))
        quantized = frame.convert("RGB").quantize(colors=arguments.get("count", 3))
        palette = quantized.getpalette()
        colors = sorted(quantized.getcolors(), reverse=True)
        return {"structuredContent": {"colors": [
            {"rgb": palette[3 * index:3 * index + 3], "pixels": count} for count, index in colors
        ]}}
