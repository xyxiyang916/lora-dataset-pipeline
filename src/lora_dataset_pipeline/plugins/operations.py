"""Small, deterministic PIL operations on the current task's in-memory images."""
from copy import deepcopy

from PIL import Image, ImageChops, ImageDraw, ImageOps

from ..detection.tools import pixels
from .context import clear_hidden_rgb
from .transports import read_catalog


def _has_alpha(image):
    return "A" in image.getbands() or "transparency" in image.info


def _gray(image):
    return image if image.mode == "L" else image.convert("L")


def _inspect(image):
    return {"image": image.copy(), "width": image.width, "height": image.height}


def _crop(image, box):
    return {"image": image.crop(pixels(box, image.size))}


def _resize(image, width, height):
    if (any(type(n) is not int or not 1 <= n <= 4096 for n in (width, height))
            or width * height > 16_000_000):
        raise ValueError("Use 1..4096 pixels per side and at most 16 million pixels")
    method = Image.Resampling.NEAREST if image.mode in {"1", "L", "P"} else Image.Resampling.LANCZOS
    return {"image": image.resize((width, height), method)}


def _overlay(image, layer, opacity=0.5):
    if image.size != layer.size:
        raise ValueError("Resize the layer to the image dimensions before overlay")
    if type(opacity) not in (int, float) or not 0 <= opacity <= 1:
        raise ValueError("opacity must be a number in 0..1")
    # On opaque RGB frames, avoid materializing two full-size RGBA conversions.
    if image.mode == "RGB" and not _has_alpha(image):
        if "transparency" in layer.info:
            layer = layer.convert("RGBA")
        if _has_alpha(layer):
            alpha = layer.getchannel("A")
            if opacity != 1:
                alpha = alpha.point(lambda a: round(a * opacity))
        else:
            alpha = None if opacity == 1 else Image.new("L", image.size, round(255 * opacity))
        result = image.copy()
        result.paste(layer, mask=alpha)
        return {"image": result}
    base = image if image.mode == "RGBA" else image.convert("RGBA")
    top = layer if layer.mode == "RGBA" and opacity == 1 else layer.convert("RGBA")
    if opacity != 1:
        top.putalpha(top.getchannel("A").point(lambda a: round(a * opacity)))
    return {"image": Image.alpha_composite(base, top)}


def _apply_mask(image, mask):
    if image.size != mask.size:
        raise ValueError("Resize the mask to the image dimensions before applying it")
    cutout = image.convert("RGBA")
    alpha = _gray(mask)
    if _has_alpha(image):
        alpha = ImageChops.multiply(cutout.getchannel("A"), alpha)
    cutout.putalpha(alpha)
    return {"image": cutout}


def _mask_result(mask):
    width, height = mask.size
    bounds = mask.getbbox()
    box = []
    if bounds:
        left, top, right, bottom = bounds
        # Round outwards to keep every nonzero pixel inside a subsequent crop.
        box = [left * 1000 // width, top * 1000 // height,
               (right * 1000 + width - 1) // width, (bottom * 1000 + height - 1) // height]
    count = width * height
    return {"mask": mask, "box": box, "coverage": (count - mask.histogram()[0]) / count}


def _threshold_mask(image, threshold=128):
    if type(threshold) is not int or not 0 <= threshold <= 255:
        raise ValueError("threshold must be an integer in 0..255")
    return _mask_result(_gray(image).point(lambda value: 255 if value >= threshold else 0))


def _invert_mask(mask):
    return _mask_result(ImageOps.invert(_gray(mask)))


def _draw_boxes(image, boxes):
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= 100:
        raise ValueError("Expected a list of 1..100 boxes")
    canvas = image.convert("RGBA" if _has_alpha(image) else "RGB")
    draw = ImageDraw.Draw(canvas)
    for box in boxes:
        left, top, right, bottom = pixels(box, image.size)
        draw.rectangle((left, top, right - 1, bottom - 1), outline="red", width=max(1, min(image.size) // 300))
    return {"image": canvas}


_OPERATIONS = {
    "inspect": _inspect,
    "crop": _crop, "resize": _resize, "overlay": _overlay, "apply_mask": _apply_mask,
    "threshold_mask": _threshold_mask, "invert_mask": _invert_mask, "draw_boxes": _draw_boxes,
}


class ImageOpsProvider:
    native_images = True

    @staticmethod
    def env_fields(config):
        if (not isinstance(config, dict) or config.get("kind") != "builtin" or config.get("provider") != "image-ops"
                or set(config) - {"kind", "provider", "version", "enabled", "tools"}
                or type(config.get("enabled", True)) is not bool):
            raise ValueError("Invalid image-ops plugin settings")
        version = config.get("version", 1)
        if type(version) not in (str, int) or not str(version).strip():
            raise ValueError("Expected an image-ops version string or integer")
        names = config.get("tools", list(_OPERATIONS))
        if (not isinstance(names, list) or not names or not all(isinstance(n, str) and n in _OPERATIONS for n in names)
                or len(names) != len(set(names))):
            raise ValueError("Expected a list of distinct image-ops tool names")
        return set(), set()

    def __init__(self, directory, config):
        self.env_fields(config)
        names = list(config.get("tools", _OPERATIONS)) if config.get("enabled", True) else []
        self.config = {**config, "tools": names}
        self.revision = str(config.get("version", 1))
        definitions = {tool.get("name"): tool for tool in read_catalog(directory, "tools.json")}
        if not set(names) <= definitions.keys():
            raise ValueError("Missing image-ops definitions in tools.json")
        self._tools = {name: definitions[name] for name in names}

    def list_tools(self):
        return deepcopy(list(self._tools.values()))

    def call_selected(self, name, arguments, fields):
        if name == "inspect" and name in self._tools and "image" not in fields:
            width, height = arguments["image"].size
            return {"width": width, "height": height}
        return self.call_tool(name, arguments)

    def call_tool(self, name, arguments):
        if name not in self._tools or not isinstance(arguments, dict):
            raise ValueError("Unknown image operation or invalid arguments")
        for key in ("image", "mask", "layer"):
            if key in arguments:
                frame = arguments[key]
                if not isinstance(frame, Image.Image) or min(frame.size) < 1:
                    raise ValueError(f"{key} must be an in-memory image")
        try:
            result = _OPERATIONS[name](**arguments)
        except TypeError:
            raise ValueError("Invalid image operation arguments") from None
        # PIL can propagate source comments and EXIF to derived images.
        for key, value in result.items():
            if isinstance(value, Image.Image):
                if key == "image" and "transparency" in value.info:
                    # Materialize indexed transparency before discarding metadata.
                    result[key] = value = value.convert("RGBA")
                clear_hidden_rgb(value)
                value.info.clear()
        return result
