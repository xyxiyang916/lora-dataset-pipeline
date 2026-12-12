"""Per-task typed values. References are local capabilities, never files or URLs."""
import base64
from copy import deepcopy
from io import BytesIO
import json
import math
from secrets import token_hex

from PIL import Image, ImageOps

from .context import _encode, clear_hidden_rgb
from .protocol import element

_PREFIX = {"String":"text", "Number":"number", "Boolean":"boolean", "Object":"object", "Image":"image"}
MAX_SLOTS = 256
MAX_PIXELS = 48_000_000
MAX_JSON = 32 * 1024
MAX_WIRE_IMAGE = 12_000_000
GUIDANCE = (
    'Typed tools take image IDs or literal JSON. Reuse returned refs with {"$ref":"id"} or '
    'select a list item or object field with {"$ref":"id","path":[0]}. '
    'Use return_fields to request only needed outputs. The first image is previewed. '
    'Boxes are relative to the supplied image. Convert derived coordinates before submitting.'
)


def _scalar(kind, value):
    if kind == "Number":
        ok = type(value) is int or (type(value) is float and math.isfinite(value))
    elif kind == "Boolean":
        ok = type(value) is bool
    elif kind == "String":
        ok = isinstance(value, str) and not value.startswith(("data:image/", "iVBORw0KGgo", "/9j/"))
    elif kind == "Object":
        ok = isinstance(value, dict)
    else:
        ok = kind == "Array" and isinstance(value, list)
    if not ok:
        raise ValueError(f"Expected a {kind} value")
    return value


def _check_json(value):
    text = json.dumps(value, allow_nan=False, ensure_ascii=False)
    if any(marker in text for marker in ('data:image/', '"iVBORw0KGgo', '"/9j/')):
        raise ValueError("Return encoded images only through Image fields")
    if len(text.encode()) > MAX_JSON:
        raise ValueError("Tool text and data must fit in 32 KiB")


def _wire(image, fmt):
    if fmt == "jpeg":
        return _encode(image)[0]
    thumb = image.copy()
    thumb.thumbnail((896,896), Image.Resampling.LANCZOS)
    if thumb.mode not in ("L", "1", "RGB", "RGBA") or "transparency" in thumb.info:
        thumb = thumb.convert("RGBA")
    clear_hidden_rgb(thumb)
    thumb.info.clear()
    data = BytesIO()
    thumb.save(data, "PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


def _decode(value, pixels):
    if not isinstance(value, str) or len(value) > MAX_WIRE_IMAGE:
        raise ValueError("Expected a bounded base64 PNG or JPEG")
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > min(16_000_000, pixels) or getattr(image, "n_frames", 1) != 1:
                raise ValueError
            frame = ImageOps.exif_transpose(image)
            if frame.mode not in ("1","L","RGB","RGBA") or "transparency" in frame.info:
                frame = frame.convert("RGBA")
            clear_hidden_rgb(frame)
            frame.info.clear()
            return frame
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError("Invalid or oversized tool image") from None


class DataPool:
    def __init__(self):
        self._nonce = token_hex(3)
        self._values = {}
        self._pixels = 0

    def put(self, kind, value):
        if len(self._values) >= MAX_SLOTS:
            raise ValueError("Task value budget exhausted")
        prefix = _PREFIX.get(kind, "array")
        key = f"{prefix}_{self._nonce}_{len(self._values)+1:03d}"
        if kind != "Image":
            value = deepcopy(value)
        self._values[key] = (kind, value)
        return key

    def _get(self, key):
        if not isinstance(key, str) or key not in self._values:
            raise ValueError("Unknown reference. Use an ID from this task.")
        return self._values[key]

    def references(self, **values):
        """Publish only the values made available by the current agent stage."""
        refs = {}
        for label, value in values.items():
            if isinstance(value, Image.Image):
                kind = "Image"
            elif isinstance(value, (tuple, list)):
                value, kind = list(value), "Array"
            elif isinstance(value, dict):
                kind = "Object"
            elif type(value) is bool:
                kind = "Boolean"
            elif type(value) in (int, float):
                kind = "Number"
            else:
                kind = "String"
            refs[label] = self.put(kind, value)
        return refs

    def preview(self, encoded):
        sizes = {}
        key = self._result("Image", encoded, sizes)
        return {"preview_ref":key, "image_sizes":sizes}

    def _reference(self, ref, expected):
        if set(ref) - {"$ref","path"}:
            raise ValueError("A reference accepts only $ref and path")
        kind, value = self._get(ref["$ref"])
        path = ref.get("path", [])
        if not isinstance(path, list) or len(path) > 8:
            raise ValueError("Invalid reference path")
        if kind == "Image":
            if path or expected != "Image":
                raise ValueError("An image reference can only supply an Image")
            return ref["$ref"]
        for key in path:
            if isinstance(value, list) and type(key) is int and 0 <= key < len(value):
                value = value[key]
            elif isinstance(value, dict) and isinstance(key, str) and key in value:
                value = value[key]
            else:
                raise ValueError("Reference path not found")
        return deepcopy(value)

    def resolve(self, kind, value, images, depth=0, *, literal=False):
        """Resolve an expression before checking the requested primitive type."""
        if depth > 12:
            raise ValueError("Tool input nested too deeply")
        if not literal and isinstance(value, dict) and "$ref" in value:
            value = self._reference(value, kind)
            # Data from a plugin must not introduce new expressions into this call.
            literal = True
        if kind == "Image":
            if self._get(value)[0] != "Image":
                raise ValueError("Expected an image reference")
            if len(images) >= 8:
                raise ValueError("At most eight input images per tool call")
            images.append(value)
            return value
        inner = element(kind) if kind else None
        if inner is not None or kind == "Array" or (kind is None and isinstance(value, list)):
            if not isinstance(value, list) or len(value) > 256:
                raise ValueError("Expected a list with at most 256 items")
            return [self.resolve(inner, v, images, depth+1, literal=literal) for v in value]
        if kind == "Object" or (kind is None and isinstance(value, dict)):
            _scalar("Object", value)
            return {key:self.resolve(None, val, images, depth+1, literal=literal) for key,val in value.items()}
        return _scalar(kind, value) if kind else value

    def _materialize(self, kind, value, provider):
        if kind == "Image":
            frame = self._get(value)[1]
            if getattr(provider, "native_images", False):
                return frame
            return _wire(frame, getattr(provider, "image_format", "png"))
        inner = element(kind)
        if inner:
            return [self._materialize(inner, v, provider) for v in value]
        return value

    def inputs(self, spec, arguments, provider):
        images = []
        resolved = {key:self.resolve(spec.inputs[key], value, images)
                    for key,value in arguments.items() if key != "return_fields"}
        _check_json(resolved)
        payload = {key:self._materialize(spec.inputs[key], value, provider)
                   for key,value in resolved.items()}
        return payload, images

    def _result(self, kind, value, sizes):
        if kind == "Image":
            if not isinstance(value, Image.Image):
                value = _decode(value, MAX_PIXELS - self._pixels)
            pixels = value.width * value.height
            if self._pixels + pixels > MAX_PIXELS:
                raise ValueError("Derived images exceed the task pixel budget")
            key = self.put("Image", value)
            self._pixels += pixels
            sizes[key] = value.size
            return key
        inner = element(kind)
        if inner:
            if not isinstance(value, list) or len(value) > 256:
                raise ValueError("Expected a bounded list output")
            return [self._result(inner, item, sizes) for item in value]
        return _scalar(kind, value)

    def publish(self, spec, raw, fields):
        """Publish selected fields atomically. Failed outputs cannot leave usable references."""
        if not isinstance(raw, dict):
            raise ValueError("Expected an object of named outputs")
        if "structuredContent" in raw and "structuredContent" not in spec.outputs:
            if raw.get("isError"):
                raise ValueError("Tool failed")
            raw = raw["structuredContent"]
        if not isinstance(raw, dict) or not set(fields).issubset(raw):
            raise ValueError("Missing requested tool outputs")
        data, refs, sizes = {}, {}, {}
        slots, pixels = len(self._values), self._pixels
        try:
            for key in fields:
                kind = spec.outputs[key]
                data[key] = self._result(kind, raw[key], sizes)
                refs[key] = data[key] if kind == "Image" else self.put(kind, data[key])
            result = {"data":data, "refs":refs}
            preview = None
            if sizes:
                first = next(iter(sizes))
                result.update(image_sizes=sizes, preview_ref=first)
                preview = _encode(self._get(first)[1])[0]
            _check_json(result)
            return result, preview
        except Exception:
            while len(self._values) > slots:
                self._values.popitem()
            self._pixels = pixels
            raise
