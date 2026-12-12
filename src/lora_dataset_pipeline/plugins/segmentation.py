"""Local mask proposals and reusable, constrained detection recipes."""
import base64
from copy import copy, deepcopy
import hashlib
from inspect import signature
from io import BytesIO
import json
import math
import re

from PIL import Image, ImageDraw

from ..segmentation.runtime import MASK_LIMIT, Segmenter
from ..segmentation.weights import manifest
from .transports import read_catalog


M2FP_CLASSES = "Human Face Hat Hair Gloves Sunglasses UpperClothes Dress Coat Socks Pants Torso-skin Scarf Skirt Left-arm Right-arm Left-leg Right-leg Left-shoe Right-shoe".split()
OPS = {"sam3(concept)": "sam3", "m2fp(concept)": "m2fp-r101-cihp"}
VIEWS = {"overlay()", "zoom_best()"}


def parse_script(script):
    if not isinstance(script, str) or len(script) > 128:
        raise ValueError("script must be short text")
    lines = [line.strip() for line in script.replace("\\n", "\n").splitlines() if line.strip()]
    # Generalize a simple example noun written by the model into the runtime
    # concept argument. No expressions, attribute access or file operations.
    if lines:
        first = re.fullmatch(r"""(sam3|m2fp)\(["']?[A-Za-z][A-Za-z -]{0,60}["']?\)""", lines[0])
        if first:
            lines[0] = first.group(1) + "(concept)"
    if len(lines) not in (1, 2) or lines[0] not in OPS or (len(lines) == 2 and lines[1] not in VIEWS):
        raise ValueError("script expects sam3(concept) or m2fp(concept), then optionally overlay() or zoom_best()")
    return lines


def env_fields(config):
    if (not isinstance(config, dict) or config.get("kind") != "builtin" or config.get("provider") != "segmentation"
            or set(config) - {"kind", "provider", "enabled", "version"}
            or type(config.get("enabled", True)) is not bool):
        raise ValueError("Invalid segmentation plugin settings. Keep local paths in .env")
    version = config.get("version", 1)
    if type(version) not in (int, str) or not str(version).strip():
        raise ValueError("Segmentation plugin version must be a string or integer")
    return set(), {"SEGMENTATION_PYTHON", "SEGMENTATION_MODELS_DIR"}


def _load_tools(directory):
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    tools = {}
    expected = {"segment": {"model", "concept"}, "define_tool": {"name", "script"}}
    for definition in read_catalog(directory, "tools.json"):
        try:
            fn = definition["function"]
            name = fn["name"]
            schema = fn["parameters"]
            if (name not in expected or schema["type"] != "object" or schema.get("additionalProperties") is not False
                    or set(schema["properties"]) != expected[name] or set(schema["required"]) != expected[name]
                    or any(prop.get("type") != "string" for prop in schema["properties"].values())):
                raise ValueError("Invalid segmentation tool definition")
            Draft202012Validator.check_schema(schema)
        except (AttributeError, KeyError, TypeError, SchemaError):
            raise ValueError("Invalid segmentation function or schema in tools.json") from None
        tools[name] = definition
    if "segment" not in tools:
        raise ValueError("Missing segment in segmentation tools.json")
    return tools


def _bounds(box, size, target):
    width, height = size
    left, top, right, bottom = box
    if (not all(type(n) is int for n in box) or not 0 <= left < right <= width
            or not 0 <= top < bottom <= height):
        raise ValueError("Segmenter returned invalid bounds")
    w, h = target
    return [left*w//width, top*h//height, math.ceil(right*w/width), math.ceil(bottom*h/height)]


def _jpeg_size(data):
    if not isinstance(data, str) or not data or len(data) > 12_000_000:
        raise ValueError("Expected a host-provided JPEG")
    with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=["JPEG"]) as image:
        return image.size


class SegmentationProvider:
    """Share a lazily started worker while keeping per-image identifiers local."""

    env_fields = staticmethod(env_fields)

    def __init__(self, directory, root, config, *, profile=None, bench=None):
        env_fields(config)
        self.visual = None
        self._version = config.get("version", 1)
        self.tools = _load_tools(directory)
        self._specs = manifest()
        settings = getattr(profile, "config", {})
        self.bench = bench if bench is not None else Segmenter(root, settings)
        self._enabled = config.get("enabled", True) and settings.get("segmentation", {}).get("enabled", True)
        self._models = set(self._specs)
        # Respect model subsets selected in legacy agent/detect/tools.json.
        legacy = getattr(profile, "tools", {})
        if "segment" in legacy and "define_tool" not in legacy:
            self.tools.pop("define_tool", None)
        for tool in (self.tools["segment"], legacy.get("segment")):
            if tool:
                schema = tool["function"]["parameters"]["properties"]["model"]
                if "enum" in schema:
                    models = schema["enum"]
                    if not isinstance(models, list) or not all(isinstance(name, str) for name in models):
                        raise ValueError("Expected a list of segmentation model names")
                    self._models.intersection_update(models)

    @property
    def available(self):
        if not self._enabled or not self._models:
            return ()
        return tuple(name for name in self.bench.available if name in self._models)

    @property
    def checkpoint_revisions(self):
        return [(name, self._specs[name]["revision"]) for name in self.available]

    @property
    def revision(self):
        # Workspace.fingerprint tracks manual recipe edits. Learned recipes must
        # not cause the next batch to invalidate the task that created them.
        identity = ["segmentation-1", self._version, self.checkpoint_revisions, self.tools]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def close(self):
        if self.visual is None:
            self.bench.close()

    def for_task(self, visual):
        task = copy(self)
        task.visual = visual
        task.cached = {}
        return task

    @staticmethod
    def uses_image(name):
        return name != "define_tool"

    def _recipes(self):
        available = self.available
        return {name: script for name, script in self.visual.workspace.scripts_by_name.items()
                if OPS[parse_script(script)[0]] in available}

    def list_tools(self):
        available = self.available
        if not available:
            return []
        segment = deepcopy(self.tools["segment"])
        schema = segment["function"]["parameters"]
        schema["properties"]["model"]["enum"] = list(available)
        if self.visual is None:
            schema["properties"]["image"] = {"type": "string"}
            schema["required"].append("image")
            return [segment]
        tools = [segment]
        if "define_tool" in self.tools:
            tools.append(deepcopy(self.tools["define_tool"]))
        for name, script in self._recipes().items():
            tools.append({"type": "function", "function": {
                "name": name, "description": "Reusable visual workflow: " + script,
                "parameters": {"type": "object", "properties": {"concept": {"type": "string"}},
                               "required": ["concept"], "additionalProperties": False}}})
        return tools

    def call_tool(self, name, arguments):
        if name == "segment":
            return {"structuredContent": self._segment(**arguments)}
        if self.visual is None or not self.available:
            raise ValueError("Unknown segmentation tool")
        if name == "define_tool" and name in self.tools:
            return {"structuredContent": self._define(**arguments)}
        script = self._recipes().get(name)
        if script is None:
            raise ValueError("Unknown segmentation recipe")
        steps = parse_script(script)
        result = self._segment(OPS[steps[0]], arguments["concept"])
        data = {**result, "script": script}
        answer = {"structuredContent": data}
        if len(steps) == 2 and data["candidates"]:
            preview = self._preview(steps[1], data)
            answer["content"] = [{"type": "image", "mimeType": "image/jpeg", "data": preview}]
        return answer

    def _define(self, name, script):
        if not isinstance(name, str) or not re.fullmatch(r"recipe_[a-z][a-z0-9_]{0,35}", name):
            raise ValueError("use recipe_ followed by a short lowercase tool name")
        steps = parse_script(script)
        if OPS[steps[0]] not in self.available:
            raise ValueError("recipe requires an unavailable segmentation model")
        script = "\n".join(steps)
        workspace = self.visual.workspace
        known = workspace.scripts_by_name
        if name in known and known[name] != script:
            raise ValueError("tool name already has a different script")
        for registered, program in known.items():
            if program == script and registered != name:
                raise ValueError("That program already exists. Invoke " + registered)
        if name not in known:
            if len(known) >= 12:
                raise ValueError("tool catalog is full")
            workspace.save_recipe(name, script, self.visual.db)
        return {"registered": name, "script": script}

    def _concept(self, model, concept):
        if not isinstance(concept, str) or not 0 < len(concept.strip()) <= 100:
            raise ValueError("concept must contain 1–100 characters")
        concept = concept.strip()
        if model not in self.available or (model != "sam3" and concept not in M2FP_CLASSES):
            raise ValueError("unsupported segmenter or M2FP category")
        if model == "sam3" and not concept.isascii():
            raise ValueError("SAM3 needs an English noun. Translate the requested object, e.g. 苹果 -> apple.")
        return concept

    def _predict(self, model, concept, image, *, include_masks=False):
        predict = self.bench.segment
        if include_masks:
            # Support external box-only implementations of the old three-argument API.
            try:
                signature(predict).bind(model, concept, image, include_masks=True)
            except (TypeError, ValueError):
                include_masks = False
        try:
            if include_masks:
                return predict(model, concept, image, include_masks=True)
            return predict(model, concept, image)
        except (RuntimeError, OSError, ValueError, TypeError) as exc:
            # Backend diagnostics may include a local checkpoint path.
            raise RuntimeError(f"Segmentation failed ({type(exc).__name__})") from None

    def _segment(self, model, concept, image=None):
        concept = self._concept(model, concept)
        visual = self.visual
        key = (model, concept)
        if visual is None:
            size = _jpeg_size(image)
        else:
            if image is not None:
                raise ValueError("Image is managed by the host")
            if key in self.cached:
                return self.cached[key]
            image, size = visual.base, visual.size
        reply = self._predict(model, concept, image)
        result = {"model": model, "revision": reply["revision"], "concept": concept}
        candidates = {}
        items = []
        for item in reply["boxes"]:
            box = _bounds(item["bbox"], size, (1000, 1000))
            if visual is None:
                items.append({"xyxy_1000": box, "score": item["score"]})
            else:
                ident = f"b{len(visual.candidates) + len(items) + 1}"
                # Map mask edges directly to original pixels to avoid compounded rounding.
                candidates[ident] = _bounds(item["bbox"], size, visual.source_size)
                items.append({"id": ident, "box": box, "score": item["score"]})
        if visual is None:
            return {**result, "boxes": items}
        visual.candidates.update(candidates)
        self.cached[key] = {**result, "candidates": items}
        return self.cached[key]

    def _preview(self, operation, result):
        from ..detection.tools import jpeg, pixels

        visual = self.visual
        if operation == "overlay()":
            canvas = visual.image.copy()
            canvas.thumbnail(visual.size)
            draw = ImageDraw.Draw(canvas)
            for item in result["candidates"]:
                box = pixels(item["box"], canvas.size)
                draw.rectangle(box, outline="lime", width=2)
                draw.text(box[:2], item["id"], fill="black", stroke_width=1, stroke_fill="white")
            return jpeg(canvas)[0]
        best = max(result["candidates"], key=lambda item: item["score"] or 0)
        region = visual.candidates[best["id"]]
        if visual.source_size != visual.image.size:
            region = pixels(best["box"], visual.image.size)
        result["window"] = best["box"]
        return jpeg(visual.image.crop(tuple(region)), 640)[0]


def _masks(items, size):
    """Keep the same index across all outputs, even with an older box-only adapter."""
    masks = [item.get("mask") for item in items]
    if any(mask is None for mask in masks):
        return []
    if not all(isinstance(mask, str) for mask in masks) or sum(map(len, masks)) > MASK_LIMIT:
        raise ValueError("Invalid or oversized segmentation masks")
    for data in masks:
        try:
            with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"]) as mask:
                if mask.size != size or mask.mode != "L":
                    raise ValueError
                mask.verify()
        except (OSError, SyntaxError, ValueError):
            raise ValueError("Expected grayscale PNG masks matching the input image") from None
    return masks


class TypedSegmentationProvider:
    """Share the worker with detection, keeping image outputs out of its candidate cache."""

    typed = True
    image_format = "jpeg"
    _outputs = {"boxes": "Array<Array<Number>>", "scores": "Array<Number>", "masks": "Array<Image>"}

    def __init__(self, legacy_provider):
        self.provider = legacy_provider
        self.config = {"tools": ["segment"]}
        self.revision = "typed-segmentation-1:" + legacy_provider.revision

    def list_tools(self):
        models = self.provider.available
        if not models:
            return []
        description = self.provider.tools["segment"]["function"].get("description", "")
        return [{
            "name": "segment",
            "description": (f"{description} Available models: {', '.join(models)}. "
                            "Boxes use xyxy 0..1000 on the supplied image. Scores and grayscale masks "
                            "match box order or are empty if unavailable. Request masks only when needed."),
            "inputs": {"image": "Image", "model": "String", "concept": "String"},
            "outputs": self._outputs.copy(),
        }]

    def call_tool(self, name, arguments):
        return self.call_selected(name, arguments, self._outputs)

    def call_selected(self, name, arguments, return_fields):
        if name != "segment" or not isinstance(arguments, dict) or set(arguments) != {"image", "model", "concept"}:
            raise ValueError("Expected segment with image, model and concept")
        fields = set(return_fields)
        if not fields or fields - self._outputs.keys():
            raise ValueError("Select boxes, scores or masks")
        model, image = arguments["model"], arguments["image"]
        concept = self.provider._concept(model, arguments["concept"])
        try:
            size = _jpeg_size(image)
        except (OSError, ValueError):
            raise ValueError("Expected a base64 JPEG") from None
        if max(size) > 896:
            raise ValueError("Segmentation JPEG edge limit is 896 pixels")
        reply = self.provider._predict(model, concept, image, include_masks="masks" in fields)
        items = reply["boxes"]
        result = {}
        if "boxes" in fields:
            result["boxes"] = [_bounds(item["bbox"], size, (1000, 1000)) for item in items]
        if "scores" in fields:
            scores = [item.get("score") for item in items]
            if any(value is not None and (type(value) not in (int, float) or not math.isfinite(value))
                   for value in scores):
                raise ValueError("Expected finite segmentation scores")
            result["scores"] = [] if None in scores else scores
        if "masks" in fields:
            result["masks"] = _masks(items, size)
        return result
