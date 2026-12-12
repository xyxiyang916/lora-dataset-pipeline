"""Explicit, host-managed tool arguments. Never pass a path, credential or raw conversation."""
from copy import deepcopy
from dataclasses import dataclass
from PIL import Image

from ..detection.tools import jpeg, pixels

IMAGES = {"current", "source", "crop", "selected"}
METADATA = {"target", "target_description", "source_description", "annotations", "bbox",
            "source_size", "crop_size", "view"}
AFTER_DESCRIPTION = {"crop", "crop_size", "source_description", "annotations", "bbox"}


def tool_bindings(config, tools):
    """Map tool name -> hidden parameter -> permitted context field."""
    bindings = deepcopy(config.get("context_arguments", {}))
    images = config.get("image_arguments", {})
    if not isinstance(bindings, dict) or not isinstance(images, dict):
        raise ValueError("context_arguments and image_arguments must be tables")
    if (bindings.keys() | images.keys()) - set(tools):
        raise ValueError("Map context only to enabled tools")
    for fields in bindings.values():
        if not isinstance(fields, dict) or any(not isinstance(v, str) or v not in IMAGES | METADATA
                                               for v in fields.values()):
            raise ValueError("Invalid tool context fields")
    for name, param in images.items():
        fields = bindings.setdefault(name, {})
        if not isinstance(param, str) or param in fields:
            raise ValueError("image_arguments must map tools to distinct image parameters")
        fields[param] = "current"
    return bindings


def public_schema(fn, fields):
    """Hide injected parameters. The model can optionally choose a view and a window."""
    schema = fn["parameters"]
    props = schema.setdefault("properties", {})
    if schema.get("type") != "object" or not isinstance(props, dict):
        raise ValueError("Tools require an object schema")
    for name, field in fields.items():
        prop = props.pop(name, None)
        if not isinstance(prop, dict) or (field in IMAGES and prop.get("type") != "string"):
            raise ValueError(f"Invalid context argument {name}")
    if fields:
        schema["required"] = [key for key in schema.get("required", []) if key not in fields]
    if "selected" in fields.values():
        if {"view", "box"} & (props.keys() | fields.keys()):
            raise ValueError("selected context reserves the parameters view and box")
        props["view"] = {"type": "string", "enum": ["source", "crop"]}
        props["box"] = {"type": "array", "minItems": 4, "maxItems": 4,
                        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "description": "Optional xyxy window in 0..1000 relative to the selected view."}
    if fields:
        supplied = ", ".join(sorted(set(fields.values())))
        fn["description"] = fn.get("description", "") + f" Host-provided context: {supplied}."


def clear_hidden_rgb(frame):
    """Remove invisible RGB data from a caller-owned copy before reuse or export."""
    if frame.mode == "RGBA":
        hidden = frame.getchannel("A").point(lambda a: 0 if a else 255)
        frame.paste((0, 0, 0, 0), mask=hidden)


def _encode(frame):
    if "transparency" in frame.info:
        frame = frame.convert("RGBA")
    if frame.mode != "RGB":
        rgba = frame.convert("RGBA")
        frame = Image.new("RGB", rgba.size, "white")
        frame.paste(rgba, mask=rgba.getchannel("A"))
    return jpeg(frame)


@dataclass
class ToolContext:
    frame: Image.Image
    view: str
    original_size: tuple | None
    source: tuple | None
    metadata: dict

    def inject(self, fields, arguments):
        payload = dict(arguments)
        if fields.keys() & payload.keys():
            raise ValueError("Context arguments are managed by the host")
        if self.view == "source" and AFTER_DESCRIPTION.intersection(fields.values()):
            raise ValueError("Describe the full source before using this tool")
        selected, box = self.view, None
        if "selected" in fields.values():
            selected, box = payload.pop("view", self.view), payload.pop("box", None)
        else:
            fixed = IMAGES.intersection(fields.values())
            if fixed == {"source"} or fixed == {"crop"}:
                selected = next(iter(fixed))
        images = {}
        for key, field in fields.items():
            if field == "view":
                payload[key] = selected
            elif field in METADATA:
                if self.metadata.get(field) is None:
                    raise ValueError(f"Unavailable context: {field}")
                payload[key] = self.metadata[field]
            else:
                view = {"current": self.view, "selected": selected}.get(field, field)
                frame, original = self.frame, self.original_size
                if view != self.view:
                    if view != "source" or self.source is None:
                        raise ValueError("Only the source image is available")
                    frame, original = self.source
                info = {"view": view, "original_size": original or frame.size}
                if field == "selected" and box is not None:
                    info["window_px"] = pixels(box, info["original_size"])
                    frame = frame.crop(pixels(box, frame.size))
                payload[key], info["size"] = _encode(frame)
                images[key] = info
        if len(images) == 1:
            return payload, {"input_image": next(iter(images.values()))}
        return payload, {"input_images": images} if images else {}
