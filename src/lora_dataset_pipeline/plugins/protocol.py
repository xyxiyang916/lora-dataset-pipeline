"""Compile plugin-owned value signatures into model-facing function schemas."""
from dataclasses import dataclass
import re

PRIMITIVES = {"Image":"string", "String":"string", "Number":"number", "Boolean":"boolean",
              "Array":"array", "Object":"object"}
REF = {"type":"object", "properties":{"$ref":{"type":"string", "maxLength":64},
        "path":{"type":"array","maxItems":8,"items":{"type":["integer","string"]}}},
       "required":["$ref"], "additionalProperties":False}


def element(kind):
    return kind[6:-1] if kind.startswith("Array<") and kind.endswith(">") else None


def _schema(kind, depth=0):
    if not isinstance(kind, str) or depth > 5:
        raise ValueError("Expected a primitive type or a bounded Array<T>")
    inner = element(kind)
    if inner is not None:
        literal = {"type":"array", "items":_schema(inner, depth+1), "maxItems":256}
    elif kind in PRIMITIVES:
        literal = {"type": PRIMITIVES[kind]}
        if kind == "Image":
            literal.update(description="An image ID from this task.", pattern="^image_[a-f0-9]+_[0-9]+$")
    else:
        raise ValueError("Unsupported tool value type")
    return {"anyOf":[literal, REF]}


def _fields(fields):
    if not isinstance(fields, dict) or len(fields) > 64:
        raise ValueError("Expected a field-to-type table")
    for name, kind in fields.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name):
            raise ValueError("Invalid typed field name")
        _schema(kind)
    return fields.copy()


@dataclass(frozen=True)
class Signature:
    name: str
    description: str
    inputs: dict
    outputs: dict
    optional: tuple

    @classmethod
    def read(cls, spec):
        name, description = spec.get("name"), spec.get("description", "")
        inputs, outputs = _fields(spec.get("inputs")), _fields(spec.get("outputs"))
        optional = spec.get("optional", [])
        if (not isinstance(name, str) or not name.strip() or not isinstance(description, str) or
                "return_fields" in inputs or not outputs or not isinstance(optional, list) or
                not all(isinstance(key, str) and key in inputs for key in optional)
                or len(optional) != len(set(optional))):
            raise ValueError("Invalid typed signature or reserved return_fields argument")
        return cls(name, description, inputs, outputs, tuple(optional))

    def function(self):
        properties = {name: _schema(kind) for name, kind in self.inputs.items()}
        properties["return_fields"] = {"type":"array", "minItems":1, "uniqueItems":True,
                                       "maxItems":len(self.outputs),
                                       "items":{"type":"string", "enum":list(self.outputs)}}
        summary = ", ".join(f"{k}: {v}" for k, v in self.outputs.items())
        return {"name":self.name, "description":f"{self.description} Outputs: {summary}.",
                "parameters":{"type":"object", "properties":properties, "additionalProperties":False,
                              "required":[k for k in self.inputs if k not in self.optional]}}

    @property
    def uses_image(self):
        return any("Image" in kind for kind in self.inputs.values())
