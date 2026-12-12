"""Bounded native function-calling loop for text-conditioned visual grounding."""
from http.client import HTTPException
import json
import math
from urllib import error, request

from ..model_config import api_token, model_settings, require_model
from ..plugins.registry import Registry
from ..plugins.pool import GUIDANCE
from .tools import pixels


VERSION = "grounding-4"


def function(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}}


class Basalt:
    """OpenAI-compatible chat client. The class name preserves the original API."""

    def __init__(self, config):
        self.config = model_settings(config)
        require_model(self.config)
        self.last_usage = {}
        self.url = self.config["base_url"] + "/chat/completions"
        self.token = api_token(self.config)

    def __call__(self, messages, tools, final):
        self.last_usage = {}
        choice = {"type":"function", "function":{"name":final if isinstance(final,str) else "submit_boxes"}} if final else "required"
        body = {"model": self.config["model"], "messages": messages, "tools": tools, "tool_choice": choice,
                "max_tokens": self.config["max_tokens"], "temperature": self.config["temperature"]}
        if "enable_thinking" in self.config:
            body["chat_template_kwargs"] = {"enable_thinking": self.config.get("enable_thinking", False)}
        headers = {"Content-Type": "application/json"}
        req = request.Request(self.url, data=json.dumps(body).encode(), headers=headers)
        if self.token:
            req.add_unredirected_header("Authorization", "Bearer " + self.token)
        try:
            with request.urlopen(req, timeout=180) as response:
                data = json.load(response)
            message = data["choices"][0]["message"]
            if not isinstance(message, dict):
                raise ValueError
        except error.HTTPError as exc:
            # The server can echo the full request, including prompt and image data.
            raise RuntimeError(f"Chat completions HTTP {exc.code}") from None
        except (OSError, HTTPException, ValueError, KeyError, TypeError, IndexError) as exc:
            raise RuntimeError(f"Chat completions failed ({type(exc).__name__})") from None
        self.last_usage = data["usage"] if isinstance(data.get("usage"), dict) else {}
        return message


def picture(data):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


def finish(args, visual):
    if set(args) != {"ids","boxes"} or not all(isinstance(args[k], list) for k in args):
        raise ValueError("submit both ids and boxes as lists")
    result = []
    seen = set()
    for ident in args["ids"]:
        if not isinstance(ident, str) or ident not in visual.candidates:
            raise ValueError("unknown candidate ID")
        box = visual.candidates[ident]
        if tuple(box) not in seen:
            result.append({"bbox_px": box, "candidate_id": ident})
            seen.add(tuple(box))
    selected = set(seen)
    for coords in args["boxes"]:
        box = pixels(coords, visual.source_size)
        # Models sometimes submit both a mask ID and its rounded 0..1000 box.
        # Preserve separate mask instances even when their boxes overlap.
        tolerance = [math.ceil(length / 1000) + 1 for length in visual.source_size] * 2
        echoed = any(all(abs(a-b) <= d for a,b,d in zip(box, candidate, tolerance))
                     for candidate in selected)
        if tuple(box) not in seen and not echoed:
            result.append({"bbox_px": box, "bbox_1000": coords})
            seen.add(tuple(box))
    return result


def locate(target, visual, chat, profile, description=None, plugins=None):
    plugins = (plugins or Registry()).for_task(visual)
    max_turns = profile.config["max_turns"]
    # Earlier workspaces may still list plugin tools in the node's tools.json.
    offered_tools = {k: v for k, v in profile.tools.items()
                     if k in {"inspect_region", "workspace_file", "submit_boxes"}}
    if plugins.tools:
        guidance = ("Use your vision and the offered tools. Consult auxiliary tools when helpful. "
                    "Review their evidence yourself before submitting full-image boxes.")
    else:
        guidance = ("Use inspect_region to verify the target, then submit tight full-image boxes "
                    "or empty lists for absence. No segmenter or recipe is available.")
    context = {}
    if plugins.typed:
        guidance += " " + GUIDANCE
        context["references"] = plugins.pool.references(
            source=visual.image, source_size=visual.source_size, target=target,
            target_description=description or target)
    messages = [{"role":"system","content":profile.prompt}, {"role":"user","content":[
        {"type":"text","text":json.dumps({"target":target, "target_description":description or target,
            "instruction":"Use the description to select matching instances and determine their boundaries.",
            "available_tools_guidance":guidance, "source_size":visual.source_size, **context}, ensure_ascii=False)},
        picture(visual.base)]}]
    trace = []
    evidence = False
    previous = set()
    try_recipe = None
    for turn in range(1, max_turns+1):
        auxiliary = plugins.offered("source")
        if not (evidence or "inspect_region" in offered_tools
                or any(plugins.uses_image(name) for name in auxiliary)):
            if turn > 1:
                raise RuntimeError("Vision calls exhausted without evidence and no other image tool is available")
            raise ValueError("没有可用的图像工具，请在 tools.json 中启用 inspect_region 或安装分割工具")
        available = {**offered_tools, **auxiliary}
        tools = [tool for name, tool in available.items() if name != "submit_boxes"]
        if try_recipe:
            tools = [tool for tool in tools if tool["function"]["name"] == try_recipe]
        if evidence:
            tools.append(profile.tools["submit_boxes"])
        offered = {tool["function"]["name"] for tool in tools}
        message = chat(messages, tools, turn == max_turns and evidence)
        calls = message.get("tool_calls") or []
        if not calls:
            messages.append({"role":"user","content":"Use one of the offered functions with valid JSON arguments."})
            continue
        if len(calls) > 8:
            raise ValueError("too many tool calls in one turn")
        messages.append({"role":"assistant","content":message.get("content") or "", "tool_calls":calls})
        views = []
        for call in calls:
            name = call["function"]["name"]
            args = None
            try:
                args = json.loads(call["function"]["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("expected JSON object arguments")
                if name not in offered:
                    raise ValueError("function was not offered this turn")
                if name == "submit_boxes":
                    if not evidence or len(calls) != 1:
                        raise ValueError("submit on a separate turn after reviewing visual evidence")
                    boxes = finish(args, visual)
                    trace.append({"turn":turn, "tool":name, "args":args})
                    return {"boxes":boxes, "turns":turn, "trace":trace}
                signature = (name, json.dumps(args, sort_keys=True))
                if signature in previous:
                    raise ValueError("Duplicate action. Review the earlier result and submit or use a different tool.")
                previous.add(signature)
                if name in plugins.tools:
                    result, view = plugins.execute(
                        name, args, visual.image, "source", visual.source_size,
                        metadata={"target": target, "target_description": description or target,
                                  "source_size": visual.source_size})
                else:
                    result, view = visual.execute(name,args)
                if "registered" in result:
                    try_recipe = result["registered"]
                elif name != "workspace_file" and (name not in plugins.tools or plugins.uses_image(name, result)):
                    evidence = True
                    try_recipe = None
                if view:
                    if plugins.typed and "preview_ref" not in result:
                        result.update(plugins.pool.preview(view))
                    label = (f"Auxiliary image from {name}. Refer to its accompanying tool result."
                             if name in plugins.tools else
                             f"{name} returned this full-image window: {result.get('window', [0,0,1000,1000])}")
                    views.extend([{"type":"text","text":label}, picture(view)])
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                if name == try_recipe:
                    try_recipe = None
                result = {"error":str(exc)[:400]}
            trace.append({"turn":turn, "tool":name, "args":None if "error" in result else args, "result":result})
            messages.append({"role":"tool", "tool_call_id":call["id"], "content":json.dumps(result)})
        if views:
            messages.append({"role":"user","content":views})
    last_error = next((t["result"]["error"] for t in reversed(trace)
                       if "error" in t.get("result", {})), "no valid submission")
    raise RuntimeError(f"agent exceeded the {max_turns}-turn budget: {last_error}")
