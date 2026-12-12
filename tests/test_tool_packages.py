"""Contract tests across directory manifests, agents and providers with generated pixels."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from lora_dataset_pipeline.caption.agent import CaptionWorkspace, describe_crop
from lora_dataset_pipeline.detection.workspace import Workspace
from lora_dataset_pipeline.doctor import doctor
from lora_dataset_pipeline.plugins.catalog import install_plugins
from lora_dataset_pipeline.plugins.context import ToolContext
from lora_dataset_pipeline.plugins.registry import normalize, open_plugins
from lora_dataset_pipeline.plugins.requirements import plugin_template

CUSTOM = '''
kind = "function"
script = "handler.py"
tools = ["compare"]
max_calls = 1

[context_arguments.compare]
scene = "source"
detail = "selected"
label = "target"
request = "target_description"
summary = "source_description"
prior = "annotations"
area = "bbox"
'''

HANDLER = '''
import base64
from io import BytesIO
from PIL import Image

def list_tools():
    props = {key: {"type": "string"} for key in ("scene", "detail", "label", "request", "summary", "question")}
    props.update(area={"type": "array"}, prior={"type": "object"})
    return [{"type": "function", "function": {"name": "compare", "description": "Compare a small patch.",
             "parameters": {"type":"object", "properties": props, "required": list(props),
                            "additionalProperties": False}}}]

def call_tool(name, arguments):
    scene, patch = [Image.open(BytesIO(base64.b64decode(arguments[k]))) for k in ("scene", "detail")]
    assert name == "compare" and scene.size == (200, 100) and patch.size == (50, 50)
    assert arguments["label"] == "block" and arguments["request"] == "left block"
    assert arguments["area"] == arguments["prior"]["bbox_px"] == [0,0,100,100]
    assert "squares" in arguments["summary"]
    assert set(arguments) == {"scene","detail","label","request","summary","question","prior","area"}
    return {"structuredContent":{"boxes":[[0,0,1000,1000]]},
            "content":[{"type":"text", "text":"A solid red patch."}]}
'''


def call(name, **args):
    return {"tool_calls": [{"id": "x", "function": {"name": name, "arguments": json.dumps(args)}}]}


class ToolPackageTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.detect = Workspace(self.root)
        self.caption = CaptionWorkspace(self.root)
        self.source = Image.new("RGB", (200, 100), "red")
        self.source.paste("blue", (100, 0, 200, 100))
        self.crop = self.source.crop((0, 0, 100, 100))
        self.manifest = self.caption.path / "plugins.toml"
        install_plugins(self.root)

    def select(self, names):
        self.manifest.write_text("[plugins]\nenabled = " + json.dumps(names))

    def test_install_local_plugin_without_host_changes_and_supply_only_requested_context(self):
        directory = self.root / "plugins/compare"
        directory.mkdir()
        (directory / "plugin.toml").write_text(CUSTOM)
        (directory / "handler.py").write_text(HANDLER)
        self.select(["compare"])
        name = "aux_compare_compare"

        def chat(messages, tools, final):
            functions = {t["function"]["name"]: t["function"] for t in tools}
            count = sum(m["role"] == "tool" for m in messages)
            if count == 0:
                self.assertNotIn(name, functions)
                return call("describe_source", description="The image contains two colored squares.")
            if count == 1:
                schema = functions[name]["parameters"]
                self.assertEqual(set(schema["properties"]), {"box", "view", "question"})
                self.assertEqual(schema["required"], ["question"])
                return call(name, question="Which color?", box=[0, 0, 500, 500])
            self.assertNotIn(name, functions)
            result = json.loads(messages[-1]["content"])
            self.assertEqual(result["data"]["boxes"], [[0,0,1000,1000]])
            self.assertEqual(result["input_images"]["detail"]["view"], "crop")
            self.assertEqual(result["text"], ["A solid red patch."])
            return call("submit_caption", caption="A solid red square fills the frame.")

        with open_plugins(self.caption.path, profile=self.caption) as registry:
            self.assertEqual(registry.list_tools(), [])
            self.assertEqual(len(registry.list_tools("crop")), 1)
            with self.assertRaises(ValueError):
                registry.execute(name, {"question":"color?", "scene":"file"}, self.source, "source")
            with self.assertRaisesRegex(ValueError, "Describe the full source"):
                registry.execute(name, {"question":"color?"}, self.source, "source")
            caption, trace = describe_crop(self.caption, chat, self.source, self.crop, "block",
                                            [0,0,100,100], "private-id", "left block", registry)
            self.assertIn("red square", caption)
            for value in ("base64", "/9j/", "private-id", str(self.root)):
                self.assertNotIn(value, json.dumps(trace))

    def test_color_and_worker_run_in_caption_without_vision_llm(self):
        self.select(["segmentation", "color-analysis"])
        bench = Mock(available=("sam3",))
        bench.segment.return_value = {"boxes":[{"bbox":[0,0,100,100], "score":1}], "revision":"test"}
        with open_plugins(self.caption.path, profile=self.caption, bench=bench) as registry:
            self.assertEqual(set(registry.tools), {"aux_segmentation_segment", "aux_color-analysis_palette"})
            image = registry.pool.put("Image", self.crop)
            result, _ = registry.execute("aux_segmentation_segment", {"model":"sam3","concept":"square",
                                         "image":image, "return_fields":["boxes"]},
                                         self.crop, "crop")
            self.assertEqual(result["data"]["boxes"][0], [0,0,1000,1000])
            palette, _ = registry.execute("aux_color-analysis_palette", {"count":1,"image":image}, self.crop, "crop")
            self.assertGreater(palette["data"]["colors"][0]["rgb"][0], 245)
        bench.close.assert_called_once()

    def test_mask_block_exposes_pixels_and_bounds_without_raw_trace(self):
        mask = Image.new("L", (20, 10))
        mask.paste(1, (6, 3, 14, 9))
        output = BytesIO()
        mask.save(output, "PNG")
        data = base64.b64encode(output.getvalue()).decode()
        block = {"type":"mask", "data":data}
        result, preview = normalize({"content":[block]})
        self.assertEqual(result["mask"], {"bbox_px":(6,3,14,9), "size":(20,10), "foreground_pixels":48})
        self.assertNotIn(data, json.dumps(result))
        with Image.open(BytesIO(base64.b64decode(preview))) as rendered:
            self.assertGreater(rendered.getpixel((10, 5))[0], 240)
        with self.assertRaises(ValueError):
            normalize({"content":[block,block]})

    def test_disabled_workers_stay_off_and_doctor_is_offline(self):
        with patch("lora_dataset_pipeline.plugins.segmentation.Segmenter") as worker:
            self.assertEqual(doctor(self.root)["errors"], 0)
            worker.return_value.close.assert_called_once()
            worker.return_value.segment.assert_not_called()
            worker.reset_mock()
            (self.detect.path / "plugins.toml").write_text("[plugins]\nenabled=[]")
            self.assertEqual(plugin_template(self.root), "")
            with open_plugins(self.detect.path, profile=self.detect) as registry:
                self.assertFalse(registry.tools or registry.sessions)
            self.assertEqual(doctor(self.root)["errors"], 0)
            worker.assert_not_called()

    def test_source_binding_during_crop_and_guard_against_early_inspect(self):
        context = ToolContext(self.crop, "crop", self.crop.size, (self.source, self.source.size), {})
        args, meta = context.inject({"image":"source", "label":"view"}, {})
        self.assertEqual(args["label"], "source")
        self.assertEqual(meta["input_image"]["view"], "source")
        parallel = call("describe_source", description="Two squares fill the scene.")
        parallel["tool_calls"] += call("inspect_detail", view="crop", box=[0,0,1000,1000])["tool_calls"]
        _, trace = describe_crop(self.caption, Mock(side_effect=[
            parallel, call("submit_caption", caption="A red square fills the frame.")]),
            self.source, self.crop, "red", [0,0,100,100], 1)
        self.assertIn("error", trace["actions"][1])

    def test_local_scripts_do_not_inherit_unrelated_environment_secrets(self):
        directory = self.root / "plugins/isolated"
        directory.mkdir()
        (directory / "plugin.toml").write_text(
            'kind="function"\nscript="test.py"\ntools=["list"]\nenv={TAG="MY_TAG"}')
        self.select(["isolated"])
        os.environ.update(MY_TAG="example", LLM_API_KEY="never-export", OTHER_SECRET="another")
        with patch("subprocess.Popen", side_effect=AssertionError("script executed")):
            self.assertFalse(doctor(self.root)["checks"]["caption"]["ok"])
        (directory / "test.py").write_text("""
import os
def list_tools():
    return [{"type":"function","function":{"name":"list","parameters":{"type":"object"}}}]
def call_tool(name, arguments):
    assert "LLM_API_KEY" not in os.environ and "MY_TAG" not in os.environ and "OTHER_SECRET" not in os.environ
    return {"structuredContent":{"tag":os.getenv("TAG")}}
""")
        with open_plugins(self.caption.path, profile=self.caption) as plugins:
            result, _ = plugins.execute("aux_isolated_list", {}, self.source, "source")
            self.assertEqual(result["data"], {"tag":"example"})

    def test_prompt_changes_invalidate_only_enabled_vision_plugin(self):
        prompt = self.root / "plugins/vision-review/prompt.md"
        self.select(["vision-review"])
        os.environ.update(VISION_AUX_BASE_URL="http://local.invalid/v1", VISION_AUX_MODEL="aux")
        with open_plugins(self.caption.path, profile=self.caption) as registry:
            old = registry.revision("v")
        prompt.write_text("Describe only visible evidence.")
        install_plugins(self.root)
        with open_plugins(self.caption.path, profile=self.caption) as registry:
            self.assertNotEqual(registry.revision("v"), old)
            with patch("urllib.request.urlopen", return_value=BytesIO(b'{"choices":[{"message":{"content":"Red"}}]}')) as post:
                source = registry.pool.put("Image", self.source)
                result, _ = registry.execute("aux_second_opinion_ask", {"images":[source],"prompt":"Color?"}, self.source, "source")
                self.assertEqual(result["data"]["answer"], "Red")
                self.assertEqual(json.loads(post.call_args.args[0].data)["messages"][0]["content"], prompt.read_text())
