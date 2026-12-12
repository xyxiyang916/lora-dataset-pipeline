import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from lora_dataset_pipeline import records
from lora_dataset_pipeline.assessment import Thresholds
from lora_dataset_pipeline.caption.dataset import caption_crops
from lora_dataset_pipeline.cropping import crop_result
from lora_dataset_pipeline.pipeline import DB_NAME, run


def respond(name, **args):
    return {"tool_calls":[{"id":"call", "type":"function",
                           "function":{"name":name,"arguments":json.dumps(args)}}]}


class CaptionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source = self.root/"input/set/frame.png"
        source.parent.mkdir(parents=True)
        y,x = np.indices((128,192))
        self.frame = Image.fromarray(np.uint8(32+180*((x//12+y//12)%2)))
        self.frame.save(source)
        run(self.root,Thresholds.read())
        (self.root/"targets.yaml").write_text("targets:\n  - name: 方格\n    description: 方格\n")
        self.result = dict(source="set/frame.png",target="方格",sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                           source_size=self.frame.size,boxes=[{"bbox_px":[0,0,24,24]},{"bbox_px":[36,36,72,72]}])
        self.update_crops()
        self.starts = 0

    def update_crops(self):
        with records.database(self.root/DB_NAME) as db:
            crop_result(db,self.root/"output",self.result,"frame",set(),lambda:self.frame)

    def chat(self,messages,tools,final):
        offered = {t["function"]["name"] for t in tools}
        if len(messages) == 2:
            self.starts += 1
            self.assertNotIn("submit_caption",offered)
            self.assertEqual(messages[1]["content"][1]["type"],"image_url")
            return respond("describe_source",description="The image shows a gray checkerboard.")
        evidence = json.loads(next(m["content"] for m in messages if m["role"]=="tool"))
        self.assertEqual(evidence["target"],"方格")
        self.assertIn("gray checkerboard",evidence["full_image_description"])
        self.assertIn("submit_caption",offered)
        self.assertEqual(messages[-1]["content"][1]["type"],"image_url")
        if sum(m["role"]=="tool" for m in messages)==1:
            return respond("inspect_detail",view="crop",box=[0,0,500,500])
        return respond("submit_caption",caption="A close-up of alternating light and dark gray squares.")

    def test_one_session_per_crop_and_cache_repair(self):
        self.assertEqual(caption_crops(self.root,chat=self.chat)["written"],2)
        self.assertEqual(self.starts,2)
        paths=sorted((self.root/"output").rglob("*.txt"))
        self.assertEqual([p.name for p in paths],["frame_1.txt","frame_2.txt"])
        paths[0].unlink()
        result=caption_crops(self.root,chat=Mock(side_effect=AssertionError()))
        self.assertEqual((result["restored"],result["reused"]),(1,1))
        self.assertEqual(paths[0].read_bytes(),paths[1].read_bytes())
        prompt=self.root/"agent/caption/system.md"
        prompt.write_text(prompt.read_text()+"\nMention texture.")
        self.assertEqual(caption_crops(self.root,chat=self.chat)["written"],2)
        self.result["boxes"].clear()
        self.update_crops()
        self.assertFalse(list((self.root/"output").rglob("*.txt")))

    def test_failure_is_retryable_and_manual_captions_are_preserved(self):
        result=caption_crops(self.root,chat=Mock(side_effect=RuntimeError("offline")))
        self.assertEqual(result["errors"],2)
        self.assertFalse(list((self.root/"output").rglob("*.txt")))
        self.assertEqual(caption_crops(self.root,chat=self.chat)["written"],2)
        txt=next((self.root/"output").rglob("*.txt"))
        txt.write_text("Hand edited.")
        self.assertEqual(caption_crops(self.root,chat=self.chat)["errors"],1)
        self.assertEqual(txt.read_text(),"Hand edited.")

    def test_new_description_reaches_agent_with_same_crop_geometry(self):
        self.assertEqual(caption_crops(self.root,chat=self.chat)["written"],2)
        description="强调深浅方格的边界\n\n细节: # " + "保留交界。" * 220
        (self.root/"targets.yaml").write_text("targets:\n  - name: 方格\n    description: |-\n"
                                             + "\n".join("      " + line for line in description.splitlines()))
        self.assertEqual(caption_crops(self.root,chat=Mock(side_effect=AssertionError()))["errors"],2)
        self.result["target_description"]=description
        self.update_crops()
        def check(messages,tools,final):
            for m in messages:
                if m["role"]=="tool" and "full_image_description" in m["content"]:
                    self.assertEqual(json.loads(m["content"])["target_description"],description)
            return self.chat(messages,tools,final)
        self.assertEqual(caption_crops(self.root,chat=check)["written"],2)
        self.assertEqual(caption_crops(self.root,chat=Mock(side_effect=AssertionError()))["reused"],2)
