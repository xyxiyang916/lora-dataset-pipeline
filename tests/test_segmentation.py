from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from lora_dataset_pipeline.segmentation import worker
from lora_dataset_pipeline.segmentation.runtime import Segmenter
from lora_dataset_pipeline.segmentation.weights import problems


class OptionalModelTests(unittest.TestCase):
    def test_missing_or_disabled_weights_skip_worker(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            root = Path(tmp)
            with patch("subprocess.Popen", side_effect=AssertionError):
                self.assertEqual(Segmenter(root, {}).available, ())
                (root / "models/segmentation/sam3").mkdir(parents=True)
                config = {"segmentation": {"enabled": False}}
                self.assertEqual(Segmenter(root, config).available, ())
                report = io.StringIO()
                with redirect_stderr(report):
                    self.assertEqual(Segmenter(root, {}).available, ())
                self.assertIn("model.safetensors", report.getvalue())

    def test_missing_interpreter_falls_back_and_same_size_tampering_is_detected(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            root = Path(tmp)
            folder = root / "weights/sam3"
            folder.mkdir(parents=True)
            (folder / "dummy").write_bytes(b"ab")
            spec = {"files": [{"name": "dummy", "size": 2, "sha256": "0" * 64}]}
            config = {"segmentation": {"models_dir": "weights", "python": str(root / "missing")}}
            self.assertEqual(problems(folder, spec), [])
            self.assertIn("SHA-256", problems(folder, spec, checksum=True)[0])
            with patch("lora_dataset_pipeline.segmentation.runtime.manifest", return_value={"sam3": spec}):
                with redirect_stderr(io.StringIO()):
                    self.assertEqual(Segmenter(root, config).available, ())
            with patch.dict("os.environ", LORA_SEGMENTATION_PYTHON=sys.executable,
                            LORA_SEGMENTATION_MODELS=str(root / "custom")):
                segmenter = Segmenter(root, config)
                self.assertEqual((segmenter.python, segmenter.folder), (sys.executable, root / "custom"))

    def test_worker_without_m2fp_keeps_sam3(self):
        reply = io.StringIO()
        with patch.dict(sys.modules, {"lora_dataset_m2fp.predictor": None, "torch": Mock(), "transformers": Mock()}), \
             patch.object(sys, "argv", ["worker", "unused", "m2fp-r101-cihp", "sam3"]), \
             patch.object(sys, "stdin", io.StringIO()), redirect_stdout(reply):
            worker.main()
        info = json.loads(reply.getvalue())
        self.assertEqual(info["available"], ["sam3"])
        self.assertIn("adapters/m2fp", info["errors"]["m2fp-r101-cihp"])

    def test_worker_loads_separate_adapter_once_for_repeated_requests(self):
        from base64 import b64encode
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (20, 25)).save(buf, format="JPEG")
        request = json.dumps({"model": "m2fp-r101-cihp", "concept": "Face",
                              "jpeg": b64encode(buf.getvalue()).decode("ascii")}) + "\n"
        predictor = Mock()
        predictor.load.return_value.return_value = [{"bbox": [5, 6, 12, 18], "score": 0.98}]
        torch = Mock()
        torch.inference_mode = nullcontext
        reply = io.StringIO()
        with patch.dict(sys.modules, {"lora_dataset_m2fp.predictor": predictor, "torch": torch}), \
             patch.object(sys, "argv", ["worker", "weights", "m2fp-r101-cihp"]), \
             patch.object(sys, "stdin", io.StringIO(request * 2)), redirect_stdout(reply):
            worker.main()
        info, first, second = map(json.loads, reply.getvalue().splitlines())
        self.assertEqual(info, {"available": ["m2fp-r101-cihp"], "errors": {}})
        self.assertEqual(first["boxes"], predictor.load.return_value.return_value)
        self.assertEqual(first, second)
        predictor.load.assert_called_once_with(Path("weights/m2fp-r101-cihp"))
        self.assertEqual(predictor.load.return_value.call_count, 2)
