import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
spec = importlib.util.spec_from_file_location("benchmark_score", BENCH / "score.py")
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


class EvaluationTests(unittest.TestCase):
    def test_match_requires_one_to_one_and_counts_exact_threshold(self):
        box = [0, 0, 40, 20]
        self.assertEqual(scoring.match([[0, 0, 20, 20]], [box]), {0: 0})
        self.assertEqual(scoring.match([box, box], []), {})
        self.assertEqual(len(scoring.match([box, box], [box])), 1)
        self.assertEqual(scoring.match([[0, 0, 19, 20]], [box]), {})

    def test_reports_can_be_rescored_without_images_or_a_model(self):
        suite = json.loads((BENCH / "cases.json").read_text())
        for name in ("baseline", "default", "chinese-names"):
            doc = json.loads((BENCH / "results" / (name + ".json")).read_text())
            self.assertEqual(doc["timing"]["cases_sha256"], hashlib.sha256((BENCH / "cases.json").read_bytes()).hexdigest())
            totals = doc["totals"]
            tp = predicted = expected = captions = matched = 0
            for row in doc["results"]:
                refs = suite["scenes"][row["scene"]]["boxes"][row["target"]]
                boxes = row["predictions"]
                matches = scoring.match([box["bbox_px"] for box in boxes], refs)
                tp += len(matches)
                expected += len(refs)
                predicted += len(boxes)
                captions += sum(bool(b.get("caption")) for b in boxes)
                matched += sum(bool(boxes[i].get("caption")) for i in matches)
            self.assertEqual([tp, predicted-tp, expected-tp, captions, matched],
                             [totals[k] for k in ("tp", "fp", "fn", "captions", "matched_caption_pairs")])
            self.assertEqual(totals["warm_detect_requests"] + totals["warm_caption_requests"], 0)
