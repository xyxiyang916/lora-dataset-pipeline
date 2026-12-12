"""Score a completed verify.py run locally, without a model or external judge."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image
import yaml


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union


def match(predicted, references):
    """One-to-one, largest overlap first, inclusive 0.50 threshold."""
    candidates = [(iou(p, r), i, j) for i, p in enumerate(predicted) for j, r in enumerate(references)]
    matches = {}
    for overlap, i, j in sorted(candidates, reverse=True):
        if overlap >= 0.5 and i not in matches and j not in matches.values():
            matches[i] = j
    return matches


def score(work):
    cases = Path(__file__).with_name("cases.json")
    suite = json.loads(cases.read_text())
    stats = json.loads((work / "run.json").read_text())
    if stats["cases_sha256"] != hashlib.sha256(cases.read_bytes()).hexdigest():
        raise ValueError("Cases changed since execution")
    if set(stats["scenes"]) != set(suite["scenes"]):
        raise ValueError("Incomplete run. Wait for verify.py to finish all scenes.")
    totals = Counter()
    rows = []
    for name, spec in suite["scenes"].items():
        folder = work / name
        entry = stats["scenes"][name]
        for phase in ("cold", "warm"):
            run = entry[phase]
            totals[phase+"_seconds"] += run["seconds"]
            totals[phase+"_errors"] += run["errors"]
            for node in ("detect", "caption"):
                calls = run[node+"_calls"]
                totals[phase+"_"+node+"_requests"] += len(calls)
                for call in calls:
                    for kind in ("input", "output"):
                        if call[kind] is None:
                            totals["missing_token_fields"] += 1
                        totals[phase+"_"+kind+"_tokens"] += call[kind] or 0
        totals["warm_detection_cache_hits"] += entry["warm"]["detections_reused"]
        totals["warm_caption_cache_hits"] += entry["warm"]["captions"]["reused"]
        blocked = entry["cold"]["quality"]["quality"] == 1
        totals["quality_correct"] += int(blocked == spec.get("reject_image", False))
        totals["quality_cases"] += 1
        totals["quality_rejected"] += int(blocked)
        if spec.get("reject_image"):
            continue
        configured = yaml.safe_load((folder / "targets.yaml").read_text())["targets"]
        for (key, refs), target in zip(spec["boxes"].items(), configured, strict=True):
            label = target["name"]
            if target["description"] != suite["targets"][key] or Path(label).name != label or label == "..":
                raise ValueError("Experiment and reference targets do not match")
            path = folder / "process/detect" / label / "photos"
            annotations = list(path.glob("*.json"))
            record = json.loads(annotations[0].read_text()) if annotations else {}
            boxes = [b["bbox_px"] for b in record.get("boxes", [])]
            matches = match(boxes, refs)
            totals["queries"] += 1
            totals["missing_reports"] += int(not record)
            totals["references"] += len(refs)
            totals["predictions"] += len(boxes)
            totals["tp"] += len(matches)
            totals["fp"] += len(boxes)-len(matches)
            totals["fn"] += len(refs)-len(matches)
            if not refs:
                totals["negative_queries"] += 1
                totals["correct_absences"] += int(record.get("status") == "absent")
            row = {"scene": name, "target": key, "name": label, "reference": refs,
                   "predictions": [], "status": record.get("status", "missing")}
            if boxes:
                focus = folder / "process/focus" / label / "photos" / annotations[0].name
                decisions = json.loads(focus.read_text())["boxes"]
                for index, (box, decision) in enumerate(zip(boxes, decisions, strict=True)):
                    ref = matches.get(index)
                    rejected = decision["status"] == "reject"
                    totals["focus_"+decision["status"]] += 1
                    if ref is not None:
                        blurred = ref in spec.get("blurred", {}).get(key, [])
                        totals["matched_blurred" if blurred else "matched_clean"] += 1
                        if rejected:
                            totals["blur_rejected" if blurred else "clean_rejected"] += 1
                    overlap = max([iou(box, r) for r in refs], default=0)
                    item = {**decision, "best_iou": round(overlap, 4), "matched_reference": ref}
                    stem = annotations[0].stem + (f"_{index+1}" if len(boxes)>1 else "")
                    crop = folder / ("process/clear" if rejected else "output") / label / "photos" / (stem + ".png")
                    txt = crop.with_suffix(".txt")
                    if not crop.exists():
                        totals["missing_crops"] += 1
                    else:
                        with Image.open(crop) as im:
                            if im.size != (box[2]-box[0], box[3]-box[1]):
                                raise ValueError("Crop geometry mismatch")
                    if rejected and txt.exists():
                        raise ValueError("Rejected crop has a caption")
                    if not rejected:
                        item["caption"] = txt.read_text().strip() if txt.exists() else None
                        totals["captions"] += int(bool(item["caption"]))
                        totals["matched_caption_pairs"] += int(bool(item["caption"]) and crop.is_file() and ref is not None)
                        totals["missing_captions"] += int(not item["caption"])
                    row["predictions"].append(item)
            rows.append(row)
    for phase in ("cold","warm"):
        totals[phase+"_seconds"] = round(totals[phase+"_seconds"], 3)
    for key, denom in (("precision", "predictions"), ("recall", "references")):
        totals[key] = round(totals["tp"] / totals[denom], 4) if totals[denom] else None
    return {"totals": dict(totals), "results": rows, "timing": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    result = score(args.work)
    (args.work / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(result["totals"], indent=2))
