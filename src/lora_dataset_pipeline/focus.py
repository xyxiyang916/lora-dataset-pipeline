"""Score detected regions on one shared analysis view before routing native crops."""
from dataclasses import asdict
import json

import numpy as np

from . import records
from .diagnostics import edge_response, edge_score, noise_sigma, preview
from .detection.outputs import atomic_file, destinations, discard_detection, write_preview
from .detection.targets import folder_name
from .pipeline import DB_NAME


VERSION = "box-focus-v1"
COLORS = {"pass": "#00FF00", "reject": "#FF0000", "uncertain": "#FFDD00"}


def policy(rules):
    return records.encode([VERSION, asdict(rules)])


def needs_focus(root, targets, rules):
    """A caption-only invocation must reconcile legacy crops and changed focus rules."""
    with records.database(root / DB_NAME) as db:
        rows = db.execute("""SELECT DISTINCT c.target FROM crop_files c LEFT JOIN focus_results f
            ON f.source=c.source AND f.target=c.target WHERE f.policy IS NOT ?""", (policy(rules),))
        return any(row["target"] in targets for row in rows)


def tile_scores(gray, details):
    h, w = gray.shape
    if min(w, h) < 16:
        return []
    ys = np.linspace(0, h, max(1, round(h / 40)) + 1, dtype=int)
    xs = np.linspace(0, w, max(1, round(w / 40)) + 1, dtype=int)
    scores = []
    for top, bottom in zip(ys, ys[1:]):
        for left, right in zip(xs, xs[1:]):
            # Test texture on luminance, not edge strength, so blurred edges still count.
            if gray[top:bottom, left:right].std() >= 3:
                scores.append(round(edge_score(details[top:bottom, left:right]), 4))
    return scores


class FocusMap:
    def __init__(self, view):
        self.width, self.height = view.source_size
        gray = np.asarray(view.frame.convert("L"))
        self.gray = preview(gray)
        self.details = edge_response(self.gray, noise_sigma(gray), gray.shape)
        reference = tile_scores(self.gray, self.details)
        self.p95 = round(float(np.percentile(reference, 95)), 4) if reference else 0

    def measure(self, box):
        h, w = self.gray.shape
        left, top, right, bottom = box
        xs = slice(left*w//self.width, (right*w+self.width-1)//self.width)
        ys = slice(top*h//self.height, (bottom*h+self.height-1)//self.height)
        # Ignore the surrounding background's contribution to the convolution.
        gray = self.gray[ys, xs][3:-3, 3:-3]
        details = self.details[ys, xs][3:-3, 3:-3]
        return tile_scores(gray, details)


def judge(box, scores, p95, rules):
    item = dict(bbox_px=box, textured_tiles=len(scores), edge_detail=None,
                relative_sharpness=None, clear_coverage=None)
    if not rules.enabled:
        return dict(item, status="disabled", reason="disabled")
    if not scores:
        return dict(item, status="uncertain", reason="insufficient_texture")
    detail = sum(scores) / len(scores)
    relative = detail / p95 if p95 else None
    cutoff = max(rules.min_edge_detail, rules.min_relative_sharpness * p95)
    coverage = sum(score >= cutoff for score in scores) / len(scores)
    item.update(edge_detail=round(detail, 4), clear_coverage=round(coverage, 4),
                relative_sharpness=None if relative is None else round(relative, 4))
    if detail < rules.min_edge_detail:
        return dict(item, status="reject", reason="low_detail")
    if (relative is not None and relative < rules.min_relative_sharpness
            and coverage < rules.min_clear_coverage):
        return dict(item, status="reject", reason="low_relative_and_coverage")
    return dict(item, status="pass", reason="clear")


def discard_focus(db, root, source, target):
    discard_detection(root / "process/focus", folder_name(target), source)
    with db:
        db.execute("DELETE FROM focus_results WHERE source=? AND target=?", (source, target))


class FocusCheck:
    """One instance per original. Reuse the analysis across targets and stored scores across runs."""
    def __init__(self, root, rules, get_image):
        self.root = root
        self.rules = rules
        self.get_image = get_image
        self.analysis = None

    def check(self, db, result, stem):
        source, target = result["source"], result["target"]
        boxes = [item["bbox_px"] for item in result["boxes"]]
        row = db.execute("SELECT * FROM focus_results WHERE source=? AND target=?", (source, target)).fetchone()
        if not boxes:
            if row:
                discard_focus(db, self.root, source, target)
            return []
        fingerprint = records.encode([VERSION, result["sha256"], result["source_size"], boxes])
        metrics = json.loads(row["metrics"]) if row and row["fingerprint"] == fingerprint else {}
        if self.rules.enabled and not metrics:
            if self.analysis is None:
                self.analysis = FocusMap(self.get_image())
            metrics = {"p95": self.analysis.p95, "scores": [self.analysis.measure(box) for box in boxes]}
        scores = metrics.get("scores", [[] for _ in boxes])
        decisions = [judge(box, tiles, metrics.get("p95"), self.rules)
                     for box, tiles in zip(boxes, scores, strict=True)]
        # Only mark the new policy applied once both output trees have been reconciled.
        if not row or row["fingerprint"] != fingerprint or row["policy"] != policy(self.rules):
            with db:
                db.execute("""INSERT OR REPLACE INTO focus_results
                    (source,target,fingerprint,metrics,decisions) VALUES (?,?,?,?,?)""",
                    (source, target, fingerprint, records.encode(metrics), records.encode(decisions)))
        base = self.root / "process/focus"
        if self.rules.enabled:
            label, preview_path = destinations(base, folder_name(target), source, stem)
            report = {key: result[key] for key in ("source", "target", "sha256", "source_size", "coordinates")}
            report.update(version=VERSION, thresholds=asdict(self.rules), reference_p95=metrics["p95"],
                          boxes=decisions, colors=COLORS)
            payload = (records.encode(report) + "\n").encode()
            matches = label.is_file() and label.read_bytes() == payload
            if not matches or not preview_path.is_file() or not preview_path.stat().st_size:
                write_preview(preview_path, self.get_image(), decisions, colors=COLORS)
            if not matches:
                with atomic_file(label) as stream:
                    stream.write(payload)
        elif row and row["policy"] != policy(self.rules):
            discard_detection(base, folder_name(target), source)
        return decisions

    def finish(self, db, result):
        with db:
            db.execute("""UPDATE focus_results SET policy=? WHERE source=? AND target=? AND policy IS NULL""",
                       (policy(self.rules), result["source"], result["target"]))
