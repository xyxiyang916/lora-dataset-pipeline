"""Objective quality measurements on an EXIF-oriented, 8-bit analysis view."""
from dataclasses import asdict, dataclass
from importlib.resources import files
import math
from pathlib import Path
import tomllib

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError, __version__ as pillow_version

from .diagnostics import measure
from . import images


MIN_EDGE = 32
ALGORITHM = "objective-photo-v1"


@dataclass(frozen=True)
class FocusRules:
    enabled: bool = True
    min_edge_detail: float = 2.5
    min_relative_sharpness: float = 0.5
    min_clear_coverage: float = 0.4

    @classmethod
    def parse(cls, fields):
        if not isinstance(fields, dict) or set(fields) - set(cls.__dataclass_fields__):
            raise ValueError("未知的 [focus] 配置字段")
        rules = cls(**fields)
        if type(rules.enabled) is not bool:
            raise ValueError("focus.enabled 须为 true 或 false")
        for key, value in asdict(rules).items():
            if key == "enabled":
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"focus.{key} 须为非负有限数值")
            if key != "min_edge_detail" and value > 1:
                raise ValueError(f"focus.{key} 须在 0–1 之间")
        return rules


@dataclass(frozen=True)
class Thresholds:
    min_edge_detail: float
    max_noise_sigma: float
    dark_median: int
    bright_median: int
    min_shadow_clip_fraction: float
    min_highlight_clip_fraction: float
    min_percentile_span: int
    min_rms_contrast: float

    @classmethod
    def read(cls, path: Path | None = None):
        return cls.read_config(path)[0]

    @classmethod
    def read_config(cls, path=None):
        resource = path or files(__package__).joinpath("defaults.toml")
        data = tomllib.loads(resource.read_text(encoding="utf-8-sig"))
        if (set(data) - {"thresholds", "focus"} or not isinstance(data.get("thresholds"), dict)
                or set(data["thresholds"]) != set(cls.__dataclass_fields__)):
            raise ValueError(f"{resource} 的阈值配置字段与 defaults.toml 不一致")
        rules = cls(**data["thresholds"])
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in asdict(rules).values()):
            raise ValueError("阈值须为非负有限数值")
        if not 0 <= rules.dark_median < rules.bright_median <= 255:
            raise ValueError("亮度阈值须满足 0 ≤ dark_median < bright_median ≤ 255")
        if max(rules.min_shadow_clip_fraction, rules.min_highlight_clip_fraction) > 1:
            raise ValueError("截断比例须在 0–1 之间")
        if max(rules.min_percentile_span, rules.min_rms_contrast) > 255:
            raise ValueError("对比度阈值超出 8 位亮度范围")
        return rules, FocusRules.parse(data.get("focus", {}))

    def policy(self):
        return {"algorithm": ALGORITHM, "thresholds": asdict(self), "min_edge": MIN_EDGE,
                "scale_above_pixels": images.SCALE_ABOVE_PIXELS, "view_edge": images.VIEW_EDGE,
                "pillow": pillow_version, "opencv": cv2.__version__,
                "numpy": np.__version__}


def rejection_reasons(metrics, rules):
    reasons = []
    bright, contrast = metrics["brightness"], metrics["contrast"]
    if metrics["sharpness"]["edge_detail"] < rules.min_edge_detail:
        reasons.append("low_detail")
    sigma = metrics["noise"]["luma_sigma_8bit"]
    if sigma is not None and sigma > rules.max_noise_sigma:
        reasons.append("high_noise")
    if bright["median_luma"] <= rules.dark_median and bright["shadow_clip_fraction"] >= rules.min_shadow_clip_fraction:
        reasons.append("too_dark")
    if bright["median_luma"] >= rules.bright_median and bright["highlight_clip_fraction"] >= rules.min_highlight_clip_fraction:
        reasons.append("too_bright")
    if contrast["p95_minus_p05"] < rules.min_percentile_span and contrast["rms_8bit"] < rules.min_rms_contrast:
        reasons.append("low_contrast")
    return reasons


def assess(stream, rules):
    try:
        view = images.read_view(stream)
        info = {"format": view.format, "stored_width": view.stored_size[0], "stored_height": view.stored_size[1],
                "width": view.source_size[0], "height": view.source_size[1]}
        if min(view.source_size) < MIN_EDGE:
            return info, ["too_small"]
        oriented = view.frame
        if oriented.size != view.source_size:
            info.update(analysis_width=oriented.width, analysis_height=oriented.height)
        if oriented.mode.startswith("I;16"):
            gray = ((np.asarray(oriented).astype(np.uint32) + 128) // 257).astype(np.uint8)
        else:
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                oriented = Image.new("RGB", rgba.size, "white")
                oriented.paste(rgba, mask=rgba.getchannel("A"))
            gray = np.asarray(oriented.convert("L"))
    except images.MultipleFrames:
        return {}, ["multiple_frames"]
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        return {}, ["decode_error"]
    _, metrics = measure(gray, view.source_size[::-1])
    return {"image": info, **metrics}, rejection_reasons(metrics, rules)
