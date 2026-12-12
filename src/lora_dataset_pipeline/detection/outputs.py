"""Publish a low-resolution boxed preview and annotation in mirrored source trees."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw

from ..images import read_view
from ..pipeline import slot
from ..records import encode


HIT_COLOR = "#FF0000"
ABSENT_COLOR = "#00FF00"
OUTLINE_WIDTH = 5


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), 0o644)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def annotation_names(names, directories=()):
    # Prefer frame.json. For same stems (including chains like x.jpg.tif)
    # preserve the whole original name only where disambiguation is necessary.
    stems = {name: Path(name).stem for name in names}
    while True:
        counts = Counter(stems.values())
        conflicts = [name for name, stem in stems.items() if counts[stem] > 1]
        if not conflicts:
            break
        for name in conflicts:
            stems[name] = name
    # JSON labels and previews now share a directory, including with input
    # names like frame.json (Pillow accepts images by content).
    occupied = set(names) | set(directories)
    for name, stem in stems.items():
        while label_filename(stem) in occupied:
            stem += ".json"
        stems[name] = stem
        occupied.add(label_filename(stem))
    return stems


def label_filename(stem):
    if len(stem.encode()) > 250:
        suffix = hashlib.sha256(stem.encode()).hexdigest()[:16]
        stem = stem.encode()[:225].decode(errors="ignore") + "～" + suffix
    return stem + ".json"


def destinations(base, folder, rel, stem):
    original = Path(rel)
    labels = Path(folder) / original.parent
    annotation = slot(base, labels / label_filename(stem))
    preview = slot(base, Path(folder) / original)
    if annotation.is_symlink() or preview.is_symlink():
        raise ValueError("检测输出不能是符号链接")
    # A sibling with the same stem may have appeared or disappeared since the last scan.
    alternate = original.name if stem == original.stem else original.stem
    previous = slot(base, labels / label_filename(alternate))
    if previous not in (annotation, preview) and previous.is_file() and not previous.is_symlink():
        try:
            prior = json.loads(previous.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError):
            prior = None
        if isinstance(prior, dict) and prior.get("source") == rel:
            previous.unlink()
    return annotation, preview


def discard_detection(base, folder, rel):
    original = Path(rel)
    preview = slot(base, Path(folder) / original)
    if preview.is_symlink():
        raise ValueError(f"检测预览为符号链接：{preview}")
    # Older runs may use either the short stem or the disambiguated original name.
    for stem in {original.stem, original.name}:
        while True:
            label = preview.with_name(label_filename(stem))
            if label.is_symlink():
                raise ValueError(f"检测标注为符号链接：{label}")
            if label != preview and label.is_file():
                try:
                    payload = json.loads(label.read_bytes())
                except (UnicodeError, json.JSONDecodeError):
                    payload = None  # A supported image can itself be named *.json.
                if isinstance(payload, dict) and payload.get("source") == rel:
                    label.unlink()
                    break
            if not label.exists() or len(stem.encode()) > 250:
                break
            stem += ".json"
    preview.unlink(missing_ok=True)


def oriented_image(stream):
    view = read_view(stream)
    if view.frame.mode != "RGB":
        rgba = view.frame.convert("RGBA")
        view.frame = Image.new("RGB", rgba.size, "white")
        view.frame.paste(rgba, mask=rgba.getchannel("A"))
    return view


def write_preview(path, view, boxes, *, colors=None):
    image, fmt = view.frame, view.format
    width, height = view.source_size
    frame = image.copy()
    frame.thumbnail((384, 384), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(frame)
    if not boxes:
        draw.rectangle((0, 0, frame.width - 1, frame.height - 1), outline=ABSENT_COLOR, width=OUTLINE_WIDTH)
    for number, item in enumerate(boxes, 1):
        x1,y1,x2,y2 = item["bbox_px"]
        left, top = x1*frame.width//width, y1*frame.height//height
        right = max(left, (x2*frame.width-1)//width)
        bottom = max(top, (y2*frame.height-1)//height)
        draw.rectangle((left,top,right,bottom), outline="black", width=OUTLINE_WIDTH + 1)
        color = colors[item["status"]] if colors else HIT_COLOR
        draw.rectangle((left,top,right,bottom), outline=color, width=OUTLINE_WIDTH)
        label = str(number)
        draw.rectangle((left,top,left+8*len(label)+3,top+13), fill="black")
        draw.text((left+2,top), label, fill="white")
    Image.init()
    if fmt not in Image.SAVE or fmt in {"EPS","PDF","MPO","ICO","MSP","PALM"}:
        fmt = "PNG"
    with atomic_file(path) as stream:
        frame.save(stream, format=fmt)


def publish(result, annotation, preview, get_image):
    if result["status"] == "absent":
        result = {key: result[key] for key in ("source", "sha256", "target", "target_description", "status", "boxes")}
        result["note"] = "未命中"
    # Style changes republish the preview while reusing the cached inference.
    color = ABSENT_COLOR if result["status"] == "absent" else HIT_COLOR
    payload = (encode({**result, "preview_outline": {"color": color, "width_px": OUTLINE_WIDTH}}) + "\n").encode()
    matching = annotation.is_file() and annotation.read_bytes() == payload
    if not matching or not preview.is_file() or preview.stat().st_size == 0:
        write_preview(preview, get_image(), result["boxes"])
    if not matching:
        with atomic_file(annotation) as stream:
            stream.write(payload)
