"""Bounded analysis views and independent, original-resolution crop reads."""
from dataclasses import dataclass
import io

from PIL import Image, ImageOps
import pyvips


SCALE_ABOVE_PIXELS = 40_000_000
VIEW_EDGE = 4096


@dataclass
class ImageView:
    frame: Image.Image
    format: str
    source_size: tuple[int, int]
    stored_size: tuple[int, int]


class MultipleFrames(ValueError):
    pass


def vips_source(stream):
    # A separate open file description keeps lazy libvips reads independent of
    # Python's buffered reader, including when different targets share a source.
    try:
        fd = stream.fileno()
    except (AttributeError, io.UnsupportedOperation):
        stream.seek(0)
        return pyvips.Source.new_from_memory(stream.read())
    return pyvips.Source.new_from_file(f"/proc/self/fd/{fd}")


def large_view(stream, fmt):
    source = pyvips.Image.new_from_source(vips_source(stream), "", access="sequential", fail_on="error")
    if source.get_typeof("n-pages") and source.get("n-pages") != 1:
        raise MultipleFrames()
    size = (source.width, source.height)
    oriented = source.autorot()
    original_size = (oriented.width, oriented.height)
    # Decoder-assisted thumbnailing uses EXIF orientation and can shrink
    # JPEGs at decode time. Only the bounded view is materialized in Python.
    thumb = pyvips.Image.thumbnail_source(vips_source(stream), VIEW_EDGE, height=VIEW_EDGE,
                                          size="down", fail_on="error")
    thumb = thumb.colourspace("srgb")
    if thumb.hasalpha():
        thumb = thumb.flatten(background=[255, 255, 255])
    frame = Image.frombytes("RGB", (thumb.width, thumb.height), thumb.write_to_memory())
    return ImageView(frame, fmt, original_size, size)


def read_view(stream):
    stream.seek(0)
    try:
        image = Image.open(stream)
    except Image.DecompressionBombError:
        # Keep Pillow's normal safety checks enabled. libvips can stream the source.
        try:
            return large_view(stream, "PNG")
        except pyvips.Error as exc:
            raise ValueError("无法读取大图的缩放视图") from exc
    with image:
        if getattr(image, "n_frames", 1) != 1:
            raise MultipleFrames()
        fmt = image.format
        stored_size = image.size
        if image.width * image.height <= SCALE_ABOVE_PIXELS:
            frame = ImageOps.exif_transpose(image)
            return ImageView(frame, fmt, frame.size, stored_size)
    try:
        return large_view(stream, fmt)
    except pyvips.Error:
        # Some Pillow formats (e.g. BMP) have no loader in the bundled libvips.
        stream.seek(0)
        with Image.open(stream) as image:
            size = image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size
            image.thumbnail((VIEW_EDGE, VIEW_EDGE), Image.Resampling.LANCZOS)
            return ImageView(ImageOps.exif_transpose(image), fmt, size, stored_size)


def original_frame(stream, size):
    if size[0] * size[1] > SCALE_ABOVE_PIXELS:
        try:
            source = pyvips.Image.new_from_source(vips_source(stream), "", access="random", fail_on="error")
            return source.autorot()
        except pyvips.Error:
            # Keep the full-resolution Pillow path for formats without a libvips loader.
            pass
    stream.seek(0)
    with Image.open(stream) as image:
        frame = ImageOps.exif_transpose(image)
        if frame.mode in ("CMYK", "LAB", "YCbCr", "F", "RGBX"):
            frame = frame.convert("RGB")
        return frame


def save_crop(frame, box, stream):
    if isinstance(frame, Image.Image):
        frame.crop(tuple(box)).save(stream, format="PNG")
        return
    left, top, right, bottom = box
    try:
        region = frame.crop(left, top, right - left, bottom - top)
        if region.interpretation == "cmyk":
            region = region.colourspace("srgb")
        target = pyvips.Target.new_to_descriptor(stream.fileno())
        region.pngsave_target(target, keep=0)
    except pyvips.Error as exc:
        raise ValueError("无法导出原尺寸裁剪") from exc
