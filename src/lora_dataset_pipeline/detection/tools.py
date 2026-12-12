"""Local visual tools. All coordinates exposed to the model refer to the full image."""
import base64
from io import BytesIO
import math

from PIL import Image

from ..plugins.segmentation import parse_script as parse_script


def jpeg(image, edge=896):
    frame = image.copy()
    frame.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    # Pillow can carry source JPEG comments into a new image, including a subregion.
    frame.info.clear()
    data = BytesIO()
    frame.save(data, "JPEG", quality=92)
    return base64.b64encode(data.getvalue()).decode("ascii"), frame.size


def valid_box(box):
    return (isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box)
            and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)


def pixels(box, size):
    if not valid_box(box):
        raise ValueError("expected full-image integer xyxy in 0..1000, positive area")
    w, h = size
    return [box[0]*w//1000, box[1]*h//1000, math.ceil(box[2]*w/1000), math.ceil(box[3]*h/1000)]


class VisualTools:
    def __init__(self, image, bench, db, workspace, task, record_id, source_size=None):
        self.image, self.bench, self.db = image, bench, db
        self.workspace, self.task, self.record_id = workspace, task, record_id
        self.source_size = source_size or image.size
        self.base, self.size = jpeg(image)
        self.candidates = {}

    def execute(self, name, args):
        if name == "workspace_file":
            return self.workspace.artifact(self.task, self.record_id, **args), None
        if name == "inspect_region":
            box = args["box"]
            return {"window": box, "coordinates": "full-image normalized xyxy"}, jpeg(self.image.crop(pixels(box, self.image.size)), 640)[0]
        raise ValueError("unknown tool")
