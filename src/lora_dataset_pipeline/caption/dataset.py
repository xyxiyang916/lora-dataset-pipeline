"""Caption publication and cache reconciliation for registered crops."""
from contextlib import ExitStack
import hashlib
import json

from .. import records
from ..plugins.registry import open_plugins
from ..images import read_view
from ..detection.agent import Basalt
from ..detection.outputs import atomic_file
from ..detection.targets import target_map
from ..pipeline import DB_NAME, exclusive_run, existing_signature, initialize, slot
from .agent import CaptionWorkspace, describe_crop


def caption_crops(root, targets=None, chat=None):
    initialize(root)
    selected = target_map(root, targets)
    counts = dict(written=0, reused=0, restored=0, errors=0)
    with exclusive_run(root), records.database(root / DB_NAME) as db, ExitStack() as resources:
        profile = CaptionWorkspace(root)
        if not selected:
            return counts
        plugins = resources.enter_context(open_plugins(profile.path, profile=profile))
        profile.revision = plugins.revision(profile.revision)
        source_key = source_image = None
        for row in db.execute("""SELECT c.* FROM crop_files c LEFT JOIN focus_results f
                ON f.source=c.source AND f.target=c.target
                WHERE c.bucket='output' AND c.signature IS NOT NULL AND (f.source IS NULL OR f.policy IS NOT NULL)
                ORDER BY c.source,c.target,c.path"""):
            if row["target"] not in selected:
                continue
            name = row["target"]
            description = selected[name]
            revision = profile.revision if description == name else hashlib.sha256(
                records.encode([profile.revision, name, description]).encode()).hexdigest()
            key = row["path"]
            previous = db.execute("SELECT * FROM crop_captions WHERE path=?", (key,)).fetchone()
            try:
                if (row["target_description"] or name) != description:
                    raise ValueError("目标描述已修改，请执行 detect 或 run 更新定位框")
                crop = slot(root / "output", key)
                sidecar = crop.with_suffix(".txt")
                source = slot(root / "input", row["source"])
                source_sha, box = row["fingerprint"].split(":", 1)
                source_sig = existing_signature(source)
                quality = db.execute("""SELECT state,signature,sha256 FROM processing_records
                    WHERE relative_path=? ORDER BY id DESC LIMIT 1""", (row["source"],)).fetchone()
                if (not quality or quality["state"] != "kept" or source.is_symlink()
                        or quality["signature"] != records.encode(source_sig) or quality["sha256"] != source_sha):
                    raise ValueError("原图与质量记录不一致，请执行 run")
                if crop.is_symlink() or row["signature"] != records.encode(existing_signature(crop)):
                    raise ValueError("裁剪文件与处理记录不一致")
                if sidecar.is_symlink():
                    raise ValueError("标注路径是符号链接")
                cached = previous and previous["caption"]
                if sidecar.exists() and (not cached or sidecar.read_bytes() != (cached+"\n").encode()):
                    raise ValueError("同名 TXT 已存在且与生成记录不符")
                if cached and previous["revision"] == revision and previous["fingerprint"] == row["fingerprint"]:
                    caption = cached
                    counter = "reused" if sidecar.exists() else "restored"
                else:
                    if source_key != (row["source"],source_sha):
                        with source.open("rb") as stream:
                            if hashlib.file_digest(stream,"sha256").hexdigest() != source_sha:
                                raise ValueError("原图内容与裁剪记录不一致")
                            source_image = read_view(stream)
                        source_key = row["source"],source_sha
                    if chat is None:
                        chat = Basalt(profile.config)
                    file_id = hashlib.sha256(records.encode([key,row["fingerprint"],revision]).encode()).hexdigest()[:24]
                    with crop.open("rb") as stream:
                        crop_view = read_view(stream)
                    caption, trace = describe_crop(
                        profile, chat, source_image.frame, crop_view.frame, name, json.loads(box), file_id,
                        description, plugins, source_size=source_image.source_size, crop_size=crop_view.source_size)
                    del crop_view
                    if (source_sig != existing_signature(source)
                            or row["signature"] != records.encode(existing_signature(crop))):
                        raise ValueError("图像在打标期间发生变化")
                    # Preserve a manual edit made during a long model call.
                    if sidecar.is_symlink() or (sidecar.exists() and
                            (not cached or sidecar.read_bytes() != (cached+"\n").encode())):
                        raise ValueError("标注文件在打标期间发生变化")
                    sidecar.unlink(missing_ok=True)
                    with db:
                        db.execute("""INSERT OR REPLACE INTO crop_captions
                            (path,revision,fingerprint,caption,trace) VALUES (?,?,?,?,?)""",
                            (key,revision,row["fingerprint"],caption,records.encode({**trace, "target":name, "target_description":description})))
                    counter = "written"
                if counter != "reused":
                    with atomic_file(sidecar) as stream:
                        stream.write((caption+"\n").encode())
                if previous and previous["error"]:
                    with db:
                        db.execute("UPDATE crop_captions SET error=NULL WHERE path=?", (key,))
                counts[counter] += 1
            except (OSError,RuntimeError,ValueError,TypeError,KeyError,IndexError) as exc:
                with db:
                    db.execute("""INSERT INTO crop_captions(path,error) VALUES (?,?)
                        ON CONFLICT(path) DO UPDATE SET error=excluded.error""", (key,str(exc)[:800]))
                counts["errors"] += 1
    return counts
