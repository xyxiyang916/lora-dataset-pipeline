"""User-editable target definitions and their portable directory names."""
from collections.abc import Mapping
import hashlib
import re
import tomllib

import yaml

from ..pipeline import create_text
from .workspace import read_text


TEMPLATE = """# 每个目标使用一个 name 和一个 description。取消下方示例的注释即可启用。
targets:
  # - name: 咖啡碟
  #   description: |-
  #     框住咖啡杯下方完整的碟子，包括可见的碟沿。
  #     排除旁边独立的餐盘。多个碟子分别框选。
"""


class TargetLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.value in seen:
                raise ValueError(f"targets.yaml 第 {key.start_mark.line + 1} 行：键重复或无效")
            seen.add(key.value)
        return super().construct_mapping(node, deep=deep)


def validate(entries):
    targets = {}
    folders = {}
    for where, name, description in entries:
        if not isinstance(name, str) or not isinstance(description, str):
            raise ValueError(f"{where}：name 和 description 必须为文本")
        name = name.strip()
        description = description.strip()
        if not name or len(name) > 1000 or len(name.splitlines()) != 1 or not description:
            raise ValueError(f"{where}：名称须为 1–1000 字的单行文本，描述不能为空")
        if name in targets and targets[name] != description:
            raise ValueError(f"{where}：目标名称“{name}”对应多个描述")
        folder = folder_name(name).casefold()
        if folder in folders and folders[folder] != name:
            raise ValueError(f"{where}：目标目录名冲突")
        folders[folder] = name
        targets[name] = description
    return targets


def legacy_toml_targets(root):
    path = root / "targets.toml"
    if not path.exists() and not path.is_symlink():
        return {}
    lines = tomllib.loads(read_text(path).removeprefix("\ufeff")).get("targets")
    if not isinstance(lines, list) or not all(isinstance(s, str) and len(s.strip().splitlines()) == 1
                                              and not s.strip().startswith("#") for s in lines):
        raise ValueError("旧 targets.toml 需要 targets 单行文本数组")
    entries = []
    for index, line in enumerate(lines, 1):
        text = line.strip()
        parts = re.split("[:：]", text, maxsplit=1)
        if len(parts) == 1:
            name = description = text
        else:
            name, description = (part.strip() for part in parts)
            if name.startswith("{") and name.endswith("}") and description.startswith("{") and description.endswith("}"):
                name, description = name[1:-1], description[1:-1]
        entries.append((f"{path.name} 第 {index} 项", name, description))
    return validate(entries)


def config_file(root):
    path = root / "targets.yaml"
    if not path.exists() and not path.is_symlink():
        targets = legacy_toml_targets(root)
        content = TEMPLATE
        if targets:
            rows = [{"name": name, "description": desc} for name, desc in targets.items()]
            content = yaml.safe_dump({"targets": rows}, allow_unicode=True, sort_keys=False, width=120)
        try:
            create_text(path, content)
        except FileExistsError:
            pass
    return path


def read_targets(root, *, read_only=False):
    path = root / "targets.yaml" if read_only else config_file(root)
    if read_only and not path.exists() and not path.is_symlink():
        return legacy_toml_targets(root)
    try:
        document = yaml.load(read_text(path), Loader=TargetLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}：{exc}") from exc
    if not isinstance(document, dict) or set(document) != {"targets"}:
        raise ValueError(f"{path}：顶层需要 targets 列表")
    rows = document["targets"]
    if rows is None:
        return {}
    if not isinstance(rows, list):
        raise ValueError(f"{path}：targets 需要是列表")
    entries = []
    for index, row in enumerate(rows, 1):
        where = f"{path.name} 第 {index} 项"
        if not isinstance(row, dict) or set(row) != {"name", "description"}:
            raise ValueError(f"{where}：每项目标需要 name 和 description 两个字段")
        entries.append((where, row["name"], row["description"]))
    return validate(entries)


def target_map(root, targets):
    if targets is None:
        return read_targets(root)
    if isinstance(targets, Mapping):
        return targets
    return {name: name for name in targets}


def folder_name(target):
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "＿", target).rstrip(" .")
    reserved = re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", safe, re.I)
    if safe == target and not reserved and len(safe.encode()) <= 240:
        return safe
    prefix = safe.encode()[:210].decode(errors="ignore") or "目标"
    return prefix + "～" + hashlib.sha256(target.encode()).hexdigest()[:16]
