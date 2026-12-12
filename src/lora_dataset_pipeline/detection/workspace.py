"""Editable configuration, reusable recipes and per-image files for the detection agent."""
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import tomllib

from ..pipeline import create_text, rename_new, slot
from ..records import encode
from ..model_config import model_settings
from .tools import parse_script

DEFAULTS = Path(__file__).with_name("defaults")
RECIPE_NAME = re.compile(r"recipe_[a-z][a-z0-9_]{0,35}")
ARTIFACT_NAME = re.compile(r"[\w-][\w. -]{0,90}\.(?:txt|md|json)")
HANDLERS = {"segment", "inspect_region", "define_tool", "workspace_file", "submit_boxes"}


def directory(path):
    if path.is_symlink():
        raise ValueError(f"工作区目录不能是符号链接：{path}")
    path.mkdir(exist_ok=True)
    return path


def read_text(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"缺少工作区文件或文件为符号链接：{path}")
    return path.read_text(encoding="utf-8")


def workspace_path(root, node):
    """Locate the node, including older single-agent workspaces, without initializing it."""
    agents = root / "agent"
    folder = agents / node
    if agents.is_symlink() or folder.is_symlink():
        raise ValueError("Agent directories cannot be symlinks")
    if node == "detect" and (agents / "agent.toml").is_file():
        return agents
    return folder


class NodeWorkspace:
    def __init__(self, root, node, defaults, handlers, required, *, read_only=False):
        self.node = node
        if read_only:
            self.path = workspace_path(root, node)
            if not self.path.exists():
                self.path = defaults
            self.files = self.path / "files"
        else:
            self._initialize(root, node, defaults)
        self._load(handlers, required)

    def _initialize(self, root, node, defaults):
        agents = directory(root / "agent")
        self.path = agents / node
        if (agents / "agent.toml").exists():
            detect_path = directory(agents / "detect")
            # Move the marker last so an interrupted upgrade can resume.
            for old in sorted(agents.iterdir(), key=lambda item: item.name == "agent.toml"):
                if old.name not in {"detect", "caption"}:
                    rename_new(old, detect_path / old.name)
        if not self.path.exists():
            with TemporaryDirectory(dir=root) as temporary:
                staged = Path(temporary) / "agent"
                shutil.copytree(defaults, staged)
                (staged / "files").mkdir()
                try:
                    rename_new(staged, self.path)
                except FileExistsError:
                    pass
        directory(self.path)
        plugin_file = self.path / "plugins.toml"
        if not plugin_file.exists():
            try:
                # Existing nodes predate package selection. Honor their original
                # segmentation switch. New nodes already copied the defaults above.
                create_text(plugin_file, "[plugins]\n")
            except FileExistsError:
                pass
        self.files = directory(self.path / "files")

    def _load(self, handlers, required):
        self.prompt = read_text(self.path / "system.md").strip()
        self.config = model_settings(tomllib.loads(read_text(self.path / "agent.toml")), self.path, self.node)
        for key, low, high in (("max_turns", 2, 32), ("max_tokens", 64, 32768)):
            value = self.config.get(key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"agent.toml: {key} 需要 {low}–{high} 的整数")
        temperature = self.config.get("temperature")
        if not self.prompt or type(temperature) not in (float, int) or not 0 <= temperature <= 2:
            raise ValueError("请检查 system.md 和 agent.toml 的模型配置")
        manifest = json.loads(read_text(self.path / "tools.json"))
        self.tools = {}
        if not isinstance(manifest, list):
            raise ValueError("tools.json 需要工具列表")
        for tool in manifest:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(fn, dict) or tool.get("type") != "function":
                raise ValueError("tools.json 需要 function 定义")
            name = fn.get("name")
            if name not in handlers or name in self.tools or not isinstance(fn.get("parameters"), dict):
                raise ValueError(f"tools.json 函数名或参数无效：{name}")
            self.tools[name] = tool
        if not required.issubset(self.tools):
            raise ValueError(f"tools.json 缺少工具：{required - self.tools.keys()}")

    def artifact(self, task, record_id, action, name="", content=""):
        folder = slot(self.files, Path(task) / str(record_id) / "placeholder").parent
        if action == "list":
            return {"files": sorted(p.name for p in folder.glob("*") if p.is_file() and not p.is_symlink())}
        if not isinstance(name, str) or not ARTIFACT_NAME.fullmatch(name):
            raise ValueError("使用单个 .txt、.md 或 .json 文件名")
        path = folder / name
        if action == "read":
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
                raise ValueError("无法读取该文件或超过 16 KiB")
            return {"name": name, "content": read_text(path)}
        if action != "write" or not isinstance(content,str) or len(content.encode()) > 16384:
            raise ValueError("工作文件每个最多 16 KiB，操作支持 list/read/write")
        if name.endswith(".json"):
            json.loads(content)
        folder.mkdir(parents=True, exist_ok=True)
        create_text(path, content)
        return {"file": str(path.relative_to(self.path))}


class Workspace(NodeWorkspace):
    def __init__(self, root, *, read_only=False):
        super().__init__(root, "detect", DEFAULTS, HANDLERS, {"submit_boxes"}, read_only=read_only)
        self.scripts = self.path / "scripts"
        if self.scripts.is_symlink():
            raise ValueError("Agent script directories cannot be symlinks")
        if not read_only:
            directory(self.scripts)
        self.scripts_by_name = self.load_scripts()

    def load_scripts(self):
        found = {}
        for path in sorted(self.scripts.glob("*.recipe")):
            if not RECIPE_NAME.fullmatch(path.stem):
                raise ValueError(f"无效的工具脚本名：{path.name}")
            found[path.stem] = "\n".join(parse_script(read_text(path)))
        return found

    def save_recipe(self, name, script, db):
        if not RECIPE_NAME.fullmatch(name):
            raise ValueError("无效脚本名")
        create_text(self.scripts / (name + ".recipe"), script + "\n")
        with db:
            db.execute("INSERT OR REPLACE INTO detection_tools VALUES (?,?)", (name, script))

        self.scripts_by_name[name] = script

    def fingerprint(self, db):
        # Learning a tool during a batch should not invalidate that batch on restart.
        # Manual additions, edits or removals do change the effective profile.
        learned = dict(db.execute("SELECT name,script FROM detection_tools"))
        current = self.scripts_by_name
        edits = {name: current.get(name) for name in current.keys() | learned.keys()
                 if current.get(name) != learned.get(name)}
        config = dict(self.config)
        config.pop("segmentation", None)
        return hashlib.sha256(encode([self.prompt, config, self.tools, edits]).encode()).hexdigest()
