"""Discover plugin deployment variables without loading scripts, clients or weights."""
from ..deployment import setting
from ..detection.workspace import workspace_path
from .catalog import load_plugins
from .providers import env_fields


def fields(providers):
    required, optional = set(), set()
    for _, config, _ in providers:
        needs, options = env_fields(config)
        required.update(needs)
        optional.update(options)
    return required, optional - required


def plugin_template(root):
    providers = (entry for node in ("detect", "caption")
                 for entry in load_plugins(workspace_path(root, node) / "plugins.toml"))
    required, optional = fields(providers)
    sections = []
    for title, names in (("Required by enabled plugins · 已启用插件必填", required),
                         ("Optional · 按需填写", optional)):
        if names:
            sections.append(f"# {title}\n" + "".join(f"{name}=\n" for name in sorted(names)))
    return "\n".join(sections)


class MissingPluginSettings(ValueError):
    """Include only validated variable names in CLI errors and doctor output."""


def require_plugin_settings(providers):
    required, _ = fields(providers)
    missing = sorted(name for name in required if not setting(name))
    if missing:
        raise MissingPluginSettings("Missing plugin variables in .env: " + ", ".join(missing))
