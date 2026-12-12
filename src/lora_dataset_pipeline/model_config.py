"""Resolve model settings once, keeping credential material out of agent state and cache keys."""
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from .deployment import file_setting, flag, path_setting, setting


class ModelSettings(dict):
    # Non-serialized references only. Secrets are read by the HTTP client.
    key_variable = None
    key_file = None


def _url(value):
    if not isinstance(value, str):
        raise ValueError("Model URL must be a string")
    value = value.strip().rstrip("/")
    if not value:
        return ""
    try:
        parts = urlsplit(value)
        valid = (parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
                 and parts.username is None and not parts.query and not parts.fragment
                 and not any(char.isspace() for char in value))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Use an HTTP(S) model URL without credentials, query or fragment")
    return value


def _credentials(result, prefix):
    """A shell endpoint override must not redirect a key from another deployment."""
    direct = prefix + "_API_KEY"
    file = direct + "_FILE"
    if os.getenv(direct):
        result.key_variable = direct
    elif os.getenv(file):
        result.key_file = path_setting(file)
    else:
        saved = file_setting(prefix + "_BASE_URL")
        if prefix in {"CAPTION", "DETECT"} and not saved:
            saved = file_setting("LLM_BASE_URL") or file_setting("BASALT_BASE_URL") or file_setting("OPENAI_BASE_URL")
        if saved and _url(saved) != result["base_url"]:
            return False
        if setting(direct) and setting(file):
            raise ValueError(f"Use only one of {direct} and {file}")
        if setting(direct):
            result.key_variable = direct
        elif setting(file):
            result.key_file = path_setting(file)
        else:
            return False
    return True


def observer_prefix(prefix):
    if (not isinstance(prefix, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", prefix)
            or prefix in {"LLM", "LORA", "BASALT", "OPENAI", "DETECT", "CAPTION"}):
        raise ValueError("Use a dedicated uppercase env_prefix for each vision model")
    return prefix


def observer_settings(prefix):
    """Keep each auxiliary model independent of all primary model settings."""
    observer_prefix(prefix)
    result = ModelSettings(model=(setting(prefix + "_MODEL") or "").strip(),
                           base_url=_url(setting(prefix + "_BASE_URL") or ""))
    if not result["model"] or not result["base_url"]:
        raise ValueError(f"Configure {prefix}_BASE_URL and {prefix}_MODEL in .env")
    thinking = flag(prefix + "_ENABLE_THINKING")
    if thinking is not None:
        result["enable_thinking"] = thinking
    if os.getenv(prefix + "_API_KEY") and os.getenv(prefix + "_API_KEY_FILE"):
        raise ValueError(f"Use only one of {prefix}_API_KEY and {prefix}_API_KEY_FILE")
    _credentials(result, prefix)
    return result


def model_settings(config, directory=None, node=None):
    if isinstance(config, ModelSettings):
        return config
    result = ModelSettings(config)
    if "api_key" in config:
        raise ValueError("Keep API keys in .env, never in agent.toml")
    original = _url(config.get("base_url", ""))
    legacy_key = result.pop("api_key_file", None)
    # Explicit shell endpoints override shared file settings, including legacy aliases.
    providers = ("LLM", "BASALT", "OPENAI")
    shared = next((p for p in providers if os.getenv(p+"_BASE_URL")), None)
    shared = shared or next((p for p in providers if setting(p+"_BASE_URL")), None)
    common = _url(setting(shared+"_BASE_URL")) if shared else original
    prefix = node.upper() if node else None
    local_url = setting(prefix+"_BASE_URL") if prefix else None
    result["base_url"] = _url(local_url) if local_url else common
    same_endpoint = common == result["base_url"]
    model = ((setting(prefix+"_MODEL") if prefix else None) or os.getenv("LLM_MODEL")
             or os.getenv("LORA_MODEL") or setting("LLM_MODEL") or setting("LORA_MODEL")
             or config.get("model", ""))
    if not isinstance(model, str):
        raise ValueError("Model ID must be a string")
    result["model"] = model.strip()

    thinking = flag(prefix+"_ENABLE_THINKING") if prefix else None
    if thinking is None and same_endpoint:
        thinking = flag("LLM_ENABLE_THINKING")
    if thinking is not None:
        result["enable_thinking"] = thinking
    elif shared == "BASALT" and same_endpoint:
        result.setdefault("enable_thinking", False)
    if "enable_thinking" in result and type(result["enable_thinking"]) is not bool:
        raise ValueError("enable_thinking must be a boolean")

    if prefix and _credentials(result, prefix):
        return result
    if same_endpoint:
        if shared:
            if _credentials(result, shared):
                return result
        else:
            # Old node files can still define a URL without an environment provider.
            legacy = "OPENAI" if original == "https://api.openai.com/v1" else "BASALT"
            if _credentials(result, "LLM") or _credentials(result, legacy):
                return result
    if original and original == result["base_url"] and legacy_key is not None:
        if not isinstance(legacy_key, str) or not legacy_key.strip():
            raise ValueError("api_key_file must name a file")
        result.key_file = str((directory or Path.cwd()) / Path(legacy_key).expanduser())
    return result


def api_token(config):
    token = setting(config.key_variable) if config.key_variable else None
    if config.key_file:
        try:
            path = Path(config.key_file)
            if not path.is_file():
                raise OSError
            token = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError, RuntimeError, ValueError):
            raise ValueError("Cannot read API key file") from None
    if token is not None and (not token or not token.isascii() or not token.isprintable()):
        raise ValueError("Invalid API key")
    return token


def require_model(config):
    if not config["base_url"] or not config["model"]:
        raise ValueError("The primary agent requires LLM_BASE_URL and LLM_MODEL in .env "
                         "(or equivalent node settings). Auxiliary plugins cannot replace it.")
