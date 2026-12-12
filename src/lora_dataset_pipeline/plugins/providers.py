"""Connect manifest entries to tool providers. Only trusted bundled code runs in-process."""
from .registry import plugin_env, resolve_plugin
from .segmentation import SegmentationProvider, TypedSegmentationProvider
from .operations import ImageOpsProvider
from .transports import check_transport, open_transport
from .vision import VisionObserver, VisionProvider


def is_worker(config):
    return config.get("kind") == "builtin" and config.get("provider") == "segmentation"


def env_fields(config):
    if config.get("kind") == "builtin" and config.get("provider") == "image-ops":
        return ImageOpsProvider.env_fields(config)
    if config.get("kind") == "vision":
        return VisionObserver.env_fields(config)
    if is_worker(config):
        return SegmentationProvider.env_fields(config)
    if config.get("kind") not in ("function", "mcp-stdio", "mcp-http", "http"):
        raise ValueError("Unknown plugin adapter")
    names = set()
    resolve_plugin(config, references=names)
    return names, set()


def activate(registry, resources, alias, config, directory, root, *,
             profile=None, bench=None, inline=False, offline=False):
    """Offline checks never launch a worker, run a script or contact a tool server."""
    if config.get("kind") == "vision":
        registry.add(alias, VisionProvider(None if inline else directory, config))
    elif config.get("kind") == "builtin" and config.get("provider") == "image-ops":
        operations = ImageOpsProvider(directory, config)
        if not offline:
            registry.add(alias, operations)
    elif is_worker(config):
        provider = SegmentationProvider(directory, root, config, profile=profile, bench=bench)
        resources.callback(provider.close)
        if offline or not provider.available:
            return
        if getattr(profile, "node", None) == "detect":
            registry.sessions.append(provider)
            registry.signature.append([alias, config, provider.revision])
        registry.add(alias, TypedSegmentationProvider(provider))
    elif offline:
        plugin_env(config)
        resolved = resolve_plugin(config)
        check_transport(directory, resolved, inline=inline)
    else:
        registry.add(alias, resources.enter_context(open_transport(directory, config)))
