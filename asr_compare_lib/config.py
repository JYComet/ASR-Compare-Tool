"""
Shared configuration loader.

All modules use a single config instance loaded from config.yaml
(and optionally config.local.yaml). Relative paths are resolved
against the project root at load time.

Usage:
    from asr_compare_lib.config import get_config
    config = get_config()
"""

import os
import threading
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_config: Optional[dict] = None
_config_lock = threading.Lock()


def get_project_root() -> str:
    return _PROJECT_ROOT


def resolve_path(path: str) -> str:
    """Resolve a path: if relative, make it absolute against project root."""
    if path and not os.path.isabs(path):
        return os.path.normpath(os.path.join(_PROJECT_ROOT, path))
    return os.path.normpath(path) if path else path


def _deep_merge(base: dict, override: dict):
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def load_config(config_path: str = None) -> dict:
    """Load YAML config, resolving all path entries to absolute.

    Args:
        config_path: Path to config.yaml. Defaults to <project_root>/config.yaml.

    Returns:
        Parsed and path-resolved config dict.
    """
    global _config

    if config_path is None:
        config_path = os.path.join(_PROJECT_ROOT, "config.yaml")

    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    # Merge config.local.yaml if present
    local_path = config_path.replace(".yaml", ".local.yaml")
    if os.path.isfile(local_path):
        with open(local_path, "r", encoding="utf-8") as f:
            local = yaml.safe_load(f) or {}
        _deep_merge(config, local)

    # Resolve all known path entries to absolute
    _resolve_config_paths(config)

    return config


def _resolve_config_paths(config: dict):
    """Resolve relative paths in the config in-place."""
    paths = config.setdefault("paths", {})

    # Standard path keys that should be resolved
    _path_keys = [
        "audio_input_dir", "output_dir",
        "firered_source_path", "firered_models_dir",
        "firered_trt_engine_dir", "temp_dir", "silero_model_dir",
        "filter_result_dir", "filter_fail_dir", "filter_log_file",
    ]
    for key in _path_keys:
        val = paths.get(key, "")
        if val:
            paths[key] = resolve_path(val)

    # Log file path
    log_file = config.get("logging", {}).get("file", "")
    if log_file and not os.path.isabs(log_file):
        config["logging"]["file"] = resolve_path(log_file)


def get_config(config_path: str = None, reload_: bool = False) -> dict:
    """Get the singleton config dict. Thread-safe, cached.

    Args:
        config_path: Path to config.yaml. Only used on first call or if reload_ is True.
        reload_: Force reload from disk.

    Returns:
        Fully resolved config dict.
    """
    global _config
    if _config is not None and not reload_:
        return _config

    with _config_lock:
        if _config is not None and not reload_:
            return _config
        _config = load_config(config_path)
        return _config


def get_path(config: dict, key: str, default: str = "") -> str:
    """Get a resolved path from config, with fallback."""
    val = config.get("paths", {}).get(key, default)
    if val:
        return resolve_path(val)
    return ""
