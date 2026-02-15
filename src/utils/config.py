"""
Configuration loader for the fine-tuning workflow.

Reads YAML configuration files and merges them with CLI overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "model": "gpt-4o-mini",
    "suffix": None,
    "seed": None,
    "method": {
        "type": "supervised",
        "hyperparameters": {
            "n_epochs": "auto",
            "batch_size": "auto",
            "learning_rate_multiplier": "auto",
        },
    },
    "monitoring": {
        "poll_interval_seconds": 5,
        "log_events": True,
    },
}


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load workflow configuration from a YAML file.

    If no path is provided, returns the default configuration.
    File values are merged on top of defaults, so you only need to
    specify the keys you want to override.

    Args:
        config_path: Path to a YAML configuration file.

    Returns:
        Merged configuration dictionary.
    """
    config = DEFAULT_CONFIG.copy()

    if config_path is None:
        logger.info("Using default configuration")
        return config

    path = Path(config_path)
    if not path.exists():
        logger.warning("Config file %s not found, using defaults", config_path)
        return config

    with open(path, "r") as f:
        file_config = yaml.safe_load(f) or {}

    config = _deep_merge(config, file_config)
    logger.info("Loaded configuration from %s", config_path)
    return config


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
