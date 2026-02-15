"""Tests for configuration loading."""

import json
from pathlib import Path

import pytest

from src.utils.config import load_config, DEFAULT_CONFIG


class TestLoadConfig:
    def test_default_config(self) -> None:
        config = load_config()
        assert config["model"] == "gpt-4o-mini"
        assert config["method"]["type"] == "supervised"

    def test_load_from_file(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text("model: gpt-3.5-turbo\nsuffix: my-test\n")

        config = load_config(str(config_file))
        assert config["model"] == "gpt-3.5-turbo"
        assert config["suffix"] == "my-test"
        # Defaults should still be present for unspecified keys
        assert config["method"]["type"] == "supervised"

    def test_missing_file_uses_defaults(self) -> None:
        config = load_config("/nonexistent/config.yaml")
        assert config["model"] == DEFAULT_CONFIG["model"]

    def test_deep_merge(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "method:\n  type: dpo\nmonitoring:\n  poll_interval_seconds: 10\n"
        )
        config = load_config(str(config_file))
        assert config["method"]["type"] == "dpo"
        assert config["monitoring"]["poll_interval_seconds"] == 10
        assert config["monitoring"]["log_events"] is True  # preserved default
