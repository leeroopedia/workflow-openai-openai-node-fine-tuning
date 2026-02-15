"""Tests for training data preparation and validation."""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.prepare import validate_jsonl, prepare_training_file


class TestValidateJsonl:
    def test_valid_file(self, tmp_path: Path) -> None:
        data = tmp_path / "train.jsonl"
        data.write_text(
            json.dumps({
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            })
            + "\n"
        )
        is_valid, errors = validate_jsonl(str(data))
        assert is_valid
        assert errors == []

    def test_valid_with_system(self, tmp_path: Path) -> None:
        data = tmp_path / "train.jsonl"
        data.write_text(
            json.dumps({
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            })
            + "\n"
        )
        is_valid, errors = validate_jsonl(str(data))
        assert is_valid

    def test_missing_file(self) -> None:
        is_valid, errors = validate_jsonl("/nonexistent/file.jsonl")
        assert not is_valid
        assert len(errors) == 1

    def test_empty_file(self, tmp_path: Path) -> None:
        data = tmp_path / "empty.jsonl"
        data.write_text("")
        is_valid, errors = validate_jsonl(str(data))
        assert not is_valid

    def test_invalid_json(self, tmp_path: Path) -> None:
        data = tmp_path / "bad.jsonl"
        data.write_text("not valid json\n")
        is_valid, errors = validate_jsonl(str(data))
        assert not is_valid
        assert any("Invalid JSON" in e for e in errors)

    def test_missing_messages_key(self, tmp_path: Path) -> None:
        data = tmp_path / "no_messages.jsonl"
        data.write_text(json.dumps({"text": "hello"}) + "\n")
        is_valid, errors = validate_jsonl(str(data))
        assert not is_valid
        assert any("Missing 'messages'" in e for e in errors)

    def test_missing_assistant_message(self, tmp_path: Path) -> None:
        data = tmp_path / "no_assistant.jsonl"
        data.write_text(
            json.dumps({
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "user", "content": "Hello?"},
                ]
            })
            + "\n"
        )
        is_valid, errors = validate_jsonl(str(data))
        assert not is_valid
        assert any("assistant" in e for e in errors)

    def test_invalid_role(self, tmp_path: Path) -> None:
        data = tmp_path / "bad_role.jsonl"
        data.write_text(
            json.dumps({
                "messages": [
                    {"role": "narrator", "content": "Once upon a time"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            })
            + "\n"
        )
        is_valid, errors = validate_jsonl(str(data))
        assert not is_valid
        assert any("Invalid role" in e for e in errors)


class TestPrepareTrainingFile:
    def test_basic_preparation(self, tmp_path: Path) -> None:
        output = str(tmp_path / "output.jsonl")
        examples = [
            {"user": "What is 2+2?", "assistant": "4"},
            {"user": "Capital of France?", "assistant": "Paris"},
        ]
        result = prepare_training_file(examples, output)
        assert result == output

        lines = Path(output).read_text().strip().split("\n")
        assert len(lines) == 2

        first = json.loads(lines[0])
        assert first["messages"][0]["role"] == "user"
        assert first["messages"][1]["role"] == "assistant"

    def test_with_system_prompt(self, tmp_path: Path) -> None:
        output = str(tmp_path / "output.jsonl")
        examples = [{"user": "Hi", "assistant": "Hello!"}]
        prepare_training_file(examples, output, system_prompt="Be helpful.")

        first = json.loads(Path(output).read_text().strip())
        assert first["messages"][0]["role"] == "system"
        assert first["messages"][0]["content"] == "Be helpful."
        assert len(first["messages"]) == 3
