"""Acceptance tests verifying Phase 2.1 deliverables."""

import json
import logging
from pathlib import Path

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

import yok_ai
from yok_ai.cli import cli
from yok_ai.config import AppConfig
from yok_ai.logging_config import setup_logging


def test_acceptance_version() -> None:
    """Acceptance: YOK AI package version must be 2.0.0."""
    assert yok_ai.__version__ == "2.0.0"

    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "2.0.0" in result.output


def test_acceptance_default_configuration() -> None:
    """Acceptance: Default AppConfig must match exact specification."""
    config = AppConfig()
    assert config.model == "qwen2.5-coder:3b"
    assert config.ollama_base_url == "http://127.0.0.1:11434"
    assert config.max_steps == 20
    assert config.request_timeout == 120.0
    assert config.workspace == Path.cwd().resolve()


def test_acceptance_immutability_and_safety() -> None:
    """Acceptance: AppConfig must be immutable and reject unknown fields."""
    config = AppConfig()
    with pytest.raises(ValidationError):
        config.model = "other"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        AppConfig(forbidden_key="value")  # type: ignore[call-arg]


def test_acceptance_cli_commands() -> None:
    """Acceptance: CLI must support info and doctor with accurate reports."""
    runner = CliRunner()

    info_res = runner.invoke(cli, ["info"])
    assert info_res.exit_code == 0
    assert "YOK AI v2.0.0" in info_res.output
    assert "qwen2.5-coder:3b" in info_res.output
    assert "http://127.0.0.1:11434" in info_res.output

    doctor_res = runner.invoke(cli, ["doctor"])
    assert doctor_res.exit_code == 0
    assert "[PASS] Python Version:" in doctor_res.output
    assert "[PASS] Workspace Directory:" in doctor_res.output
    assert "[PASS] Configuration Model:" in doctor_res.output
    assert "[INFO] Ollama Connectivity:  Not checked" in doctor_res.output


def test_acceptance_structured_logging(tmp_path: Path) -> None:
    """Acceptance: Structured logging produces valid UTF-8 JSON Lines with timestamps."""
    log_file = tmp_path / "acceptance.jsonl"
    logger = setup_logging(log_file=log_file, level=logging.INFO)

    logger.info("Acceptance test record")

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8").strip()
    record = json.loads(content)
    assert record["message"] == "Acceptance test record"
    assert record["level"] == "INFO"
    assert record["logger"] == "yok_ai"
    assert "timestamp" in record
