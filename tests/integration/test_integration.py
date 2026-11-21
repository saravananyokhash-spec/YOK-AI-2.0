"""Integration tests for YOK AI 2.0 foundation components."""

import json
from pathlib import Path

from click.testing import CliRunner

from yok_ai.cli import cli
from yok_ai.config import AppConfig
from yok_ai.logging_config import setup_logging


def test_config_and_logging_in_workspace(tmp_path: Path) -> None:
    """Verify configuration and logging operate cleanly together within a target workspace."""
    workspace = tmp_path / "custom_ws"
    workspace.mkdir()
    log_file = workspace / "logs" / "agent.jsonl"

    config = AppConfig(
        model="qwen2.5-coder:3b",
        ollama_base_url="http://127.0.0.1:11434",
        max_steps=10,
        request_timeout=30.0,
        workspace=workspace,
    )
    assert config.workspace == workspace.resolve()

    logger = setup_logging(log_file=log_file)
    logger.info(
        "Initializing agent in workspace",
        extra={"model": config.model, "workspace": str(config.workspace)},
    )

    assert log_file.exists()
    record = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert record["message"] == "Initializing agent in workspace"
    assert record["model"] == "qwen2.5-coder:3b"
    assert record["workspace"] == str(workspace.resolve())


def test_cli_runner_with_isolated_filesystem(tmp_path: Path) -> None:
    """Verify CLI commands operate seamlessly inside an isolated workspace."""
    runner = CliRunner()
    result = runner.invoke(cli, ["info", "--workspace", str(tmp_path)])
    assert result.exit_code == 0
    assert str(tmp_path.resolve()) in result.output

    doctor_result = runner.invoke(cli, ["doctor", "--workspace", str(tmp_path)])
    assert doctor_result.exit_code == 0
    assert "[PASS]" in doctor_result.output
