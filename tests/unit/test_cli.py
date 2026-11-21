"""Unit tests for YOK AI 2.0 CLI module."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from yok_ai import __version__
from yok_ai.cli import cli
from yok_ai.llm.exceptions import LLMConnectionError
from yok_ai.llm.schemas import ChatMessage, ChatResponse, ModelInfo, Role


class TestCliGeneral:
    """Test general CLI options."""

    def test_version_command(self) -> None:
        """Verify 'yok --version' outputs the correct version."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert f"version {__version__}" in result.output

    def test_help_command(self) -> None:
        """Verify 'yok --help' displays usage and registered commands."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "info" in result.output
        assert "doctor" in result.output
        assert "models" in result.output
        assert "ask" in result.output
        assert "YOK AI 2.0" in result.output


class TestCliInfoCommand:
    """Test 'yok info' command and overrides."""

    def test_info_defaults(self) -> None:
        """Verify 'yok info' displays default configuration values."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info"])
        assert result.exit_code == 0
        assert "YOK AI v2.0.0" in result.output
        assert "qwen2.5-coder:3b" in result.output
        assert "http://127.0.0.1:11434" in result.output
        assert "20" in result.output
        assert "120" in result.output

    def test_info_model_override(self) -> None:
        """Verify 'yok info --model' overrides model name."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info", "--model", "custom-model:7b"])
        assert result.exit_code == 0
        assert "custom-model:7b" in result.output

    def test_info_workspace_override(self, tmp_path: Path) -> None:
        """Verify 'yok info --workspace' overrides workspace directory."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info", "--workspace", str(tmp_path)])
        assert result.exit_code == 0
        assert str(tmp_path.resolve()) in result.output

    def test_info_invalid_workspace_fails(self, tmp_path: Path) -> None:
        """Verify 'yok info --workspace' exits with error code on nonexistent directory."""
        nonexistent = tmp_path / "does_not_exist"
        runner = CliRunner()
        result = runner.invoke(cli, ["info", "--workspace", str(nonexistent)])
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_info_invalid_model_fails(self) -> None:
        """Verify 'yok info --model' fails on empty model."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info", "--model", "   "])
        assert result.exit_code != 0
        assert "Model name cannot be empty" in result.output


class TestCliDoctorCommand:
    """Test 'yok doctor' command."""

    def test_doctor_success_current_workspace(self) -> None:
        """Verify 'yok doctor' passes in current valid environment."""
        runner = CliRunner()
        result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "[PASS] Python Version:" in result.output
        assert "[PASS] Workspace Directory:" in result.output
        assert "[PASS] Configuration Model:" in result.output
        assert "[INFO] Ollama Connectivity:  Not checked" in result.output
        assert "healthy and ready" in result.output

    def test_doctor_with_valid_workspace_flag(self, tmp_path: Path) -> None:
        """Verify 'yok doctor --workspace' passes with a valid custom workspace."""
        runner = CliRunner()
        result = runner.invoke(cli, ["doctor", "--workspace", str(tmp_path)])
        assert result.exit_code == 0
        assert str(tmp_path.resolve()) in result.output
        assert "healthy and ready" in result.output

    def test_doctor_with_invalid_workspace_fails(self, tmp_path: Path) -> None:
        """Verify 'yok doctor --workspace' fails with nonexistent workspace."""
        nonexistent = tmp_path / "missing_dir"
        runner = CliRunner()
        result = runner.invoke(cli, ["doctor", "--workspace", str(nonexistent)])
        assert result.exit_code != 0
        assert "[FAIL] Workspace Directory:" in result.output
        assert "detected environment issues" in result.output

    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_doctor_check_ollama_success(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok doctor --check-ollama' passes when server and model are ready."""
        mock_instance = mock_client_cls.return_value.__enter__.return_value
        mock_instance.list_models.return_value = [ModelInfo(name="qwen2.5:3b")]
        mock_instance.is_model_available.return_value = True

        runner = CliRunner()
        result = runner.invoke(cli, ["doctor", "--check-ollama"])
        assert result.exit_code == 0
        assert "[PASS] Ollama Reachability:" in result.output
        assert "[PASS] Configured Model:" in result.output
        assert "healthy and ready" in result.output

    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_doctor_check_ollama_server_offline_fails(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok doctor --check-ollama' fails when Ollama server is offline."""
        from yok_ai.llm.exceptions import LLMConnectionError

        mock_instance = mock_client_cls.return_value.__enter__.return_value
        mock_instance.list_models.side_effect = LLMConnectionError("Connection refused")

        runner = CliRunner()
        result = runner.invoke(cli, ["doctor", "--check-ollama"])
        assert result.exit_code != 0
        assert "[FAIL] Ollama Reachability:" in result.output
        assert "detected environment issues" in result.output

    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_doctor_check_ollama_model_missing_fails(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok doctor --check-ollama' fails when configured model is missing."""
        mock_instance = mock_client_cls.return_value.__enter__.return_value
        mock_instance.list_models.return_value = [ModelInfo(name="other-model:latest")]
        mock_instance.is_model_available.return_value = False

        runner = CliRunner()
        result = runner.invoke(cli, ["doctor", "--check-ollama"])
        assert result.exit_code != 0
        assert "[FAIL] Configured Model:" in result.output
        assert "detected environment issues" in result.output


class TestCliModelsCommand:
    """Test 'yok models' command."""

    @patch("yok_ai.cli.OllamaClient")
    def test_models_success(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok models' displays model listing."""
        mock_instance = mock_client_cls.return_value
        mock_instance.list_models.return_value = [
            ModelInfo(
                name="qwen2.5-coder:3b",
                size=1929912626,
                modified_at="2026-11-17T18:59:43.222Z",
            ),
            ModelInfo(
                name="qwen2.5:3b",
                size=1929912432,
                modified_at="2026-09-24T15:58:22.973Z",
            ),
        ]

        runner = CliRunner()
        result = runner.invoke(cli, ["models"])
        assert result.exit_code == 0
        assert "qwen2.5-coder:3b" in result.output
        assert "qwen2.5:3b" in result.output
        assert "1.8 GB" in result.output

    @patch("yok_ai.cli.OllamaClient")
    def test_models_empty(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok models' handles empty model repository."""
        mock_instance = mock_client_cls.return_value
        mock_instance.list_models.return_value = []

        runner = CliRunner()
        result = runner.invoke(cli, ["models"])
        assert result.exit_code == 0
        assert "No models found" in result.output

    @patch("yok_ai.cli.OllamaClient")
    def test_models_connection_failure(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok models' handles connection failure cleanly."""
        mock_instance = mock_client_cls.return_value
        mock_instance.list_models.side_effect = LLMConnectionError("Server unreachable")

        runner = CliRunner()
        result = runner.invoke(cli, ["models"])
        assert result.exit_code != 0
        assert "Error connecting to Ollama" in result.output


class TestCliAskCommand:
    """Test 'yok ask' command."""

    @patch("yok_ai.cli.OllamaClient")
    def test_ask_success(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok ask' sends prompt and outputs response content."""
        mock_instance = mock_client_cls.return_value
        mock_instance.is_model_available.return_value = True
        mock_instance.chat.return_value = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="A decorator is a design pattern in Python.",
            ),
            done=True,
        )

        runner = CliRunner()
        result = runner.invoke(cli, ["ask", "Explain Python decorators"])
        assert result.exit_code == 0
        assert "A decorator is a design pattern in Python." in result.output

    def test_ask_empty_prompt_fails(self) -> None:
        """Verify 'yok ask' fails on whitespace prompt."""
        runner = CliRunner()
        result = runner.invoke(cli, ["ask", "   "])
        assert result.exit_code != 0
        assert "Prompt cannot be empty" in result.output

    @patch("yok_ai.cli.OllamaClient")
    def test_ask_model_missing_fails_actionably(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok ask' displays actionable message when model is missing."""
        mock_instance = mock_client_cls.return_value
        mock_instance.is_model_available.return_value = False

        runner = CliRunner()
        result = runner.invoke(cli, ["ask", "Hello", "--model", "nonexistent-model"])
        assert result.exit_code != 0
        assert "is not installed on Ollama server" in result.output
        assert "ollama pull nonexistent-model" in result.output

    @patch("yok_ai.cli.OllamaClient")
    def test_ask_connection_error_fails(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok ask' exits with error code when Ollama connection fails."""
        mock_instance = mock_client_cls.return_value
        mock_instance.is_model_available.return_value = True
        mock_instance.chat.side_effect = LLMConnectionError("Connection refused")

        runner = CliRunner()
        result = runner.invoke(cli, ["ask", "Hello"])
        assert result.exit_code != 0
        assert "Connection refused" in result.output


class TestCliRunCommand:
    """Test 'yok run' command."""

    def test_run_empty_task_fails(self) -> None:
        """Verify 'yok run' fails on whitespace task."""
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "   "])
        assert result.exit_code != 0
        assert "Task prompt cannot be empty" in result.output

    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_run_model_missing_fails(self, mock_client_cls: MagicMock) -> None:
        """Verify 'yok run' fails when model is missing on Ollama server."""
        mock_instance = mock_client_cls.return_value
        mock_instance.is_model_available.return_value = False

        runner = CliRunner()
        result = runner.invoke(cli, ["run", "Do task", "--model", "missing_model:latest"])
        assert result.exit_code != 0
        assert "is not installed on Ollama server" in result.output

    @patch("yok_ai.agent.controller.ReActAgent")
    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_run_success(
        self,
        mock_client_cls: MagicMock,
        mock_agent_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Verify 'yok run' executes task and prints summary."""
        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.agent.state import AgentState

        mock_client = mock_client_cls.return_value
        mock_client.is_model_available.return_value = True

        evidence = VerificationEvidence(
            files_created={"main.py"},
            tests_passed=True,
            test_commands_run=["pytest"],
            verification_status="VERIFIED",
        )
        mock_agent = mock_agent_cls.return_value
        mock_agent.run.return_value = AgentRunResult(
            task="Create main.py",
            workspace=str(tmp_path),
            final_state=AgentState.COMPLETED,
            step_count=2,
            max_steps=10,
            final_message="Created and verified main.py.",
            evidence=evidence,
        )

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Create main.py", "--workspace", str(tmp_path), "--auto-approve"],
        )

        assert result.exit_code == 0
        assert "YOK AI 2.0 Autonomous Agent" in result.output
        assert "Final State:         COMPLETED (VERIFIED)" in result.output
        assert "Files Created:       main.py" in result.output
        assert "Tests:               PASSED" in result.output
        assert "Created and verified main.py." in result.output
