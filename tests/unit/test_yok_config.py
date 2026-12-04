"""Unit tests for YOK AI 2.0 centralized persistent configuration system.

Verifies:
1. Default configuration loading and persistence.
2. Dotted key access, get and list commands.
3. Persistent setting updates (set command) across models, execution, verification, and agents.
4. Rejection of invalid configuration keys.
5. Rejection of invalid types and values.
6. CLI argument precedence over persistent configuration values.
7. Configuration reset with confirmation and --yes bypass.
8. Preservation of existing configuration without overwrite.
9. Shell authorization safety (auto_approve default is False).
10. Atomic write integrity and TOML format conformance.
"""

import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from yok_ai.cli import cli
from yok_ai.config import (
    SUPPORTED_CONFIG_KEYS,
    YokConfig,
    get_config_value,
    list_config_values,
    load_config,
    load_or_create_config,
    reset_config,
    set_config_value,
)


@pytest.fixture
def temp_config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fixture providing an isolated temporary configuration file path."""
    cfg_file = tmp_path / "config.toml"
    monkeypatch.setenv("YOK_CONFIG_PATH", str(cfg_file))
    return cfg_file


class TestYokConfigDefaults:
    """Test default values and schema of YokConfig."""

    def test_default_values(self) -> None:
        """Verify default values across all sections."""
        config = YokConfig()
        assert config.models.provider == "ollama"
        assert config.models.planner == "qwen3:4b"
        assert config.models.coder == "qwen2.5-coder:7b"

        assert config.execution.max_steps == 30
        assert config.execution.default_mode == "single"
        assert config.execution.auto_approve is False

        assert config.verification.enabled is True
        assert config.verification.require_behavioral_checks is True

        assert config.agents.requirements is True
        assert config.agents.architect is True
        assert config.agents.developer is True
        assert config.agents.qa is True
        assert config.agents.debugger is True
        assert config.agents.documentation is True

    def test_load_or_create_config_creates_file(self, temp_config_path: Path) -> None:
        """Verify load_or_create_config creates file when it does not exist."""
        assert not temp_config_path.exists()
        cfg = load_or_create_config(temp_config_path)
        assert temp_config_path.exists()
        assert cfg.models.provider == "ollama"

        # Verify it is valid TOML
        with open(temp_config_path, "rb") as f:
            data = tomllib.load(f)
        assert data["models"]["planner"] == "qwen3:4b"
        assert data["execution"]["max_steps"] == 30
        assert data["execution"]["auto_approve"] is False

    def test_existing_config_is_preserved(self, temp_config_path: Path) -> None:
        """Verify that existing configuration is loaded and not overwritten."""
        custom_toml = (
            "[models]\n"
            'provider = "ollama"\n'
            'planner = "custom-planner:latest"\n'
            'coder = "custom-coder:latest"\n\n'
            "[execution]\n"
            "max_steps = 45\n"
            'default_mode = "dual"\n'
            "auto_approve = true\n\n"
            "[verification]\n"
            "enabled = false\n"
            "require_behavioral_checks = false\n\n"
            "[agents]\n"
            "requirements = true\n"
            "architect = false\n"
            "developer = true\n"
            "qa = false\n"
            "debugger = true\n"
            "documentation = false\n"
        )
        temp_config_path.write_text(custom_toml, encoding="utf-8")

        loaded = load_or_create_config(temp_config_path)
        assert loaded.models.planner == "custom-planner:latest"
        assert loaded.execution.max_steps == 45
        assert loaded.execution.default_mode == "dual"
        assert loaded.execution.auto_approve is True
        assert loaded.verification.enabled is False
        assert loaded.agents.architect is False


class TestYokConfigPersistence:
    """Test get, set, reset, and atomic updates."""

    def test_set_and_get_value(self, temp_config_path: Path) -> None:
        """Verify updating a setting persists to disk and can be retrieved."""
        set_config_value("models.planner", "deepseek-r1:7b", temp_config_path)
        val = get_config_value("models.planner", temp_config_path)
        assert val == "deepseek-r1:7b"

        # Re-read raw TOML from disk
        with open(temp_config_path, "rb") as f:
            disk_data = tomllib.load(f)
        assert disk_data["models"]["planner"] == "deepseek-r1:7b"

    def test_set_integer_value(self, temp_config_path: Path) -> None:
        """Verify integer field validation and persistence."""
        set_config_value("execution.max_steps", "50", temp_config_path)
        val = get_config_value("execution.max_steps", temp_config_path)
        assert val == 50

    def test_set_boolean_value(self, temp_config_path: Path) -> None:
        """Verify boolean conversions from various string representations."""
        for truthy in ("true", "1", "yes", "on"):
            set_config_value("execution.auto_approve", truthy, temp_config_path)
            assert get_config_value("execution.auto_approve", temp_config_path) is True

        for falsy in ("false", "0", "no", "off"):
            set_config_value("execution.auto_approve", falsy, temp_config_path)
            assert get_config_value("execution.auto_approve", temp_config_path) is False

    def test_reset_config(self, temp_config_path: Path) -> None:
        """Verify reset_config restores all defaults."""
        set_config_value("models.planner", "my-custom-model", temp_config_path)
        set_config_value("execution.max_steps", 75, temp_config_path)

        reset_config(temp_config_path)
        cfg = load_config(temp_config_path)
        assert cfg.models.planner == "qwen3:4b"
        assert cfg.execution.max_steps == 30

    def test_list_config_values(self, temp_config_path: Path) -> None:
        """Verify list_config_values returns all 14 supported keys."""
        flat = list_config_values(path=temp_config_path)
        assert len(flat) == len(SUPPORTED_CONFIG_KEYS)
        for k in SUPPORTED_CONFIG_KEYS:
            assert k in flat


class TestYokConfigValidation:
    """Test validation errors for invalid keys and values."""

    def test_reject_unknown_key_get(self, temp_config_path: Path) -> None:
        """Verify get_config_value raises ValueError for unknown keys."""
        with pytest.raises(ValueError, match="Unknown configuration key 'invalid.key'"):
            get_config_value("invalid.key", temp_config_path)

    def test_reject_unknown_key_set(self, temp_config_path: Path) -> None:
        """Verify set_config_value raises ValueError for unknown keys."""
        with pytest.raises(ValueError, match="Unknown configuration key 'models.unknown'"):
            set_config_value("models.unknown", "value", temp_config_path)

    def test_reject_invalid_integer(self, temp_config_path: Path) -> None:
        """Verify non-integer value is rejected for max_steps."""
        with pytest.raises(ValueError, match="must be an integer"):
            set_config_value("execution.max_steps", "not_a_number", temp_config_path)

    def test_reject_out_of_range_max_steps(self, temp_config_path: Path) -> None:
        """Verify out-of-range integer is rejected for max_steps."""
        with pytest.raises(ValueError, match="between 1 and 100"):
            set_config_value("execution.max_steps", 0, temp_config_path)
        with pytest.raises(ValueError, match="between 1 and 100"):
            set_config_value("execution.max_steps", 150, temp_config_path)

    def test_reject_invalid_boolean(self, temp_config_path: Path) -> None:
        """Verify non-boolean value is rejected for auto_approve."""
        with pytest.raises(ValueError, match="Invalid boolean value"):
            set_config_value("execution.auto_approve", "maybe", temp_config_path)

    def test_reject_empty_string(self, temp_config_path: Path) -> None:
        """Verify empty string is rejected for string keys."""
        with pytest.raises(ValueError, match="cannot be empty"):
            set_config_value("models.planner", "   ", temp_config_path)

    def test_reject_invalid_default_mode(self, temp_config_path: Path) -> None:
        """Verify invalid mode string is rejected for default_mode."""
        with pytest.raises(ValueError, match="Allowed modes: 'single', 'dual'"):
            set_config_value("execution.default_mode", "turbo", temp_config_path)


class TestYokConfigCliCommands:
    """Test Click CLI commands under 'yok config'."""

    def test_config_display(self, temp_config_path: Path) -> None:
        """Verify 'yok config' displays TOML content."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config"])
        assert result.exit_code == 0
        assert "[models]" in result.output
        assert 'provider = "ollama"' in result.output
        assert "[execution]" in result.output

    def test_config_list(self, temp_config_path: Path) -> None:
        """Verify 'yok config list' outputs all dotted key-values."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "list"])
        assert result.exit_code == 0
        assert "models.provider = ollama" in result.output
        assert "models.planner = qwen3:4b" in result.output
        assert "execution.max_steps = 30" in result.output
        assert "execution.auto_approve = false" in result.output

    def test_config_path(self, temp_config_path: Path) -> None:
        """Verify 'yok config path' displays the active configuration path."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "path"])
        assert result.exit_code == 0
        assert str(temp_config_path.resolve()) in result.output

    def test_config_get_and_set(self, temp_config_path: Path) -> None:
        """Verify 'yok config set' and 'yok config get' CLI workflow."""
        runner = CliRunner()
        res_set = runner.invoke(cli, ["config", "set", "models.planner", "my-planner:7b"])
        assert res_set.exit_code == 0
        assert "Set models.planner = my-planner:7b" in res_set.output

        res_get = runner.invoke(cli, ["config", "get", "models.planner"])
        assert res_get.exit_code == 0
        assert "my-planner:7b" in res_get.output

    def test_config_get_invalid_key_fails(self, temp_config_path: Path) -> None:
        """Verify 'yok config get' exits with error code for invalid key."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "get", "nonexistent.key"])
        assert result.exit_code != 0
        assert "Unknown configuration key" in result.output

    def test_config_set_invalid_value_fails(self, temp_config_path: Path) -> None:
        """Verify 'yok config set' exits with error code for invalid value."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "set", "execution.max_steps", "bad_int"])
        assert result.exit_code != 0
        assert "must be an integer" in result.output

    def test_config_reset_with_yes(self, temp_config_path: Path) -> None:
        """Verify 'yok config reset --yes' restores default values."""
        runner = CliRunner()
        runner.invoke(cli, ["config", "set", "execution.max_steps", "60"])
        res_reset = runner.invoke(cli, ["config", "reset", "--yes"])
        assert res_reset.exit_code == 0
        assert "Configuration reset to defaults." in res_reset.output

        res_get = runner.invoke(cli, ["config", "get", "execution.max_steps"])
        assert res_get.exit_code == 0
        assert "30" in res_get.output

    def test_config_reset_cancelled(self, temp_config_path: Path) -> None:
        """Verify 'yok config reset' without confirmation preserves settings."""
        runner = CliRunner()
        runner.invoke(cli, ["config", "set", "execution.max_steps", "85"])
        res_reset = runner.invoke(cli, ["config", "reset"], input="n\n")
        assert res_reset.exit_code == 0
        assert "Configuration reset cancelled." in res_reset.output

        res_get = runner.invoke(cli, ["config", "get", "execution.max_steps"])
        assert "85" in res_get.output


class TestYokRunConfigurationIntegration:
    """Test integration of persistent configuration into 'yok run'."""

    @patch("yok_ai.agent.controller.ReActAgent")
    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_run_uses_configured_max_steps(
        self,
        mock_client_cls: MagicMock,
        mock_agent_cls: MagicMock,
        temp_config_path: Path,
        tmp_path: Path,
    ) -> None:
        """Verify 'yok run' respects execution.max_steps from configuration."""
        set_config_value("execution.max_steps", 42, temp_config_path)

        mock_client = mock_client_cls.return_value
        mock_client.is_model_available.return_value = True

        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.agent.state import AgentState

        evidence = VerificationEvidence(verification_status="VERIFIED")
        mock_agent = mock_agent_cls.return_value
        mock_agent.run.return_value = AgentRunResult(
            task="Test task",
            workspace=str(tmp_path),
            final_state=AgentState.COMPLETED,
            step_count=1,
            max_steps=42,
            final_message="Done.",
            evidence=evidence,
        )

        runner = CliRunner()
        result = runner.invoke(cli, ["run", "Test task", "--workspace", str(tmp_path), "-y"])
        assert result.exit_code == 0
        assert "Max Steps:   42" in result.output
        mock_agent_cls.assert_called_once()
        assert mock_agent_cls.call_args[1]["max_steps"] == 42

    @patch("yok_ai.agent.controller.ReActAgent")
    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_run_cli_max_steps_overrides_config(
        self,
        mock_client_cls: MagicMock,
        mock_agent_cls: MagicMock,
        temp_config_path: Path,
        tmp_path: Path,
    ) -> None:
        """Verify explicit CLI argument overrides configured max_steps."""
        set_config_value("execution.max_steps", 42, temp_config_path)

        mock_client = mock_client_cls.return_value
        mock_client.is_model_available.return_value = True

        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.agent.state import AgentState

        evidence = VerificationEvidence(verification_status="VERIFIED")
        mock_agent = mock_agent_cls.return_value
        mock_agent.run.return_value = AgentRunResult(
            task="Test task",
            workspace=str(tmp_path),
            final_state=AgentState.COMPLETED,
            step_count=1,
            max_steps=15,
            final_message="Done.",
            evidence=evidence,
        )

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Test task", "--workspace", str(tmp_path), "--max-steps", "15", "-y"],
        )
        assert result.exit_code == 0
        assert "Max Steps:   15" in result.output
        assert mock_agent_cls.call_args[1]["max_steps"] == 15

    @patch("yok_ai.agent.controller.ReActAgent")
    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_run_configured_dual_mode_default(
        self,
        mock_client_cls: MagicMock,
        mock_agent_cls: MagicMock,
        temp_config_path: Path,
        tmp_path: Path,
    ) -> None:
        """Verify default_mode='dual' in config enables dual-model routing."""
        set_config_value("execution.default_mode", "dual", temp_config_path)
        set_config_value("models.planner", "my-planner:4b", temp_config_path)
        set_config_value("models.coder", "my-coder:7b", temp_config_path)

        mock_client = mock_client_cls.return_value
        mock_client.is_model_available.return_value = True

        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.agent.state import AgentState

        evidence = VerificationEvidence(verification_status="VERIFIED")
        mock_agent = mock_agent_cls.return_value
        mock_agent.run.return_value = AgentRunResult(
            task="Test dual",
            workspace=str(tmp_path),
            final_state=AgentState.COMPLETED,
            step_count=1,
            max_steps=30,
            final_message="Done.",
            evidence=evidence,
        )

        runner = CliRunner()
        result = runner.invoke(cli, ["run", "Test dual", "--workspace", str(tmp_path), "-y"])
        assert result.exit_code == 0
        assert "Planner:     my-planner:4b" in result.output
        assert "Coder:       my-coder:7b" in result.output
        assert mock_agent_cls.call_args[1]["enable_planning"] is True
        assert mock_agent_cls.call_args[1]["planner_model"] == "my-planner:4b"
        assert mock_agent_cls.call_args[1]["coder_model"] == "my-coder:7b"
