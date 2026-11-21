"""Unit tests for YOK AI 2.0 configuration module."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from yok_ai.config import AppConfig


class TestAppConfigDefaults:
    """Test default values of AppConfig."""

    def test_valid_defaults(self) -> None:
        """Verify that default AppConfig instantiates with expected values."""
        config = AppConfig()
        assert config.model == "qwen2.5-coder:3b"
        assert config.planner_model == "qwen3:4b"
        assert config.coder_model == "qwen2.5-coder:7b"
        assert config.ollama_base_url == "http://127.0.0.1:11434"
        assert config.max_steps == 20
        assert config.request_timeout == 120.0
        assert config.workspace == Path.cwd().resolve()


class TestAppConfigModel:
    """Test model field validation."""

    def test_custom_valid_model(self) -> None:
        """Verify custom model name is accepted."""
        config = AppConfig(model="qwen2.5:3b")
        assert config.model == "qwen2.5:3b"

    def test_model_whitespace_stripped(self) -> None:
        """Verify model name with leading/trailing whitespace is stripped."""
        config = AppConfig(model="  custom-model  ")
        assert config.model == "custom-model"

    @pytest.mark.parametrize("invalid_model", ["", "   ", "\t\n"])
    def test_empty_model_name_rejected(self, invalid_model: str) -> None:
        """Verify empty or whitespace-only model names are rejected."""
        with pytest.raises(ValidationError, match="Model name cannot be empty"):
            AppConfig(model=invalid_model)

    def test_non_string_model_rejected(self) -> None:
        """Verify non-string model values are rejected."""
        with pytest.raises(ValidationError):
            AppConfig(model=123)  # type: ignore[arg-type]


class TestAppConfigDualModel:
    """Test planner_model and coder_model fields validation."""

    def test_default_planner_model(self) -> None:
        """Verify default planner model is qwen3:4b."""
        config = AppConfig()
        assert config.planner_model == "qwen3:4b"

    def test_default_coder_model(self) -> None:
        """Verify default coder model is qwen2.5-coder:7b."""
        config = AppConfig()
        assert config.coder_model == "qwen2.5-coder:7b"

    def test_custom_planner_and_coder_models(self) -> None:
        """Verify custom planner and coder model names are accepted."""
        config = AppConfig(
            planner_model="custom-planner:latest",
            coder_model="custom-coder:latest",
        )
        assert config.planner_model == "custom-planner:latest"
        assert config.coder_model == "custom-coder:latest"

    def test_planner_and_coder_whitespace_stripped(self) -> None:
        """Verify whitespace is stripped for planner and coder models."""
        config = AppConfig(
            planner_model="  deepseek-r1:7b  ",
            coder_model="  qwen2.5-coder:14b  ",
        )
        assert config.planner_model == "deepseek-r1:7b"
        assert config.coder_model == "qwen2.5-coder:14b"

    @pytest.mark.parametrize("invalid_name", ["", "   ", "\t\n"])
    def test_empty_planner_model_rejected(self, invalid_name: str) -> None:
        """Verify empty and whitespace-only planner model names are rejected."""
        with pytest.raises(ValidationError, match="Model name cannot be empty"):
            AppConfig(planner_model=invalid_name)

    @pytest.mark.parametrize("invalid_name", ["", "   ", "\t\n"])
    def test_empty_coder_model_rejected(self, invalid_name: str) -> None:
        """Verify empty and whitespace-only coder model names are rejected."""
        with pytest.raises(ValidationError, match="Model name cannot be empty"):
            AppConfig(coder_model=invalid_name)

    def test_invalid_types_rejected(self) -> None:
        """Verify non-string values are rejected for planner and coder models."""
        with pytest.raises(ValidationError):
            AppConfig(planner_model=123)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            AppConfig(coder_model=False)  # type: ignore[arg-type]

    def test_immutability_for_new_fields(self) -> None:
        """Verify planner_model and coder_model fields cannot be mutated."""
        config = AppConfig()
        with pytest.raises(ValidationError):
            config.planner_model = "another-model"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            config.coder_model = "another-model"  # type: ignore[misc]

    def test_existing_model_behavior_unchanged(self) -> None:
        """Verify existing model field behavior and defaults remain completely unchanged."""
        config = AppConfig(model="qwen2.5:3b")
        assert config.model == "qwen2.5:3b"
        assert config.planner_model == "qwen3:4b"
        assert config.coder_model == "qwen2.5-coder:7b"


class TestAppConfigWorkspace:
    """Test workspace directory validation."""

    def test_valid_custom_workspace(self, tmp_path: Path) -> None:
        """Verify custom existing directory path is accepted and resolved."""
        config = AppConfig(workspace=tmp_path)
        assert config.workspace == tmp_path.resolve()

    def test_valid_workspace_from_string(self, tmp_path: Path) -> None:
        """Verify string directory path is resolved properly."""
        config = AppConfig(workspace=str(tmp_path))
        assert config.workspace == tmp_path.resolve()

    def test_nonexistent_workspace_rejected(self, tmp_path: Path) -> None:
        """Verify nonexistent workspace path raises ValidationError."""
        nonexistent = tmp_path / "nonexistent_subfolder"
        with pytest.raises(ValidationError, match="Workspace directory does not exist"):
            AppConfig(workspace=nonexistent)

    def test_file_as_workspace_rejected(self, tmp_path: Path) -> None:
        """Verify a file path passed as workspace raises ValidationError."""
        test_file = tmp_path / "some_file.txt"
        test_file.write_text("hello", encoding="utf-8")
        with pytest.raises(ValidationError, match="Workspace path is not a directory"):
            AppConfig(workspace=test_file)

    def test_invalid_workspace_type_rejected(self) -> None:
        """Verify invalid workspace types are rejected."""
        with pytest.raises(ValidationError, match="Invalid workspace type"):
            AppConfig(workspace=12345)  # type: ignore[arg-type]


class TestAppConfigStepLimits:
    """Test max_steps validation."""

    @pytest.mark.parametrize("valid_steps", [1, 20, 50, 100])
    def test_valid_step_limits(self, valid_steps: int) -> None:
        """Verify valid step boundaries."""
        config = AppConfig(max_steps=valid_steps)
        assert config.max_steps == valid_steps

    @pytest.mark.parametrize("invalid_steps", [0, -1, 101, 200])
    def test_out_of_range_steps_rejected(self, invalid_steps: int) -> None:
        """Verify step counts out of range [1, 100] are rejected."""
        with pytest.raises(ValidationError, match="max_steps must be between 1 and 100"):
            AppConfig(max_steps=invalid_steps)

    def test_boolean_steps_rejected(self) -> None:
        """Verify boolean values are rejected for max_steps."""
        with pytest.raises(ValidationError, match="max_steps must be an integer"):
            AppConfig(max_steps=True)  # type: ignore[arg-type]


class TestAppConfigRequestTimeout:
    """Test request_timeout validation."""

    @pytest.mark.parametrize("valid_timeout", [0.1, 1.0, 120.0, 600.0])
    def test_valid_request_timeouts(self, valid_timeout: float) -> None:
        """Verify valid timeout boundaries."""
        config = AppConfig(request_timeout=valid_timeout)
        assert config.request_timeout == valid_timeout

    @pytest.mark.parametrize("invalid_timeout", [0.0, -1.0, -0.001, 600.1, 1000.0])
    def test_out_of_range_timeout_rejected(self, invalid_timeout: float) -> None:
        """Verify timeout values outside (0, 600] are rejected."""
        with pytest.raises(ValidationError, match="request_timeout must be greater than 0"):
            AppConfig(request_timeout=invalid_timeout)

    def test_boolean_timeout_rejected(self) -> None:
        """Verify boolean values are rejected for request_timeout."""
        with pytest.raises(ValidationError, match="request_timeout must be a number"):
            AppConfig(request_timeout=False)  # type: ignore[arg-type]


class TestAppConfigOllamaUrl:
    """Test Ollama base URL validation."""

    @pytest.mark.parametrize(
        "valid_url, expected",
        [
            ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
            ("http://127.0.0.1:11434/", "http://127.0.0.1:11434"),
            ("https://ollama.internal:8443", "https://ollama.internal:8443"),
            ("http://localhost:11434", "http://localhost:11434"),
            ("http://my-host", "http://my-host"),
        ],
    )
    def test_valid_ollama_urls(self, valid_url: str, expected: str) -> None:
        """Verify valid HTTP/HTTPS origins are accepted and normalized."""
        config = AppConfig(ollama_base_url=valid_url)
        assert config.ollama_base_url == expected

    def test_ftp_scheme_rejected(self) -> None:
        """Verify non-HTTP/HTTPS schemes are rejected."""
        with pytest.raises(ValidationError, match="Invalid URL scheme 'ftp'"):
            AppConfig(ollama_base_url="ftp://127.0.0.1:11434")

    def test_ws_scheme_rejected(self) -> None:
        """Verify websocket scheme is rejected."""
        with pytest.raises(ValidationError, match="Invalid URL scheme 'ws'"):
            AppConfig(ollama_base_url="ws://127.0.0.1:11434")

    def test_embedded_credentials_rejected(self) -> None:
        """Verify embedded credentials in URL are rejected."""
        with pytest.raises(ValidationError, match="Embedded credentials"):
            AppConfig(ollama_base_url="http://admin:secret@127.0.0.1:11434")

    @pytest.mark.parametrize(
        "invalid_port_url",
        [
            "http://127.0.0.1:0",
            "http://127.0.0.1:65536",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:abc",
        ],
    )
    def test_invalid_ports_rejected(self, invalid_port_url: str) -> None:
        """Verify out-of-range or non-numeric ports are rejected."""
        with pytest.raises(ValidationError, match="[Pp]ort"):
            AppConfig(ollama_base_url=invalid_port_url)

    @pytest.mark.parametrize(
        "url_with_path",
        [
            "http://127.0.0.1:11434/api/generate",
            "http://127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/subpath/",
        ],
    )
    def test_unexpected_url_paths_rejected(self, url_with_path: str) -> None:
        """Verify URLs with unexpected paths are rejected."""
        with pytest.raises(ValidationError, match="Unexpected URL path"):
            AppConfig(ollama_base_url=url_with_path)

    def test_query_parameters_rejected(self) -> None:
        """Verify query parameters are rejected."""
        with pytest.raises(ValidationError, match="Unexpected query parameters"):
            AppConfig(ollama_base_url="http://127.0.0.1:11434?timeout=10")

    def test_fragment_rejected(self) -> None:
        """Verify URL fragment is rejected."""
        with pytest.raises(ValidationError, match="Unexpected fragment"):
            AppConfig(ollama_base_url="http://127.0.0.1:11434#api")

    @pytest.mark.parametrize("malformed", ["", "   ", "not-a-url", "http://"])
    def test_malformed_urls_rejected(self, malformed: str) -> None:
        """Verify completely malformed URLs are rejected."""
        with pytest.raises(ValidationError):
            AppConfig(ollama_base_url=malformed)


class TestAppConfigImmutabilityAndStrictness:
    """Test frozen immutability and rejection of unknown fields."""

    def test_configuration_immutability(self) -> None:
        """Verify mutating fields raises ValidationError."""
        config = AppConfig()
        with pytest.raises(ValidationError):
            config.model = "different-model"  # type: ignore[misc]

    def test_unknown_fields_rejected(self) -> None:
        """Verify extra unexpected fields are forbidden."""
        with pytest.raises(ValidationError):
            AppConfig(unknown_setting="unexpected_value")  # type: ignore[call-arg]
