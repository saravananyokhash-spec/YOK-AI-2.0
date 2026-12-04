"""Unit tests for OpenAI provider compatibility, parameter translation, and error handling."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from yok_ai.cli import cli
from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import (
    LLMError,
    LLMHTTPError,
    MalformedResponseError,
)
from yok_ai.llm.providers.openai import (
    OpenAIProvider,
    is_reasoning_or_modern_model,
    supports_temperature,
    uses_max_completion_tokens,
)
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    MessageRole,
)


def _make_mock_completion(
    content: str = "Test response",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    tool_calls: list | None = None,
) -> MagicMock:
    """Helper to build a mock OpenAI chat completion object."""
    mock_choice = MagicMock()
    mock_choice.finish_reason = finish_reason
    mock_choice.message.content = content
    mock_choice.message.tool_calls = tool_calls

    mock_usage = MagicMock()
    mock_usage.prompt_tokens = prompt_tokens
    mock_usage.completion_tokens = completion_tokens
    mock_usage.total_tokens = prompt_tokens + completion_tokens

    mock_completion = MagicMock()
    mock_completion.choices = [mock_choice]
    mock_completion.usage = mock_usage
    mock_completion.model_dump.return_value = {"id": "mock_id"}
    return mock_completion


class TestOpenAIModelClassification:
    """Test model detection and parameter capability classification."""

    def test_reasoning_and_modern_models_detected(self) -> None:
        """Verify reasoning and next-gen preview models are identified."""
        assert is_reasoning_or_modern_model("gpt-6-luna") is True
        assert is_reasoning_or_modern_model("gpt-6-mini") is True
        assert is_reasoning_or_modern_model("gpt-5") is True
        assert is_reasoning_or_modern_model("gpt-5-preview") is True
        assert is_reasoning_or_modern_model("o1") is True
        assert is_reasoning_or_modern_model("o1-mini") is True
        assert is_reasoning_or_modern_model("o3-mini") is True
        assert is_reasoning_or_modern_model("custom-reasoning-model") is True

    def test_standard_and_legacy_models_not_reasoning(self) -> None:
        """Verify standard and legacy models are not classified as reasoning."""
        assert is_reasoning_or_modern_model("gpt-4o") is False
        assert is_reasoning_or_modern_model("gpt-4o-mini") is False
        assert is_reasoning_or_modern_model("gpt-4") is False
        assert is_reasoning_or_modern_model("gpt-3.5-turbo") is False

    def test_uses_max_completion_tokens(self) -> None:
        """Verify models requiring max_completion_tokens."""
        assert uses_max_completion_tokens("gpt-6-luna") is True
        assert uses_max_completion_tokens("o1") is True
        assert uses_max_completion_tokens("o3-mini") is True
        assert uses_max_completion_tokens("gpt-4o") is True
        assert uses_max_completion_tokens("chatgpt-4o-latest") is True
        assert uses_max_completion_tokens("gpt-4.5-preview") is True
        # Legacy models use max_tokens
        assert uses_max_completion_tokens("gpt-4") is False
        assert uses_max_completion_tokens("gpt-3.5-turbo") is False

    def test_supports_temperature(self) -> None:
        """Verify which models support temperature parameter."""
        assert supports_temperature("gpt-6-luna") is False
        assert supports_temperature("o1") is False
        assert supports_temperature("o3-mini") is False
        assert supports_temperature("gpt-4o") is True
        assert supports_temperature("gpt-4") is True
        assert supports_temperature("gpt-3.5-turbo") is True


class TestOpenAIParameterTranslation:
    """Test parameter mapping in OpenAIProvider.chat."""

    def test_gpt_6_luna_parameter_translation(self) -> None:
        """Verify gpt-6-luna uses max_completion_tokens, developer role, no temperature."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_completion("Luna OK")

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-6-luna",
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content="System instructions"),
                ChatMessage(role=MessageRole.USER, content="Hello"),
            ],
            temperature=0.7,
            max_tokens=100,
        )

        resp = prov.chat(req)
        assert resp.content == "Luna OK"

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "gpt-6-luna"
        assert "max_completion_tokens" in call_kwargs
        assert call_kwargs["max_completion_tokens"] == 100
        assert "max_tokens" not in call_kwargs
        assert "temperature" not in call_kwargs

        msgs = call_kwargs["messages"]
        assert msgs[0]["role"] == "developer"
        assert msgs[0]["content"] == "System instructions"
        assert msgs[1]["role"] == "user"

    def test_o1_reasoning_parameter_translation(self) -> None:
        """Verify o1 model uses max_completion_tokens, developer role, no temperature."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_completion("O1 OK")

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="o1-mini",
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content="You are a helpful assistant"),
                ChatMessage(role=MessageRole.USER, content="Solve X"),
            ],
            temperature=1.0,
            max_tokens=256,
        )

        resp = prov.chat(req)
        assert resp.content == "O1 OK"

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "max_completion_tokens" in call_kwargs
        assert call_kwargs["max_completion_tokens"] == 256
        assert "max_tokens" not in call_kwargs
        assert "temperature" not in call_kwargs
        assert call_kwargs["messages"][0]["role"] == "developer"

    def test_gpt_4o_parameter_translation(self) -> None:
        """Verify gpt-4o uses max_completion_tokens and retains temperature."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_completion("4o OK")

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-4o",
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content="Instructions"),
                ChatMessage(role=MessageRole.USER, content="Hello"),
            ],
            temperature=0.3,
            max_tokens=500,
        )

        prov.chat(req)
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["max_completion_tokens"] == 500
        assert "max_tokens" not in call_kwargs
        assert call_kwargs["temperature"] == 0.3
        assert call_kwargs["messages"][0]["role"] == "system"

    def test_legacy_gpt_4_parameter_translation(self) -> None:
        """Verify legacy gpt-4 uses max_tokens and retains temperature."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_completion("Legacy OK")

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-4",
            messages=[ChatMessage(role=MessageRole.USER, content="Hello")],
            temperature=0.5,
            max_tokens=150,
        )

        prov.chat(req)
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 150
        assert "max_completion_tokens" not in call_kwargs
        assert call_kwargs["temperature"] == 0.5


class TestOpenAIResponseAndErrorHandling:
    """Test response validation, finish reason handling, and error translation."""

    def test_empty_response_raises_malformed_response_error(self) -> None:
        """Verify empty response raises MalformedResponseError."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_completion(
            content="",
            finish_reason="stop",
        )

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-6-luna",
            messages=[ChatMessage(role=MessageRole.USER, content="Hi")],
        )
        with pytest.raises(MalformedResponseError, match="OpenAI returned empty response"):
            prov.chat(req)

    def test_content_filter_raises_llm_error(self) -> None:
        """Verify content filter rejection raises LLMError."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_completion(
            content="",
            finish_reason="content_filter",
        )

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-6-luna",
            messages=[ChatMessage(role=MessageRole.USER, content="Blocked prompt")],
        )
        with pytest.raises(LLMError, match="blocked by content filter"):
            prov.chat(req)

    def test_bad_request_error_non_retryable(self) -> None:
        """Verify OpenAI BadRequestError (HTTP 400) maps to non-retryable LLMHTTPError."""
        mock_client = MagicMock()

        class MockBadRequestError(Exception):
            pass

        MockBadRequestError.__name__ = "BadRequestError"
        mock_client.chat.completions.create.side_effect = MockBadRequestError(
            "Unsupported parameter: 'max_tokens' with key sk-abcdef1234567890123"
        )

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-6-luna",
            messages=[ChatMessage(role=MessageRole.USER, content="Test")],
        )

        with pytest.raises(LLMHTTPError) as exc_info:
            prov.chat(req)

        err = exc_info.value
        assert err.status_code == 400
        assert err.retryable is False
        assert "[REDACTED_API_KEY]" in str(err)
        assert "sk-abcdef" not in str(err)

    def test_token_usage_reporting(self) -> None:
        """Verify token usage is accurately extracted and reported."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_completion(
            content="Usage test",
            prompt_tokens=42,
            completion_tokens=17,
        )

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-6-luna",
            messages=[ChatMessage(role=MessageRole.USER, content="Count")],
        )
        resp = prov.chat(req)
        assert resp.token_usage is not None
        assert resp.token_usage.prompt_tokens == 42
        assert resp.token_usage.completion_tokens == 17
        assert resp.token_usage.total_tokens == 59


class TestDiagnosticCliStatusAndTest:
    """Test 'yok models status' and 'yok models test' with OpenAI hotfix changes."""

    def test_models_status_displays_cloud_distinction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify models status shows global auth vs selected provider."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.provider = "openai"
        cfg.models.cloud.model = "gpt-6-luna"

        monkeypatch.setattr("yok_ai.cli.load_or_create_config", lambda: cfg)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-mock-key-for-status")

        runner = CliRunner()
        result = runner.invoke(cli, ["models", "status"])
        assert result.exit_code == 0
        assert "Global Auth:     AUTHORIZED" in result.output
        assert "Provider Status: SELECTED (ACTIVE)" in result.output
        assert "Active Model:    gpt-6-luna" in result.output
        assert "Provider:  openai (cloud)" in result.output

    def test_models_status_shows_disabled_when_cloud_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify models status shows disabled state when cloud is off."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = False
        cfg.models.cloud.provider = "openai"
        cfg.models.cloud.model = "gpt-6-luna"

        monkeypatch.setattr("yok_ai.cli.load_or_create_config", lambda: cfg)
        runner = CliRunner()
        result = runner.invoke(cli, ["models", "status"])
        assert result.exit_code == 0
        assert "Global Auth:     DISABLED (models.cloud.enabled=false)" in result.output
        assert "Provider Status: SELECTED (INACTIVE - Cloud Disabled)" in result.output

    def test_models_test_fails_on_truncated_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify models test fails when finish_reason is length."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.provider = "openai"
        monkeypatch.setattr("yok_ai.cli.load_or_create_config", lambda: cfg)

        mock_prov = MagicMock()
        mock_prov.is_cloud = True
        mock_prov.provider_id = "openai"
        mock_prov.chat.return_value = ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content="Partial text..."),
            provider="openai",
            model="gpt-6-luna",
            finish_reason="length",
        )

        mock_registry = MagicMock()
        mock_registry.has_provider.return_value = True
        mock_registry.get.return_value = mock_prov
        monkeypatch.setattr("yok_ai.cli.create_default_registry", lambda config: mock_registry)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["models", "test", "--provider", "openai", "--model", "gpt-6-luna"],
        )
        assert result.exit_code == 1
        assert "truncated due to token limit" in result.output

    def test_models_test_fails_on_empty_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify models test fails when model returns empty response."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.provider = "openai"
        monkeypatch.setattr("yok_ai.cli.load_or_create_config", lambda: cfg)

        mock_prov = MagicMock()
        mock_prov.is_cloud = True
        mock_prov.provider_id = "openai"
        mock_prov.chat.return_value = ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content=""),
            provider="openai",
            model="gpt-6-luna",
            finish_reason="stop",
        )

        mock_registry = MagicMock()
        mock_registry.has_provider.return_value = True
        mock_registry.get.return_value = mock_prov
        monkeypatch.setattr("yok_ai.cli.create_default_registry", lambda config: mock_registry)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["models", "test", "--provider", "openai", "--model", "gpt-6-luna"],
        )
        assert result.exit_code == 1
        assert "returned empty response" in result.output
