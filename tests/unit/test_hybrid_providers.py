"""Unit and integration tests for unified hybrid model provider infrastructure."""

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
    set_config_value,
)
from yok_ai.llm.client import ModelProvider
from yok_ai.llm.exceptions import (
    AuthenticationError,
    CloudInferenceNotPermittedError,
    InvalidModelError,
    LLMConnectionError,
    LLMError,
    MissingDependencyError,
    QuotaExceededError,
    sanitize_secret,
)
from yok_ai.llm.providers.gemini import GeminiProvider
from yok_ai.llm.providers.openai import OpenAIProvider
from yok_ai.llm.registry import (
    ModelRouter,
    ProviderRegistry,
)
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ModelInfo,
    NormalizedError,
    ProviderMetadata,
    Role,
    TokenUsage,
)

# =====================================================================
# 1. Unified Schemas Tests
# =====================================================================


class TestUnifiedSchemas:
    """Test unified request, response, and metadata schemas."""

    def test_token_usage_schema(self) -> None:
        """Verify TokenUsage fields and validation."""
        usage = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        assert usage.prompt_tokens == 10
        assert usage.completion_tokens == 20
        assert usage.total_tokens == 30

    def test_normalized_error_schema(self) -> None:
        """Verify NormalizedError structured representation."""
        err = NormalizedError(
            provider="openai",
            error_type="AuthenticationError",
            message="Invalid API key provided",
            status_code=401,
            retryable=False,
            model="gpt-4o",
        )
        assert err.provider == "openai"
        assert err.status_code == 401
        assert err.retryable is False

    def test_chat_request_validation(self) -> None:
        """Verify ChatRequest fields including system_prompt and options."""
        req = ChatRequest(
            model="qwen2.5:3b",
            messages=[ChatMessage(role=Role.USER, content="Hello")],
            system_prompt="You are a helpful assistant.",
            temperature=0.7,
            max_tokens=256,
            provider="ollama",
        )
        assert req.model == "qwen2.5:3b"
        assert req.system_prompt == "You are a helpful assistant."
        assert req.temperature == 0.7
        assert req.max_tokens == 256
        assert req.provider == "ollama"

    def test_chat_response_done_reason_sync(self) -> None:
        """Verify backward compatibility sync between done_reason and finish_reason."""
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Done"),
            done_reason="stop",
        )
        assert resp1.finish_reason == "stop"

        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Done"),
            finish_reason="length",
        )
        assert resp2.done_reason == "length"

    def test_chat_response_metadata_to_tokens(self) -> None:
        """Verify TokenUsage populated from provider metadata without fabricating."""
        meta = ProviderMetadata(prompt_eval_count=15, eval_count=25)
        resp = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Test"),
            metadata=meta,
        )
        assert resp.token_usage is not None
        assert resp.token_usage.prompt_tokens == 15
        assert resp.token_usage.completion_tokens == 25
        assert resp.token_usage.total_tokens == 40

    def test_chat_response_no_fabricated_tokens(self) -> None:
        """Verify token_usage remains None if provider does not return counts."""
        resp = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Test"),
            metadata=ProviderMetadata(),
        )
        assert resp.token_usage is None


# =====================================================================
# 2. Credential Sanitization Tests
# =====================================================================


class TestCredentialSanitization:
    """Test credential redaction in logs and exception messages."""

    def test_redact_openai_key(self) -> None:
        """Verify OpenAI API keys are redacted."""
        raw = "Error with key sk-abcdef1234567890abcdef1234567890 at endpoint"
        sanitized = sanitize_secret(raw)
        assert "sk-abcdef1234567890abcdef1234567890" not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

    def test_redact_gemini_key(self) -> None:
        """Verify Gemini API keys are redacted."""
        raw = "Auth failed: AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q"
        sanitized = sanitize_secret(raw)
        assert "AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q" not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

    def test_redact_env_var_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify active environment variable secret values are redacted."""
        monkeypatch.setenv("OPENAI_API_KEY", "secret_openai_token_xyz_987")
        raw = "Failed connection using secret_openai_token_xyz_987"
        sanitized = sanitize_secret(raw)
        assert "secret_openai_token_xyz_987" not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

    def test_llm_error_auto_sanitizes(self) -> None:
        """Verify LLMError base class automatically redacts secrets in message."""
        err = LLMError("Failed request with sk-1234567890abcdef1234567890abcdef")
        assert "sk-1234567890abcdef1234567890abcdef" not in str(err)
        assert "[REDACTED_API_KEY]" in str(err)


# =====================================================================
# 3. Provider Registry Tests
# =====================================================================


class DummyProvider(ModelProvider):
    """Dummy provider for testing registry mechanics."""

    def __init__(self, pid: str, is_cloud_prov: bool = False) -> None:
        self._pid = pid
        self._is_cloud = is_cloud_prov

    @property
    def provider_id(self) -> str:
        return self._pid

    @property
    def is_cloud(self) -> bool:
        return self._is_cloud

    def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content=f"Echo from {self._pid}"),
            provider=self._pid,
            model=request.model,
        )

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name=f"{self._pid}-model", provider=self._pid, is_cloud=self._is_cloud)]

    def is_model_available(self, model_name: str) -> bool:
        return model_name == f"{self._pid}-model"

    def close(self) -> None:
        pass


class TestProviderRegistry:
    """Test ProviderRegistry registration, lookup, and availability."""

    def test_register_and_get(self) -> None:
        """Verify registering and retrieving a provider."""
        reg = ProviderRegistry()
        p = DummyProvider("mock_p")
        reg.register(p)
        assert reg.has_provider("mock_p")
        assert reg.get("mock_p") is p

    def test_unregister(self) -> None:
        """Verify unregistering a provider."""
        reg = ProviderRegistry()
        p = DummyProvider("temp_p")
        reg.register(p)
        assert reg.has_provider("temp_p")
        reg.unregister("temp_p")
        assert not reg.has_provider("temp_p")

    def test_get_unregistered_raises(self) -> None:
        """Verify looking up unregistered provider raises InvalidModelError."""
        reg = ProviderRegistry()
        with pytest.raises(InvalidModelError, match="Provider 'unknown' is not registered"):
            reg.get("unknown")

    def test_check_status_zero_inference(self) -> None:
        """Verify check_status queries availability without billable inference."""
        reg = ProviderRegistry()
        p1 = DummyProvider("p1", is_cloud_prov=False)
        p2 = DummyProvider("p2", is_cloud_prov=True)
        reg.register(p1)
        reg.register(p2)

        status = reg.check_status()
        assert "p1" in status
        assert "p2" in status
        assert status["p1"]["is_cloud"] is False
        assert status["p2"]["is_cloud"] is True


# =====================================================================
# 4. Model Router Tests
# =====================================================================


class TestModelRouter:
    """Test ModelRouter routing, policy gating, and fallback."""

    def test_route_local_by_default(self) -> None:
        """Verify local model routes to local provider."""
        reg = ProviderRegistry()
        local_p = DummyProvider("ollama", is_cloud_prov=False)
        reg.register(local_p)
        router = ModelRouter(reg)

        prov, model = router.route(model="qwen2.5:3b")
        assert prov.provider_id == "ollama"
        assert model == "qwen2.5:3b"

    def test_cloud_inference_disabled_by_default(self) -> None:
        """Verify cloud request is rejected when models.cloud.enabled is False."""
        reg = ProviderRegistry()
        cloud_p = DummyProvider("gemini", is_cloud_prov=True)
        reg.register(cloud_p)
        cfg = YokConfig()
        cfg.models.cloud.enabled = False
        router = ModelRouter(reg, config=cfg)

        with pytest.raises(CloudInferenceNotPermittedError, match="Cloud inference via 'gemini'"):
            router.route(model="gemini-2.5-flash", provider="gemini")

    def test_cloud_inference_allowed_when_enabled(self) -> None:
        """Verify cloud request succeeds when models.cloud.enabled is True."""
        reg = ProviderRegistry()
        cloud_p = DummyProvider("gemini", is_cloud_prov=True)
        reg.register(cloud_p)
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        router = ModelRouter(reg, config=cfg)

        prov, model = router.route(model="gemini-2.5-flash", provider="gemini")
        assert prov.provider_id == "gemini"
        assert model == "gemini-2.5-flash"

    def test_cloud_request_limit_enforced(self) -> None:
        """Verify router enforces per-run cloud request limit."""
        reg = ProviderRegistry()
        cloud_p = DummyProvider("gemini", is_cloud_prov=True)
        reg.register(cloud_p)
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.max_requests_per_run = 2
        router = ModelRouter(reg, config=cfg)

        req = ChatRequest(
            model="gemini-2.5-flash",
            messages=[ChatMessage(role=Role.USER, content="Hi")],
            provider="gemini",
        )

        # 1st request
        resp1 = router.chat(req)
        assert resp1.content == "Echo from gemini"
        assert router.cloud_requests_count == 1

        # 2nd request
        resp2 = router.chat(req)
        assert resp2.content == "Echo from gemini"
        assert router.cloud_requests_count == 2

        # 3rd request exceeds limit
        with pytest.raises(QuotaExceededError, match="Per-run cloud request limit exceeded"):
            router.chat(req)

    def test_fallback_when_authorized(self) -> None:
        """Verify authorized fallback from failed local provider to cloud provider."""
        reg = ProviderRegistry()
        failing_local = DummyProvider("ollama", is_cloud_prov=False)

        def _fail_chat(r: ChatRequest) -> ChatResponse:
            raise LLMConnectionError("Ollama offline")

        failing_local.chat = _fail_chat  # type: ignore[method-assign]

        working_cloud = DummyProvider("gemini", is_cloud_prov=True)
        reg.register(failing_local)
        reg.register(working_cloud)

        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.fallback_enabled = True
        cfg.models.cloud.provider = "gemini"
        cfg.models.cloud.model = "gemini-2.5-flash"
        router = ModelRouter(reg, config=cfg)

        req = ChatRequest(
            model="qwen2.5:3b",
            messages=[ChatMessage(role=Role.USER, content="Hello")],
            provider="ollama",
        )

        resp = router.chat(req)
        assert resp.content == "Echo from gemini"
        assert resp.provider == "gemini"
        assert router.cloud_requests_count == 1

    def test_fallback_disabled_raises_local_error(self) -> None:
        """Verify when fallback is disabled, local failure raises directly without cloud call."""
        reg = ProviderRegistry()
        failing_local = DummyProvider("ollama", is_cloud_prov=False)

        def _fail_chat(r: ChatRequest) -> ChatResponse:
            raise LLMConnectionError("Ollama offline")

        failing_local.chat = _fail_chat  # type: ignore[method-assign]
        cloud_p = DummyProvider("gemini", is_cloud_prov=True)
        reg.register(failing_local)
        reg.register(cloud_p)

        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.fallback_enabled = False  # Disabled!
        router = ModelRouter(reg, config=cfg)

        req = ChatRequest(
            model="qwen2.5:3b",
            messages=[ChatMessage(role=Role.USER, content="Hello")],
            provider="ollama",
        )

        with pytest.raises(LLMConnectionError, match="Ollama offline"):
            router.chat(req)
        assert router.cloud_requests_count == 0


# =====================================================================
# 5. Gemini Provider Tests
# =====================================================================


class TestGeminiProvider:
    """Test GeminiProvider credential checks, error translation, and mock chat."""

    def test_missing_credentials_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify AuthenticationError raised when GEMINI_API_KEY is missing."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        prov = GeminiProvider(api_key="")
        req = ChatRequest(
            model="gemini-2.5-flash",
            messages=[ChatMessage(role=Role.USER, content="Hi")],
        )
        with pytest.raises(AuthenticationError, match="GEMINI_API_KEY environment variable"):
            prov.chat(req)

    def test_missing_dependency_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify MissingDependencyError raised when SDK is missing."""
        monkeypatch.setenv("GEMINI_API_KEY", "dummy_gemini_key")
        prov = GeminiProvider()
        req = ChatRequest(
            model="gemini-2.5-flash",
            messages=[ChatMessage(role=Role.USER, content="Hi")],
        )
        with (
            patch.dict("sys.modules", {"google.genai": None, "google.generativeai": None}),
            pytest.raises(MissingDependencyError, match="Google GenAI SDK is required"),
        ):
            prov.chat(req)

    def test_mocked_gemini_chat_success(self) -> None:
        """Verify Gemini chat completion with injected mock client."""
        mock_client = MagicMock()
        mock_candidate = MagicMock()
        mock_candidate.finish_reason = "STOP"
        mock_part = MagicMock()
        mock_part.text = "Hello from Gemini"
        mock_part.function_call = None
        mock_candidate.content.parts = [mock_part]
        mock_usage = MagicMock()
        mock_usage.prompt_token_count = 10
        mock_usage.candidates_token_count = 5
        mock_usage.total_token_count = 15

        mock_resp = MagicMock()
        mock_resp.candidates = [mock_candidate]
        mock_resp.usage_metadata = mock_usage

        mock_client.models.generate_content.return_value = mock_resp

        prov = GeminiProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gemini-2.5-flash",
            messages=[ChatMessage(role=Role.USER, content="Test")],
            temperature=0.2,
        )
        resp = prov.chat(req)
        assert resp.content == "Hello from Gemini"
        assert resp.provider == "gemini"
        assert resp.finish_reason == "STOP"
        assert resp.token_usage is not None
        assert resp.token_usage.total_tokens == 15


# =====================================================================
# 6. OpenAI Provider Tests
# =====================================================================


class TestOpenAIProvider:
    """Test OpenAIProvider credential checks, error translation, and mock chat."""

    def test_missing_credentials_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify AuthenticationError raised when OPENAI_API_KEY is missing."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        prov = OpenAIProvider(api_key="")
        req = ChatRequest(
            model="gpt-4o",
            messages=[ChatMessage(role=Role.USER, content="Hi")],
        )
        with pytest.raises(AuthenticationError, match="OPENAI_API_KEY environment variable"):
            prov.chat(req)

    def test_mocked_openai_chat_success(self) -> None:
        """Verify OpenAI chat completion with injected mock client."""
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_choice.message.content = "Hello from OpenAI"
        mock_choice.message.tool_calls = None

        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 12
        mock_usage.completion_tokens = 6
        mock_usage.total_tokens = 18

        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = mock_usage

        mock_client.chat.completions.create.return_value = mock_completion

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-4o",
            messages=[ChatMessage(role=Role.USER, content="Hello")],
        )
        resp = prov.chat(req)
        assert resp.content == "Hello from OpenAI"
        assert resp.provider == "openai"
        assert resp.finish_reason == "stop"
        assert resp.token_usage is not None
        assert resp.token_usage.total_tokens == 18


# =====================================================================
# 7. Configuration Hybrid Persistence Tests
# =====================================================================


class TestConfigurationHybrid:
    """Test 24 supported configuration keys and migration behavior."""

    def test_all_24_keys_defined(self) -> None:
        """Verify all 37 supported configuration keys exist (24 Phase 1 + 12 role + 1 strict)."""
        assert len(SUPPORTED_CONFIG_KEYS) == 37
        assert "verification.strict_semantic" in SUPPORTED_CONFIG_KEYS

    def test_older_toml_migration(self, tmp_path: Path) -> None:
        """Verify loading older 14-key TOML without local/cloud tables preserves settings."""
        older_toml = (
            '[models]\n'
            'provider = "ollama"\n'
            'planner = "qwen3:4b"\n'
            'coder = "qwen2.5-coder:7b"\n'
            '\n'
            '[execution]\n'
            'max_steps = 42\n'
        )
        cfg_path = tmp_path / "older_config.toml"
        cfg_path.write_text(older_toml, encoding="utf-8")

        cfg = load_config(cfg_path)
        assert cfg.models.provider == "ollama"
        assert cfg.models.planner == "qwen3:4b"
        assert cfg.models.coder == "qwen2.5-coder:7b"
        assert cfg.execution.max_steps == 42
        # Verify defaults populated
        assert cfg.models.local.provider == "ollama"
        assert cfg.models.local.model == "qwen2.5:3b"
        assert cfg.models.cloud.enabled is False
        assert cfg.models.cloud.timeout_seconds == 60

    def test_set_and_get_hybrid_keys(self, tmp_path: Path) -> None:
        """Verify reading and writing 3-segment hybrid configuration keys."""
        cfg_path = tmp_path / "test_hybrid_config.toml"
        load_or_create_config(cfg_path)

        set_config_value("models.cloud.enabled", "true", cfg_path)
        assert get_config_value("models.cloud.enabled", cfg_path) is True

        set_config_value("models.cloud.model", "gemini-2.5-pro", cfg_path)
        assert get_config_value("models.cloud.model", cfg_path) == "gemini-2.5-pro"

        set_config_value("models.cloud.max_requests_per_run", "25", cfg_path)
        assert get_config_value("models.cloud.max_requests_per_run", cfg_path) == 25

        flat = list_config_values(path=cfg_path)
        assert flat["models.cloud.enabled"] is True
        assert flat["models.cloud.model"] == "gemini-2.5-pro"
        assert flat["models.cloud.max_requests_per_run"] == 25


# =====================================================================
# 8. Diagnostic CLI Commands Tests
# =====================================================================


class TestDiagnosticCliCommands:
    """Test new diagnostic CLI commands without chargeable inference."""

    def test_models_status_command(self) -> None:
        """Verify 'yok models status' runs cleanly without billable inference."""
        runner = CliRunner()
        result = runner.invoke(cli, ["models", "status"])
        assert result.exit_code == 0
        assert "YOK AI 2.0 Model Providers Diagnostic Status" in result.output
        assert "Provider:  ollama (local)" in result.output
        assert "Provider:  gemini (cloud)" in result.output
        assert "Provider:  openai (cloud)" in result.output

    @patch("yok_ai.cli.OllamaClient")
    def test_models_list_command(self, mock_client_cls) -> None:
        """Verify 'yok models list' lists models with backward compatibility."""
        runner = CliRunner()
        mock_client_cls.return_value.list_models.return_value = [
            ModelInfo(name="qwen2.5:3b", model="qwen2.5:3b")
        ]
        result = runner.invoke(cli, ["models", "list"])
        assert result.exit_code == 0
        assert "Installed Ollama models" in result.output

    def test_models_test_cloud_rejected_when_disabled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify 'yok models test' with cloud provider is rejected when cloud is disabled."""
        monkeypatch.setenv("YOK_CONFIG_PATH", str(tmp_path / "isolated_config.toml"))
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["models", "test", "--provider", "gemini", "--model", "gemini-2.5-flash"],
        )
        assert result.exit_code == 1
        assert "Cloud inference is disabled" in result.output

    def test_models_test_unknown_provider_rejected(self) -> None:
        """Verify 'yok models test' with unknown provider rejects with available list."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["models", "test", "--provider", "nonexistent", "--model", "some-model"],
        )
        assert result.exit_code == 1
        assert "Unknown provider 'nonexistent'" in result.output
