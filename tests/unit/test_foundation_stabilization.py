"""Regression boundaries for diagnostics, configuration and actual HTTP budgets."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from yok_ai.cli import cli
from yok_ai.config import YokConfig, get_config_path, load_or_create_config, set_config_value
from yok_ai.llm.exceptions import LLMError, QuotaExceededError
from yok_ai.llm.providers.gemini import GeminiProvider
from yok_ai.llm.providers.openai import OpenAIProvider
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.diagnostic import (
    DiagnosticResponseSchema,
    DiagnosticTestAgent,
    _extract_and_validate_json,
)
from yok_ai.multi_agent.protocol import AgentTask

VALID = '{"status":"ok","summary":"Diagnostic agent ready"}'


@pytest.mark.parametrize("payload", [
    {}, {"status": "ok"}, {"summary": "Diagnostic agent ready"},
    {"status": None, "summary": "Diagnostic agent ready"},
    {"status": "OK", "summary": "Diagnostic agent ready"},
    {"status": True, "summary": "Diagnostic agent ready"},
    {"status": "ok", "summary": None}, {"status": "ok", "summary": 3},
    {"status": "ok", "summary": "diagnostic agent ready"},
    {"status": "ok", "summary": " Diagnostic agent ready "},
    {"status": "ok", "summary": "Diagnostic agent ready", "extra": 1},
])
def test_diagnostic_rejects_invalid_payload(payload):
    with pytest.raises(ValueError):
        _extract_and_validate_json(json.dumps(payload))


@pytest.mark.parametrize("raw", [
    "", "[]", "null", VALID[:-1], VALID + " trailing", "prose " + VALID,
    "[" + VALID + "]", VALID + VALID, "```json\n" + VALID,
    "```python\n" + VALID + "\n```", "```json\n" + VALID + "\n```\nextra",
    "```json\n" + VALID + "\n```\n```json\n{}\n```",
    '{"status":"bad","status":"ok","summary":"Diagnostic agent ready"}',
])
def test_diagnostic_rejects_malformed_wrapping(raw):
    with pytest.raises(ValueError):
        _extract_and_validate_json(raw)


@pytest.mark.parametrize("raw", [VALID, "  " + VALID + "\n",
                                "```json\n" + VALID + "\n```",
                                "```\n" + VALID + "\n```"])
def test_diagnostic_accepts_bounded_json(raw):
    assert _extract_and_validate_json(raw).model_dump() == json.loads(VALID)
    assert set(DiagnosticResponseSchema.model_json_schema()["required"]) == {"status", "summary"}


@pytest.mark.parametrize("finish", [None, "", "content_filter", "tool_calls", "unknown"])
def test_diagnostic_requires_successful_finish(finish):
    provider = MagicMock(provider_id="ollama", is_cloud=False)
    router = MagicMock(spec=ModelRouter)
    router.route.return_value = (provider, "qwen2.5:3b")
    router.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content=VALID), finish_reason=finish,
    )
    result = DiagnosticTestAgent(router=router).execute(
        AgentTask(assigned_role="diagnostic", objective="validate"), AgentContext(),
    )
    assert not result.is_success
    assert router.chat.call_count == 1


def test_config_read_set_and_cancelled_reset_preserve_cloud_authorization(tmp_path):
    path = get_config_path()
    assert path != Path.home() / ".yok-ai" / "config.toml"
    assert not path.is_relative_to(tmp_path)
    set_config_value("models.cloud.enabled", True)
    set_config_value("models.cloud.model", "gpt-6-luna")
    original = path.read_bytes()
    runner = CliRunner()
    for args in (["config"], ["config", "get", "models.cloud.enabled"],
                 ["config", "list"], ["config", "reset"]):
        assert runner.invoke(cli, args, input="n\n").exit_code == 0
        assert path.read_bytes() == original
    set_config_value("execution.max_steps", 42)
    assert load_or_create_config().models.cloud.enabled is True
    assert load_or_create_config().models.cloud.model == "gpt-6-luna"


def test_default_home_is_isolated_even_without_override(monkeypatch):
    monkeypatch.delenv("YOK_CONFIG_PATH")
    cfg = load_or_create_config()
    assert cfg.models.cloud.enabled is False
    assert get_config_path().is_relative_to(Path.home())
    assert CliRunner().invoke(cli, ["config", "reset", "--yes"]).exit_code == 0


@pytest.mark.parametrize("key,value", [
    ("models.cloud.enabled", 2), ("models.cloud.enabled", 0.5),
    ("models.cloud.max_requests_per_run", 1.9),
    ("models.cloud.max_retries", True), ("models.cloud.max_output_tokens", 0),
    ("models.cloud.timeout_seconds", 0),
])
def test_invalid_configuration_does_not_change_disk(key, value):
    load_or_create_config()
    before = get_config_path().read_bytes()
    with pytest.raises(ValueError):
        set_config_value(key, value)
    assert get_config_path().read_bytes() == before


def test_configuration_strings_round_trip():
    value = 'custom-"model"\\name\nwith\ttabs-\U0001f680-\x7f'
    set_config_value("models.local.model", value)
    assert load_or_create_config().models.local.model == value


def make_router(provider, ceiling=2, retries=5):
    config = YokConfig()
    config.models.cloud.enabled = True
    config.models.cloud.max_requests_per_run = ceiling
    config.models.cloud.max_retries = retries
    registry = ProviderRegistry()
    registry.register(provider)
    return ModelRouter(registry, config)


def request():
    return ChatRequest(model="gpt-6-luna", provider="openai",
                       messages=[ChatMessage(role=Role.USER, content="diagnostic")])


@pytest.mark.parametrize("status", [429, 500, 401, "timeout", "connection"])
def test_sdk_http_attempts_obey_budget(status):
    openai = pytest.importorskip("openai")
    # Use the transport library used by the installed SDK (httpx or httpx2).
    sdk_globals = openai.OpenAI.__init__.__globals__
    transport_api = sdk_globals.get("httpx2") or sdk_globals["httpx"]
    calls = []

    def respond(req):
        calls.append(req)
        if status == "timeout":
            raise transport_api.ReadTimeout("test timeout", request=req)
        if status == "connection":
            raise transport_api.ConnectError("test connection", request=req)
        return transport_api.Response(status, json={"error": {"message": "test failure"}})

    with transport_api.Client(transport=transport_api.MockTransport(respond)) as http:
        client = openai.OpenAI(api_key="test-only", http_client=http, max_retries=10)
        provider = OpenAIProvider(client=client)
        router = make_router(provider)
        with pytest.raises(LLMError):
            router.chat(request())
        expected = 1 if status == 401 else 2
        assert len(calls) == router.cloud_requests_count == expected
        if expected == 2:
            with pytest.raises(QuotaExceededError):
                router.chat(request())
            assert len(calls) == 2


@pytest.mark.parametrize("ceiling", [1, 2])
def test_diagnostic_recovery_shares_http_budget(ceiling):
    openai = pytest.importorskip("openai")
    sdk_globals = openai.OpenAI.__init__.__globals__
    transport_api = sdk_globals.get("httpx2") or sdk_globals["httpx"]
    calls = []

    def respond(req):
        calls.append(json.loads(req.content))
        return transport_api.Response(200, json={
            "id": "test", "created": 0, "object": "chat.completion", "model": "gpt-6-luna",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": VALID},
                         "finish_reason": "length" if len(calls) == 1 else "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
        })

    with transport_api.Client(transport=transport_api.MockTransport(respond)) as http:
        provider = OpenAIProvider(client=openai.OpenAI(api_key="test-only", http_client=http))
        router = make_router(provider, ceiling)
        result = DiagnosticTestAgent(router=router, provider_id="openai", model_name="gpt-6-luna")
        result = result.execute(AgentTask(assigned_role="diagnostic", objective="test"),
                                AgentContext())
        assert result.is_success is (ceiling == 2)
        assert len(calls) == router.cloud_requests_count == ceiling
        assert [c["max_completion_tokens"] for c in calls] == [1024, 2048][:ceiling]
        assert result.token_usage.total_tokens == 6


def test_concurrent_cloud_calls_cannot_overspend():
    provider = MagicMock(provider_id="openai", is_cloud=True)
    router = make_router(provider, ceiling=1)

    def dispatch(_):
        try:
            router.chat(request())
        except QuotaExceededError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(dispatch, range(20))) == 1
    assert provider.chat.call_count == router.cloud_requests_count == 1


def test_zero_cloud_ceiling_prevents_dispatch():
    provider = MagicMock(provider_id="openai", is_cloud=True)
    router = make_router(provider, ceiling=0)
    with pytest.raises(QuotaExceededError):
        router.chat(request())
    provider.chat.assert_not_called()
    assert router.cloud_requests_count == 0


def test_cli_model_test_respects_zero_ceiling(monkeypatch):
    provider = MagicMock(provider_id="openai", is_cloud=True)
    router = make_router(provider, ceiling=0)
    monkeypatch.setattr("yok_ai.cli.load_or_create_config", lambda: router._config)
    monkeypatch.setattr("yok_ai.cli.create_default_registry", lambda config: router.registry)
    result = CliRunner().invoke(
        cli, ["models", "test", "--provider", "openai", "--model", "gpt-6-luna"],
    )
    assert result.exit_code == 1
    assert "Per-run cloud request limit exceeded" in result.output
    provider.chat.assert_not_called()


def test_router_caps_tokens_and_timeout_without_mutating_request():
    provider = MagicMock(provider_id="openai", is_cloud=True)
    router = make_router(provider)
    original = request().model_copy(update={"max_tokens": 9000, "timeout_seconds": 120})
    router.chat(original)
    actual = provider.chat.call_args.args[0]
    assert actual.max_tokens == 4096
    assert actual.timeout_seconds == 60
    assert original.max_tokens == 9000
    assert original.timeout_seconds == 120


def test_gemini_sdk_retry_controls():
    response = SimpleNamespace(candidates=[], text=VALID, usage_metadata=None)
    generate = MagicMock(return_value=response)
    modern = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    GeminiProvider(client=modern).chat(request())
    config = generate.call_args.kwargs["config"]
    assert config["http_options"]["retry_options"] == {"attempts": 1}
    assert config["automatic_function_calling"] == {"disable": True}
    legacy = SimpleNamespace(GenerativeModel=MagicMock())
    legacy.GenerativeModel.return_value.generate_content.return_value = response
    GeminiProvider(client=legacy).chat(request())
    options = legacy.GenerativeModel.return_value.generate_content.call_args.kwargs
    assert options["request_options"]["retry"] is None
