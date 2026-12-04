"""Unit tests for diagnostic token budgeting, response validation, and bounded recovery."""

import json
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from yok_ai.config import YokConfig, get_config_path
from yok_ai.llm.exceptions import (
    AuthenticationError,
    CloudInferenceNotPermittedError,
    TokenExhaustionError,
)
from yok_ai.llm.providers.openai import OpenAIProvider
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Role,
    TokenUsage,
)
from yok_ai.multi_agent.bus import AgentMessage, AgentMessageType, MessageBus
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.diagnostic import (
    DiagnosticTestAgent,
    _extract_and_validate_json,
)
from yok_ai.multi_agent.lifecycle import AgentLifecycleState
from yok_ai.multi_agent.protocol import AgentTask, TaskExecutionStatus


def _create_mock_chat_response(
    content: str,
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 10,
    reasoning_tokens: int | None = None,
    provider: str = "ollama",
    model: str = "qwen2.5:3b",
) -> ChatResponse:
    """Helper to construct ChatResponse for unit testing."""
    return ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content=content),
        provider=provider,
        model=model,
        finish_reason=finish_reason,
        token_usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            reasoning_tokens=reasoning_tokens,
        ),
    )


class TestStructuredSchemaValidation:
    """Test deterministic JSON schema parsing and strict field validation."""

    def test_successful_structured_json_validation(self) -> None:
        """Verify exact diagnostic schema matches."""
        raw = '{"status": "ok", "summary": "Diagnostic agent ready"}'
        parsed = _extract_and_validate_json(raw)
        assert parsed.status == "ok"
        assert parsed.summary == "Diagnostic agent ready"

    def test_markdown_fenced_json_extracted(self) -> None:
        """Verify JSON wrapped inside markdown code fences is extracted."""
        raw = (
            "```json\n"
            '{\n  "status": "ok",\n  "summary": "Diagnostic agent ready"\n}\n'
            "```"
        )
        parsed = _extract_and_validate_json(raw)
        assert parsed.status == "ok"
        assert parsed.summary == "Diagnostic agent ready"

    def test_invalid_status_rejected(self) -> None:
        """Verify schema rejects status values other than 'ok'."""
        raw = '{"status": "error", "summary": "Diagnostic agent ready"}'
        with pytest.raises(ValidationError):
            _extract_and_validate_json(raw)

    def test_invalid_summary_rejected(self) -> None:
        """Verify schema rejects unexpected summary prose."""
        raw = '{"status": "ok", "summary": "Some arbitrary summary"}'
        with pytest.raises(ValidationError, match="Expected diagnostic summary"):
            _extract_and_validate_json(raw)

    def test_missing_schema_fields_rejected(self) -> None:
        """Verify schema rejects JSON missing required fields."""
        raw = '{"status": "ok"}'
        with pytest.raises(ValidationError):
            _extract_and_validate_json(raw)

    def test_malformed_json_rejected(self) -> None:
        """Verify truncated or malformed JSON raises JSONDecodeError."""
        raw = '{"status": "ok", "summary": "Diag'
        with pytest.raises(json.JSONDecodeError):
            _extract_and_validate_json(raw)

    def test_empty_response_rejected(self) -> None:
        """Verify empty model response raises ValueError."""
        with pytest.raises(ValueError, match="Model response is empty"):
            _extract_and_validate_json("")


class TestTokenBudgetingAndCeilings:
    """Test provider-aware token budgeting and ceiling enforcement."""

    def test_local_diagnostic_token_budget_256(self) -> None:
        """Verify local diagnostic starts with 256 token budget."""
        mock_router = MagicMock(spec=ModelRouter)
        mock_prov = MagicMock()
        mock_prov.is_cloud = False
        mock_prov.provider_id = "ollama"
        mock_router.route.return_value = (mock_prov, "qwen2.5:3b")

        mock_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diagnostic agent ready"}'
        )
        mock_router.chat.return_value = mock_resp

        agent = DiagnosticTestAgent(router=mock_router)
        task = AgentTask(assigned_role="diagnostic", objective="Self-test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is True

        call_req: ChatRequest = mock_router.chat.call_args[0][0]
        assert call_req.max_tokens == 256
        assert result.structured_output["effective_token_budget"] == 256

    def test_cloud_diagnostic_token_budget_1024(self) -> None:
        """Verify cloud diagnostic starts with 1024 token budget."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.max_output_tokens = 4096

        mock_router = MagicMock(spec=ModelRouter)
        mock_router._config = cfg
        mock_router.cloud_requests_count = 0

        mock_prov = MagicMock()
        mock_prov.is_cloud = True
        mock_prov.provider_id = "openai"
        mock_router.route.return_value = (mock_prov, "gpt-6-luna")

        mock_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diagnostic agent ready"}',
            provider="openai",
            model="gpt-6-luna",
        )
        mock_router.chat.return_value = mock_resp

        agent = DiagnosticTestAgent(
            router=mock_router,
            provider_id="openai",
            model_name="gpt-6-luna",
        )
        task = AgentTask(assigned_role="diagnostic", objective="Cloud self-test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is True

        call_req: ChatRequest = mock_router.chat.call_args[0][0]
        assert call_req.max_tokens == 1024
        assert result.structured_output["effective_token_budget"] == 1024

    def test_configured_token_ceiling_enforced(self) -> None:
        """Verify configured ceiling caps initial and recovery budgets."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.max_output_tokens = 500  # Ceiling lower than 1024

        mock_router = MagicMock(spec=ModelRouter)
        mock_router._config = cfg
        mock_router.cloud_requests_count = 0

        mock_prov = MagicMock()
        mock_prov.is_cloud = True
        mock_prov.provider_id = "openai"
        mock_router.route.return_value = (mock_prov, "gpt-6-luna")

        mock_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diagnostic agent ready"}',
            provider="openai",
            model="gpt-6-luna",
        )
        mock_router.chat.return_value = mock_resp

        agent = DiagnosticTestAgent(
            router=mock_router,
            provider_id="openai",
            model_name="gpt-6-luna",
        )
        task = AgentTask(assigned_role="diagnostic", objective="Ceiling test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is True

        call_req: ChatRequest = mock_router.chat.call_args[0][0]
        assert call_req.max_tokens == 500
        assert result.structured_output["effective_token_budget"] == 500


class TestTokenExhaustionAndBoundedRecovery:
    """Test token limit exhaustion handling, recovery limits, and failure modes."""

    def test_empty_reasoning_response_triggers_recovery(self) -> None:
        """Verify empty reasoning response with finish_reason='length' triggers retry."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.max_output_tokens = 4096

        mock_router = MagicMock(spec=ModelRouter)
        mock_router._config = cfg
        mock_router.cloud_requests_count = 0

        mock_prov = MagicMock()
        mock_prov.is_cloud = True
        mock_prov.provider_id = "openai"
        mock_router.route.return_value = (mock_prov, "gpt-6-luna")

        # 1st call raises TokenExhaustionError (empty response, finish_reason=length)
        # 2nd call succeeds with valid JSON
        first_error = TokenExhaustionError(
            "OpenAI response exhausted token budget (finish_reason='length')",
            finish_reason="length",
            token_usage=TokenUsage(prompt_tokens=10, completion_tokens=1024),
        )
        second_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diagnostic agent ready"}',
            provider="openai",
            model="gpt-6-luna",
            prompt_tokens=10,
            completion_tokens=30,
        )
        mock_router.chat.side_effect = [first_error, second_resp]

        agent = DiagnosticTestAgent(
            router=mock_router,
            provider_id="openai",
            model_name="gpt-6-luna",
        )
        task = AgentTask(assigned_role="diagnostic", objective="Recovery test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is True
        assert result.structured_output["retry_count"] == 1
        assert result.structured_output["effective_token_budget"] == 2048
        assert mock_router.chat.call_count == 2

        first_req = mock_router.chat.call_args_list[0][0][0]
        second_req = mock_router.chat.call_args_list[1][0][0]
        assert first_req.max_tokens == 1024
        assert second_req.max_tokens == 2048

    def test_truncated_local_response_triggers_recovery(self) -> None:
        """Verify local response with finish_reason='length' triggers recovery to 512."""
        mock_router = MagicMock(spec=ModelRouter)
        mock_prov = MagicMock()
        mock_prov.is_cloud = False
        mock_prov.provider_id = "ollama"
        mock_router.route.return_value = (mock_prov, "qwen2.5:3b")

        # 1st call truncated mid-sentence with finish_reason='length'
        first_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diag',
            finish_reason="length",
        )
        # 2nd call completes cleanly
        second_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diagnostic agent ready"}',
            finish_reason="stop",
        )
        mock_router.chat.side_effect = [first_resp, second_resp]

        agent = DiagnosticTestAgent(router=mock_router)
        task = AgentTask(assigned_role="diagnostic", objective="Local recovery test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is True
        assert result.structured_output["retry_count"] == 1
        assert result.structured_output["effective_token_budget"] == 512
        assert mock_router.chat.call_count == 2

    def test_recovery_fails_after_max_one_retry(self) -> None:
        """Verify token exhaustion fails after reaching max 1 retry."""
        mock_router = MagicMock(spec=ModelRouter)
        mock_prov = MagicMock()
        mock_prov.is_cloud = False
        mock_prov.provider_id = "ollama"
        mock_router.route.return_value = (mock_prov, "qwen2.5:3b")

        exhausted_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diag',
            finish_reason="length",
        )
        mock_router.chat.return_value = exhausted_resp

        agent = DiagnosticTestAgent(router=mock_router)
        task = AgentTask(assigned_role="diagnostic", objective="Exhaustion limit test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is False
        assert result.status == TaskExecutionStatus.FAILED
        assert result.structured_output["retry_count"] == 1
        assert "truncated due to token limit" in (result.error or "")
        assert mock_router.chat.call_count == 2
        assert agent.state == AgentLifecycleState.FAILED

    def test_recovery_blocked_by_token_ceiling(self) -> None:
        """Verify retry is skipped when configured token ceiling prevents budget increase."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.max_output_tokens = 1024  # ceiling equals initial budget

        mock_router = MagicMock(spec=ModelRouter)
        mock_router._config = cfg
        mock_router.cloud_requests_count = 0

        mock_prov = MagicMock()
        mock_prov.is_cloud = True
        mock_prov.provider_id = "openai"
        mock_router.route.return_value = (mock_prov, "gpt-6-luna")

        token_err = TokenExhaustionError(
            "Exhausted",
            finish_reason="length",
            token_usage=TokenUsage(prompt_tokens=10, completion_tokens=1024),
        )
        mock_router.chat.side_effect = token_err

        agent = DiagnosticTestAgent(
            router=mock_router,
            provider_id="openai",
            model_name="gpt-6-luna",
        )
        task = AgentTask(assigned_role="diagnostic", objective="Ceiling block test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is False
        assert result.structured_output["retry_count"] == 0
        assert mock_router.chat.call_count == 1  # No repeated retry

    def test_recovery_blocked_by_exhausted_request_budget(self) -> None:
        """Verify retry is skipped when cloud request budget is exhausted."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = True
        cfg.models.cloud.max_output_tokens = 4096
        cfg.models.cloud.max_requests_per_run = 1  # only 1 request permitted

        mock_router = MagicMock(spec=ModelRouter)
        mock_router._config = cfg
        mock_router.cloud_requests_count = 1  # already consumed 1 request

        mock_prov = MagicMock()
        mock_prov.is_cloud = True
        mock_prov.provider_id = "openai"
        mock_router.route.return_value = (mock_prov, "gpt-6-luna")

        token_err = TokenExhaustionError(
            "Exhausted",
            finish_reason="length",
            token_usage=TokenUsage(prompt_tokens=10, completion_tokens=1024),
        )
        mock_router.chat.side_effect = token_err

        agent = DiagnosticTestAgent(
            router=mock_router,
            provider_id="openai",
            model_name="gpt-6-luna",
        )
        task = AgentTask(assigned_role="diagnostic", objective="Request budget block test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is False
        assert result.structured_output["retry_count"] == 0
        assert mock_router.chat.call_count == 1

    def test_non_retryable_error_does_not_retry(self) -> None:
        """Verify non-retryable error (e.g. AuthenticationError) fails immediately."""
        mock_router = MagicMock(spec=ModelRouter)
        mock_prov = MagicMock()
        mock_prov.is_cloud = False
        mock_prov.provider_id = "ollama"
        mock_router.route.return_value = (mock_prov, "qwen2.5:3b")

        mock_router.chat.side_effect = AuthenticationError("Invalid API key")

        agent = DiagnosticTestAgent(router=mock_router)
        task = AgentTask(assigned_role="diagnostic", objective="Auth failure test")
        context = AgentContext()

        result = agent.execute(task, context)
        assert result.is_success is False
        assert result.structured_output["retry_count"] == 0
        assert mock_router.chat.call_count == 1
        assert "Invalid API key" in (result.error or "")


class TestMessageBusProtocolCorrections:
    """Test message directions, run IDs, correlation IDs, and deduplication."""

    def test_successful_message_direction_and_ids(self) -> None:
        """Verify Orchestrator -> Agent (ASSIGNMENT) and Agent -> Orchestrator (RESULT/COMPLETION).
        """
        mock_router = MagicMock(spec=ModelRouter)
        mock_prov = MagicMock()
        mock_prov.is_cloud = False
        mock_prov.provider_id = "ollama"
        mock_router.route.return_value = (mock_prov, "qwen2.5:3b")

        mock_resp = _create_mock_chat_response(
            '{"status": "ok", "summary": "Diagnostic agent ready"}'
        )
        mock_router.chat.return_value = mock_resp

        bus = MessageBus()
        agent = DiagnosticTestAgent(router=mock_router, message_bus=bus)
        task = AgentTask(assigned_role="diagnostic", objective="Bus direction check")
        context = AgentContext()

        # Orchestrator issues TASK_ASSIGNMENT
        bus.publish(
            AgentMessage(
                sender="orchestrator",
                recipient=agent.agent_id,
                run_id=context.run_id,
                correlation_id=task.task_id,
                message_type=AgentMessageType.TASK_ASSIGNMENT,
                payload={"task_id": task.task_id, "objective": task.objective},
            )
        )

        agent.transition_to(AgentLifecycleState.READY)
        result = agent.execute(task, context)
        assert result.is_success is True

        msgs = bus.get_messages(run_id=context.run_id)
        assert len(msgs) == 3

        # 1. TASK_ASSIGNMENT: orchestrator -> agent
        assert msgs[0].sender == "orchestrator"
        assert msgs[0].recipient == agent.agent_id
        assert msgs[0].message_type == AgentMessageType.TASK_ASSIGNMENT
        assert msgs[0].correlation_id == task.task_id

        # 2. TASK_RESULT: agent -> orchestrator
        assert msgs[1].sender == agent.agent_id
        assert msgs[1].recipient == "orchestrator"
        assert msgs[1].message_type == AgentMessageType.TASK_RESULT
        assert msgs[1].correlation_id == task.task_id
        assert msgs[1].payload["structured_output"]["status"] == "ok"

        # 3. COMPLETION_NOTIFICATION: agent -> orchestrator
        assert msgs[2].sender == agent.agent_id
        assert msgs[2].recipient == "orchestrator"
        assert msgs[2].message_type == AgentMessageType.COMPLETION_NOTIFICATION
        assert msgs[2].correlation_id == task.task_id
        assert msgs[2].payload["status"] == "SUCCESS"

    def test_failure_message_direction_and_ids(self) -> None:
        """Verify failure emits ERROR_REPORTING with correct correlation_id."""
        mock_router = MagicMock(spec=ModelRouter)
        mock_prov = MagicMock()
        mock_prov.is_cloud = False
        mock_prov.provider_id = "ollama"
        mock_router.route.return_value = (mock_prov, "qwen2.5:3b")
        mock_router.chat.side_effect = RuntimeError("Fatal hardware failure")

        bus = MessageBus()
        agent = DiagnosticTestAgent(router=mock_router, message_bus=bus)
        task = AgentTask(assigned_role="diagnostic", objective="Bus failure check")
        context = AgentContext()

        # Orchestrator issues TASK_ASSIGNMENT
        bus.publish(
            AgentMessage(
                sender="orchestrator",
                recipient=agent.agent_id,
                run_id=context.run_id,
                correlation_id=task.task_id,
                message_type=AgentMessageType.TASK_ASSIGNMENT,
                payload={"task_id": task.task_id, "objective": task.objective},
            )
        )

        agent.transition_to(AgentLifecycleState.READY)
        result = agent.execute(task, context)
        assert result.is_success is False

        msgs = bus.get_messages(run_id=context.run_id)
        assert len(msgs) == 2

        # 1. TASK_ASSIGNMENT: orchestrator -> agent
        assert msgs[0].sender == "orchestrator"
        assert msgs[0].recipient == agent.agent_id

        # 2. ERROR_REPORTING: agent -> orchestrator
        assert msgs[1].sender == agent.agent_id
        assert msgs[1].recipient == "orchestrator"
        assert msgs[1].message_type == AgentMessageType.ERROR_REPORTING
        assert msgs[1].correlation_id == task.task_id
        assert "Fatal hardware failure" in msgs[1].payload["error"]


class TestReasoningTokenObservability:
    """Test reasoning token extraction and reporting across providers."""

    def test_reasoning_tokens_extracted_from_details(self) -> None:
        """Verify reasoning_tokens extracted from completion_tokens_details."""
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_choice.message.content = '{"status": "ok", "summary": "Diagnostic agent ready"}'
        mock_choice.message.tool_calls = None

        mock_details = MagicMock()
        mock_details.reasoning_tokens = 64

        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 15
        mock_usage.completion_tokens = 80
        mock_usage.total_tokens = 95
        mock_usage.completion_tokens_details = mock_details

        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = mock_usage
        mock_client.chat.completions.create.return_value = mock_completion

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-6-luna",
            messages=[ChatMessage(role=Role.USER, content="Hello")],
        )

        resp = prov.chat(req)
        assert resp.token_usage is not None
        assert resp.token_usage.prompt_tokens == 15
        assert resp.token_usage.completion_tokens == 80
        assert resp.token_usage.total_tokens == 95
        assert resp.token_usage.reasoning_tokens == 64

    def test_missing_reasoning_tokens_handled(self) -> None:
        """Verify reasoning_tokens is None when details are absent."""
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_choice.message.content = "Standard output"
        mock_choice.message.tool_calls = None

        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 10
        mock_usage.completion_tokens = 20
        mock_usage.total_tokens = 30
        mock_usage.completion_tokens_details = None

        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = mock_usage
        mock_client.chat.completions.create.return_value = mock_completion

        prov = OpenAIProvider(api_key="mock_key", client=mock_client)
        req = ChatRequest(
            model="gpt-4o",
            messages=[ChatMessage(role=Role.USER, content="Hi")],
        )

        resp = prov.chat(req)
        assert resp.token_usage is not None
        assert resp.token_usage.reasoning_tokens is None


class TestConfigurationIsolationAndSecurity:
    """Test persistent configuration isolation and security policy enforcement."""

    def test_cloud_authorization_enforced(self) -> None:
        """Verify CloudInferenceNotPermittedError raised when cloud is not enabled."""
        cfg = YokConfig()
        cfg.models.cloud.enabled = False

        reg = ProviderRegistry()
        mock_cloud = MagicMock()
        mock_cloud.is_cloud = True
        mock_cloud.provider_id = "openai"
        reg.register(mock_cloud, "openai")

        router = ModelRouter(reg, config=cfg)
        with pytest.raises(CloudInferenceNotPermittedError):
            router.route(provider="openai", model="gpt-6-luna")

    def test_persistent_config_remains_unmodified(self) -> None:
        """Verify the user's active config file is not altered during tests."""
        cfg_path = get_config_path()
        original_content = None
        if cfg_path.exists():
            original_content = cfg_path.read_text(encoding="utf-8")

        # Run an isolated test using in-memory config
        isolated_cfg = YokConfig()
        isolated_cfg.models.cloud.enabled = True
        isolated_cfg.models.cloud.max_output_tokens = 2048

        assert isolated_cfg.models.cloud.enabled is True

        # Assert disk config file remains exactly identical
        if original_content is not None:
            assert cfg_path.read_text(encoding="utf-8") == original_content
