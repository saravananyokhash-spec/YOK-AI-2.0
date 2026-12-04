"""Adversarial control-boundary regressions. No live providers or credentials."""

from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from tests.unit.test_execution_budgets_and_recovery import (
    ProgrammableAgent,
    make_engine,
    make_task,
)
from yok_ai.llm.exceptions import (
    AuthenticationError,
    CloudInferenceNotPermittedError,
    LLMConnectionError,
    LLMHTTPError,
    QuotaExceededError,
    RateLimitError,
)
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent import (
    AgentContext,
    AgentMessage,
    AgentMessageType,
    AgentResult,
    WorkflowDefinition,
    WorkflowLimits,
    WorkflowState,
    WorkflowValidationError,
    classify_failure,
)
from yok_ai.multi_agent.budget import (
    ExecutionBudget,
    ExecutionStoppedError,
    ToolAuthorizationError,
    WorkflowBudgetExceededError,
)
from yok_ai.multi_agent.failure import ContextTransactionError, FailureCategory
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status
from yok_ai.tools.base import BaseTool, ToolContext, ToolResult
from yok_ai.tools.registry import ToolRegistry, create_default_registry
from yok_ai.tools.sandbox import WorkspaceSecurityError, validate_workspace_path


def good(agent, task, **kwargs):
    return AgentResult(
        task_id=task.task_id,
        agent_id=agent.agent_id,
        status=Status.SUCCESS,
        structured_output={"ok": True},
        **kwargs,
    )


def request(tokens=10, provider="openai"):
    return ChatRequest(
        model="fake",
        provider=provider,
        max_tokens=tokens,
        messages=[ChatMessage(role=Role.USER, content="test")],
    )


def run(engine, tasks=None, context=None, **kwargs):
    wf = WorkflowDefinition(tasks=tasks or [make_task("a")], **kwargs)
    ctx = context or AgentContext(run_id=wf.run_id)
    return engine.execute(wf, ctx), ctx


@pytest.mark.parametrize(
    "exc,category",
    [
        (
            RuntimeError("transient connection reset rate limit"),
            FailureCategory.UNEXPECTED_EXCEPTION,
        ),
        (PermissionError("connection reset"), FailureCategory.AUTHORIZATION),
        (AuthenticationError("transient"), FailureCategory.AUTHENTICATION),
        (LLMHTTPError("transient", 403), FailureCategory.AUTHORIZATION),
        (QuotaExceededError("transient"), FailureCategory.CLOUD_QUOTA_EXHAUSTION),
        (WorkspaceSecurityError("transient"), FailureCategory.SECURITY_VIOLATION),
        (ContextTransactionError("transient"), FailureCategory.CONTEXT_TRANSACTION_FAILURE),
        (ToolAuthorizationError("transient"), FailureCategory.TOOL_AUTHORIZATION),
    ],
)
def test_typed_permanent_failures_cannot_be_promoted_by_text(exc, category):
    agent = ProgrammableAgent(actions=[exc] * 3)
    engine, _, _ = make_engine(agent)
    result, _ = run(engine, [make_task("a", max_attempts=3, retry_safe=True)])
    assert result.tasks[0].attempts == 1
    assert result.tasks[0].failure_category == category
    assert not classify_failure(exc).is_retry_eligible


def test_unknown_agent_cannot_replay_even_if_task_declares_retry_safe():
    agent = ProgrammableAgent(actions=[LLMConnectionError("transient")] * 3)
    agent.supports_controlled_replay = False
    engine, _, _ = make_engine(agent)
    result, _ = run(engine, [make_task("a", max_attempts=3, retry_safe=True)])
    assert result.tasks[0].attempts == 1
    assert result.tasks[0].attempt_history[0]["replay_safe"] is False


class SideEffectTool(BaseTool):
    name = "external_write"
    description = "Test side effect"
    parameters = {"type": "object"}

    def __init__(self):
        self.calls = 0

    def execute(self, arguments, context):
        self.calls += 1
        return ToolResult(success=True)


def test_external_tool_effect_prevents_task_replay(tmp_path):
    tool = SideEffectTool()
    registry = ToolRegistry()
    registry.register(tool)

    def action(agent, task, context):
        registry.execute(tool.name, {}, ToolContext(workspace=context.workspace))
        raise LLMConnectionError("transient failure after irreversible operation")

    agent = ProgrammableAgent(actions=[action] * 3)
    agent.allowed_tools.add(tool.name)
    engine, _, _ = make_engine(agent)
    wf = WorkflowDefinition(tasks=[make_task("a", max_attempts=3, retry_safe=True)])
    result = engine.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))
    assert tool.calls == result.tasks[0].attempts == 1
    assert result.resources["execution_steps"] == 2


def test_safe_read_operation_and_transient_failure_can_retry(tmp_path):
    (tmp_path / "data.txt").write_text("data")
    registry = create_default_registry()

    def action(agent, task, context):
        assert registry.execute(
            "read_file", {"path": "data.txt"}, ToolContext(workspace=context.workspace)
        ).success
        if task.attempt_number == 1:
            raise LLMConnectionError("transient")
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action] * 2)
    engine, _, _ = make_engine(agent)
    wf = WorkflowDefinition(tasks=[make_task("a", max_attempts=2, retry_safe=True)])
    result = engine.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))
    assert result.state == WorkflowState.COMPLETED
    assert result.resources["execution_steps"] == 4
    assert result.tasks[0].attempts == 2


@pytest.mark.parametrize("operation", ["provider", "tool"])
def test_internal_steps_reserve_before_operation(operation, tmp_path):
    tool = SideEffectTool()
    tools = ToolRegistry()
    tools.register(tool)

    def action(agent, task, context):
        if operation == "provider":
            agent.router.chat(request(provider="ollama"))
            agent.router.chat(request(provider="ollama"))
        else:
            tools.execute(tool.name, {}, ToolContext(workspace=context.workspace))
            tools.execute(tool.name, {}, ToolContext(workspace=context.workspace))
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action])
    agent.allowed_tools.add(tool.name)
    engine, provider, _ = make_engine(agent)
    result, _ = run(engine, limits=WorkflowLimits(max_steps=2))
    assert result.tasks[0].status == Status.FAILED
    assert result.resources["execution_steps"] == 2
    assert (provider.chat.call_count if operation == "provider" else tool.calls) == 1
    assert result.budget_exhausted


def test_nested_provider_retries_use_one_cloud_counter_and_telemetry():
    def action(agent, task, context):
        agent.router.chat(request())
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action] * 3, provider_id="openai")
    engine, provider, _ = make_engine(agent, cloud=True, cloud_enabled=True, cloud_quota=2)
    engine.router._config.models.cloud.max_retries = 3
    provider.chat.side_effect = RateLimitError("retryable")
    result, _ = run(engine, [make_task("a", max_attempts=3, retry_safe=True)])
    assert provider.chat.call_count == engine.router.cloud_requests_count == 2
    assert result.resources["provider_attempts"] == 2
    assert result.resources["provider_retries"] == 1
    assert result.resources["missing_usage_reports"] == 2
    assert result.tasks[0].attempts == 1


def test_nested_router_calls_reserve_output_capacity_before_recursion():
    def action(agent, task, context):
        agent.router.chat(request(tokens=10))
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action], provider_id="openai")
    engine, provider, _ = make_engine(agent, cloud=True, cloud_enabled=True)

    def nested(req):
        if provider.chat.call_count == 1:
            engine.router.chat(request(tokens=10))
        return ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="ok"),
            token_usage=TokenUsage(completion_tokens=req.max_tokens),
        )

    provider.chat.side_effect = nested
    result, _ = run(engine, limits=WorkflowLimits(max_output_tokens=15))
    assert result.state == WorkflowState.COMPLETED
    assert [c.args[0].max_tokens for c in provider.chat.call_args_list] == [10, 5]
    assert result.reported_completion_tokens == 15
    assert result.resources["remaining_output_tokens"] == 0


def test_partial_and_missing_usage_are_unknown_not_fabricated():
    def action(agent, task, context):
        agent.router.chat(request(5))
        agent.router.chat(request(5))
        return good(agent, task, token_usage=TokenUsage(completion_tokens=999))

    agent = ProgrammableAgent(actions=[action], provider_id="openai")
    engine, provider, _ = make_engine(agent, cloud=True, cloud_enabled=True)
    provider.chat.side_effect = [
        ChatResponse(message=ChatMessage(role=Role.ASSISTANT, content="x")),
        ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="x"),
            token_usage=TokenUsage(
                prompt_tokens=7, completion_tokens=3, total_tokens=10, reasoning_tokens=2
            ),
        ),
    ]
    result, _ = run(engine, limits=WorkflowLimits(max_output_tokens=10))
    assert result.reported_total_tokens == 10
    assert result.reported_completion_tokens == 3
    assert result.reported_reasoning_tokens == 2
    assert result.resources["missing_usage_reports"] == 1
    assert result.resources["reserved_unknown_output_tokens"] == 5
    assert result.resources["remaining_output_tokens"] == 2


@pytest.mark.parametrize("event", ["timeout", "cancel"])
def test_no_provider_or_tool_starts_after_stop(event):
    tool = SideEffectTool()
    tools = ToolRegistry()
    tools.register(tool)

    def action(agent, task, context):
        if event == "timeout":
            clock.advance(2)
        else:
            engine.cancel("operator stop")
        for call in (
            lambda: agent.router.chat(request(provider="ollama")),
            lambda: tools.execute(tool.name, {}, ToolContext(workspace=context.workspace)),
        ):
            with pytest.raises(ExecutionStoppedError):
                call()
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action])
    agent.allowed_tools.add(tool.name)
    engine, provider, clock = make_engine(agent)
    result, ctx = run(engine, [make_task("a", timeout_seconds=1), make_task("b")])
    provider.chat.assert_not_called()
    assert tool.calls == 0 and "a" not in ctx.task_results
    assert result.tasks[0].status == (Status.TIMEOUT if event == "timeout" else Status.CANCELLED)
    assert result.tasks[1].status == (Status.SUCCESS if event == "timeout" else Status.CANCELLED)


@pytest.mark.parametrize("event", ["timeout", "cancel"])
def test_final_commit_boundary_rolls_back_prepared_state(event):
    agent = ProgrammableAgent()
    engine, _, clock = make_engine(agent)
    original = AgentContext.record_task_result

    def late(self, result):
        original(self, result)
        if event == "timeout":
            clock.advance(1)
        else:
            engine.cancel("cancel at commit preparation")

    with patch.object(AgentContext, "record_task_result", late):
        result, ctx = run(engine, [make_task("a", timeout_seconds=1)])
    assert ctx.task_results == {}
    assert result.tasks[0].status == (Status.TIMEOUT if event == "timeout" else Status.CANCELLED)


def test_task_deadline_is_not_reset_between_attempts():
    observed = []

    def action(agent, task, context):
        observed.append(agent.remaining_execution_time())
        clock.advance(0.6)
        if task.attempt_number == 1:
            raise LLMConnectionError("transient")
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action] * 3)
    engine, _, clock = make_engine(agent)
    result, ctx = run(engine, [make_task("a", max_attempts=3, retry_safe=True, timeout_seconds=1)])
    assert result.tasks[0].status == Status.TIMEOUT
    assert result.tasks[0].attempts == 2
    assert observed == pytest.approx([1, 0.4])
    assert ctx.task_results == {}


def test_cancellation_precedence_preserves_committed_upstream():
    def action(agent, task, context):
        if task.task_id == "b":
            engine.cancel("operator stop")
            clock.advance(500)
            raise AuthenticationError("other failure")
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action] * 3)
    engine, _, clock = make_engine(agent)
    result, ctx = run(engine, [make_task("a"), make_task("b", ("a",)), make_task("z")])
    assert result.state == WorkflowState.CANCELLED
    assert set(ctx.task_results) == {"a"}
    assert result.tasks[1].failure_category == FailureCategory.WORKFLOW_CANCELLATION
    assert result.tasks[2].dispatch_count == 0


def test_task_scoped_cancellation_allows_independent_branch():
    def action(agent, task, context):
        agent.cancel_current_task("task stop")
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action])
    engine, _, _ = make_engine(agent)
    result, ctx = run(engine, [make_task("a"), make_task("b", ("a",)), make_task("z")])
    assert [t.status for t in result.tasks] == [Status.CANCELLED, Status.BLOCKED, Status.SUCCESS]
    assert set(ctx.task_results) == {"z"}


def test_nested_other_router_and_counter_reset_fail_closed():
    def action(agent, task, context):
        with pytest.raises(PermissionError):
            agent.router.reset_cloud_count()
        other = ModelRouter(agent.router.registry, agent.router._config)
        with pytest.raises(PermissionError):
            other.chat(request())
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action], provider_id="openai")
    engine, provider, _ = make_engine(agent, cloud=True, cloud_enabled=True)
    result, _ = run(engine)
    assert result.cloud_requests_count == 0
    provider.chat.assert_not_called()


@pytest.mark.parametrize("change", ["capabilities", "allowed_tools", "enabled", "provider"])
def test_authorization_changes_between_attempts_reject_next_dispatch(change):
    def action(agent, task, context):
        if change == "provider":
            engine.router._config.models.cloud.enabled = False
        elif change == "enabled":
            agent.enabled = False
        else:
            getattr(agent, change).clear()
        raise LLMConnectionError("transient")

    agent = ProgrammableAgent(actions=[action] * 3, provider_id="openai")
    engine, provider, _ = make_engine(agent, cloud=True, cloud_enabled=True)
    result, _ = run(
        engine,
        [
            make_task(
                "a",
                max_attempts=3,
                retry_safe=True,
                required_capabilities=["testing"],
                required_tools=["read_file"],
            )
        ],
    )
    assert result.tasks[0].attempts == result.dispatch_count == 1
    assert (
        result.tasks[0].attempt_history[0]["failure_category"] == FailureCategory.TRANSIENT_PROVIDER
    )
    provider.chat.assert_not_called()


def test_pre_dispatch_rejection_does_not_fabricate_attempt():
    agent = ProgrammableAgent()
    engine, _, _ = make_engine(agent)
    engine.message_bus.subscribe("worker", lambda message: setattr(agent, "enabled", False))
    result, _ = run(engine)
    assert result.tasks[0].attempts == result.tasks[0].dispatch_count == result.total_attempts == 0
    assert result.tasks[0].attempt_history == ()


def test_atomic_commit_failure_leaves_no_partial_fields():
    def action(agent, task, context):
        context.requirements.append("must rollback")
        context.shared_metadata["dirty"] = True
        return good(agent, task)

    engine, _, _ = make_engine(ProgrammableAgent(actions=[action]))

    def broken(self, result):
        self.architecture["partial"] = True
        raise RuntimeError("commit failure")

    with patch.object(AgentContext, "record_task_result", broken):
        result, ctx = run(engine)
    assert ctx.requirements == [] and ctx.architecture == {} and ctx.shared_metadata == {}
    assert result.tasks[0].failure_category == FailureCategory.CONTEXT_TRANSACTION_FAILURE


def test_existing_verification_evidence_cannot_be_replaced():
    def action(agent, task, context):
        context.verification_evidence[0]["passed"] = True
        return good(agent, task)

    engine, _, _ = make_engine(ProgrammableAgent(actions=[action]))
    wf = WorkflowDefinition(tasks=[make_task("a")])
    ctx = AgentContext(
        run_id=wf.run_id, verification_evidence=[{"passed": False, "authorized_by": "qa"}]
    )
    result = engine.execute(wf, ctx)
    assert ctx.verification_evidence[0]["passed"] is False
    assert result.tasks[0].status == Status.FAILED


@pytest.mark.parametrize("granted", [False, True])
def test_verification_evidence_requires_trusted_grant(granted):
    def action(agent, task, context):
        context.add_verification_evidence({"passed": True}, "qa")
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action])
    if granted:
        agent.verification_authorizers = frozenset({"qa"})
    engine, _, _ = make_engine(agent)
    result, ctx = run(engine)
    assert result.tasks[0].status == (Status.SUCCESS if granted else Status.FAILED)
    assert len(ctx.verification_evidence) == int(granted)


def test_attempt_audit_has_one_logical_outcome_and_rejects_stale_message():
    def action(agent, task, context):
        agent.message_bus.publish(
            AgentMessage(
                sender=agent.agent_id,
                recipient="orchestrator",
                run_id=context.run_id,
                correlation_id=task.task_id,
                message_type=AgentMessageType.COMPLETION_NOTIFICATION,
            )
        )
        if task.attempt_number == 1:
            raise LLMConnectionError("transient")
        with pytest.raises(WorkflowValidationError):
            agent.message_bus.publish(
                AgentMessage(
                    sender=agent.agent_id,
                    recipient="orchestrator",
                    run_id=context.run_id,
                    correlation_id=task.task_id,
                    payload={"attempt": 1},
                    message_type=AgentMessageType.TASK_RESULT,
                )
            )
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action] * 2)
    engine, _, _ = make_engine(agent)
    result, _ = run(engine, [make_task("a", max_attempts=2, retry_safe=True)])
    assert result.state == WorkflowState.COMPLETED
    log = engine.auditor.get_audit_log()
    assert len([e for e in log if e["event_type"] == "TASK_FINALIZED"]) == 1
    reconciled = [e for e in log if e["event_type"] == "OUTCOME_RECONCILED"]
    assert reconciled[0]["superseded_premature_success"] is True
    assert reconciled[1]["superseded_premature_success"] is False


def test_audit_history_bounded_sanitized_and_detached():
    from yok_ai.multi_agent.audit import WorkflowMessageAuditor
    from yok_ai.multi_agent.bus import MessageBus

    auditor = WorkflowMessageAuditor("run", max_audit_log=2)
    bus = MessageBus(max_history=2, auditor=auditor)
    for _ in range(5):
        bus.publish(
            AgentMessage(
                sender="agent",
                recipient="other",
                run_id="run",
                message_type=AgentMessageType.INFORMATION_SHARING,
                payload={"nested": [{"key": "sk-1234567890abcdefghijk"}]},
            )
        )
    assert auditor.audit_count == bus.message_count == 2
    assert "sk-1234567890" not in str(auditor.get_audit_log())
    assert "sk-1234567890" not in str(bus.get_messages())
    bus.get_messages()[0].payload["changed"] = True
    assert "changed" not in bus.get_messages()[0].payload


def test_provider_request_timeout_and_option_caps_are_forwarded():
    def action(agent, task, context):
        req = request(100, "ollama").model_copy(update={"options": {"num_predict": -1}})
        agent.router.chat(req)
        return good(agent, task)

    engine, provider, _ = make_engine(ProgrammableAgent(actions=[action]))
    result, _ = run(
        engine,
        [make_task("a", timeout_seconds=0.25)],
        limits=WorkflowLimits(max_request_output_tokens=4),
    )
    sent = provider.chat.call_args.args[0]
    assert sent.timeout_seconds == 0.25
    assert sent.max_tokens == sent.options["num_predict"] == 4
    assert result.state == WorkflowState.COMPLETED


def test_ollama_applies_request_timeout_and_disables_hidden_retry_in_controlled_run():
    from yok_ai.llm.providers.ollama import OllamaProvider

    seen = []

    def transport(req):
        seen.append(req.extensions["timeout"])
        raise httpx.ConnectError("offline", request=req)

    local = OllamaProvider(transport=httpx.MockTransport(transport), max_retries=3)

    def action(agent, task, context):
        agent.router.chat(request(provider="ollama"), allow_fallback=False)
        return good(agent, task)

    engine, _, _ = make_engine(ProgrammableAgent(actions=[action]))
    engine.router.registry.register(local)
    try:
        result, _ = run(engine, [make_task("a", timeout_seconds=0.25)])
    finally:
        local.close()
    assert len(seen) == 1
    assert all(t == 0.25 for t in seen[0].values())
    assert result.resources["provider_attempts"] == 1


def test_control_binding_removed_after_run_and_fresh_run_has_fresh_budget():
    from yok_ai.execution_control import active_execution

    engine, _, _ = make_engine(ProgrammableAgent())
    first, _ = run(engine)
    first_budget = engine.budget
    second, _ = run(engine)
    assert first_budget is not engine.budget
    assert first.total_attempts == second.total_attempts == 1
    assert active_execution.get() is None and engine.router._execution_control is None
    engine.router.reset_cloud_count()


def test_untrusted_metadata_cannot_enable_recovery():
    engine, _, _ = make_engine(ProgrammableAgent())
    engine.enable_recovery = False
    with pytest.raises(WorkflowValidationError):
        run(
            engine,
            [make_task("a", max_attempts=2, retry_safe=True)],
            metadata={"enable_recovery": True, "phase": "3.4"},
        )


def test_injected_budget_must_match_router_limits_and_be_single_use():
    engine, _, clock = make_engine(ProgrammableAgent())
    engine._provided_budget = ExecutionBudget(WorkflowLimits(max_tasks=10), engine.router, clock)
    with pytest.raises(WorkflowValidationError):
        run(engine)
    engine._provided_budget = ExecutionBudget(
        WorkflowLimits(), ModelRouter(ProviderRegistry()), clock
    )
    with pytest.raises(WorkflowValidationError):
        run(engine)


@pytest.mark.parametrize("path", ["../outside", "file:stream", "CON.txt", "NUL", "../../x"])
def test_artifact_security_blocks_escape(path, tmp_path):
    def action(agent, task, context):
        context.add_artifact("bad", path)
        return good(agent, task)

    engine, _, _ = make_engine(ProgrammableAgent(actions=[action]))
    wf = WorkflowDefinition(tasks=[make_task("a")])
    ctx = AgentContext(run_id=wf.run_id, workspace=tmp_path)
    result = engine.execute(wf, ctx)
    assert result.tasks[0].failure_category == FailureCategory.SECURITY_VIOLATION
    assert ctx.artifacts == {}


def test_workspace_link_resolution_blocks_outside_target(tmp_path, monkeypatch):
    # Portable fallback exercises canonical junction/symlink resolution without elevated creation.
    ws = tmp_path / "workspace"
    ws.mkdir()
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        if str(path).endswith("junction"):
            return tmp_path / "outside"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    with pytest.raises(WorkspaceSecurityError):
        validate_workspace_path(ws, "junction")


def test_actual_junction_or_symlink_escape_is_rejected(tmp_path):
    import os
    import subprocess

    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    link = ws / "link"
    if os.name == "nt":
        created = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True
        )
        if created.returncode and b"Access is denied" in created.stderr:
            pytest.skip(
                "Windows sandbox denies junction creation; canonical-resolution test remains active"
            )
        created.check_returncode()
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(WorkspaceSecurityError):
            validate_workspace_path(ws, "link/escape.txt")
    finally:
        if os.name == "nt":
            link.rmdir()  # Remove the junction only; its target is retained.
        else:
            link.unlink()
    assert outside.is_dir()


@pytest.mark.parametrize("expire_in_authorizer", [False, True])
def test_shell_timeout_cap_and_post_authorization_deadline(expire_in_authorizer):
    from unittest.mock import MagicMock

    from yok_ai.tools.shell import RunShellCommandTool

    def authorizer(command, context):
        if expire_in_authorizer:
            clock.advance(1)
        return True

    tools = ToolRegistry()
    tools.register(RunShellCommandTool(authorizer=authorizer))

    def action(agent, task, context):
        tools.execute(
            "run_shell_command",
            {"command": 'python -c "print(1)"', "timeout_seconds": 100},
            ToolContext(workspace=context.workspace),
        )
        return good(agent, task)

    agent = ProgrammableAgent(actions=[action])
    agent.allowed_tools.add("run_shell_command")
    engine, _, clock = make_engine(agent)
    process = MagicMock()
    process.communicate.return_value = ("1", "")
    process.returncode = 0
    with patch("yok_ai.tools.shell.subprocess.Popen", return_value=process) as spawn:
        result, _ = run(engine, [make_task("a", timeout_seconds=0.25)])
    if expire_in_authorizer:
        spawn.assert_not_called()
        assert result.tasks[0].status == Status.TIMEOUT
    else:
        assert spawn.call_count == 1
        assert process.communicate.call_args.kwargs["timeout"] == 0.25
        assert result.state == WorkflowState.COMPLETED


def test_cancellation_before_execution_has_zero_attempts():
    engine, provider, _ = make_engine(ProgrammableAgent())
    engine.cancel("already cancelled")
    result, ctx = run(engine)
    assert result.state == WorkflowState.CANCELLED and result.dispatch_count == 0
    assert result.resources["execution_steps"] == 0
    assert ctx.task_results == {}
    provider.chat.assert_not_called()


def test_fake_agent_report_cannot_exceed_output_budget_and_commit():
    def action(agent, task, context):
        context.requirements.append("uncommitted")
        return good(agent, task, token_usage=TokenUsage(completion_tokens=11))

    engine, _, _ = make_engine(ProgrammableAgent(actions=[action]))
    result, ctx = run(engine, limits=WorkflowLimits(max_output_tokens=10))
    assert result.state == WorkflowState.FAILED
    assert result.reported_completion_tokens == 11
    assert ctx.task_results == {} and ctx.requirements == []
    assert result.budget_exhausted


def test_successful_provider_report_not_counted_again_from_agent_result():
    def action(agent, task, context):
        response = agent.router.chat(request(10))
        return good(agent, task, token_usage=response.token_usage)

    agent = ProgrammableAgent(actions=[action], provider_id="openai")
    engine, provider, _ = make_engine(agent, cloud=True, cloud_enabled=True)
    provider.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content="x"),
        token_usage=TokenUsage(
            prompt_tokens=2, completion_tokens=4, total_tokens=6, reasoning_tokens=3
        ),
    )
    result, _ = run(engine)
    assert result.reported_total_tokens == 6
    assert result.reported_reasoning_tokens == 3
    assert result.reported_completion_tokens == 4
    assert result.resources["usage_reports"] == 1


def test_ignored_resource_exhaustion_cannot_commit_success():
    def action(agent, task, context):
        with pytest.raises(WorkflowBudgetExceededError):
            agent.router.chat(request(provider="ollama"))
        return good(agent, task)

    engine, provider, _ = make_engine(ProgrammableAgent(actions=[action]))
    result, ctx = run(engine, limits=WorkflowLimits(max_steps=1))
    provider.chat.assert_not_called()
    assert result.state == WorkflowState.FAILED and ctx.task_results == {}


@pytest.mark.parametrize("kind", ["zero", "negative", "bool", "hard_timeout"])
def test_invalid_budget_guarantees_rejected_before_dispatch(kind):
    engine, provider, _ = make_engine(ProgrammableAgent())
    wf = WorkflowDefinition(tasks=[make_task("a")])
    data = wf.model_dump()
    if kind == "hard_timeout":
        data["limits"]["hard_timeout"] = True
    else:
        data["limits"]["max_request_output_tokens"] = {"zero": 0, "negative": -1, "bool": True}[
            kind
        ]
    with pytest.raises(ValueError):
        engine.execute(WorkflowDefinition.model_construct(**data))
    provider.chat.assert_not_called()


def test_missing_required_artifact_is_not_success():
    engine, _, _ = make_engine(ProgrammableAgent())
    result, ctx = run(engine, [make_task("a", expected_artifacts=["required.txt"])])
    assert result.tasks[0].status == Status.FAILED
    assert ctx.task_results == {}


def test_nested_dependency_mutation_and_failed_retry_leave_upstream_intact():
    def action(agent, task, context):
        if task.task_id == "a":
            result = good(agent, task)
            result.structured_output = {"nested": {"values": [1, 2]}}
            return result
        handoff = context.get_dependency_handoff("a")
        handoff.structured_output["nested"]["values"].append(99)
        context.task_results["a"].structured_output["nested"]["values"].append(88)
        if task.attempt_number == 1:
            raise LLMConnectionError("transient")
        return good(agent, task)

    engine, _, _ = make_engine(ProgrammableAgent(actions=[action] * 3))
    result, ctx = run(
        engine, [make_task("a"), make_task("b", ("a",), max_attempts=2, retry_safe=True)]
    )
    assert result.state == WorkflowState.COMPLETED
    assert ctx.task_results["a"].structured_output == {"nested": {"values": [1, 2]}}


def test_partial_provider_metadata_does_not_invent_total_usage():
    from yok_ai.llm.schemas import ProviderMetadata

    response = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content="x"),
        metadata=ProviderMetadata(eval_count=5),
    )
    assert response.token_usage.completion_tokens == 5
    assert response.token_usage.prompt_tokens is None
    assert response.token_usage.total_tokens is None


@pytest.mark.parametrize(
    "exc",
    [
        AuthenticationError("no", retryable=True),
        CloudInferenceNotPermittedError("no"),
        QuotaExceededError("no", retryable=True),
    ],
)
def test_provider_retry_loop_never_retries_authorization_or_quota(exc):
    def action(agent, task, context):
        agent.router.chat(request())
        return good(agent, task)

    engine, provider, _ = make_engine(
        ProgrammableAgent(actions=[action], provider_id="openai"), cloud=True, cloud_enabled=True
    )
    engine.router._config.models.cloud.max_retries = 3
    provider.chat.side_effect = exc
    result, _ = run(engine, [make_task("a", max_attempts=3, retry_safe=True)])
    assert provider.chat.call_count == result.resources["provider_attempts"] == 1
    assert result.resources["provider_retries"] == 0


def test_nested_orchestrator_cannot_replace_active_budget():
    nested, provider, _ = make_engine(ProgrammableAgent())

    def action(agent, task, context):
        with pytest.raises(RuntimeError, match="Nested workflow"):
            run(nested)
        return good(agent, task)

    engine, _, _ = make_engine(ProgrammableAgent(actions=[action]))
    result, _ = run(engine)
    assert result.state == WorkflowState.COMPLETED
    assert nested.budget is None
    provider.chat.assert_not_called()


def test_rejected_result_message_does_not_poison_valid_attempt():
    from yok_ai.multi_agent.audit import WorkflowMessageAuditor
    from yok_ai.multi_agent.workflow import WorkflowAssignment

    auditor = WorkflowMessageAuditor(
        "run",
        {"a": WorkflowAssignment(task_id="a", agent_id="worker", role="tester")},
        strict_attempts=True,
    )
    auditor.begin_attempt("a", 1)
    msg = AgentMessage(
        sender="wrong",
        recipient="orchestrator",
        run_id="run",
        correlation_id="a",
        message_type=AgentMessageType.TASK_RESULT,
    )
    with pytest.raises(WorkflowValidationError):
        auditor.audit_message(msg)
    msg.sender = "worker"
    auditor.audit_message(msg)
    assert auditor.audit_count == 1
