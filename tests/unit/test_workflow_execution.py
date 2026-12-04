"""Deterministic execution regressions using fake agents and mocked providers only."""

from asyncio import CancelledError
from itertools import permutations
from unittest.mock import MagicMock

import pytest

from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import CloudInferenceNotPermittedError
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role
from yok_ai.multi_agent import (
    AgentContext,
    AgentMessageType,
    AgentRegistry,
    AgentResult,
    BaseAgent,
    CentralOrchestrator,
    MessageBus,
    WorkflowDefinition,
    WorkflowExecutionResult,
    WorkflowLimits,
    WorkflowState,
    WorkflowTask,
    WorkflowValidationError,
)
from yok_ai.multi_agent import (
    AgentLifecycleState as Lifecycle,
)
from yok_ai.multi_agent import (
    TaskExecutionStatus as Status,
)


class FakeAgent(BaseAgent):
    def __init__(self, agent_id="worker", action=None, **kwargs):
        super().__init__(
            agent_id,
            agent_id,
            "tester",
            capabilities=["testing"],
            allowed_tools=["read_file"],
            **kwargs,
        )
        self.action = action
        self.calls = []
        self.routers = []

    def execute(self, task, context):
        self.transition_to(Lifecycle.RUNNING)
        self.calls.append(task.task_id)
        self.routers.append(self.router)
        if self.action:
            return self.action(self, task, context)
        return good(self, task)


def good(agent, task, **kwargs):
    return AgentResult(
        task_id=task.task_id,
        agent_id=agent.agent_id,
        status=Status.SUCCESS,
        structured_output={"value": 1},
        **kwargs,
    )


def task(tid, deps=(), **kwargs):
    return WorkflowTask(
        task_id=tid, objective=tid, assigned_role="tester", dependencies=list(deps), **kwargs
    )


def setup(*agents, cloud=False, enabled=False, quota=10):
    provider = MagicMock()
    provider.provider_id = "openai" if cloud else "ollama"
    provider.is_cloud = cloud
    provider.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content="ok"),
        model="fake",
        provider=provider.provider_id,
    )
    providers = ProviderRegistry()
    providers.register(provider)
    config = YokConfig()
    config.models.cloud.enabled = enabled
    config.models.cloud.max_requests_per_run = quota
    config.models.cloud.max_retries = 0
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    router = ModelRouter(providers, config)
    bus = MessageBus()
    return CentralOrchestrator(registry, router, bus), provider


def run(engine, tasks, **kwargs):
    workflow = WorkflowDefinition(tasks=tasks, **kwargs)
    context = AgentContext(run_id=workflow.run_id)
    return engine.execute(workflow, context), context


def by_id(result):
    return {o.task_id: o for o in result.tasks}


@pytest.mark.parametrize("names", list(permutations("abcd")))
def test_diamond_order_and_success_states(names):
    agent = FakeAgent()
    engine, provider = setup(agent)
    deps = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    result, context = run(engine, [task(tid, deps[tid]) for tid in names])
    assert result.execution_order == ("a", "b", "c", "d")
    assert agent.calls == list(result.execution_order)
    assert result.state == WorkflowState.COMPLETED
    assert result.state_history == (
        WorkflowState.CREATED,
        WorkflowState.VALIDATED,
        WorkflowState.RUNNING,
        WorkflowState.COMPLETED,
    )
    assert all(
        o.state_history == (Status.PENDING, Status.READY, Status.RUNNING, Status.SUCCESS)
        and o.dispatch_count == 1
        for o in result.tasks
    )
    assert agent.state == Lifecycle.COMPLETED
    assert all(router is engine.router for router in agent.routers)
    assert set(context.task_results) == set("abcd")
    assert context.verification_evidence == []
    assert "VERIFIED" not in result.model_dump_json()
    assert WorkflowExecutionResult.model_validate_json(result.model_dump_json()) == result
    assert provider.chat.call_count == 0
    assert len(engine.message_bus.get_messages(message_type=AgentMessageType.TASK_ASSIGNMENT)) == 4


def test_linear_multiple_agents_and_independent_roots():
    first, second = FakeAgent("one"), FakeAgent("two")
    engine, _ = setup(first, second)
    result, _ = run(
        engine,
        [task("z"), task("b", ["a"], assigned_agent_id="two"), task("a", assigned_agent_id="one")],
    )
    assert result.execution_order == ("a", "b", "z")
    assert first.calls == ["a", "z"] and second.calls == ["b"]
    assert first.router is second.router is engine.router


@pytest.mark.parametrize("failed,expected", [("a", ("a",)), ("b", ("a", "b", "c"))])
def test_failure_transitively_blocks_but_independent_branch_continues(failed, expected):
    def action(agent, t, context):
        if t.task_id == failed:
            return AgentResult(
                task_id=t.task_id,
                agent_id=agent.agent_id,
                status=Status.FAILED,
                error="original failure",
            )
        return good(agent, t)

    agent = FakeAgent(action=action)
    engine, _ = setup(agent)
    result, context = run(
        engine, [task("d", ["b", "c"]), task("c", ["a"]), task("b", ["a"]), task("a")]
    )
    assert result.execution_order == expected
    assert result.state == WorkflowState.FAILED
    outcomes = by_id(result)
    assert outcomes[failed].error == "original failure"
    assert outcomes["d"].status == Status.BLOCKED
    assert "original failure" in outcomes["d"].error
    assert outcomes["d"].state_history == (Status.PENDING, Status.BLOCKED)
    assert failed not in context.task_results
    assert "d" not in agent.calls


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "disabled",
        "role",
        "capability",
        "tools",
        "busy",
        "identity",
        "replaced",
        "router",
        "bus",
    ],
)
def test_agent_changes_after_validation_fail_closed(mutation):
    later = FakeAgent("later")

    def action(agent, t, context):
        if mutation == "missing":
            engine.registry.unregister("later")
        elif mutation == "disabled":
            later.enabled = False
        elif mutation == "role":
            later.role = "other"
        elif mutation == "capability":
            later.capabilities.clear()
        elif mutation == "tools":
            later.allowed_tools.clear()
        elif mutation == "busy":
            later.state = Lifecycle.RUNNING
        elif mutation == "identity":
            later.agent_id = "changed"
        elif mutation == "replaced":
            engine.registry.unregister("later")
            engine.registry.register(FakeAgent("later"))
        elif mutation == "router":
            later.router = ModelRouter(ProviderRegistry())
        else:
            later.message_bus = MessageBus()
        return good(agent, t)

    first = FakeAgent("first", action)
    engine, _ = setup(first, later)
    result, _ = run(
        engine,
        [
            task("a", assigned_agent_id="first"),
            task(
                "b",
                assigned_agent_id="later",
                required_capabilities=["testing"],
                required_tools=["read_file"],
            ),
            task("c", ["b"], assigned_agent_id="first"),
        ],
    )
    assert later.calls == []
    assert result.execution_order == ("a",)
    assert by_id(result)["b"].status == Status.FAILED
    assert by_id(result)["b"].state_history == (Status.PENDING, Status.READY, Status.FAILED)
    assert by_id(result)["c"].status == Status.BLOCKED


@pytest.mark.parametrize(
    "invalid",
    [
        "disabled",
        "missing",
        "retry",
        "retry_safe",
        "task_limit",
        "dispatch_limit",
        "step_limit",
        "cycle",
        "timeout",
        "tokens",
        "task_timeout",
        "schema_ref",
    ],
)
def test_invalid_workflows_have_zero_side_effects(invalid):
    agent = FakeAgent()
    engine, provider = setup(agent)
    workflow = WorkflowDefinition(tasks=[task("a"), task("b")])
    if invalid == "disabled":
        agent.enabled = False
    elif invalid == "missing":
        workflow.tasks[1].__dict__["assigned_agent_id"] = "missing"
    elif invalid in {"retry", "retry_safe"}:
        workflow.tasks[1].__dict__.update(
            max_attempts=2 if invalid == "retry" else 1, retry_safe=True
        )
    elif invalid in {"task_limit", "dispatch_limit", "step_limit"}:
        key = {
            "task_limit": "max_tasks",
            "dispatch_limit": "max_attempts",
            "step_limit": "max_steps",
        }[invalid]
        workflow.limits.__dict__[key] = 1
    elif invalid == "cycle":
        workflow.tasks[0].dependencies.append("a")
    elif invalid == "timeout":
        workflow.limits.__dict__["timeout_seconds"] = 1.0
    elif invalid == "tokens":
        workflow.limits.__dict__["max_output_tokens"] = 1
    elif invalid == "task_timeout":
        workflow.tasks[0].__dict__["timeout_seconds"] = 1.0
    else:
        workflow.tasks[0].expected_output_schema["$ref"] = "https://invalid.test/schema"
    context = AgentContext(run_id=workflow.run_id)
    original = context.model_dump()
    with pytest.raises((ValueError, KeyError)):
        engine.execute(workflow, context)
    assert agent.calls == [] and agent.state == Lifecycle.IDLE
    assert provider.mock_calls == []
    assert context.model_dump() == original
    assert engine.message_bus.message_count == 0


@pytest.mark.parametrize(
    "bad",
    [
        "dict",
        "none",
        "task_id",
        "agent_id",
        "pending",
        "running",
        "blocked",
        "missing_output",
        "wrong_output",
        "nan",
        "exception",
        "mutated",
        "run_id",
        "artifact",
    ],
)
def test_invalid_results_are_quarantined_and_lifecycle_recovers(bad):
    def action(agent, t, context):
        if t.task_id == "z":
            assert context.task_results == {}
            return good(agent, t)
        raw = good(agent, t)
        context.record_task_result(raw)
        context.record_task_result(raw.model_copy(update={"task_id": "forged"}))
        context.add_artifact("forged", "bad")
        if bad == "dict":
            return raw.model_dump()
        if bad == "none":
            return None
        if bad == "exception":
            raise RuntimeError("original exception")
        if bad in {"task_id", "agent_id"}:
            setattr(raw, bad, "wrong")
        elif bad in {"pending", "running", "blocked"}:
            raw.status = Status[bad.upper()]
        elif bad == "missing_output":
            return AgentResult(task_id=t.task_id, agent_id=agent.agent_id, status=Status.SUCCESS)
        elif bad == "wrong_output":
            raw.structured_output = {"value": "wrong"}
        elif bad == "nan":
            raw.structured_output = {"value": float("nan")}
        elif bad == "mutated":
            raw.status = "UNRECOGNIZED"
        elif bad == "run_id":
            context.run_id = "wrong"
        return raw

    agent = FakeAgent(action=action)
    engine, _ = setup(agent)
    schema = {"type": "object", "required": ["value"], "properties": {"value": {"type": "integer"}}}
    result, context = run(
        engine,
        [
            task(
                "a",
                expected_output_schema=schema,
                expected_artifacts=["required"] if bad == "artifact" else [],
            ),
            task("b", ["a"]),
            task("z"),
        ],
    )
    assert by_id(result)["a"].status == Status.FAILED
    assert by_id(result)["b"].status == Status.BLOCKED
    assert by_id(result)["z"].status == Status.SUCCESS
    assert agent.state == Lifecycle.COMPLETED
    assert set(context.task_results) == {"z"}
    assert context.artifacts == {}
    assert result.execution_order == ("a", "z")
    if bad == "exception":
        assert by_id(result)["a"].error == "original exception"


@pytest.mark.parametrize("status", [Status.FAILED, Status.CANCELLED, Status.TIMEOUT])
def test_terminal_agent_status_and_original_reason_preserved(status):
    def action(agent, t, context):
        return AgentResult(
            task_id=t.task_id, agent_id=agent.agent_id, status=status, error="reason"
        )

    agent = FakeAgent(action=action)
    engine, _ = setup(agent)
    result, _ = run(engine, [task("a"), task("b", ["a"])])
    assert by_id(result)["a"].status == status and by_id(result)["a"].error == "reason"
    assert result.state == (
        WorkflowState.CANCELLED if status == Status.CANCELLED else WorkflowState.FAILED
    )
    assert agent.state not in {Lifecycle.RUNNING, Lifecycle.WAITING}


@pytest.mark.parametrize("exc", [CancelledError, KeyboardInterrupt])
def test_cancellation_exception_has_terminal_states(exc):
    def action(agent, t, context):
        raise exc()

    agent = FakeAgent(action=action)
    engine, _ = setup(agent)
    result, _ = run(engine, [task("a"), task("b", ["a"])])
    assert result.state == WorkflowState.CANCELLED
    assert agent.state == Lifecycle.CANCELLED
    assert by_id(result)["b"].status == Status.BLOCKED


def test_provider_authorization_preflight_denies_all_dispatches():
    agent = FakeAgent(provider_id="openai")
    engine, provider = setup(agent, cloud=True)
    with pytest.raises(CloudInferenceNotPermittedError):
        run(engine, [task("a")])
    assert agent.calls == [] and engine.message_bus.message_count == 0
    provider.chat.assert_not_called()


def test_cloud_counter_shared_and_quota_rechecked_between_tasks():
    def action(agent, t, context):
        agent.router.chat(
            ChatRequest(
                model="fake",
                provider="openai",
                messages=[ChatMessage(role=Role.USER, content="test")],
            )
        )
        return good(agent, t)

    first, second = (
        FakeAgent("first", action, provider_id="openai"),
        FakeAgent("second", action, provider_id="openai"),
    )
    engine, provider = setup(first, second, cloud=True, enabled=True, quota=1)
    result, _ = run(
        engine, [task("a", assigned_agent_id="first"), task("b", assigned_agent_id="second")]
    )
    assert result.execution_order == ("a",)
    assert by_id(result)["b"].status == Status.FAILED
    assert engine.router.cloud_requests_count == 1
    assert provider.chat.call_count == 1
    assert first.router is engine.router


def test_assignment_callback_cannot_disable_agent_then_execute():
    agent = FakeAgent()
    engine, _ = setup(agent)
    engine.message_bus.subscribe("worker", lambda msg: setattr(agent, "enabled", False))
    result, _ = run(engine, [task("a")])
    assert result.dispatch_count == 0 and agent.calls == []
    assert by_id(result)["a"].status == Status.FAILED
    assert engine.message_bus.message_count == 1


@pytest.mark.parametrize("field", ["run_id", "task_results"])
def test_wrong_or_stale_context_is_rejected(field):
    agent = FakeAgent()
    engine, _ = setup(agent)
    workflow = WorkflowDefinition(tasks=[task("a")])
    context = AgentContext(run_id=workflow.run_id)
    if field == "run_id":
        context.run_id = "other"
    else:
        context.record_task_result(good(agent, workflow.tasks[0]))
    with pytest.raises(WorkflowValidationError):
        engine.execute(workflow, context)
    assert agent.calls == []


def test_task_count_and_dispatch_count_exact_boundary():
    agent = FakeAgent()
    engine, _ = setup(agent)
    result, _ = run(
        engine,
        [task("a"), task("b")],
        limits=WorkflowLimits(max_tasks=2, max_attempts=2, max_steps=2),
    )
    assert result.dispatch_count == 2 and agent.calls == ["a", "b"]


def test_completed_agent_reuse_and_result_message_ownership():
    from yok_ai.multi_agent import DiagnosticTestAgent

    agent = DiagnosticTestAgent()
    engine, provider = setup(agent)
    provider.chat.return_value = ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT, content='{"status":"ok","summary":"Diagnostic agent ready"}'
        ),
        model="fake",
        provider="ollama",
        finish_reason="stop",
    )
    tasks = [WorkflowTask(task_id=tid, objective=tid, assigned_role="diagnostic") for tid in "ab"]
    result, _ = run(engine, tasks)
    assert result.state == WorkflowState.COMPLETED
    assert agent.state == Lifecycle.COMPLETED
    for message_type in (
        AgentMessageType.TASK_ASSIGNMENT,
        AgentMessageType.TASK_RESULT,
        AgentMessageType.COMPLETION_NOTIFICATION,
    ):
        messages = engine.message_bus.get_messages(message_type=message_type)
        assert len(messages) == 2
        assert {m.correlation_id for m in messages} == {"a", "b"}
        assert {m.run_id for m in messages} == {result.run_id}


def test_previous_success_cannot_be_overwritten_by_later_agent():
    def action(agent, t, context):
        if t.task_id == "b":
            context.task_results["a"].structured_output["value"] = "tampered"
            context.record_task_result(good(agent, t).model_copy(update={"task_id": "forged"}))
        if t.task_id == "c":
            assert context.task_results["a"].structured_output == {"value": 1}
            assert "forged" not in context.task_results
        return good(agent, t)

    engine, _ = setup(FakeAgent(action=action))
    result, context = run(engine, [task("a"), task("b", ["a"]), task("c", ["b"])])
    assert result.state == WorkflowState.COMPLETED
    assert by_id(result)["a"].result.structured_output == {"value": 1}
    assert set(context.task_results) == set("abc")


def test_valid_context_mutations_are_preserved():
    def action(agent, t, context):
        context.add_requirement("requirement")
        context.add_artifact("named", "artifact.txt")
        context.update_metadata("custom", True)
        return good(agent, t, artifacts=["artifact.txt"])

    engine, _ = setup(FakeAgent(action=action))
    result, context = run(engine, [task("a", expected_artifacts=["artifact.txt"])])
    assert result.state == WorkflowState.COMPLETED
    assert context.artifacts == {"named": "artifact.txt", "artifact.txt": "artifact.txt"}
    assert context.requirements == ["requirement"]
    assert context.shared_metadata == {"custom": True}


@pytest.mark.parametrize("final_state", [Lifecycle.COMPLETED, Lifecycle.WAITING, Lifecycle.RUNNING])
@pytest.mark.parametrize("fail", [False, True])
def test_agent_owned_lifecycle_reconciles_after_return_or_exception(final_state, fail):
    def action(agent, t, context):
        agent.transition_to(final_state)
        if fail:
            raise RuntimeError("failure after lifecycle transition")
        return good(agent, t)

    agent = FakeAgent(action=action)
    engine, _ = setup(agent)
    result, _ = run(engine, [task("a")])
    assert agent.state == (Lifecycle.FAILED if fail else Lifecycle.COMPLETED)
    assert by_id(result)["a"].status == (Status.FAILED if fail else Status.SUCCESS)


def test_role_assignment_pinned_even_if_a_new_agent_sorts_first():
    def action(agent, t, context):
        if t.task_id == "a":
            engine.registry.register(FakeAgent("aaa"))
        return good(agent, t)

    agent = FakeAgent("original", action)
    engine, _ = setup(agent)
    result, _ = run(engine, [task("a"), task("b")])
    assert agent.calls == ["a", "b"]
    assert all(o.agent_id == "original" for o in result.tasks)
    assert engine.registry.get("aaa").calls == []


def test_cloud_enablement_revoked_by_assignment_callback():
    agent = FakeAgent(provider_id="openai")
    engine, provider = setup(agent, cloud=True, enabled=True)
    engine.message_bus.subscribe(
        "worker", lambda msg: setattr(engine.router._config.models.cloud, "enabled", False)
    )
    result, _ = run(engine, [task("a")])
    assert result.dispatch_count == 0
    assert by_id(result)["a"].status == Status.FAILED
    assert engine.router.cloud_requests_count == 0
    provider.chat.assert_not_called()


def test_router_counter_is_not_reset_on_another_execute_call():
    def action(agent, t, context):
        agent.router.chat(
            ChatRequest(
                model="fake",
                provider="openai",
                messages=[ChatMessage(role=Role.USER, content="test")],
            )
        )
        return good(agent, t)

    agent = FakeAgent(action=action, provider_id="openai")
    engine, provider = setup(agent, cloud=True, enabled=True, quota=2)
    first, _ = run(engine, [task("a")])
    second, _ = run(engine, [task("b")])
    assert first.state == second.state == WorkflowState.COMPLETED
    assert engine.router.cloud_requests_count == provider.chat.call_count == 2


def test_late_unauthorized_provider_prevents_earlier_local_dispatch():
    local, cloud = FakeAgent("local"), FakeAgent("cloud", provider_id="openai")
    engine, local_provider = setup(local, cloud)
    cloud_provider = MagicMock(provider_id="openai", is_cloud=True)
    engine.router.registry.register(cloud_provider)
    with pytest.raises(CloudInferenceNotPermittedError):
        run(engine, [task("a", assigned_agent_id="local"), task("b", assigned_agent_id="cloud")])
    assert local.calls == cloud.calls == []
    assert engine.message_bus.message_count == 0
    local_provider.chat.assert_not_called()
    cloud_provider.chat.assert_not_called()


def test_reentrant_execution_rejected_and_lock_released():
    rejected = []

    def nested(message):
        with pytest.raises(RuntimeError, match="already running"):
            run(engine, [task("nested")])
        rejected.append(message.correlation_id)

    agent = FakeAgent()
    engine, _ = setup(agent)
    engine.message_bus.subscribe("worker", nested)
    first, _ = run(engine, [task("a")])
    second, _ = run(engine, [task("b")])
    assert first.state == second.state == WorkflowState.COMPLETED
    assert rejected == ["a", "b"] and agent.calls == ["a", "b"]


def test_original_workflow_mutation_does_not_change_validated_snapshot():
    def action(agent, t, context):
        workflow.tasks[1].dependencies.append("missing")
        workflow.limits.__dict__["max_tasks"] = 1
        t.expected_output_schema["$ref"] = "https://invalid.test"
        return good(agent, t)

    agent = FakeAgent(action=action)
    engine, _ = setup(agent)
    workflow = WorkflowDefinition(tasks=[task("a"), task("b", ["a"])])
    result = engine.execute(workflow)
    assert result.state == WorkflowState.COMPLETED
    assert result.execution_order == ("a", "b")


@pytest.mark.parametrize("field", ["router", "message_bus"])
def test_preexisting_different_infrastructure_is_not_silently_replaced(field):
    agent = FakeAgent()
    engine, provider = setup(agent)
    other = ModelRouter(ProviderRegistry()) if field == "router" else MessageBus()
    setattr(agent, field, other)
    with pytest.raises(WorkflowValidationError):
        run(engine, [task("a")])
    assert getattr(agent, field) is other
    assert agent.calls == [] and engine.message_bus.message_count == 0
    provider.chat.assert_not_called()


def test_transition_tables_reject_skipping_running_or_verifying():
    from yok_ai.multi_agent.orchestrator import (
        _TASK_TRANSITIONS,
        _WORKFLOW_TRANSITIONS,
        _advance,
    )

    with pytest.raises(ValueError):
        _advance([Status.PENDING], Status.SUCCESS, _TASK_TRANSITIONS)
    with pytest.raises(ValueError):
        _advance([WorkflowState.CREATED], WorkflowState.COMPLETED, _WORKFLOW_TRANSITIONS)
    with pytest.raises(ValueError):
        _advance([WorkflowState.COMPLETED], "VERIFIED", _WORKFLOW_TRANSITIONS)


def test_failed_result_schema_does_not_replace_original_error():
    def action(agent, t, context):
        return AgentResult(
            task_id=t.task_id,
            agent_id=agent.agent_id,
            status=Status.FAILED,
            error="original failure",
        )

    engine, _ = setup(FakeAgent(action=action))
    result, _ = run(engine, [task("a", expected_output_schema={"required": ["value"]})])
    assert by_id(result)["a"].error == "original failure"


def test_exception_before_agent_marks_running_is_cleaned_up():
    agent = FakeAgent()

    def execute(task, context):
        raise ValueError("failed before running")

    agent.execute = execute
    engine, _ = setup(agent)
    result, _ = run(engine, [task("a")])
    assert by_id(result)["a"].state_history == (
        Status.PENDING,
        Status.READY,
        Status.RUNNING,
        Status.FAILED,
    )
    assert agent.state == Lifecycle.FAILED


def test_repeated_merges_deduplicate_failure_reasons():
    def action(agent, t, context):
        return AgentResult(
            task_id=t.task_id,
            agent_id=agent.agent_id,
            status=Status.FAILED,
            error="original root failure",
        )

    engine, _ = setup(FakeAgent(action=action))
    tasks = [task("root")]
    parents = ["root"]
    for depth in range(30):
        children = [f"layer-{depth:02d}-{branch}" for branch in "ab"]
        tasks.extend(task(child, parents) for child in children)
        parents = children
    result, _ = run(engine, tasks, limits=WorkflowLimits(max_tasks=100))
    assert result.execution_order == ("root",)
    assert all(o.error.count("original root failure") == 1 for o in result.tasks)
    assert all(len(o.error) < 100 for o in result.tasks)


def test_standalone_result_validation_rejects_schema_references():
    from yok_ai.multi_agent import AgentDispatcher, WorkflowAssignment

    t = task("a")
    t.expected_output_schema["$ref"] = "https://invalid.test/schema"
    assignment = WorkflowAssignment(task_id="a", agent_id="worker", role="tester")
    with pytest.raises(ValueError, match="must not use references"):
        AgentDispatcher.validate_result(good(FakeAgent(), t), t, assignment)
