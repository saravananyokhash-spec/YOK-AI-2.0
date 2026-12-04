"""Unit tests for Phase 3.4: Execution budgets, timeout management, and failure recovery.

Covers Scenarios A through H, failure classification, monotonic deadlines,
token accounting, and cooperative cancellation without live cloud inference.
"""

from unittest.mock import MagicMock

import pytest

from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import (
    AuthenticationError,
    CloudInferenceNotPermittedError,
    LLMConnectionError,
    LLMTimeoutError,
    QuotaExceededError,
    TokenExhaustionError,
)
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent import (
    AgentContext,
    AgentRegistry,
    AgentResult,
    BaseAgent,
    CentralOrchestrator,
    ExecutionBudget,
    FailureCategory,
    MessageBus,
    WorkflowBudgetExceededError,
    WorkflowDefinition,
    WorkflowLimits,
    WorkflowState,
    WorkflowTask,
    WorkflowValidationError,
    classify_failure,
)
from yok_ai.multi_agent.lifecycle import AgentLifecycleState as Lifecycle
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status


class FakeClock:
    """Controllable monotonic clock for deterministic time and deadline testing."""

    def __init__(self, start_time: float = 1000.0) -> None:
        self.current_time = start_time

    def __call__(self) -> float:
        return self.current_time

    def advance(self, seconds: float) -> None:
        self.current_time += seconds


class ProgrammableAgent(BaseAgent):
    """Test agent whose execution behavior is driven by an action callback or queue."""

    supports_controlled_replay = True  # Test actions use context-only effects or the shared router.

    def __init__(self, agent_id: str = "worker", actions=None, **kwargs) -> None:
        super().__init__(
            agent_id,
            agent_id,
            "tester",
            capabilities=["testing"],
            allowed_tools=["read_file"],
            **kwargs,
        )
        self.actions = list(actions or [])
        self.calls = []
        self.attempt_call_count = 0

    def execute(self, task: WorkflowTask, context: AgentContext) -> AgentResult:
        self.transition_to(Lifecycle.RUNNING)
        self.calls.append(task.task_id)
        self.attempt_call_count += 1
        if self.actions:
            action = self.actions.pop(0)
            if callable(action):
                return action(self, task, context)
            if isinstance(action, Exception):
                raise action
            if isinstance(action, AgentResult):
                return action
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=Status.SUCCESS,
            structured_output={"success": True},
        )


def make_engine(
    *agents: BaseAgent,
    clock: FakeClock | None = None,
    cloud: bool = False,
    cloud_enabled: bool = False,
    cloud_quota: int = 10,
    budget: ExecutionBudget | None = None,
) -> tuple[CentralOrchestrator, MagicMock, FakeClock]:
    clk = clock or FakeClock()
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
    config.models.cloud.enabled = cloud_enabled
    config.models.cloud.max_requests_per_run = cloud_quota
    config.models.cloud.max_retries = 0

    registry = AgentRegistry()
    for ag in agents:
        registry.register(ag)
    router = ModelRouter(providers, config)
    bus = MessageBus()
    orchestrator = CentralOrchestrator(
        registry=registry,
        router=router,
        message_bus=bus,
        budget=budget,
        enable_recovery=True,
        clock=clk,
    )
    return orchestrator, provider, clk


def make_task(task_id: str, deps: tuple[str, ...] = (), **kwargs) -> WorkflowTask:
    return WorkflowTask(
        task_id=task_id,
        objective=f"Execute {task_id}",
        assigned_role="tester",
        dependencies=list(deps),
        **kwargs,
    )


# ==============================================================================
# Milestone 2: Failure Classification Policy Tests
# ==============================================================================


def test_failure_classification_categories_and_retryability() -> None:
    """Verify that failure classification strictly assigns categories and retryability."""
    # Transient provider error -> Retry eligible
    cls1 = classify_failure(LLMConnectionError("Connection refused"))
    assert cls1.category == FailureCategory.TRANSIENT_PROVIDER
    assert cls1.is_retry_eligible is True

    # LLM Timeout error -> Transient provider error (retry eligible)
    cls2 = classify_failure(LLMTimeoutError("Request timed out"))
    assert cls2.category == FailureCategory.TRANSIENT_PROVIDER
    assert cls2.is_retry_eligible is True

    # Token exhaustion -> Permanent provider error (NOT retry eligible)
    cls3 = classify_failure(TokenExhaustionError("Token budget exceeded"))
    assert cls3.category == FailureCategory.PERMANENT_PROVIDER
    assert cls3.is_retry_eligible is False

    # Authentication failure -> NOT retry eligible
    cls4 = classify_failure(AuthenticationError("Invalid API key sk-1234567890abcdef"))
    assert cls4.category == FailureCategory.AUTHENTICATION
    assert cls4.is_retry_eligible is False
    assert "[REDACTED_API_KEY]" in cls4.sanitized_reason

    # Cloud authorization failure -> NOT retry eligible
    cls5 = classify_failure(CloudInferenceNotPermittedError("Cloud not enabled"))
    assert cls5.category == FailureCategory.AUTHORIZATION
    assert cls5.is_retry_eligible is False

    # Cloud quota exhaustion -> NOT retry eligible
    cls6 = classify_failure(QuotaExceededError("Credit exhausted"))
    assert cls6.category == FailureCategory.CLOUD_QUOTA_EXHAUSTION
    assert cls6.is_retry_eligible is False

    # Workflow budget exceeded -> NOT retry eligible
    cls7 = classify_failure(WorkflowBudgetExceededError("Workflow steps exceeded"))
    assert cls7.category == FailureCategory.WORKFLOW_BUDGET_EXHAUSTION
    assert cls7.is_retry_eligible is False

    # Workflow validation error -> NOT retry eligible
    cls8 = classify_failure(WorkflowValidationError("Task contract invalid"))
    assert cls8.category == FailureCategory.INVALID_AGENT_RESULT
    assert cls8.is_retry_eligible is False

    # Status.TIMEOUT -> Category TIMEOUT, NOT retry eligible
    cls9 = classify_failure("Task exceeded deadline", status=Status.TIMEOUT)
    assert cls9.category == FailureCategory.TIMEOUT
    assert cls9.is_retry_eligible is False

    # Status.CANCELLED -> Category CANCELLATION, NOT retry eligible
    cls10 = classify_failure("Cancelled by user", status=Status.CANCELLED)
    assert cls10.category == FailureCategory.CANCELLATION
    assert cls10.is_retry_eligible is False


# ==============================================================================
# Milestone 7: Scenarios A through H
# ==============================================================================


def test_scenario_a_successful_recovery_after_transient_failure() -> None:
    """Scenario A: Successful recovery after transient failure.

    Task configured with max_attempts=3, retry_safe=True.
    Attempt 1: Transient failure (LLMConnectionError).
    Attempt 2: Success.
    Verify:
    - Attempt 1 rolled back cleanly.
    - Attempt 2 committed.
    - Task marked SUCCESS with attempts=2, retry_count=1.
    - Downstream tasks execute normally.
    """

    def attempt_1(agent, task, context):
        context.requirements.append("provisional from attempt 1")
        raise LLMConnectionError("Remote connection reset by peer")

    def attempt_2(agent, task, context):
        context.requirements.append("committed from attempt 2")
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"recovered": True},
        )

    agent_a = ProgrammableAgent("agent_a", actions=[attempt_1, attempt_2])
    agent_b = ProgrammableAgent("agent_b")
    engine, _, _ = make_engine(agent_a, agent_b)

    task_a = make_task("task_a", max_attempts=3, retry_safe=True, assigned_agent_id="agent_a")
    task_b = make_task("task_b", deps=("task_a",), assigned_agent_id="agent_b")
    wf = WorkflowDefinition(tasks=[task_a, task_b], metadata={"phase": "3.4"})
    context = AgentContext(run_id=wf.run_id)

    res = engine.execute(wf, context)

    assert res.state == WorkflowState.COMPLETED
    assert res.execution_order == ("task_a", "task_a", "task_b")
    assert res.total_attempts == 3

    outcomes = {t.task_id: t for t in res.tasks}
    outcome_a = outcomes["task_a"]
    assert outcome_a.status == Status.SUCCESS
    assert outcome_a.attempts == 2
    assert outcome_a.retry_count == 1
    assert len(outcome_a.attempt_history) == 2
    assert outcome_a.attempt_history[0]["status"] == Status.FAILED.value
    assert outcome_a.attempt_history[0]["failure_category"] == (
        FailureCategory.TRANSIENT_PROVIDER.value
    )
    assert outcome_a.attempt_history[1]["status"] == Status.SUCCESS.value

    # Verify context integrity: provisional attempt 1 discarded, attempt 2 committed
    assert "provisional from attempt 1" not in context.requirements
    assert "committed from attempt 2" in context.requirements

    # Downstream task executed normally
    outcome_b = outcomes["task_b"]
    assert outcome_b.status == Status.SUCCESS
    assert outcome_b.attempts == 1


def test_scenario_b_permanent_failure_blocks_downstream_and_preserves_independent() -> None:
    """Scenario B: Permanent failure blocks downstream and preserves independent branches.

    Task A: Permanent failure (schema violation).
    Task B: Depends on Task A -> BLOCKED.
    Task C: Independent root -> executes and completes SUCCESS.
    Verify:
    - Task A attempts=1 (non-retryable).
    - Task B marked BLOCKED with blocked_by=('task_a',).
    - Task C marked SUCCESS.
    - Workflow terminal state is FAILED.
    """

    def fail_with_bad_schema(agent, task, context):
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"unexpected_field": "wrong"},
        )

    agent_a = ProgrammableAgent("agent_a", actions=[fail_with_bad_schema])
    agent_b = ProgrammableAgent("agent_b")
    agent_c = ProgrammableAgent("agent_c")
    engine, _, _ = make_engine(agent_a, agent_b, agent_c)

    task_a = make_task(
        "task_a",
        max_attempts=3,
        retry_safe=True,
        assigned_agent_id="agent_a",
        expected_output_schema={
            "type": "object",
            "required": ["expected_field"],
            "properties": {"expected_field": {"type": "string"}},
        },
    )
    task_b = make_task("task_b", deps=("task_a",), assigned_agent_id="agent_b")
    task_c = make_task("task_c", assigned_agent_id="agent_c")

    wf = WorkflowDefinition(tasks=[task_a, task_b, task_c], metadata={"phase": "3.4"})
    res = engine.execute(wf)

    assert res.state == WorkflowState.FAILED
    outcomes = {t.task_id: t for t in res.tasks}

    # Task A failed and was NOT retried because schema validation is a permanent failure
    assert outcomes["task_a"].status == Status.FAILED
    assert outcomes["task_a"].attempts == 1
    assert outcomes["task_a"].retry_count == 0
    assert outcomes["task_a"].failure_category == (
        FailureCategory.INVALID_STRUCTURED_OUTPUT.value
    )

    # Task B blocked by dependency Task A
    assert outcomes["task_b"].status == Status.BLOCKED
    assert outcomes["task_b"].blocked_by == ("task_a",)
    assert outcomes["task_b"].dispatch_count == 0

    # Task C independent branch succeeded
    assert outcomes["task_c"].status == Status.SUCCESS
    assert outcomes["task_c"].dispatch_count == 1


def test_scenario_c_shared_cloud_budget_exhaustion_across_multiple_agents() -> None:
    """Scenario C: Shared cloud budget exhaustion across multiple agents.

    Cloud quota = 2.
    Agent 1 uses 2 cloud requests.
    Agent 2 attempts 3rd cloud request -> rejected by shared ModelRouter.
    Verify:
    - Shared ModelRouter counter reaches 2.
    - Agent 2 fails with QuotaExceededError.
    - Workflow reports cloud_requests_count=2.
    """
    clock = FakeClock()

    def agent_1_action(agent, task, context):
        req = ChatRequest(
            messages=[ChatMessage(role=Role.USER, content="ping")],
            model="gpt-4o",
            provider="openai",
        )
        agent.router.chat(req)
        agent.router.chat(req)
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"calls": 2},
        )

    def agent_2_action(agent, task, context):
        req = ChatRequest(
            messages=[ChatMessage(role=Role.USER, content="ping")],
            model="gpt-4o",
            provider="openai",
        )
        agent.router.chat(req)
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
        )

    agent_1 = ProgrammableAgent("agent_1", actions=[agent_1_action], provider_id="openai")
    agent_2 = ProgrammableAgent("agent_2", actions=[agent_2_action], provider_id="openai")
    engine, _, _ = make_engine(
        agent_1,
        agent_2,
        clock=clock,
        cloud=True,
        cloud_enabled=True,
        cloud_quota=2,
    )

    task_1 = make_task("task_1", assigned_agent_id="agent_1")
    task_2 = make_task("task_2", deps=("task_1",), assigned_agent_id="agent_2")
    wf = WorkflowDefinition(tasks=[task_1, task_2], metadata={"phase": "3.4"})

    res = engine.execute(wf)

    assert res.state == WorkflowState.FAILED
    assert res.cloud_requests_count == 2
    outcomes = {t.task_id: t for t in res.tasks}
    assert outcomes["task_1"].status == Status.SUCCESS
    assert outcomes["task_2"].status == Status.FAILED
    assert outcomes["task_2"].failure_category == (
        FailureCategory.CLOUD_QUOTA_EXHAUSTION.value
    )


def test_scenario_d_workflow_deadline_halts_further_dispatch() -> None:
    """Scenario D: Workflow deadline halts further dispatch.

    Workflow limits: timeout_seconds = 10.
    Fake clock advances by 15s after Task 1 completes.
    Verify:
    - Task 1 completes successfully.
    - Task 2 fails pre-dispatch with TIMEOUT.
    - Task 2 marked TIMEOUT with dispatch_count=0.
    - Workflow terminal state is FAILED, budget_exhausted=True.
    """
    clock = FakeClock(start_time=100.0)

    def task_1_action(agent, task, context):
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"done": 1},
        )

    agent_1 = ProgrammableAgent("agent_1", actions=[task_1_action])
    agent_2 = ProgrammableAgent("agent_2")
    engine, _, _ = make_engine(agent_1, agent_2, clock=clock)

    task_1 = make_task("task_1", assigned_agent_id="agent_1")
    task_2 = make_task("task_2", deps=("task_1",), assigned_agent_id="agent_2")
    wf = WorkflowDefinition(
        tasks=[task_1, task_2],
        limits=WorkflowLimits(timeout_seconds=10),
        metadata={"phase": "3.4"},
    )

    from yok_ai.multi_agent.audit import WorkflowMessageAuditor
    original_finalize = WorkflowMessageAuditor.finalize_task
    from unittest.mock import patch

    def finalize(auditor, task_id, status):
        original_finalize(auditor, task_id, status)
        if task_id == "task_1":
            clock.advance(20)

    with patch.object(WorkflowMessageAuditor, "finalize_task", finalize):
        res = engine.execute(wf)

    assert res.state == WorkflowState.FAILED
    assert res.budget_exhausted is True
    assert "deadline exceeded" in str(res.budget_exhaustion_reason).lower()
    outcomes = {t.task_id: t for t in res.tasks}
    assert outcomes["task_1"].status == Status.SUCCESS
    assert outcomes["task_2"].status == Status.TIMEOUT
    assert outcomes["task_2"].dispatch_count == 0
    assert outcomes["task_2"].is_timeout is True


def test_scenario_e_late_success_after_deadline_quarantined_and_marked_timeout() -> None:
    """Scenario E: Late success after deadline is rejected and marked TIMEOUT without committing.

    Task has timeout_seconds = 5.
    Agent internally runs for 8s before returning SUCCESS with provisional mutations.
    Verify:
    - Agent execution completed after deadline.
    - Late result is quarantined: converted to Status.TIMEOUT.
    - Provisional context is rolled back, NOT committed.
    - TaskOutcome is_timeout=True, status=TIMEOUT.
    """
    clock = FakeClock(start_time=50.0)

    def slow_agent_action(agent, task, context):
        context.requirements.append("unauthorized late modification")
        clock.advance(8.0)  # Advances clock past task deadline of 5.0s
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"late": True},
        )

    agent = ProgrammableAgent("agent", actions=[slow_agent_action])
    engine, _, _ = make_engine(agent, clock=clock)

    task_late = make_task(
        "task_late",
        timeout_seconds=5.0,
        assigned_agent_id="agent",
    )
    wf = WorkflowDefinition(tasks=[task_late], metadata={"phase": "3.4"})
    context = AgentContext(run_id=wf.run_id)

    res = engine.execute(wf, context)

    assert res.state == WorkflowState.FAILED
    outcomes = {t.task_id: t for t in res.tasks}
    outcome = outcomes["task_late"]
    assert outcome.status == Status.TIMEOUT
    assert outcome.is_timeout is True
    assert "deadline exceeded" in str(outcome.error).lower()

    # Verify provisional context mutation was quarantined and discarded
    assert "unauthorized late modification" not in context.requirements
    assert len(context.task_results) == 0


def test_scenario_f_cooperative_workflow_cancellation_prevents_new_dispatch() -> None:
    """Scenario F: Cooperative workflow cancellation prevents new task dispatch.

    Task 1 completes.
    orchestrator.cancel() is invoked.
    Verify:
    - Task 1 provisional output is rolled back before commit.
    - Task 2 is marked CANCELLED with dispatch_count=0.
    - Workflow terminal state is CANCELLED.
    """

    def cancel_orchestrator(agent, task, context):
        context.requirements.append("task 1 preserved")
        engine.cancel("Operator emergency stop")
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"step": 1},
        )

    agent_1 = ProgrammableAgent("agent_1", actions=[cancel_orchestrator])
    agent_2 = ProgrammableAgent("agent_2")
    engine, _, _ = make_engine(agent_1, agent_2)

    task_1 = make_task("task_1", assigned_agent_id="agent_1")
    task_2 = make_task("task_2", deps=("task_1",), assigned_agent_id="agent_2")
    wf = WorkflowDefinition(tasks=[task_1, task_2], metadata={"phase": "3.4"})
    context = AgentContext(run_id=wf.run_id)

    res = engine.execute(wf, context)

    assert res.state == WorkflowState.CANCELLED
    outcomes = {t.task_id: t for t in res.tasks}
    assert outcomes["task_1"].status == Status.CANCELLED
    assert outcomes["task_2"].status == Status.CANCELLED
    assert outcomes["task_2"].dispatch_count == 0
    assert outcomes["task_2"].is_cancelled is True

    # Cancellation before commit cannot publish Task 1
    assert "task 1 preserved" not in context.requirements
    assert context.task_results == {}


def test_scenario_g_unsafe_replay_prevention() -> None:
    """Scenario G: Unsafe replay prevention.

    1. Task declared with max_attempts > 1 but retry_safe=False fails pre-execution validation.
    2. Task returning non-retryable failure (AuthenticationError) is NEVER retried even if
       retry_safe=True and attempts remain.
    """
    # 1. Unsafe retry declaration rejected before execution
    with pytest.raises((WorkflowValidationError, ValueError), match="retry_safe"):
        WorkflowTask(
            task_id="task_unsafe",
            objective="test",
            assigned_role="tester",
            max_attempts=3,
            retry_safe=False,
            assigned_agent_id="agent",
        )

    # 2. Non-retryable failure terminates after exactly 1 attempt
    def auth_failure(ag, t, ctx):
        raise AuthenticationError("API key revoked")

    agent_auth = ProgrammableAgent("agent_auth", actions=[auth_failure, auth_failure])
    engine_auth, _, _ = make_engine(agent_auth)

    task_auth = make_task(
        "task_auth",
        max_attempts=3,
        retry_safe=True,
        assigned_agent_id="agent_auth",
    )
    wf_auth = WorkflowDefinition(tasks=[task_auth], metadata={"phase": "3.4"})

    res = engine_auth.execute(wf_auth)
    assert res.state == WorkflowState.FAILED
    outcome = res.tasks[0]
    assert outcome.status == Status.FAILED
    assert outcome.attempts == 1
    assert outcome.retry_count == 0
    assert outcome.failure_category == FailureCategory.AUTHENTICATION.value
    assert agent_auth.attempt_call_count == 1


def test_scenario_h_transaction_and_audit_integrity_across_retries() -> None:
    """Scenario H: Transaction and message audit integrity across retries.

    Verify:
    - Provisional mutations from failed attempt are discarded.
    - Committed context visible only on success.
    - WorkflowMessageAuditor records attempt-aware events without treating retry as duplicate.
    - Reconciled outcome accurately reflects final state.
    """

    def attempt_1(agent, task, context):
        context.shared_metadata["provisional_key"] = "leak"
        raise LLMConnectionError("Socket timeout")

    def attempt_2(agent, task, context):
        context.shared_metadata["committed_key"] = "clean"
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"status": "ok"},
        )

    agent = ProgrammableAgent("agent", actions=[attempt_1, attempt_2])
    engine, _, _ = make_engine(agent)

    task = make_task("task_retry", max_attempts=2, retry_safe=True, assigned_agent_id="agent")
    wf = WorkflowDefinition(tasks=[task], metadata={"phase": "3.4"})
    context = AgentContext(run_id=wf.run_id)

    res = engine.execute(wf, context)

    assert res.state == WorkflowState.COMPLETED
    assert context.shared_metadata.get("committed_key") == "clean"
    assert "provisional_key" not in context.shared_metadata

    # Audit history verification
    auditor = engine.auditor
    assert auditor is not None
    log = auditor.get_audit_log()

    # Verify attempt-aware message auditing
    assignments = [e for e in log if e["event_type"] == "MESSAGE_AUDITED" and "attempt" in e]
    attempts_recorded = [e["attempt"] for e in assignments]
    assert 1 in attempts_recorded
    assert 2 in attempts_recorded

    # Verify reconciliation events
    reconciled = [e for e in log if e["event_type"] == "OUTCOME_RECONCILED"]
    assert len(reconciled) == 2
    assert reconciled[0]["attempt"] == 1
    assert reconciled[0]["authoritative_status"] == Status.FAILED.value
    assert reconciled[1]["attempt"] == 2
    assert reconciled[1]["authoritative_status"] == Status.SUCCESS.value


# ==============================================================================
# Additional Boundary and Telemetry Verification
# ==============================================================================


def test_token_telemetry_monotonic_recording() -> None:
    """Verify that token telemetry records prompt, completion, total, and reasoning tokens."""
    clock = FakeClock()

    def token_reporting_action(agent, task, context):
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            token_usage=TokenUsage(
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                reasoning_tokens=20,
            ),
        )

    agent = ProgrammableAgent("agent", actions=[token_reporting_action])
    engine, _, _ = make_engine(agent, clock=clock)

    task = make_task("task_tokens", assigned_agent_id="agent")
    wf = WorkflowDefinition(tasks=[task], metadata={"phase": "3.4"})

    res = engine.execute(wf)
    assert res.state == WorkflowState.COMPLETED
    assert res.reported_prompt_tokens == 100
    assert res.reported_completion_tokens == 50
    assert res.reported_total_tokens == 150
    assert res.reported_reasoning_tokens == 20


def test_dispatch_attempt_ceiling_enforcement() -> None:
    """Verify that workflow limits max_attempts halts execution when exceeded."""
    clock = FakeClock()

    def fail_with_retry(agent, task, context):
        raise LLMConnectionError("Transient drop")

    agent = ProgrammableAgent("agent", actions=[fail_with_retry] * 10)
    engine, _, _ = make_engine(agent, clock=clock)

    task_1 = make_task("t1", max_attempts=3, retry_safe=True, assigned_agent_id="agent")
    task_2 = make_task("t2", max_attempts=3, retry_safe=True, assigned_agent_id="agent")
    wf = WorkflowDefinition(
        tasks=[task_1, task_2],
        limits=WorkflowLimits(max_attempts=2),
        metadata={"phase": "3.4"},
    )

    res = engine.execute(wf)
    assert res.state == WorkflowState.FAILED
    assert res.budget_exhausted is True
    assert "dispatch attempts exceeded" in str(res.budget_exhaustion_reason).lower()


def test_exact_retry_exhaustion_boundary() -> None:
    """Verify that a retryable task failing all max_attempts terminates after exactly 3 calls."""

    def fail_call(agent, task, context):
        raise LLMConnectionError("Server disconnected")

    agent = ProgrammableAgent("agent", actions=[fail_call] * 5)
    engine, _, _ = make_engine(agent)

    task = make_task("task_exhaust", max_attempts=3, retry_safe=True, assigned_agent_id="agent")
    wf = WorkflowDefinition(tasks=[task], metadata={"phase": "3.4"})

    res = engine.execute(wf)
    assert res.state == WorkflowState.FAILED
    outcome = res.tasks[0]
    assert outcome.status == Status.FAILED
    assert outcome.attempts == 3
    assert outcome.retry_count == 2
    assert len(outcome.attempt_history) == 3
    assert [a["attempt"] for a in outcome.attempt_history] == [1, 2, 3]
    assert agent.attempt_call_count == 3


def test_steps_ceiling_enforcement() -> None:
    """Verify that workflow limits max_steps halts execution when exceeded."""

    def fail_with_retry(agent, task, context):
        raise LLMConnectionError("Transient drop")

    agent = ProgrammableAgent("agent", actions=[fail_with_retry] * 5)
    engine, _, _ = make_engine(agent)

    task = make_task("task_steps", max_attempts=3, retry_safe=True, assigned_agent_id="agent")
    wf = WorkflowDefinition(
        tasks=[task],
        limits=WorkflowLimits(max_steps=2),
        metadata={"phase": "3.4"},
    )

    res = engine.execute(wf)
    assert res.state == WorkflowState.FAILED
    assert res.budget_exhausted is True
    assert "steps ceiling exceeded" in str(res.budget_exhaustion_reason).lower()


def test_policy_revocation_between_attempts_halts_retry() -> None:
    """Verify that policy change (disabling agent) between retries halts further attempts."""

    def fail_and_disable(agent, task, context):
        agent.enabled = False
        raise LLMConnectionError("Transient drop")

    agent = ProgrammableAgent("agent", actions=[fail_and_disable, fail_and_disable])
    engine, _, _ = make_engine(agent)

    task = make_task("task_revoke", max_attempts=3, retry_safe=True, assigned_agent_id="agent")
    wf = WorkflowDefinition(tasks=[task], metadata={"phase": "3.4"})

    res = engine.execute(wf)
    assert res.state == WorkflowState.FAILED
    outcome = res.tasks[0]
    assert outcome.status == Status.FAILED
    assert outcome.attempts == 1
    assert outcome.retry_count == 0
    assert agent.attempt_call_count == 1


def test_ambiguous_failure_fails_closed() -> None:
    """Verify that ambiguous or unrecognized errors default to non-retryable (fail closed)."""

    def ambiguous_error_action(agent, task, context):
        raise RuntimeError("Something unprecedented and unexplained")

    agent = ProgrammableAgent("agent", actions=[ambiguous_error_action] * 3)
    engine, _, _ = make_engine(agent)

    task = make_task("task_ambiguous", max_attempts=3, retry_safe=True, assigned_agent_id="agent")
    wf = WorkflowDefinition(tasks=[task], metadata={"phase": "3.4"})

    res = engine.execute(wf)
    assert res.state == WorkflowState.FAILED
    outcome = res.tasks[0]
    assert outcome.status == Status.FAILED
    assert outcome.attempts == 1
    assert outcome.retry_count == 0
    assert outcome.failure_category == FailureCategory.UNEXPECTED_EXCEPTION.value
    assert agent.attempt_call_count == 1

