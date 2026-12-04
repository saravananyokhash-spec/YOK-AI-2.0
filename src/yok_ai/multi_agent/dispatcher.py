"""Sequential dispatch boundary; agents retain execution and result-message ownership."""

import json
from asyncio import CancelledError
from collections.abc import Callable

from jsonschema import Draft202012Validator

from yok_ai.llm.registry import ModelRouter
from yok_ai.multi_agent.base import BaseAgent
from yok_ai.multi_agent.budget import ExecutionBudget, ExecutionStoppedError
from yok_ai.multi_agent.bus import AgentMessage, AgentMessageType, MessageBus
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.failure import classify_failure
from yok_ai.multi_agent.lifecycle import AgentLifecycleState as Lifecycle
from yok_ai.multi_agent.protocol import AgentResult
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status
from yok_ai.multi_agent.registry import AgentRegistry
from yok_ai.multi_agent.transaction import ContextTransaction
from yok_ai.multi_agent.workflow import (
    WorkflowAssignment,
    WorkflowTask,
    WorkflowValidationError,
    _resolve_task_assignment,
)


class AgentDispatcher:
    """Dispatch once through a pinned instance and one shared, authorized router.

    Assignment messages belong to this dispatcher. Agents own result messages.
    The caller must validate the complete workflow before using this boundary.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        router: ModelRouter,
        message_bus: MessageBus,
        enable_recovery: bool = False,
    ):
        if not isinstance(router, ModelRouter):
            raise TypeError("A shared ModelRouter is required")
        self.registry = registry
        self.router = router
        self.message_bus = message_bus
        self.enable_recovery = enable_recovery
        self.last_failure = None

    def check(
        self,
        task: WorkflowTask,
        assignment: WorkflowAssignment,
        agent: BaseAgent,
    ) -> None:
        """Read-only metadata and provider-policy checks; never performs inference."""
        task = WorkflowTask.model_validate(task.model_dump())
        if not self.enable_recovery:
            if task.max_attempts != 1 or task.retry_safe or task.timeout_seconds is not None:
                raise WorkflowValidationError("Unsupported task retry or timeout declaration")
        else:
            if task.max_attempts < 1 or task.max_attempts > 3:
                raise WorkflowValidationError("task.max_attempts must be between 1 and 3")
            if task.max_attempts > 1 and not task.retry_safe:
                raise WorkflowValidationError(
                    f"Task '{task.task_id}' declared max_attempts={task.max_attempts} "
                    "without retry_safe=True"
                )
            if task.timeout_seconds is not None and task.timeout_seconds <= 0:
                raise WorkflowValidationError(
                    f"Task '{task.task_id}' declared non-positive timeout_seconds"
                )
        if assignment.task_id != task.task_id:
            raise WorkflowValidationError("Assignment task identity changed")
        if self.registry.get(assignment.agent_id) is not agent:
            raise WorkflowValidationError("Registered agent instance changed")
        if agent.agent_id != assignment.agent_id or agent.role != assignment.role:
            raise WorkflowValidationError("Agent identity or role changed")
        pinned = task.model_copy(update={"assigned_agent_id": assignment.agent_id})
        _resolve_task_assignment(pinned, self.registry)
        if not isinstance(agent.state, Lifecycle):
            raise WorkflowValidationError("Invalid agent lifecycle state")
        if agent.router is not None and agent.router is not self.router:
            raise WorkflowValidationError("Agent uses a different router; counters cannot be reset")
        if agent.message_bus is not None and agent.message_bus is not self.message_bus:
            raise WorkflowValidationError("Agent uses a different message bus")
        # route() enforces cloud enablement/quota without invoking a provider.
        self.router.route(model=agent.model_name, provider=agent.provider_id)

    def dispatch(
        self,
        task: WorkflowTask,
        assignment: WorkflowAssignment,
        agent: BaseAgent,
        context: AgentContext,
        on_dispatch: Callable[[], None],
        attempt: int = 1,
        deadline: float | None = None,
        clock: Callable[[], float] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> AgentResult:
        """Execute at most once; reconcile lifecycle and quarantine unvalidated results."""
        self.last_failure = None
        run_id = context.run_id
        started = False
        result = None
        raw = None
        fallback_usage_recorded = False
        provider_before = budget.provider_attempts if budget else 0
        tx = ContextTransaction(
            committed_context=context,
            task=task,
            assignment=assignment,
            verification_authorizers=agent.verification_authorizers,
        )
        try:
            if budget:
                budget.check(task)
            self.check(task, assignment, agent)
            self.message_bus.publish(
                AgentMessage(
                    sender="orchestrator",
                    recipient=assignment.agent_id,
                    run_id=run_id,
                    correlation_id=task.task_id,
                    message_type=AgentMessageType.TASK_ASSIGNMENT,
                    payload={"task_id": task.task_id, "attempt": attempt},
                )
            )
            # Subscribers run synchronously and may change permissions or availability.
            self.check(task, assignment, agent)
            if context.run_id != run_id:
                raise WorkflowValidationError("Context run identity changed")
            provisional_context = tx.begin()
            agent.router = self.router
            agent.message_bus = self.message_bus
            agent.transition_to(Lifecycle.READY)
            on_dispatch()
            started = True
            raw = agent.execute(
                task.model_copy(deep=True, update={"attempt_number": attempt}), provisional_context
            )
            if budget:
                budget.check(task)
            if budget and budget.provider_attempts == provider_before:
                fallback_usage_recorded = True
                budget.record_agent_usage(raw.token_usage if isinstance(raw, AgentResult) else None)
            result = tx.validate(raw)
            if result.is_success:
                if budget:
                    budget.commit(lambda: tx.commit(result, before_publish=budget.check))
                else:
                    tx.commit(result)
            else:
                self.last_failure = classify_failure(result.error, result.status)
                result.error = self.last_failure.sanitized_reason
        except (Exception, CancelledError, KeyboardInterrupt) as original:
            exc = original
            if budget:
                try:
                    budget.check(task)
                except Exception as boundary:
                    exc = boundary
            self.last_failure = classify_failure(exc)
            if isinstance(exc, ExecutionStoppedError):
                status = Status.CANCELLED if exc.cancelled else Status.TIMEOUT
            elif isinstance(exc, (CancelledError, KeyboardInterrupt)):
                status = Status.CANCELLED
            elif isinstance(exc, TimeoutError):
                status = Status.TIMEOUT
            else:
                status = Status.FAILED
            result = AgentResult(
                task_id=task.task_id,
                agent_id=assignment.agent_id,
                status=status,
                error=self.last_failure.sanitized_reason,
            )
        finally:
            if (
                budget
                and started
                and not fallback_usage_recorded
                and budget.provider_attempts == provider_before
            ):
                budget.record_tokens(None)
            context.run_id = run_id
            if result is None or not result.is_success:
                tx.rollback(
                    error=result.error if result else "Execution failed",
                    task_id=task.task_id,
                    agent_id=assignment.agent_id,
                )
            if started:
                self._finish_agent(agent, result.status if result else Status.FAILED)
        assert result is not None
        return result

    @staticmethod
    def _finish_agent(agent: BaseAgent, status: Status) -> None:
        target = (
            Lifecycle.COMPLETED
            if status == Status.SUCCESS
            else Lifecycle.CANCELLED
            if status == Status.CANCELLED
            else Lifecycle.FAILED
        )
        if agent.state == target:
            return
        if agent.state not in {Lifecycle.RUNNING, Lifecycle.WAITING}:
            agent.transition_to(Lifecycle.READY)
            agent.transition_to(Lifecycle.RUNNING)
        if agent.state == Lifecycle.WAITING and target == Lifecycle.COMPLETED:
            agent.transition_to(Lifecycle.RUNNING)
        agent.transition_to(target)

    @staticmethod
    def validate_result(
        raw: object,
        task: WorkflowTask,
        assignment: WorkflowAssignment,
    ) -> AgentResult:
        """Revalidate actual AgentResult objects, including unsafe constructed instances."""
        task = WorkflowTask.model_validate(task.model_dump())
        if not isinstance(raw, AgentResult):
            raise WorkflowValidationError("Agent returned an invalid result type")
        result = AgentResult.model_validate(raw.model_dump(warnings="error"))
        if result.task_id != task.task_id or result.agent_id != assignment.agent_id:
            raise WorkflowValidationError("Result task or agent identity mismatch")
        if result.status not in {Status.SUCCESS, Status.FAILED, Status.CANCELLED, Status.TIMEOUT}:
            raise WorkflowValidationError("Agent returned a nonterminal execution result")
        if result.is_success:
            if task.expected_output_schema and "structured_output" not in raw.model_fields_set:
                raise WorkflowValidationError("Missing required structured output")
            json.dumps(result.structured_output, allow_nan=False)
            Draft202012Validator(task.expected_output_schema).validate(result.structured_output)
            if not set(task.expected_artifacts) <= set(result.artifacts):
                raise WorkflowValidationError("Missing declared output artifacts")
        elif not result.error:
            result.error = f"Agent returned {result.status.value}"
        return result
