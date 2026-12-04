"""Run-scoped reservation accounting and cooperative execution control."""

import time
from collections.abc import Callable
from copy import deepcopy
from threading import RLock
from typing import Any

from pydantic import BaseModel, ConfigDict

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.llm.registry import ModelRouter
from yok_ai.llm.schemas import TokenUsage
from yok_ai.multi_agent.workflow import WorkflowLimits, WorkflowTask, WorkflowValidationError


class WorkflowBudgetExceededError(WorkflowValidationError):
    """A supported resource has no remaining capacity."""


class ExecutionStoppedError(WorkflowValidationError):
    """Typed cooperative stop with deterministic task/workflow scope."""

    def __init__(self, reason: str, *, scope: str, cancelled: bool = False):
        super().__init__(sanitize_secret(reason))
        self.scope = scope
        self.cancelled = cancelled


class ToolAuthorizationError(PermissionError):
    """The selected agent cannot execute this tool."""


class ExecutionBudgetTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    scheduled_tasks: int = 0
    dispatch_attempts: int = 0
    execution_steps: int = 0
    cloud_requests: int = 0
    provider_attempts: int = 0
    provider_retries: int = 0
    reported_prompt_tokens: int = 0
    reported_completion_tokens: int = 0
    reported_reasoning_tokens: int = 0
    reported_total_tokens: int = 0
    missing_usage_reports: int = 0
    incomplete_usage_reports: int = 0
    usage_reports: int = 0
    reserved_unknown_output_tokens: int = 0
    remaining_output_tokens: int = 0
    remaining_attempts: int = 0
    remaining_steps: int = 0
    elapsed_duration_seconds: float = 0.0
    remaining_time_seconds: float = 0.0
    budget_exhausted: bool = False
    exhaustion_reason: str | None = None
    cancelled: bool = False
    cancellation_reason: str | None = None


class ExecutionBudget:
    """Own dispatch/operation reservations; ModelRouter alone owns cloud requests.

    A step is one dispatch, actual provider attempt, or ToolRegistry invocation.
    max_output_tokens remains the aggregate workflow completion-token ceiling.
    Missing usage retains the entire output reservation, never invented usage.
    """

    def __init__(
        self, limits: WorkflowLimits, router: ModelRouter, clock: Callable[[], float] | None = None
    ) -> None:
        if not isinstance(router, ModelRouter):
            raise TypeError("A shared ModelRouter instance is required")
        self.limits = WorkflowLimits.model_validate(limits.model_dump())
        self.router = router
        self.clock = clock or time.monotonic
        self.start_time = self.clock()
        self.workflow_deadline = self.start_time + limits.timeout_seconds
        self._lock = RLock()
        self.run_id: str | None = None
        self.scheduled_tasks_count = 0
        self.dispatch_attempts_count = 0
        self.task_attempts: dict[str, int] = {}
        self.execution_steps_count = 0
        self.provider_attempts = 0
        self.provider_retries = 0
        self.reported_prompt_tokens = 0
        self.reported_completion_tokens = 0
        self.reported_reasoning_tokens = 0
        self.reported_total_tokens = 0
        self.missing_usage_reports = 0
        self.incomplete_usage_reports = 0
        self.usage_reports = 0
        self._output_charged = 0
        self.reserved_unknown_output_tokens = 0
        self._cloud_start = router.cloud_requests_count
        self.cancelled = False
        self.cancellation_reason = None
        self.task_cancellations: dict[str, str] = {}
        self.budget_exhausted = False
        self.budget_exhaustion_reason = None
        self.task: WorkflowTask | None = None
        self.agent = None
        self.workspace = None
        self.task_start_time: float | None = None
        self.attempt_replay_safe = False
        self.attempt_violation: Exception | None = None
        self.provider_events: list[dict] = []
        self.mutating_tool_observed = False
        self.provider_request_admitted = False
        self.on_durable_event: Callable[[str, dict[str, Any]], None] | None = None

    def bind_run(self, run_id: str, limits: WorkflowLimits, count: int) -> None:
        if self.run_id is not None:
            raise WorkflowValidationError(
                "ExecutionBudget is single-run; counter reuse is forbidden"
            )
        if limits != self.limits or count > self.limits.max_tasks:
            raise WorkflowValidationError("Budget does not match the validated workflow limits")
        self.run_id = run_id
        self.scheduled_tasks_count = count

    @property
    def cloud_requests_count(self) -> int:
        return self.router.cloud_requests_count - self._cloud_start

    def elapsed_time(self) -> float:
        return max(0.0, self.clock() - self.start_time)

    def remaining_workflow_time(self) -> float:
        return max(0.0, self.workflow_deadline - self.clock())

    def is_workflow_deadline_exceeded(self) -> bool:
        return self.clock() >= self.workflow_deadline

    def remaining_task_time(self, task: WorkflowTask, task_start_time=None) -> float:
        deadline = self.workflow_deadline
        if task.timeout_seconds is not None and task_start_time is not None:
            deadline = min(deadline, task_start_time + task.timeout_seconds)
        return max(0.0, deadline - self.clock())

    def cancel(self, reason: str = "Workflow execution cancelled by operator") -> None:
        with self._lock:
            self.cancelled = True
            self.cancellation_reason = sanitize_secret(reason)[:2000]

    def cancel_task(self, task_id: str, reason: str = "Task cancelled") -> None:
        with self._lock:
            self.task_cancellations[task_id] = sanitize_secret(reason)[:2000]

    def check(self, task: WorkflowTask | None = None, task_start_time=None) -> None:
        """Precedence: workflow cancellation, workflow timeout, task cancellation/timeout."""
        task = task or self.task
        if task_start_time is None:
            task_start_time = self.task_start_time
        if self.cancelled:
            raise ExecutionStoppedError(
                self.cancellation_reason or "Workflow cancelled", scope="workflow", cancelled=True
            )
        if self.is_workflow_deadline_exceeded():
            self.budget_exhausted = True
            self.budget_exhaustion_reason = "Workflow deadline exceeded"
            raise ExecutionStoppedError(self.budget_exhaustion_reason, scope="workflow")
        if task and task.task_id in self.task_cancellations:
            raise ExecutionStoppedError(
                self.task_cancellations[task.task_id], scope="task", cancelled=True
            )
        if task and self.remaining_task_time(task, task_start_time) <= 0:
            raise ExecutionStoppedError(f"Task '{task.task_id}' deadline exceeded", scope="task")
        if self.attempt_violation is not None:
            raise self.attempt_violation

    def _exhaust(self, reason: str):
        self.budget_exhausted = True
        self.budget_exhaustion_reason = reason
        exc = WorkflowBudgetExceededError(reason)
        self.attempt_violation = exc
        raise exc

    def check_dispatch_allowed(self, task: WorkflowTask, task_start_time=None) -> None:
        self.check(task, task_start_time)
        if self.dispatch_attempts_count >= self.limits.max_attempts:
            self._exhaust("Workflow maximum dispatch attempts exceeded")
        if self.task_attempts.get(task.task_id, 0) >= task.max_attempts:
            raise WorkflowBudgetExceededError(f"Task '{task.task_id}' exceeded attempt limit")
        if self.execution_steps_count >= self.limits.max_steps:
            self._exhaust("Workflow execution steps ceiling exceeded")

    def begin_attempt(self, task, agent, workspace, start_time):
        self.task, self.agent, self.workspace = task, agent, workspace.resolve()
        self.task_start_time = start_time
        self.attempt_violation = None
        self.mutating_tool_observed = False
        self.provider_request_admitted = False
        # Trusted registration attestation, separate from untrusted task retry_safe.
        self.attempt_replay_safe = agent.supports_controlled_replay is True

    def record_dispatch_attempt(self, task_id: str) -> int:
        with self._lock:
            if self.task is None or self.task.task_id != task_id:
                raise WorkflowValidationError("No active logical task")
            self.check_dispatch_allowed(self.task, self.task_start_time)
            self.dispatch_attempts_count += 1
            self.execution_steps_count += 1
            self.task_attempts[task_id] = self.task_attempts.get(task_id, 0) + 1
            return self.task_attempts[task_id]

    def record_step(self) -> None:
        with self._lock:
            self.check()
            if self.task is None:
                raise WorkflowValidationError("Operation outside an active task")
            if self.execution_steps_count >= self.limits.max_steps:
                self._exhaust("Workflow execution steps ceiling exceeded")
            self.execution_steps_count += 1

    def reserve_provider(self, router, request, *, retry=False):
        with self._lock:
            self.check()
            if router is not self.router:
                raise PermissionError("Nested provider calls must use the run-scoped router")
            remaining = self.limits.max_output_tokens - self._output_charged
            if remaining <= 0:
                self._exhaust("Workflow output-token capacity exhausted")
            self.record_step()
            cap = min(
                request.max_tokens or self.limits.max_request_output_tokens,
                self.limits.max_request_output_tokens,
                remaining,
            )
            if cap <= 0:
                raise WorkflowValidationError("Provider output-token request must be positive")
            timeout = self.remaining_task_time(self.task, self.task_start_time)
            if request.timeout_seconds is not None:
                timeout = min(timeout, request.timeout_seconds)
            if timeout <= 0:
                raise WorkflowValidationError("Provider timeout must be positive")
            self._output_charged += cap
            self.provider_attempts += 1
            self.provider_retries += int(retry)
            self.provider_request_admitted = True
            options = dict(request.options or {})
            if "num_predict" in options:
                options["num_predict"] = cap
            event = {
                "request_id": f"{self.run_id}:provider:{self.provider_attempts}",
                "task_id": self.task.task_id,
                "attempt": self.task_attempts[self.task.task_id],
                "reserved_output_tokens": cap,
                "provider_retry": retry,
            }
            self.provider_events.append(event)
            if self.on_durable_event is not None:
                self.on_durable_event("PROVIDER_REQUEST", event)
            return request.model_copy(
                update={"max_tokens": cap, "timeout_seconds": timeout, "options": options}
            ), event

    def finish_provider(self, event, usage):
        with self._lock:
            self.record_tokens(usage)
            cap = event["reserved_output_tokens"]
            completion = usage.completion_tokens if isinstance(usage, TokenUsage) else None
            event["reported_usage"] = (
                {
                    key: getattr(usage, key)
                    for key in (
                        "prompt_tokens",
                        "completion_tokens",
                        "reasoning_tokens",
                        "total_tokens",
                    )
                }
                if isinstance(usage, TokenUsage)
                else None
            )
            if completion is None or completion < 0:
                self.reserved_unknown_output_tokens += cap
            else:
                self._output_charged += completion - cap
                if completion > cap:
                    self._exhaust("Provider exceeded its reserved output-token ceiling")

    def record_agent_usage(self, usage: TokenUsage | None) -> None:
        """Fallback telemetry only when the attempt made no observed provider calls."""
        self.record_tokens(usage)
        if isinstance(usage, TokenUsage) and usage.completion_tokens is not None:
            self._output_charged += max(0, usage.completion_tokens)
            if self._output_charged > self.limits.max_output_tokens:
                self._exhaust("Agent reported usage exceeding the workflow output-token ceiling")

    def record_tokens(self, usage: TokenUsage | None) -> None:
        if not isinstance(usage, TokenUsage):
            self.missing_usage_reports += 1
            return
        self.usage_reports += 1
        fields = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens")
        if any(getattr(usage, key) is None for key in fields):
            self.incomplete_usage_reports += 1
        for key in fields:
            value = getattr(usage, key)
            if isinstance(value, int) and value >= 0:
                setattr(self, "reported_" + key, getattr(self, "reported_" + key) + value)
        # Reasoning is reported separately, never added to completion or total.

    def prepare_tool(self, tool, context):
        from dataclasses import replace

        from yok_ai.tools.filesystem import ListDirectoryTool, ReadFileTool, SearchFilesTool
        from yok_ai.tools.sandbox import WorkspaceSecurityError

        self.check()
        if self.agent is None or not self.agent.is_tool_allowed(tool.name):
            self.attempt_violation = ToolAuthorizationError(f"Tool '{tool.name}' is not authorized")
            raise self.attempt_violation
        if context.workspace.resolve() != self.workspace:
            self.attempt_violation = WorkspaceSecurityError(
                "Tool workspace differs from run workspace"
            )
            raise self.attempt_violation
        if type(tool) not in {ReadFileTool, ListDirectoryTool, SearchFilesTool}:
            self.attempt_replay_safe = False
            self.mutating_tool_observed = True
        self.record_step()
        if self.on_durable_event is not None:
            self.on_durable_event(
                "TOOL_CALL",
                {"tool_name": tool.name, "mutating": self.mutating_tool_observed},
            )
        return replace(
            context,
            timeout=min(context.timeout, self.remaining_task_time(self.task, self.task_start_time)),
        )

    def commit(self, callback):
        # Cancellation uses the same lock: a commit linearizes before or after cancellation.
        with self._lock:
            self.check()
            callback()

    def get_telemetry(self) -> ExecutionBudgetTelemetry:
        return ExecutionBudgetTelemetry(
            scheduled_tasks=self.scheduled_tasks_count,
            dispatch_attempts=self.dispatch_attempts_count,
            execution_steps=self.execution_steps_count,
            cloud_requests=self.cloud_requests_count,
            provider_attempts=self.provider_attempts,
            provider_retries=self.provider_retries,
            reported_prompt_tokens=self.reported_prompt_tokens,
            reported_completion_tokens=self.reported_completion_tokens,
            reported_reasoning_tokens=self.reported_reasoning_tokens,
            reported_total_tokens=self.reported_total_tokens,
            missing_usage_reports=self.missing_usage_reports,
            incomplete_usage_reports=self.incomplete_usage_reports,
            usage_reports=self.usage_reports,
            reserved_unknown_output_tokens=self.reserved_unknown_output_tokens,
            remaining_output_tokens=max(0, self.limits.max_output_tokens - self._output_charged),
            remaining_attempts=max(0, self.limits.max_attempts - self.dispatch_attempts_count),
            remaining_steps=max(0, self.limits.max_steps - self.execution_steps_count),
            elapsed_duration_seconds=self.elapsed_time(),
            remaining_time_seconds=self.remaining_workflow_time(),
            budget_exhausted=self.budget_exhausted,
            exhaustion_reason=self.budget_exhaustion_reason,
            cancelled=self.cancelled,
            cancellation_reason=self.cancellation_reason,
        )

    def export_resource_state(self, wall_clock: Callable[[], float] | None = None):
        """Export current resource consumption and cross-process deadline state."""
        from yok_ai.multi_agent.checkpoint import CheckpointResourceState, sanitize_checkpoint_value

        wclock = wall_clock or time.time
        with self._lock:
            now_epoch = float(wclock())
            elapsed = self.elapsed_time()
            active_task_elapsed = (
                max(0.0, self.clock() - self.task_start_time)
                if self.task is not None and self.task_start_time is not None
                else 0.0
            )
            return CheckpointResourceState(
                scheduled_tasks_count=self.scheduled_tasks_count,
                dispatch_attempts_count=self.dispatch_attempts_count,
                task_attempts=dict(self.task_attempts),
                execution_steps_count=self.execution_steps_count,
                cloud_requests_count=self.cloud_requests_count,
                provider_attempts=self.provider_attempts,
                provider_retries=self.provider_retries,
                provider_events=sanitize_checkpoint_value(deepcopy(self.provider_events)),
                reported_prompt_tokens=self.reported_prompt_tokens,
                reported_completion_tokens=self.reported_completion_tokens,
                reported_reasoning_tokens=self.reported_reasoning_tokens,
                reported_total_tokens=self.reported_total_tokens,
                missing_usage_reports=self.missing_usage_reports,
                incomplete_usage_reports=self.incomplete_usage_reports,
                usage_reports=self.usage_reports,
                output_charged=self._output_charged,
                reserved_unknown_output_tokens=self.reserved_unknown_output_tokens,
                remaining_output_tokens=max(
                    0, self.limits.max_output_tokens - self._output_charged
                ),
                max_request_output_tokens=self.limits.max_request_output_tokens,
                timeout_seconds=self.limits.timeout_seconds,
                elapsed_before_checkpoint_seconds=elapsed,
                remaining_workflow_time_seconds=self.remaining_workflow_time(),
                workflow_started_at_epoch=max(0.0, now_epoch - elapsed),
                checkpoint_saved_at_epoch=now_epoch,
                active_task_id=self.task.task_id if self.task is not None else None,
                active_task_elapsed_seconds=active_task_elapsed,
                cancelled=self.cancelled,
                cancellation_reason=self.cancellation_reason,
                task_cancellations=dict(self.task_cancellations),
                budget_exhausted=self.budget_exhausted,
                budget_exhaustion_reason=self.budget_exhaustion_reason,
            )

    @classmethod
    def restore_from_checkpoint(
        cls,
        limits: WorkflowLimits,
        router: ModelRouter,
        resources,
        run_id: str,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> "ExecutionBudget":
        """Reconstruct ExecutionBudget conservatively from a validated checkpoint."""
        from yok_ai.multi_agent.checkpoint import CheckpointResumeError

        wclock = wall_clock or time.time
        now_epoch = float(wclock())
        downtime = now_epoch - resources.checkpoint_saved_at_epoch
        if downtime < 0.0:
            raise CheckpointResumeError(
                "Inconsistent wall clock: current time precedes checkpoint timestamp"
            )
        total_elapsed = resources.elapsed_before_checkpoint_seconds + downtime

        budget = cls(limits=limits, router=router, clock=clock)
        now_mono = budget.clock()
        budget.start_time = now_mono - total_elapsed
        budget.workflow_deadline = budget.start_time + limits.timeout_seconds

        # Idempotently restore consumed cloud requests onto the authoritative ModelRouter
        router.restore_cloud_requests(run_id, resources.cloud_requests_count)
        budget._cloud_start = router.cloud_requests_count - resources.cloud_requests_count

        budget.run_id = run_id
        budget.scheduled_tasks_count = resources.scheduled_tasks_count
        budget.dispatch_attempts_count = resources.dispatch_attempts_count
        budget.task_attempts = dict(resources.task_attempts)
        budget.execution_steps_count = resources.execution_steps_count
        budget.provider_attempts = resources.provider_attempts
        budget.provider_retries = resources.provider_retries
        budget.provider_events = deepcopy(resources.provider_events)
        budget.reported_prompt_tokens = resources.reported_prompt_tokens
        budget.reported_completion_tokens = resources.reported_completion_tokens
        budget.reported_reasoning_tokens = resources.reported_reasoning_tokens
        budget.reported_total_tokens = resources.reported_total_tokens
        budget.missing_usage_reports = resources.missing_usage_reports
        budget.incomplete_usage_reports = resources.incomplete_usage_reports
        budget.usage_reports = resources.usage_reports
        budget._output_charged = resources.output_charged
        budget.reserved_unknown_output_tokens = resources.reserved_unknown_output_tokens

        # Account conservatively for any interrupted provider requests lacking reported_usage
        for ev in budget.provider_events:
            if "reported_usage" not in ev:
                ev["reported_usage"] = None
                ev["interrupted"] = True
                cap = int(ev.get("reserved_output_tokens", 0))
                if cap > 0:
                    budget.reserved_unknown_output_tokens += cap
                budget.missing_usage_reports += 1

        budget.cancelled = resources.cancelled
        budget.cancellation_reason = resources.cancellation_reason
        budget.task_cancellations = dict(resources.task_cancellations)
        budget.budget_exhausted = resources.budget_exhausted
        budget.budget_exhaustion_reason = resources.budget_exhaustion_reason
        return budget
