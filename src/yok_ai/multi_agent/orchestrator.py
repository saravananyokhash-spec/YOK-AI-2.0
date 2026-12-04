"""Deterministic sequential orchestration with execution budgets, retries, and checkpoints."""

import contextlib
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from yok_ai.execution_control import active_execution
from yok_ai.llm.registry import ModelRouter
from yok_ai.multi_agent.audit import WorkflowMessageAuditor
from yok_ai.multi_agent.budget import ExecutionBudget, ExecutionStoppedError
from yok_ai.multi_agent.bus import MessageBus
from yok_ai.multi_agent.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointBoundary,
    CheckpointResumeError,
    CheckpointStorageError,
    InFlightOperation,
)
from yok_ai.multi_agent.checkpoint_recovery import (
    build_workflow_checkpoint,
    reconstruct_committed_context,
)
from yok_ai.multi_agent.checkpoint_store import AtomicCheckpointStore, verify_artifact_records
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.dispatcher import AgentDispatcher
from yok_ai.multi_agent.failure import FailureCategory, classify_failure
from yok_ai.multi_agent.protocol import AgentResult
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status
from yok_ai.multi_agent.registry import AgentRegistry
from yok_ai.multi_agent.workflow import (
    WorkflowDefinition,
    WorkflowLimits,
    WorkflowState,
    WorkflowValidationError,
    validate_workflow,
)

_TASK_TRANSITIONS = {
    Status.PENDING: {Status.READY, Status.BLOCKED, Status.CANCELLED, Status.TIMEOUT, Status.FAILED},
    Status.READY: {Status.RUNNING, Status.FAILED, Status.CANCELLED, Status.TIMEOUT},
    Status.RUNNING: {Status.SUCCESS, Status.FAILED, Status.CANCELLED, Status.TIMEOUT},
}
_WORKFLOW_TRANSITIONS = {
    WorkflowState.CREATED: {WorkflowState.VALIDATED},
    WorkflowState.VALIDATED: {WorkflowState.RUNNING},
    WorkflowState.RUNNING: {
        WorkflowState.COMPLETED,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    },
}


def _advance(history: list, target, allowed: dict) -> None:
    if target not in allowed.get(history[-1], set()):
        raise ValueError(f"Invalid execution transition: {history[-1]} -> {target}")
    history.append(target)


class AttemptOutcome(BaseModel):
    """One actual dispatch, retaining failure and resource telemetry after recovery."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    attempt: int
    attempt_id: str
    status: Status
    error: str | None
    duration_seconds: float
    failure_category: str | None
    replay_safe: bool
    resources: dict[str, int]

    def __getitem__(self, key: str):
        # Retain the earlier dictionary-style read API.
        return getattr(self, key)


class TaskOutcome(BaseModel):
    """Scheduler outcome, retaining original failures and transitive blocking causes."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str
    agent_id: str
    status: Status
    state_history: tuple[Status, ...]
    dispatch_count: int
    result: AgentResult | None = None
    error: str | None = None
    blocked_by: tuple[str, ...] = ()

    # Phase 3.4 extensions
    attempts: int = 0
    retry_count: int = 0
    attempt_history: tuple[AttemptOutcome, ...] = ()
    duration_seconds: float = 0.0
    failure_category: str | None = None
    is_timeout: bool = False
    is_cancelled: bool = False


class WorkflowExecutionResult(BaseModel):
    """Execution is not project verification; no VERIFIED status or evidence is created."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    workflow_id: str
    run_id: str
    state: Literal[WorkflowState.COMPLETED, WorkflowState.FAILED, WorkflowState.CANCELLED]
    state_history: tuple[WorkflowState, ...]
    tasks: tuple[TaskOutcome, ...]
    execution_order: tuple[str, ...]
    dispatch_count: int
    failures: tuple[str, ...]
    unenforced_limits: tuple[str, ...] = (
        "Workflow wall-clock deadline",
        "Agent-internal step count",
        "Workflow output-token budget (provider limits remain enforced)",
    )

    # Phase 3.4 extensions
    duration_seconds: float = 0.0
    total_attempts: int = 0
    cloud_requests_count: int = 0
    reported_prompt_tokens: int = 0
    reported_completion_tokens: int = 0
    reported_reasoning_tokens: int = 0
    reported_total_tokens: int = 0
    remaining_time_seconds: float = 0.0
    failure_categories: tuple[str, ...] = ()
    budget_exhausted: bool = False
    budget_exhaustion_reason: str | None = None
    resources: dict[str, Any] = {}
    provider_requests: tuple[dict[str, Any], ...] = ()

    # Phase 3.5 recovery telemetry extensions
    checkpoint_id: str | None = None
    checkpoint_generation: int = 0
    checkpoint_schema_version: str | None = None
    last_checkpoint_boundary: str | None = None
    restore_status: str | None = None
    resume_eligible: bool | None = None
    restored_task_count: int = 0
    skipped_completed_task_count: int = 0
    newly_dispatched_task_count: int = 0
    interrupted_task_ids: tuple[str, ...] = ()
    resume_rejection_reason: str | None = None


class CentralOrchestrator:
    """Validate all assignments, then execute eligible tasks in static DAG order.

    Supply the same run-scoped router to every participant. No router is created
    or reset here. Invalid specifications raise before any dispatch or publication.
    Calls are sequential; concurrent/reentrant calls on this instance are rejected.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        router: ModelRouter,
        message_bus: MessageBus | None = None,
        budget: ExecutionBudget | None = None,
        enable_recovery: bool = False,
        clock: Callable[[], float] | None = None,
        checkpoint_store: AtomicCheckpointStore | None = None,
        enable_checkpoints: bool = False,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        self.registry = registry
        self.router = router
        self.message_bus = message_bus if message_bus is not None else MessageBus()
        self.budget = budget
        self._provided_budget = budget
        self._pending_cancellation: str | None = None
        self.enable_recovery = enable_recovery
        self.clock = clock or time.monotonic
        self.wall_clock = wall_clock or time.time
        self.checkpoint_store = checkpoint_store
        self.enable_checkpoints = enable_checkpoints or (checkpoint_store is not None)
        self.dispatcher = AgentDispatcher(
            registry,
            router,
            self.message_bus,
            enable_recovery=enable_recovery,
        )
        self.auditor: WorkflowMessageAuditor | None = None
        self._run_lock = Lock()

    def cancel(self, reason: str = "Workflow execution cancelled by operator") -> None:
        """Signal cooperative workflow cancellation to halt new dispatches and retries."""
        if self._run_lock.locked() and self.budget is not None:
            self.budget.cancel(reason)
        else:
            self._pending_cancellation = reason

    def cancel_task(self, task_id: str, reason: str = "Task cancelled") -> None:
        if self.budget is None:
            raise RuntimeError("No active workflow")
        self.budget.cancel_task(task_id, reason)

    def execute(
        self,
        workflow: WorkflowDefinition,
        context: AgentContext | None = None,
        enable_recovery: bool | None = None,
        checkpoint_store: AtomicCheckpointStore | None = None,
        enable_checkpoints: bool | None = None,
    ) -> WorkflowExecutionResult:
        if active_execution.get() is not None and not self._run_lock.locked():
            raise RuntimeError("Nested workflow execution cannot replace the active run budget")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This orchestrator is already running")
        previous_auditor = self.message_bus.auditor
        previous_control = self.router._execution_control
        if previous_control is not None:
            self._run_lock.release()
            raise RuntimeError("Router is already bound to an active workflow")
        token = active_execution.set(None)
        try:
            return self._execute(
                workflow,
                context,
                enable_recovery=enable_recovery,
                checkpoint_store=checkpoint_store,
                enable_checkpoints=enable_checkpoints,
            )
        finally:
            active_execution.reset(token)
            self.router._execution_control = previous_control
            self.message_bus.auditor = previous_auditor
            self._run_lock.release()

    def resume(
        self,
        run_id: str,
        checkpoint_store: AtomicCheckpointStore | None = None,
        workspace: Path | None = None,
        *,
        allow_controlled_replay: bool = False,
        enable_recovery: bool | None = None,
    ) -> WorkflowExecutionResult:
        """Safely restore and resume an interrupted multi-agent workflow from a checkpoint."""
        if active_execution.get() is not None and not self._run_lock.locked():
            raise RuntimeError("Nested workflow execution cannot replace the active run budget")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This orchestrator is already running")
        previous_auditor = self.message_bus.auditor
        previous_control = self.router._execution_control
        if previous_control is not None:
            self._run_lock.release()
            raise RuntimeError("Router is already bound to an active workflow")
        token = active_execution.set(None)
        try:
            return self._resume(
                run_id=run_id,
                checkpoint_store=checkpoint_store,
                workspace=workspace,
                allow_controlled_replay=allow_controlled_replay,
                enable_recovery=enable_recovery,
            )
        finally:
            active_execution.reset(token)
            self.router._execution_control = previous_control
            self.message_bus.auditor = previous_auditor
            self._run_lock.release()

    def _persist_checkpoint(
        self,
        store: AtomicCheckpointStore | None,
        *,
        checkpoint_id: str,
        generation_ref: list[int],
        created_at_ref: list[str | None],
        last_boundary_ref: list[str | None],
        boundary: CheckpointBoundary,
        snapshot: WorkflowDefinition,
        topological_order: tuple[str, ...],
        assignments: dict[str, Any],
        states: list[WorkflowState],
        outcomes: dict[str, TaskOutcome],
        execution_order: list[str],
        attempt_history_by_task: dict[str, list[dict[str, Any]]],
        context: AgentContext,
        budget: ExecutionBudget,
        auditor: WorkflowMessageAuditor,
        in_flight: InFlightOperation | None = None,
    ) -> None:
        if store is None:
            return
        next_gen = generation_ref[0] + 1
        ckpt = build_workflow_checkpoint(
            checkpoint_id=checkpoint_id,
            generation=next_gen,
            boundary=boundary,
            snapshot=snapshot,
            topological_order=topological_order,
            assignments=assignments,
            states=states,
            outcomes=outcomes,
            execution_order=execution_order,
            attempt_history_by_task=attempt_history_by_task,
            context=context,
            budget=budget,
            auditor=auditor,
            in_flight=in_flight,
            created_at=created_at_ref[0],
            wall_clock=self.wall_clock,
        )
        store.save(ckpt, expected_previous_generation=generation_ref[0])
        generation_ref[0] = next_gen
        created_at_ref[0] = ckpt.created_at
        last_boundary_ref[0] = boundary.value

    def _execute(
        self,
        workflow: WorkflowDefinition,
        context: AgentContext | None,
        enable_recovery: bool | None = None,
        checkpoint_store: AtomicCheckpointStore | None = None,
        enable_checkpoints: bool | None = None,
    ) -> WorkflowExecutionResult:
        snapshot = WorkflowDefinition.model_validate(workflow.model_dump(warnings="error"))
        validation = validate_workflow(snapshot, self.registry)
        recovery_active = self.enable_recovery if enable_recovery is None else enable_recovery
        recovery_active = recovery_active or self._provided_budget is not None
        # Model-generated metadata never enables trusted execution policy.
        self.dispatcher.enable_recovery = recovery_active
        defaults = WorkflowLimits()
        if not recovery_active:
            if any(t.max_attempts != 1 or t.retry_safe for t in snapshot.tasks):
                raise WorkflowValidationError(
                    "Retry-enabled workflows require enable_recovery=True"
                )
            if any(t.timeout_seconds is not None for t in snapshot.tasks):
                raise WorkflowValidationError("Task timeouts require enable_recovery=True")
            if (
                snapshot.limits.timeout_seconds != defaults.timeout_seconds
                or snapshot.limits.max_output_tokens != defaults.max_output_tokens
            ):
                raise WorkflowValidationError("Custom workflow limits require enable_recovery=True")
        if context is None:
            context = AgentContext(run_id=snapshot.run_id)
        if context.run_id != snapshot.run_id or context.task_results:
            raise WorkflowValidationError("Context run identity mismatch or non-fresh task results")

        ckpt_active = (
            enable_checkpoints
            if enable_checkpoints is not None
            else (self.enable_checkpoints or checkpoint_store is not None)
        )
        store: AtomicCheckpointStore | None = None
        if ckpt_active:
            store = checkpoint_store or self.checkpoint_store or AtomicCheckpointStore(
                context.workspace
            )

        budget = self._provided_budget or ExecutionBudget(snapshot.limits, self.router, self.clock)
        if budget.router is not self.router:
            raise WorkflowValidationError("Budget router must be the shared run-scoped router")
        budget.bind_run(snapshot.run_id, snapshot.limits, len(snapshot.tasks))
        self.budget = budget
        if self._pending_cancellation is not None:
            budget.cancel(self._pending_cancellation)
            self._pending_cancellation = None
        tasks = {t.task_id: t for t in snapshot.tasks}
        assignments = {a.task_id: a for a in validation.assignments}
        agents = {a.task_id: self.registry.get(a.agent_id) for a in validation.assignments}
        for tid in validation.topological_order:
            self.dispatcher.check(tasks[tid], assignments[tid], agents[tid])
        auditor = WorkflowMessageAuditor(snapshot.run_id, assignments, strict_attempts=True)
        self.auditor = auditor
        self.message_bus.auditor = auditor
        self.router._execution_control = budget
        active_execution.set(budget)
        states = [WorkflowState.CREATED]
        _advance(states, WorkflowState.VALIDATED, _WORKFLOW_TRANSITIONS)
        _advance(states, WorkflowState.RUNNING, _WORKFLOW_TRANSITIONS)
        outcomes: dict[str, TaskOutcome] = {}
        roots: dict[str, tuple[str, ...]] = {}
        execution_order: list[str] = []
        attempt_history_by_task: dict[str, list[dict[str, Any]]] = {}
        checkpoint_id = f"ckpt_{uuid.uuid4().hex[:12]}" if store is not None else None
        generation_ref = [0]
        created_at_ref: list[str | None] = [None]
        last_boundary_ref: list[str | None] = [None]
        newly_dispatched_ref = [0]

        with contextlib.ExitStack() as lease_stack:
            if store is not None:
                lease_stack.enter_context(store.acquire_run_lease(snapshot.run_id))

            if store is not None and checkpoint_id is not None:
                self._persist_checkpoint(
                    store,
                    checkpoint_id=checkpoint_id,
                    generation_ref=generation_ref,
                    created_at_ref=created_at_ref,
                    last_boundary_ref=last_boundary_ref,
                    boundary=CheckpointBoundary.VALIDATED,
                    snapshot=snapshot,
                    topological_order=validation.topological_order,
                    assignments=assignments,
                    states=states,
                    outcomes=outcomes,
                    execution_order=execution_order,
                    attempt_history_by_task=attempt_history_by_task,
                    context=context,
                    budget=budget,
                    auditor=auditor,
                )

            self._run_task_loop(
                snapshot=snapshot,
                topological_order=validation.topological_order,
                tasks=tasks,
                assignments=assignments,
                agents=agents,
                context=context,
                budget=budget,
                auditor=auditor,
                recovery_active=recovery_active,
                states=states,
                outcomes=outcomes,
                roots=roots,
                execution_order=execution_order,
                attempt_history_by_task=attempt_history_by_task,
                store=store,
                checkpoint_id=checkpoint_id or "",
                generation_ref=generation_ref,
                created_at_ref=created_at_ref,
                last_boundary_ref=last_boundary_ref,
                newly_dispatched_ref=newly_dispatched_ref,
            )

            return self._finalize_workflow(
                snapshot=snapshot,
                topological_order=validation.topological_order,
                assignments=assignments,
                states=states,
                outcomes=outcomes,
                execution_order=execution_order,
                attempt_history_by_task=attempt_history_by_task,
                context=context,
                budget=budget,
                auditor=auditor,
                store=store,
                checkpoint_id=checkpoint_id,
                generation_ref=generation_ref,
                created_at_ref=created_at_ref,
                last_boundary_ref=last_boundary_ref,
                restore_status="NOT_RESUMED",
                resume_eligible=None,
                restored_task_count=0,
                skipped_completed_task_count=0,
                newly_dispatched_task_count=newly_dispatched_ref[0],
                interrupted_task_ids=(),
                resume_rejection_reason=None,
            )

    def _resume(
        self,
        *,
        run_id: str,
        checkpoint_store: AtomicCheckpointStore | None,
        workspace: Path | None,
        allow_controlled_replay: bool,
        enable_recovery: bool | None,
    ) -> WorkflowExecutionResult:
        store = checkpoint_store or self.checkpoint_store
        if store is None:
            if workspace is None:
                raise CheckpointStorageError(
                    "Either checkpoint_store or workspace is required to resume"
                )
            store = AtomicCheckpointStore(workspace)

        with store.acquire_run_lease(run_id):
            return self._resume_with_lease(
                run_id=run_id,
                store=store,
                allow_controlled_replay=allow_controlled_replay,
                enable_recovery=enable_recovery,
            )

    def _resume_with_lease(
        self,
        *,
        run_id: str,
        store: AtomicCheckpointStore,
        allow_controlled_replay: bool,
        enable_recovery: bool | None,
    ) -> WorkflowExecutionResult:
        ckpt = store.load(run_id)
        snapshot = WorkflowDefinition.model_validate(ckpt.workflow_definition)
        context = reconstruct_committed_context(ckpt)

        # Reconstruct finalized outcomes and failure roots
        outcomes: dict[str, TaskOutcome] = {}
        roots: dict[str, tuple[str, ...]] = {}
        for tid, raw_out in ckpt.completed_outcomes.items():
            outcomes[tid] = TaskOutcome.model_validate(raw_out)
            roots[tid] = ()
        for tid, raw_out in ckpt.failed_or_blocked_outcomes.items():
            parsed_out = TaskOutcome.model_validate(raw_out)
            outcomes[tid] = parsed_out
            if parsed_out.blocked_by:
                roots[tid] = tuple(
                    sorted({r for d in parsed_out.blocked_by for r in roots.get(d, (d,))})
                )
            else:
                roots[tid] = (tid,)

        # Terminal workflow protection: never silently reopen completed/failed/cancelled workflows
        if ckpt.workflow_state in {
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }:
            budget = ExecutionBudget.restore_from_checkpoint(
                snapshot.limits,
                self.router,
                ckpt.resources,
                snapshot.run_id,
                clock=self.clock,
                wall_clock=self.wall_clock,
            )
            self.budget = budget
            telemetry = budget.get_telemetry()
            ordered_outcomes = tuple(
                outcomes[tid] for tid in ckpt.topological_order if tid in outcomes
            )
            return WorkflowExecutionResult(
                workflow_id=snapshot.workflow_id,
                run_id=snapshot.run_id,
                state=ckpt.workflow_state,
                state_history=ckpt.state_history,
                tasks=ordered_outcomes,
                execution_order=ckpt.execution_order,
                dispatch_count=len(ckpt.execution_order),
                failures=tuple(
                    f"{o.task_id}: {o.error}"
                    for o in ordered_outcomes
                    if o.status != Status.SUCCESS
                ),
                unenforced_limits=(
                    "Preemptive interruption of arbitrary Python",
                    "Unregistered internal operations",
                ),
                duration_seconds=telemetry.elapsed_duration_seconds,
                total_attempts=telemetry.dispatch_attempts,
                cloud_requests_count=telemetry.cloud_requests,
                reported_prompt_tokens=telemetry.reported_prompt_tokens,
                reported_completion_tokens=telemetry.reported_completion_tokens,
                reported_reasoning_tokens=telemetry.reported_reasoning_tokens,
                reported_total_tokens=telemetry.reported_total_tokens,
                remaining_time_seconds=telemetry.remaining_time_seconds,
                failure_categories=tuple(
                    o.failure_category for o in ordered_outcomes if o.failure_category
                ),
                budget_exhausted=telemetry.budget_exhausted,
                budget_exhaustion_reason=telemetry.exhaustion_reason,
                resources=telemetry.model_dump(),
                provider_requests=tuple(budget.provider_events),
                checkpoint_id=ckpt.checkpoint_id,
                checkpoint_generation=ckpt.generation,
                checkpoint_schema_version=ckpt.schema_version,
                last_checkpoint_boundary=ckpt.last_boundary.value,
                restore_status="TERMINAL_PROTECTED",
                resume_eligible=False,
                restored_task_count=len(ordered_outcomes),
                skipped_completed_task_count=len(ckpt.completed_outcomes),
                newly_dispatched_task_count=0,
                interrupted_task_ids=(),
                resume_rejection_reason=(
                    f"Workflow already terminated in state {ckpt.workflow_state.value}"
                ),
            )

        # Verify workspace artifact digests before continuing
        verify_artifact_records(context.workspace, ckpt.committed_context.artifact_records)

        # Revalidate workflow graph, current agent registry, and current provider/tool policies
        validation = validate_workflow(snapshot, self.registry)
        if validation.topological_order != ckpt.topological_order:
            raise CheckpointResumeError("Workflow topological order changed since checkpoint")

        tasks = {t.task_id: t for t in snapshot.tasks}
        assignments = {a.task_id: a for a in validation.assignments}
        agents = {a.task_id: self.registry.get(a.agent_id) for a in validation.assignments}

        for tid in ckpt.topological_order:
            persisted_agent = ckpt.assignments[tid].get("agent_id")
            persisted_role = ckpt.assignments[tid].get("role")
            if (
                assignments[tid].agent_id != persisted_agent
                or assignments[tid].role != persisted_role
            ):
                raise CheckpointResumeError(
                    f"Agent assignment identity changed for task '{tid}' since checkpoint"
                )

        recovery_active = True if enable_recovery is None else enable_recovery
        self.dispatcher.enable_recovery = recovery_active

        # Restore budget and auditor
        budget = ExecutionBudget.restore_from_checkpoint(
            snapshot.limits,
            self.router,
            ckpt.resources,
            snapshot.run_id,
            clock=self.clock,
            wall_clock=self.wall_clock,
        )
        self.budget = budget
        if self._pending_cancellation is not None:
            budget.cancel(self._pending_cancellation)
            self._pending_cancellation = None

        # Revalidate current provider/tool authorization for all unfinalized tasks
        for tid in ckpt.topological_order:
            if tid not in outcomes:
                self.dispatcher.check(tasks[tid], assignments[tid], agents[tid])

        auditor = WorkflowMessageAuditor(snapshot.run_id, assignments, strict_attempts=True)
        auditor.restore_from_snapshot(ckpt.audit)
        self.auditor = auditor
        self.message_bus.auditor = auditor
        self.router._execution_control = budget
        active_execution.set(budget)

        states = list(ckpt.state_history)
        execution_order = list(ckpt.execution_order)
        attempt_history_by_task: dict[str, list[dict[str, Any]]] = {
            k: list(v) for k, v in ckpt.attempt_history.items()
        }
        generation_ref = [ckpt.generation]
        created_at_ref: list[str | None] = [ckpt.created_at]
        last_boundary_ref: list[str | None] = [ckpt.last_boundary.value]
        restored_task_count = len(outcomes)
        skipped_completed_count = len(ckpt.completed_outcomes)
        newly_dispatched_ref = [0]

        # Evaluate any interrupted in-flight operation
        interrupted_task_ids: tuple[str, ...] = ()
        interrupted_resume_task: tuple[str, int] | None = None
        if ckpt.in_flight_operation is not None:
            inflight = ckpt.in_flight_operation
            interrupted_task_ids = (inflight.task_id,)
            t_obj = tasks[inflight.task_id]
            ag_obj = agents[inflight.task_id]

            if (inflight.task_id, inflight.attempt) not in auditor._reconciled_attempts:
                auditor.reconcile_task_outcome(
                    inflight.task_id,
                    Status.FAILED,
                    error="Interrupted in-flight operation during prior execution",
                    attempt=inflight.attempt,
                )

            attempt_history_by_task.setdefault(inflight.task_id, []).append(
                {
                    "attempt": inflight.attempt,
                    "attempt_id": inflight.attempt_id,
                    "status": Status.FAILED.value,
                    "error": "Interrupted in-flight operation during prior execution",
                    "duration_seconds": 0.0,
                    "failure_category": FailureCategory.UNEXPECTED_EXCEPTION.value,
                    "replay_safe": inflight.replay_safe_at_admission,
                    "resources": {},
                }
            )

            can_replay = (
                allow_controlled_replay
                and recovery_active
                and t_obj.retry_safe
                and ag_obj.supports_controlled_replay is True
                and inflight.replay_safe_at_admission
                and not inflight.mutating_tool_observed
                and inflight.attempt < t_obj.max_attempts
                and not budget.cancelled
                and not budget.is_workflow_deadline_exceeded()
                and budget.dispatch_attempts_count < budget.limits.max_attempts
                and budget.execution_steps_count < budget.limits.max_steps
            )
            if can_replay:
                interrupted_resume_task = (inflight.task_id, inflight.attempt + 1)
            else:
                reason = "Interrupted in-flight operation cannot be safely replayed"
                outcomes[inflight.task_id] = TaskOutcome(
                    task_id=inflight.task_id,
                    agent_id=inflight.agent_id,
                    status=Status.FAILED,
                    state_history=(Status.PENDING, Status.READY, Status.RUNNING, Status.FAILED),
                    dispatch_count=len(attempt_history_by_task[inflight.task_id]),
                    result=None,
                    error=reason,
                    blocked_by=(),
                    attempts=len(attempt_history_by_task[inflight.task_id]),
                    retry_count=max(0, len(attempt_history_by_task[inflight.task_id]) - 1),
                    attempt_history=tuple(attempt_history_by_task[inflight.task_id]),
                    duration_seconds=0.0,
                    failure_category=FailureCategory.UNEXPECTED_EXCEPTION.value,
                    is_timeout=False,
                    is_cancelled=False,
                )
                roots[inflight.task_id] = (inflight.task_id,)
                if inflight.task_id not in auditor._logical_outcomes:
                    auditor.finalize_task(inflight.task_id, Status.FAILED)

        self._run_task_loop(
            snapshot=snapshot,
            topological_order=ckpt.topological_order,
            tasks=tasks,
            assignments=assignments,
            agents=agents,
            context=context,
            budget=budget,
            auditor=auditor,
            recovery_active=recovery_active,
            states=states,
            outcomes=outcomes,
            roots=roots,
            execution_order=execution_order,
            attempt_history_by_task=attempt_history_by_task,
            store=store,
            checkpoint_id=ckpt.checkpoint_id,
            generation_ref=generation_ref,
            created_at_ref=created_at_ref,
            last_boundary_ref=last_boundary_ref,
            newly_dispatched_ref=newly_dispatched_ref,
            interrupted_resume_task=interrupted_resume_task,
            initial_task_elapsed=ckpt.resources.active_task_elapsed_seconds,
            downtime_seconds=max(
                0.0, float(self.wall_clock()) - ckpt.resources.checkpoint_saved_at_epoch
            ),
        )

        return self._finalize_workflow(
            snapshot=snapshot,
            topological_order=ckpt.topological_order,
            assignments=assignments,
            states=states,
            outcomes=outcomes,
            execution_order=execution_order,
            attempt_history_by_task=attempt_history_by_task,
            context=context,
            budget=budget,
            auditor=auditor,
            store=store,
            checkpoint_id=ckpt.checkpoint_id,
            generation_ref=generation_ref,
            created_at_ref=created_at_ref,
            last_boundary_ref=last_boundary_ref,
            restore_status="RESUMED",
            resume_eligible=True,
            restored_task_count=restored_task_count,
            skipped_completed_task_count=skipped_completed_count,
            newly_dispatched_task_count=newly_dispatched_ref[0],
            interrupted_task_ids=interrupted_task_ids,
            resume_rejection_reason=None,
        )

    def _run_task_loop(
        self,
        *,
        snapshot: WorkflowDefinition,
        topological_order: tuple[str, ...],
        tasks: dict[str, Any],
        assignments: dict[str, Any],
        agents: dict[str, Any],
        context: AgentContext,
        budget: ExecutionBudget,
        auditor: WorkflowMessageAuditor,
        recovery_active: bool,
        states: list[WorkflowState],
        outcomes: dict[str, TaskOutcome],
        roots: dict[str, tuple[str, ...]],
        execution_order: list[str],
        attempt_history_by_task: dict[str, list[dict[str, Any]]],
        store: AtomicCheckpointStore | None,
        checkpoint_id: str,
        generation_ref: list[int],
        created_at_ref: list[str | None],
        last_boundary_ref: list[str | None],
        newly_dispatched_ref: list[int],
        interrupted_resume_task: tuple[str, int] | None = None,
        initial_task_elapsed: float = 0.0,
        downtime_seconds: float = 0.0,
    ) -> None:
        for tid in topological_order:
            if tid in outcomes:
                continue

            task, assignment, agent = tasks[tid], assignments[tid], agents[tid]
            history = [Status.PENDING]
            if interrupted_resume_task and interrupted_resume_task[0] == tid:
                start_attempt = interrupted_resume_task[1]
                task_start = budget.clock() - (initial_task_elapsed + downtime_seconds)
            else:
                start_attempt = 1
                task_start = budget.clock()

            attempt_history = attempt_history_by_task.setdefault(tid, [])
            result = None
            failure = None
            status = Status.FAILED
            error = None
            blocked = tuple(
                sorted(d for d in task.dependencies if outcomes[d].status != Status.SUCCESS)
            )
            budget.begin_attempt(task, agent, context.workspace, task_start)
            try:
                budget.check(task, task_start)
            except ExecutionStoppedError as exc:
                failure = classify_failure(exc)
                status = Status.CANCELLED if exc.cancelled else Status.TIMEOUT
                error = failure.sanitized_reason
            else:
                if blocked:
                    status = Status.BLOCKED
                    roots[tid] = tuple(sorted({r for d in blocked for r in roots[d]}))
                    error = "Blocked by dependencies: " + "; ".join(
                        f"{r}: {outcomes[r].error}" for r in roots[tid]
                    )
                else:
                    _advance(history, Status.READY, _TASK_TRANSITIONS)
                    if start_attempt > 1:
                        _advance(history, Status.RUNNING, _TASK_TRANSITIONS)
                    task_dispatched_now = False
                    for attempt in range(start_attempt, task.max_attempts + 1):
                        budget.begin_attempt(task, agent, context.workspace, task_start)
                        try:
                            budget.check_dispatch_allowed(task, task_start)
                            self.dispatcher.check(task, assignment, agent)
                        except Exception as exc:
                            failure = classify_failure(exc)
                            status = (
                                Status.CANCELLED
                                if isinstance(exc, ExecutionStoppedError) and exc.cancelled
                                else Status.TIMEOUT
                                if isinstance(exc, ExecutionStoppedError)
                                else Status.FAILED
                            )
                            error = failure.sanitized_reason
                            break

                        attempt_id = f"{snapshot.run_id}:{tid}:{attempt}"
                        in_flight = InFlightOperation(
                            task_id=tid,
                            attempt=attempt,
                            attempt_id=attempt_id,
                            agent_id=assignment.agent_id,
                            operation_type="TASK_DISPATCH",
                            started_at_epoch=float(self.wall_clock()),
                            replay_safe_at_admission=budget.attempt_replay_safe,
                        )
                        # Persist intent BEFORE admitting dispatch
                        if store is not None:
                            self._persist_checkpoint(
                                store,
                                checkpoint_id=checkpoint_id,
                                generation_ref=generation_ref,
                                created_at_ref=created_at_ref,
                                last_boundary_ref=last_boundary_ref,
                                boundary=CheckpointBoundary.INTENT_ADMITTED,
                                snapshot=snapshot,
                                topological_order=topological_order,
                                assignments=assignments,
                                states=states,
                                outcomes=outcomes,
                                execution_order=execution_order,
                                attempt_history_by_task=attempt_history_by_task,
                                context=context,
                                budget=budget,
                                auditor=auditor,
                                in_flight=in_flight,
                            )

                            def _on_durable(
                                op_type: str,
                                _details: dict[str, Any],
                                task_id: str = tid,
                                att: int = attempt,
                                att_id: str = attempt_id,
                                ag_id: str = assignment.agent_id,
                            ) -> None:
                                op_lit: Literal[
                                    "TASK_DISPATCH", "PROVIDER_REQUEST", "TOOL_CALL"
                                ] = (
                                    "PROVIDER_REQUEST"
                                    if op_type == "PROVIDER_REQUEST"
                                    else "TOOL_CALL"
                                )
                                updated = InFlightOperation(
                                    task_id=task_id,
                                    attempt=att,
                                    attempt_id=att_id,
                                    agent_id=ag_id,
                                    operation_type=op_lit,
                                    started_at_epoch=float(self.wall_clock()),
                                    replay_safe_at_admission=budget.attempt_replay_safe,
                                    mutating_tool_observed=budget.mutating_tool_observed,
                                    provider_request_admitted=budget.provider_request_admitted,
                                )
                                self._persist_checkpoint(
                                    store,
                                    checkpoint_id=checkpoint_id,
                                    generation_ref=generation_ref,
                                    created_at_ref=created_at_ref,
                                    last_boundary_ref=last_boundary_ref,
                                    boundary=CheckpointBoundary.INTENT_ADMITTED,
                                    snapshot=snapshot,
                                    topological_order=topological_order,
                                    assignments=assignments,
                                    states=states,
                                    outcomes=outcomes,
                                    execution_order=execution_order,
                                    attempt_history_by_task=attempt_history_by_task,
                                    context=context,
                                    budget=budget,
                                    auditor=auditor,
                                    in_flight=updated,
                                )

                            budget.on_durable_event = _on_durable
                        else:
                            budget.on_durable_event = None

                        auditor.begin_attempt(tid, attempt)
                        start = budget.clock()
                        before = budget.get_telemetry().model_dump()
                        called = False

                        def on_dispatch(task_id=tid, task_history=history):
                            nonlocal called, task_dispatched_now
                            budget.record_dispatch_attempt(task_id)
                            called = True
                            if not task_dispatched_now:
                                task_dispatched_now = True
                                newly_dispatched_ref[0] += 1
                            if task_history[-1] == Status.READY:
                                _advance(task_history, Status.RUNNING, _TASK_TRANSITIONS)
                            execution_order.append(task_id)

                        try:
                            result = self.dispatcher.dispatch(
                                task,
                                assignment,
                                agent,
                                context,
                                on_dispatch,
                                attempt=attempt,
                                budget=budget,
                            )
                        finally:
                            budget.on_durable_event = None

                        status, error = result.status, result.error
                        failure = self.dispatcher.last_failure
                        auditor.reconcile_task_outcome(tid, status, error=error, attempt=attempt)
                        after = budget.get_telemetry().model_dump()
                        if called:
                            attempt_history.append(
                                {
                                    "attempt": attempt,
                                    "attempt_id": attempt_id,
                                    "status": status.value,
                                    "error": error,
                                    "duration_seconds": max(0, budget.clock() - start),
                                    "failure_category": (
                                        failure.category.value if failure else None
                                    ),
                                    "replay_safe": budget.attempt_replay_safe,
                                    "resources": {
                                        k: after[k] - before[k]
                                        for k in (
                                            "dispatch_attempts",
                                            "execution_steps",
                                            "cloud_requests",
                                            "provider_attempts",
                                            "provider_retries",
                                            "reported_prompt_tokens",
                                            "reported_completion_tokens",
                                            "reported_reasoning_tokens",
                                            "reported_total_tokens",
                                            "missing_usage_reports",
                                        )
                                    },
                                }
                            )

                        will_retry = not (
                            status == Status.SUCCESS
                            or not recovery_active
                            or not task.retry_safe
                            or not failure
                            or not failure.is_retry_eligible
                            or not budget.attempt_replay_safe
                            or not called
                            or attempt >= task.max_attempts
                        )

                        if store is not None and status != Status.SUCCESS and will_retry:
                            self._persist_checkpoint(
                                store,
                                checkpoint_id=checkpoint_id,
                                generation_ref=generation_ref,
                                created_at_ref=created_at_ref,
                                last_boundary_ref=last_boundary_ref,
                                boundary=CheckpointBoundary.ATTEMPT_ROLLED_BACK,
                                snapshot=snapshot,
                                topological_order=topological_order,
                                assignments=assignments,
                                states=states,
                                outcomes=outcomes,
                                execution_order=execution_order,
                                attempt_history_by_task=attempt_history_by_task,
                                context=context,
                                budget=budget,
                                auditor=auditor,
                                in_flight=None,
                            )

                        if not will_retry:
                            break
            _advance(history, status, _TASK_TRANSITIONS)
            if tid not in roots:
                roots[tid] = () if status == Status.SUCCESS else (tid,)
            count = len(attempt_history)
            outcomes[tid] = TaskOutcome(
                task_id=tid,
                agent_id=assignment.agent_id,
                status=status,
                state_history=tuple(history),
                dispatch_count=count,
                result=result,
                error=error,
                blocked_by=blocked if status == Status.BLOCKED else (),
                attempts=count,
                retry_count=max(0, count - 1),
                attempt_history=tuple(attempt_history),
                duration_seconds=max(0, budget.clock() - task_start),
                failure_category=failure.category.value if failure else None,
                is_timeout=status == Status.TIMEOUT,
                is_cancelled=status == Status.CANCELLED,
            )
            auditor.finalize_task(tid, status)
            budget.task = None
            if store is not None:
                boundary = (
                    CheckpointBoundary.TASK_COMMITTED
                    if status == Status.SUCCESS
                    else CheckpointBoundary.CANCELLED
                    if status == Status.CANCELLED
                    else CheckpointBoundary.TIMEOUT
                    if status == Status.TIMEOUT
                    else CheckpointBoundary.TASK_FINALIZED
                )
                self._persist_checkpoint(
                    store,
                    checkpoint_id=checkpoint_id,
                    generation_ref=generation_ref,
                    created_at_ref=created_at_ref,
                    last_boundary_ref=last_boundary_ref,
                    boundary=boundary,
                    snapshot=snapshot,
                    topological_order=topological_order,
                    assignments=assignments,
                    states=states,
                    outcomes=outcomes,
                    execution_order=execution_order,
                    attempt_history_by_task=attempt_history_by_task,
                    context=context,
                    budget=budget,
                    auditor=auditor,
                    in_flight=None,
                )

    def _finalize_workflow(
        self,
        *,
        snapshot: WorkflowDefinition,
        topological_order: tuple[str, ...],
        assignments: dict[str, Any],
        states: list[WorkflowState],
        outcomes: dict[str, TaskOutcome],
        execution_order: list[str],
        attempt_history_by_task: dict[str, list[dict[str, Any]]],
        context: AgentContext,
        budget: ExecutionBudget,
        auditor: WorkflowMessageAuditor,
        store: AtomicCheckpointStore | None,
        checkpoint_id: str | None,
        generation_ref: list[int],
        created_at_ref: list[str | None],
        last_boundary_ref: list[str | None],
        restore_status: str,
        resume_eligible: bool | None,
        restored_task_count: int,
        skipped_completed_task_count: int,
        newly_dispatched_task_count: int,
        interrupted_task_ids: tuple[str, ...],
        resume_rejection_reason: str | None,
    ) -> WorkflowExecutionResult:
        workflow_stop = None
        try:
            budget.check()
        except ExecutionStoppedError as exc:
            workflow_stop = exc
        except Exception:
            pass  # Task-local resource errors are already represented by task outcomes.
        statuses = {o.status for o in outcomes.values()}
        terminal = (
            WorkflowState.CANCELLED
            if budget.cancelled
            else WorkflowState.COMPLETED
            if statuses == {Status.SUCCESS} and workflow_stop is None
            else WorkflowState.FAILED
            if statuses & {Status.FAILED, Status.TIMEOUT}
            else WorkflowState.CANCELLED
            if Status.CANCELLED in statuses
            else WorkflowState.FAILED
        )
        _advance(states, terminal, _WORKFLOW_TRANSITIONS)
        if store is not None and checkpoint_id is not None:
            term_boundary = (
                CheckpointBoundary.CANCELLED
                if terminal == WorkflowState.CANCELLED
                else CheckpointBoundary.TERMINAL
            )
            self._persist_checkpoint(
                store,
                checkpoint_id=checkpoint_id,
                generation_ref=generation_ref,
                created_at_ref=created_at_ref,
                last_boundary_ref=last_boundary_ref,
                boundary=term_boundary,
                snapshot=snapshot,
                topological_order=topological_order,
                assignments=assignments,
                states=states,
                outcomes=outcomes,
                execution_order=execution_order,
                attempt_history_by_task=attempt_history_by_task,
                context=context,
                budget=budget,
                auditor=auditor,
                in_flight=None,
            )
        telemetry = budget.get_telemetry()
        ordered_outcomes = tuple(outcomes[tid] for tid in topological_order if tid in outcomes)
        return WorkflowExecutionResult(
            workflow_id=snapshot.workflow_id,
            run_id=snapshot.run_id,
            state=terminal,
            state_history=tuple(states),
            tasks=ordered_outcomes,
            execution_order=tuple(execution_order),
            dispatch_count=len(execution_order),
            failures=tuple(
                f"{o.task_id}: {o.error}" for o in ordered_outcomes if o.status != Status.SUCCESS
            ),
            unenforced_limits=(
                "Preemptive interruption of arbitrary Python",
                "Unregistered internal operations",
            ),
            duration_seconds=telemetry.elapsed_duration_seconds,
            total_attempts=telemetry.dispatch_attempts,
            cloud_requests_count=telemetry.cloud_requests,
            reported_prompt_tokens=telemetry.reported_prompt_tokens,
            reported_completion_tokens=telemetry.reported_completion_tokens,
            reported_reasoning_tokens=telemetry.reported_reasoning_tokens,
            reported_total_tokens=telemetry.reported_total_tokens,
            remaining_time_seconds=telemetry.remaining_time_seconds,
            failure_categories=tuple(
                o.failure_category for o in ordered_outcomes if o.failure_category
            ),
            budget_exhausted=telemetry.budget_exhausted,
            budget_exhaustion_reason=telemetry.exhaustion_reason,
            resources=telemetry.model_dump(),
            provider_requests=tuple(budget.provider_events),
            checkpoint_id=checkpoint_id,
            checkpoint_generation=generation_ref[0],
            checkpoint_schema_version=CHECKPOINT_SCHEMA_VERSION if store is not None else None,
            last_checkpoint_boundary=last_boundary_ref[0],
            restore_status=restore_status,
            resume_eligible=resume_eligible,
            restored_task_count=restored_task_count,
            skipped_completed_task_count=skipped_completed_task_count,
            newly_dispatched_task_count=newly_dispatched_task_count,
            interrupted_task_ids=interrupted_task_ids,
            resume_rejection_reason=resume_rejection_reason,
        )
