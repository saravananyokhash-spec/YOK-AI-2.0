"""Checkpoint snapshot construction and context/outcome reconstruction (Phase 3.5)."""

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yok_ai.multi_agent.audit import WorkflowMessageAuditor
from yok_ai.multi_agent.budget import ExecutionBudget
from yok_ai.multi_agent.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointBoundary,
    CheckpointIntegrityError,
    CommittedContextSnapshot,
    InFlightOperation,
    WorkflowCheckpoint,
    compute_workflow_fingerprint,
    sanitize_checkpoint_value,
)
from yok_ai.multi_agent.checkpoint_store import capture_artifact_records
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.protocol import AgentResult, TaskExecutionStatus
from yok_ai.multi_agent.workflow import (
    WorkflowAssignment,
    WorkflowDefinition,
    WorkflowState,
)


def _assert_no_committed_secrets(value: Any, field_name: str) -> Any:
    """Reject committed downstream data containing credentials rather than silently mutating it."""
    if sanitize_checkpoint_value(value) != value:
        raise CheckpointIntegrityError(
            f"Committed context field '{field_name}' contains sensitive credential material "
            "and cannot be safely persisted for resume"
        )
    return value


def build_committed_context_snapshot(context: AgentContext) -> CommittedContextSnapshot:
    """Serialize strictly committed AgentContext state, rejecting secrets in committed data."""
    artifact_records = capture_artifact_records(context.workspace, context.artifacts)
    raw_task_results = {
        tid: res.model_dump(mode="json") for tid, res in context.task_results.items()
    }
    return CommittedContextSnapshot(
        run_id=context.run_id,
        project_id=context.project_id,
        workspace_path=str(context.workspace.resolve()),
        user_request=_assert_no_committed_secrets(context.user_request, "user_request"),
        requirements=_assert_no_committed_secrets(list(context.requirements), "requirements"),
        acceptance_criteria=_assert_no_committed_secrets(
            list(context.acceptance_criteria), "acceptance_criteria"
        ),
        architecture=_assert_no_committed_secrets(
            deepcopy(context.architecture), "architecture"
        ),
        shared_metadata=_assert_no_committed_secrets(
            deepcopy(context.shared_metadata), "shared_metadata"
        ),
        task_results=_assert_no_committed_secrets(raw_task_results, "task_results"),
        artifacts=dict(context.artifacts),
        artifact_records=artifact_records,
        verification_evidence=sanitize_checkpoint_value(deepcopy(context.verification_evidence)),
        error_history=sanitize_checkpoint_value(deepcopy(context.error_history)),
    )


def reconstruct_committed_context(ckpt: WorkflowCheckpoint) -> AgentContext:
    """Reconstruct AgentContext strictly from persisted committed state."""
    snap = ckpt.committed_context
    restored_results = {
        tid: AgentResult.model_validate(res_dict)
        for tid, res_dict in snap.task_results.items()
    }
    return AgentContext(
        run_id=snap.run_id,
        project_id=snap.project_id,
        workspace=Path(snap.workspace_path),
        user_request=snap.user_request,
        requirements=list(snap.requirements),
        acceptance_criteria=list(snap.acceptance_criteria),
        architecture=deepcopy(snap.architecture),
        artifacts=dict(snap.artifacts),
        task_results=restored_results,
        verification_evidence=deepcopy(snap.verification_evidence),
        error_history=deepcopy(snap.error_history),
        shared_metadata=deepcopy(snap.shared_metadata),
        dependency_handoffs={},
    )


def build_workflow_checkpoint(
    *,
    checkpoint_id: str,
    generation: int,
    boundary: CheckpointBoundary,
    snapshot: WorkflowDefinition,
    topological_order: tuple[str, ...],
    assignments: dict[str, WorkflowAssignment],
    states: list[WorkflowState],
    outcomes: dict[str, Any],
    execution_order: list[str],
    attempt_history_by_task: dict[str, list[dict[str, Any]]],
    context: AgentContext,
    budget: ExecutionBudget,
    auditor: WorkflowMessageAuditor,
    in_flight: InFlightOperation | None = None,
    created_at: str | None = None,
    wall_clock: Any = None,
) -> WorkflowCheckpoint:
    """Construct a complete, integrity-validated WorkflowCheckpoint."""
    now_iso = datetime.now(UTC).isoformat()
    completed: dict[str, dict[str, Any]] = {}
    failed_or_blocked: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    task_statuses: dict[str, TaskExecutionStatus] = {}

    for tid in topological_order:
        if tid in outcomes:
            outcome = outcomes[tid]
            dumped = sanitize_checkpoint_value(outcome.model_dump(mode="json"))
            task_statuses[tid] = outcome.status
            if outcome.status == TaskExecutionStatus.SUCCESS:
                completed[tid] = dumped
            else:
                failed_or_blocked[tid] = dumped
        else:
            pending.append(tid)
            if in_flight is not None and in_flight.task_id == tid:
                task_statuses[tid] = TaskExecutionStatus.RUNNING
            else:
                task_statuses[tid] = TaskExecutionStatus.PENDING

    return WorkflowCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        checkpoint_id=checkpoint_id,
        generation=generation,
        workflow_id=snapshot.workflow_id,
        run_id=snapshot.run_id,
        project_id=context.project_id,
        workspace_path=str(context.workspace.resolve()),
        workflow_fingerprint=compute_workflow_fingerprint(snapshot),
        created_at=created_at or now_iso,
        updated_at=now_iso,
        last_boundary=boundary,
        workflow_definition=snapshot.model_dump(mode="json"),
        topological_order=topological_order,
        assignments={
            tid: assign.model_dump(mode="json") for tid, assign in assignments.items()
        },
        workflow_state=states[-1],
        state_history=tuple(states),
        task_statuses=task_statuses,
        completed_outcomes=completed,
        failed_or_blocked_outcomes=failed_or_blocked,
        pending_task_ids=tuple(pending),
        execution_order=tuple(execution_order),
        attempt_history=sanitize_checkpoint_value(deepcopy(attempt_history_by_task)),
        in_flight_operation=in_flight,
        committed_context=build_committed_context_snapshot(context),
        resources=budget.export_resource_state(wall_clock=wall_clock),
        audit=auditor.export_snapshot(),
    )
