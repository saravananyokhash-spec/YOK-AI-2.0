"""Versioned, integrity-checked workflow checkpoint contracts (Phase 3.5 Milestone 1 & 3).

Provides strict Pydantic schemas for durable workflow checkpoints, deterministic
canonical JSON serialization, SHA-256 corruption detection, and cross-field
consistency validation.

Trust Model Notice:
- A plain SHA-256 digest detects accidental file truncation or corruption.
  It is NOT cryptographic proof of authenticity against an attacker who can
  modify both the checkpoint file and its digest.
- Checkpoints are treated as untrusted input during loading: checkpoint metadata
  never grants cloud authorization, tool permissions, trusted replay eligibility,
  verification evidence authorization, or increased execution budgets.
- Checkpoints may contain project requirements and private project metadata;
  they are stored locally and never uploaded to external services.
"""

import hashlib
import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.multi_agent.protocol import AgentResult, TaskExecutionStatus
from yok_ai.multi_agent.workflow import (
    WorkflowAssignment,
    WorkflowDefinition,
    WorkflowState,
    WorkflowValidationError,
)

CHECKPOINT_SCHEMA_VERSION = "1.0.0"
SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS: frozenset[str] = frozenset({CHECKPOINT_SCHEMA_VERSION})
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024  # 16 MiB bounded checkpoint size


class CheckpointError(WorkflowValidationError):
    """Base error for checkpoint schema, storage, integrity, or resume failures."""


class CheckpointIntegrityError(CheckpointError):
    """Raised when a checkpoint fails schema, digest, or cross-field consistency checks."""


class CheckpointStorageError(CheckpointError):
    """Raised when atomic checkpoint storage or path validation fails."""


class CheckpointConcurrencyError(CheckpointError):
    """Raised when a stale checkpoint generation attempts to overwrite a newer one."""


class CheckpointResumeError(CheckpointError):
    """Raised when a checkpoint cannot be safely resumed under current policy/state."""


class CheckpointBoundary(StrEnum):
    """Explicit durable boundaries in the workflow execution lifecycle."""

    VALIDATED = "VALIDATED"
    INTENT_ADMITTED = "INTENT_ADMITTED"
    TASK_COMMITTED = "TASK_COMMITTED"
    ATTEMPT_ROLLED_BACK = "ATTEMPT_ROLLED_BACK"
    TASK_FINALIZED = "TASK_FINALIZED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    TERMINAL = "TERMINAL"


def parse_strict_json(raw_text: str) -> Any:
    """Parse JSON while rejecting duplicate keys, NaN, and Infinity."""

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise CheckpointIntegrityError(f"Duplicate JSON key detected: '{key}'")
            obj[key] = value
        return obj

    def _reject_non_finite(constant: str) -> Any:
        raise CheckpointIntegrityError(f"Invalid non-finite JSON numeric constant: '{constant}'")

    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except CheckpointIntegrityError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise CheckpointIntegrityError(f"Malformed checkpoint JSON: {exc}") from exc


def canonical_json_bytes(data: Any) -> bytes:
    """Serialize JSON-compatible data deterministically for hashing and persistence."""
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_workflow_fingerprint(workflow: WorkflowDefinition | dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint of the validated workflow definition."""
    payload = (
        workflow.model_dump(mode="json")
        if isinstance(workflow, WorkflowDefinition)
        else WorkflowDefinition.model_validate(workflow).model_dump(mode="json")
    )
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute SHA-256 digest over canonical JSON of a checkpoint payload."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


class ArtifactRecord(BaseModel):
    """Persisted metadata and content digest for a workspace artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str
    exists_at_checkpoint: bool
    size_bytes: int | None = Field(default=None, ge=0)
    sha256_digest: str | None = None

    @field_validator("relative_path")
    @classmethod
    def validate_path_non_empty(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("relative_path cannot be empty")
        return v.strip()


class InFlightOperation(BaseModel):
    """Durable intent marker for an admitted operation that may be interrupted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    attempt: int = Field(ge=1, le=3)
    attempt_id: str
    agent_id: str
    operation_type: Literal["TASK_DISPATCH", "PROVIDER_REQUEST", "TOOL_CALL"] = "TASK_DISPATCH"
    started_at_epoch: float = Field(ge=0.0, allow_inf_nan=False)
    replay_safe_at_admission: bool = False
    mutating_tool_observed: bool = False
    provider_request_admitted: bool = False


class CommittedContextSnapshot(BaseModel):
    """Serialized snapshot of strictly committed AgentContext state (never provisional)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    project_id: str
    workspace_path: str
    user_request: str = ""
    requirements: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    architecture: dict[str, Any] = Field(default_factory=dict)
    shared_metadata: dict[str, Any] = Field(default_factory=dict)
    task_results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    artifact_records: dict[str, ArtifactRecord] = Field(default_factory=dict)
    verification_evidence: list[dict[str, Any]] = Field(default_factory=list)
    error_history: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("task_results")
    @classmethod
    def validate_task_results_are_success(
        cls, v: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        for tid, raw_res in v.items():
            parsed = AgentResult.model_validate(raw_res)
            if parsed.task_id != tid:
                raise ValueError(f"Committed task_result key '{tid}' != result.task_id")
            if parsed.status != TaskExecutionStatus.SUCCESS:
                raise ValueError(
                    f"Only SUCCESS task_results may be committed (got {parsed.status} for '{tid}')"
                )
        return v


class CheckpointResourceState(BaseModel):
    """Persisted resource consumption, token accounting, and cross-process deadline state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scheduled_tasks_count: int = Field(ge=0, strict=True)
    dispatch_attempts_count: int = Field(ge=0, strict=True)
    task_attempts: dict[str, int] = Field(default_factory=dict)
    execution_steps_count: int = Field(ge=0, strict=True)
    cloud_requests_count: int = Field(ge=0, strict=True)
    provider_attempts: int = Field(ge=0, strict=True)
    provider_retries: int = Field(ge=0, strict=True)
    provider_events: list[dict[str, Any]] = Field(default_factory=list)
    reported_prompt_tokens: int = Field(ge=0, strict=True)
    reported_completion_tokens: int = Field(ge=0, strict=True)
    reported_reasoning_tokens: int = Field(ge=0, strict=True)
    reported_total_tokens: int = Field(ge=0, strict=True)
    missing_usage_reports: int = Field(ge=0, strict=True)
    incomplete_usage_reports: int = Field(ge=0, strict=True)
    usage_reports: int = Field(ge=0, strict=True)
    output_charged: int = Field(ge=0, strict=True)
    reserved_unknown_output_tokens: int = Field(ge=0, strict=True)
    remaining_output_tokens: int = Field(ge=0, strict=True)
    max_request_output_tokens: int = Field(ge=1, strict=True)
    timeout_seconds: float = Field(gt=0.0, allow_inf_nan=False)
    elapsed_before_checkpoint_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    remaining_workflow_time_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    workflow_started_at_epoch: float = Field(ge=0.0, allow_inf_nan=False)
    checkpoint_saved_at_epoch: float = Field(ge=0.0, allow_inf_nan=False)
    active_task_id: str | None = None
    active_task_elapsed_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cancelled: bool = False
    cancellation_reason: str | None = None
    task_cancellations: dict[str, str] = Field(default_factory=dict)
    budget_exhausted: bool = False
    budget_exhaustion_reason: str | None = None

    @model_validator(mode="after")
    def validate_resource_invariants(self) -> "CheckpointResourceState":
        for tid, count in self.task_attempts.items():
            if not isinstance(count, int) or count < 0:
                raise ValueError(f"Negative attempt count for task '{tid}'")
        if self.provider_retries > self.provider_attempts:
            raise ValueError("provider_retries cannot exceed provider_attempts")
        if self.checkpoint_saved_at_epoch < self.workflow_started_at_epoch:
            raise ValueError("checkpoint_saved_at_epoch cannot precede workflow_started_at_epoch")
        if math.isnan(self.elapsed_before_checkpoint_seconds) or math.isnan(
            self.remaining_workflow_time_seconds
        ):
            raise ValueError("Non-finite deadline telemetry")
        return self


class CheckpointAuditSnapshot(BaseModel):
    """Sanitized, bounded audit continuity state for WorkflowMessageAuditor restoration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assigned_attempts: list[tuple[str, int]] = Field(default_factory=list)
    completed_attempts: list[tuple[str, int]] = Field(default_factory=list)
    reconciled_attempts: list[tuple[str, int]] = Field(default_factory=list)
    logical_outcomes: list[str] = Field(default_factory=list)
    authoritative_successes: list[str] = Field(default_factory=list)
    audit_log: list[dict[str, Any]] = Field(default_factory=list)


class WorkflowCheckpoint(BaseModel):
    """Strict, versioned durable checkpoint for a multi-agent workflow run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Identity
    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    checkpoint_id: str
    generation: int = Field(ge=1, strict=True)
    workflow_id: str
    run_id: str
    project_id: str
    workspace_path: str
    workflow_fingerprint: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    last_boundary: CheckpointBoundary

    # Workflow execution state
    workflow_definition: dict[str, Any]
    topological_order: tuple[str, ...]
    assignments: dict[str, dict[str, Any]]
    workflow_state: WorkflowState
    state_history: tuple[WorkflowState, ...]
    task_statuses: dict[str, TaskExecutionStatus]
    completed_outcomes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    failed_or_blocked_outcomes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    pending_task_ids: tuple[str, ...] = ()
    execution_order: tuple[str, ...] = ()
    attempt_history: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    in_flight_operation: InFlightOperation | None = None

    # Committed context
    committed_context: CommittedContextSnapshot

    # Resource and deadline state
    resources: CheckpointResourceState

    # Audit continuity
    audit: CheckpointAuditSnapshot = Field(default_factory=CheckpointAuditSnapshot)

    @field_validator("schema_version")
    @classmethod
    def validate_schema_version(cls, v: str) -> str:
        if v not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
            raise CheckpointIntegrityError(f"Unsupported checkpoint schema version: '{v}'")
        return v

    @field_validator("checkpoint_id", "workflow_id", "run_id", "project_id", "workspace_path")
    @classmethod
    def validate_non_empty_ids(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Checkpoint identity field cannot be empty")
        return v.strip()

    @model_validator(mode="after")
    def validate_cross_field_consistency(self) -> "WorkflowCheckpoint":
        # 1. Validate workflow definition and fingerprint
        try:
            wf = WorkflowDefinition.model_validate(self.workflow_definition)
        except Exception as exc:
            raise CheckpointIntegrityError(f"Invalid persisted workflow_definition: {exc}") from exc

        if wf.workflow_id != self.workflow_id or wf.run_id != self.run_id:
            raise CheckpointIntegrityError(
                "Workflow/run identity mismatch with workflow_definition"
            )

        expected_fp = compute_workflow_fingerprint(wf)
        if self.workflow_fingerprint != expected_fp:
            raise CheckpointIntegrityError(
                "Workflow fingerprint mismatch: definition does not match persisted fingerprint"
            )

        # 2. Validate task graph & assignments
        wf_task_ids = {t.task_id for t in wf.tasks}
        if set(self.topological_order) != wf_task_ids or len(self.topological_order) != len(
            wf_task_ids
        ):
            raise CheckpointIntegrityError("topological_order does not match workflow tasks")

        if set(self.assignments.keys()) != wf_task_ids:
            raise CheckpointIntegrityError("assignments do not match workflow tasks")
        for tid, raw_assign in self.assignments.items():
            assign = WorkflowAssignment.model_validate(raw_assign)
            if assign.task_id != tid:
                raise CheckpointIntegrityError(f"Assignment task_id mismatch for '{tid}'")

        # 3. Validate task partitioning (completed, failed/blocked, pending)
        completed_ids = set(self.completed_outcomes.keys())
        failed_ids = set(self.failed_or_blocked_outcomes.keys())
        pending_ids = set(self.pending_task_ids)

        if completed_ids & failed_ids:
            raise CheckpointIntegrityError("Task cannot be both completed and failed/blocked")
        if (completed_ids | failed_ids) & pending_ids:
            raise CheckpointIntegrityError("Task cannot be both finalized and pending")
        if (completed_ids | failed_ids | pending_ids) != wf_task_ids:
            raise CheckpointIntegrityError(
                "Task outcomes and pending_task_ids do not cover all workflow tasks"
            )
        if set(self.task_statuses.keys()) != wf_task_ids:
            raise CheckpointIntegrityError("task_statuses must cover every workflow task")

        for tid in completed_ids:
            if self.task_statuses[tid] != TaskExecutionStatus.SUCCESS:
                raise CheckpointIntegrityError(f"Completed task '{tid}' must have SUCCESS status")
        for tid in failed_ids:
            if self.task_statuses[tid] not in {
                TaskExecutionStatus.FAILED,
                TaskExecutionStatus.BLOCKED,
                TaskExecutionStatus.TIMEOUT,
                TaskExecutionStatus.CANCELLED,
            }:
                raise CheckpointIntegrityError(
                    f"Failed/blocked task '{tid}' has non-terminal status {self.task_statuses[tid]}"
                )

        # 4. Validate committed context consistency
        if self.committed_context.run_id != self.run_id:
            raise CheckpointIntegrityError("committed_context.run_id mismatch")
        if self.committed_context.project_id != self.project_id:
            raise CheckpointIntegrityError("committed_context.project_id mismatch")
        if set(self.committed_context.task_results.keys()) - completed_ids:
            raise CheckpointIntegrityError(
                "committed_context contains task_results for uncompleted tasks"
            )

        # 5. Validate workflow state history consistency
        if not self.state_history or self.state_history[-1] != self.workflow_state:
            raise CheckpointIntegrityError("state_history[-1] must equal workflow_state")
        if self.state_history[0] != WorkflowState.CREATED:
            raise CheckpointIntegrityError("state_history must start with CREATED")

        # 6. Validate in-flight operation if present
        if self.in_flight_operation is not None:
            if self.in_flight_operation.task_id not in wf_task_ids:
                raise CheckpointIntegrityError("in_flight_operation references unknown task")
            if self.in_flight_operation.task_id in (completed_ids | failed_ids):
                raise CheckpointIntegrityError(
                    "in_flight_operation cannot reference an already finalized task"
                )

        # 7. Validate resource limits match workflow limits
        if self.resources.scheduled_tasks_count > wf.limits.max_tasks:
            raise CheckpointIntegrityError("scheduled_tasks_count exceeds workflow max_tasks")
        if self.resources.dispatch_attempts_count > wf.limits.max_attempts:
            # Can equal max_attempts; exceeding suggests tampering/corruption
            raise CheckpointIntegrityError("dispatch_attempts_count exceeds workflow max_attempts")

        return self


class CheckpointEnvelope(BaseModel):
    """Integrity-wrapped checkpoint container persisted on disk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    digest_algorithm: Literal["sha256"] = "sha256"
    payload_sha256: str
    checkpoint: WorkflowCheckpoint

    @field_validator("schema_version")
    @classmethod
    def validate_envelope_version(cls, v: str) -> str:
        if v not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
            raise CheckpointIntegrityError(f"Unsupported envelope schema version: '{v}'")
        return v

    @model_validator(mode="after")
    def validate_digest_and_version(self) -> "CheckpointEnvelope":
        if self.schema_version != self.checkpoint.schema_version:
            raise CheckpointIntegrityError("Envelope and checkpoint schema_version mismatch")
        computed = compute_payload_sha256(self.checkpoint.model_dump(mode="json"))
        if self.payload_sha256 != computed:
            raise CheckpointIntegrityError(
                "Checkpoint SHA-256 digest mismatch: file may be corrupted or modified"
            )
        return self

    @classmethod
    def wrap(cls, checkpoint: WorkflowCheckpoint) -> "CheckpointEnvelope":
        """Wrap a validated WorkflowCheckpoint in an integrity-checked envelope."""
        payload = checkpoint.model_dump(mode="json")
        digest = compute_payload_sha256(payload)
        return cls(
            schema_version=checkpoint.schema_version,
            digest_algorithm="sha256",
            payload_sha256=digest,
            checkpoint=checkpoint,
        )


def sanitize_checkpoint_value(value: Any) -> Any:
    """Recursively sanitize strings in nested JSON structures to prevent secret leakage."""
    if isinstance(value, str):
        return sanitize_secret(value)
    if isinstance(value, dict):
        return {str(k): sanitize_checkpoint_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_checkpoint_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_checkpoint_value(item) for item in value]
    return value
