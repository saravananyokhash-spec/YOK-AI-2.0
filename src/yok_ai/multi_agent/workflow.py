"""Pure workflow contracts and registry-aware DAG validation; no execution or I/O."""

import heapq
import json
import uuid
from enum import StrEnum
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yok_ai.multi_agent.lifecycle import AgentLifecycleState
from yok_ai.multi_agent.protocol import AgentTask
from yok_ai.multi_agent.registry import AgentRegistry


class WorkflowValidationError(ValueError):
    """A workflow graph, constraint, or agent assignment is invalid."""


class WorkflowState(StrEnum):
    """Future workflow execution states, distinct from software verification."""

    CREATED = "CREATED"
    VALIDATED = "VALIDATED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class WorkflowLimits(BaseModel):
    """Validated declarations for a future executor; this module consumes no budgets."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    max_tasks: int = Field(default=32, ge=1, le=1000, strict=True)
    max_attempts: int = Field(default=64, ge=1, le=10000, strict=True)
    max_steps: int = Field(default=256, ge=1, le=100000, strict=True)
    timeout_seconds: float = Field(
        default=300.0,
        gt=0,
        le=86400,
        allow_inf_nan=False,
        strict=True,
    )
    # Aggregate workflow completion-token capacity; unknown usage retains reservations.
    max_output_tokens: int = Field(default=4096, ge=1, le=100000, strict=True)
    max_request_output_tokens: int = Field(default=1024, ge=1, le=100000, strict=True)


class WorkflowTask(AgentTask):
    """Reuse AgentTask inputs/objectives/dependencies with declarative assignment constraints."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    # Explicit IDs can be used without a role selector. AgentTask itself stays unchanged.
    assigned_role: str = ""
    assigned_agent_id: str | None = None
    required_capabilities: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    expected_output_schema: dict[str, Any] = Field(default_factory=dict)
    expected_artifacts: list[str] = Field(default_factory=list)
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        strict=True,
    )
    attempt_number: int = Field(default=1, ge=1, le=1, strict=True)
    max_attempts: int = Field(default=1, ge=1, le=3, strict=True)
    retry_safe: bool = Field(default=False, strict=True)

    @field_validator("task_id")
    @classmethod
    def validate_task_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("task_id cannot be empty")
        return value.strip()

    @field_validator("assigned_role")
    @classmethod
    def validate_assigned_role(cls, value: str) -> str:
        """Override AgentTask's mandatory role only for explicit workflow assignments."""
        return value.strip().lower()

    @field_validator("assigned_agent_id")
    @classmethod
    def validate_agent_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("assigned_agent_id cannot be empty")
        return value.strip().lower()

    @field_validator("dependencies", "required_tools", "expected_artifacts")
    @classmethod
    def validate_named_items(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value for value in cleaned):
            raise ValueError("Names and references cannot be empty")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Duplicate names or references")
        return cleaned

    @field_validator("required_capabilities")
    @classmethod
    def validate_capabilities(cls, values: list[str]) -> list[str]:
        return cls.validate_named_items([value.lower() for value in values])

    @model_validator(mode="after")
    def validate_constraints(self) -> "WorkflowTask":
        if not self.assigned_role and not self.assigned_agent_id:
            raise WorkflowValidationError("Task requires an assigned role or explicit agent ID")
        if self.max_attempts > 1 and not self.retry_safe:
            raise WorkflowValidationError("Retries require an explicit retry_safe declaration")
        # Only self-contained JSON schemas are supported. No external reference resolution.
        try:
            json.dumps(self.expected_output_schema, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise WorkflowValidationError("Expected output schema must be JSON data") from exc
        pending: list[Any] = [self.expected_output_schema]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                if {"$ref", "$dynamicRef", "$recursiveRef"} & value.keys():
                    raise WorkflowValidationError("Expected output schema must not use references")
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
        try:
            Draft202012Validator.check_schema(self.expected_output_schema)
        except SchemaError as exc:
            raise WorkflowValidationError(f"Invalid expected output schema: {exc.message}") from exc
        return self


def _ordered_task_ids(tasks: tuple[WorkflowTask, ...]) -> tuple[str, ...]:
    """Kahn's algorithm with a min-heap; smallest ready task ID wins at each step."""
    ids = [task.task_id for task in tasks]
    known = set(ids)
    if len(known) != len(ids):
        raise WorkflowValidationError("Duplicate task IDs")
    followers: dict[str, list[str]] = {tid: [] for tid in ids}
    indegree = {}
    for task in tasks:
        if task.task_id in task.dependencies:
            raise WorkflowValidationError(f"Self-dependency: {task.task_id}")
        missing = set(task.dependencies) - known
        if missing:
            raise WorkflowValidationError(
                f"Missing dependencies for {task.task_id}: {', '.join(sorted(missing))}"
            )
        indegree[task.task_id] = len(task.dependencies)
        for dependency in task.dependencies:
            followers[dependency].append(task.task_id)
    ready = [tid for tid, count in indegree.items() if count == 0]
    heapq.heapify(ready)
    ordered = []
    while ready:
        tid = heapq.heappop(ready)
        ordered.append(tid)
        for follower in followers[tid]:
            indegree[follower] -= 1
            if indegree[follower] == 0:
                heapq.heappush(ready, follower)
    if len(ordered) != len(tasks):
        unresolved = sorted(known - set(ordered))
        raise WorkflowValidationError(f"Cyclic dependencies; unresolved tasks: {unresolved}")
    return tuple(ordered)


class WorkflowDefinition(BaseModel):
    """A complete workflow specification, validated independently of runtime services."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow_id: str = Field(default_factory=lambda: f"workflow_{uuid.uuid4().hex}")
    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex}")
    tasks: tuple[WorkflowTask, ...] = Field(min_length=1)
    limits: WorkflowLimits = Field(default_factory=WorkflowLimits)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("workflow_id", "run_id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Workflow and run identifiers cannot be empty")
        return value.strip()

    @model_validator(mode="after")
    def validate_graph(self) -> "WorkflowDefinition":
        count = len(self.tasks)
        if count > self.limits.max_tasks:
            raise WorkflowValidationError("Workflow exceeds max_tasks")
        if count > min(self.limits.max_attempts, self.limits.max_steps):
            raise WorkflowValidationError("Workflow budgets cannot cover one attempt per task")
        _ordered_task_ids(self.tasks)
        return self

    def topological_order(self) -> tuple[str, ...]:
        """Return a static ordering, rechecking nested data that might have been mutated."""
        snapshot = WorkflowDefinition.model_validate(self.model_dump())
        return _ordered_task_ids(snapshot.tasks)


class WorkflowAssignment(BaseModel):
    """Resolved metadata only: no live agent or provider references."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str
    agent_id: str
    role: str


class WorkflowValidationResult(BaseModel):
    """An immutable validation snapshot, not permission to execute or a verification verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    workflow_id: str
    run_id: str
    state: Literal[WorkflowState.VALIDATED] = WorkflowState.VALIDATED
    topological_order: tuple[str, ...]
    assignments: tuple[WorkflowAssignment, ...]


def validate_workflow(
    workflow: WorkflowDefinition,
    registry: AgentRegistry,
) -> WorkflowValidationResult:
    """Validate the whole graph and resolve every assignment without execution side effects.

    Explicit IDs never fall back to another agent. Role selectors choose the
    lexicographically smallest compatible enabled ID. Consumers must validate
    again before any future execution because registry state may change.
    """
    snapshot = WorkflowDefinition.model_validate(workflow.model_dump())
    order = _ordered_task_ids(snapshot.tasks)
    tasks = {task.task_id: task for task in snapshot.tasks}
    assignments = [_resolve_task_assignment(tasks[tid], registry) for tid in order]
    return WorkflowValidationResult(
        workflow_id=snapshot.workflow_id,
        run_id=snapshot.run_id,
        topological_order=order,
        assignments=tuple(assignments),
    )


def _resolve_task_assignment(task: WorkflowTask, registry: AgentRegistry) -> WorkflowAssignment:
    """Resolve compatible metadata for both validation and dispatch-time rechecks."""
    if task.assigned_agent_id is not None:
        try:
            candidates = [registry.get(task.assigned_agent_id)]
        except KeyError as exc:
            raise WorkflowValidationError(
                f"Missing agent {task.assigned_agent_id} for task {task.task_id}"
            ) from exc
    else:
        candidates = sorted(registry.get_by_role(task.assigned_role), key=lambda a: a.agent_id)
    compatible = [
        agent
        for agent in candidates
        if (
            agent.enabled
            and (not task.assigned_role or agent.role == task.assigned_role)
            and set(task.required_capabilities)
            <= {c.strip().lower() for c in agent.capabilities}
            and set(task.required_tools) <= agent.allowed_tools
            and agent.state not in {AgentLifecycleState.RUNNING, AgentLifecycleState.WAITING}
        )
    ]
    if not compatible:
        raise WorkflowValidationError(
            f"No enabled compatible agent available for task {task.task_id}"
        )
    selected = compatible[0]
    return WorkflowAssignment(task_id=task.task_id, agent_id=selected.agent_id, role=selected.role)
