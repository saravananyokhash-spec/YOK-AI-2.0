"""Typed, immutable dependency handoffs for multi-agent workflows."""

from copy import deepcopy
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from yok_ai.multi_agent.protocol import TaskExecutionStatus

if TYPE_CHECKING:
    from yok_ai.multi_agent.context import AgentContext
    from yok_ai.multi_agent.workflow import WorkflowTask


class DependencyHandoff(BaseModel):
    """Immutable representation of a completed dependency's outputs and artifacts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    workflow_run_id: str
    task_id: str
    agent_id: str
    structured_output: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)

    @field_validator("workflow_run_id", "task_id", "agent_id")
    @classmethod
    def validate_non_empty(cls, v: str, info: Any) -> str:
        """Validate critical identifier fields are non-empty strings."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{info.field_name} cannot be empty.")
        return v.strip()

    @field_validator("structured_output", "artifacts", mode="before")
    @classmethod
    def deepcopy_fields(cls, v: Any) -> Any:
        """Ensure nested mappings are deep-copied on assignment."""
        return deepcopy(v)


def build_dependency_handoffs(
    task: "WorkflowTask",
    context: "AgentContext",
) -> dict[str, DependencyHandoff]:
    """Construct validated, immutable dependency handoffs for a task.

    Only direct declared dependencies of the given task are included.
    All dependencies must have succeeded and have their outputs committed in context.
    Dependency order in the returned dictionary matches task.dependencies.

    Args:
        task: The task declaring dependencies.
        context: The execution context containing committed task results.

    Returns:
        Mapping of dependency task ID to DependencyHandoff.

    Raises:
        WorkflowValidationError: If a dependency is missing, not succeeded, or uncommitted.
    """
    from yok_ai.multi_agent.workflow import WorkflowValidationError

    handoffs: dict[str, DependencyHandoff] = {}
    for dep_id in task.dependencies:
        if dep_id not in context.task_results:
            raise WorkflowValidationError(
                f"Dependency '{dep_id}' for task '{task.task_id}' has no committed "
                "result in context."
            )
        dep_result = context.task_results[dep_id]
        if dep_result.status != TaskExecutionStatus.SUCCESS:
            raise WorkflowValidationError(
                f"Dependency '{dep_id}' for task '{task.task_id}' did not succeed "
                f"(status={dep_result.status.value})."
            )

        dep_artifacts: dict[str, str] = {}
        for art in dep_result.artifacts:
            dep_artifacts[art] = context.artifacts.get(art, art)

        handoffs[dep_id] = DependencyHandoff(
            workflow_run_id=context.run_id,
            task_id=dep_id,
            agent_id=dep_result.agent_id,
            structured_output=deepcopy(dep_result.structured_output),
            artifacts=deepcopy(dep_artifacts),
        )
    return handoffs
