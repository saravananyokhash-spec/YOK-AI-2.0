"""Protocol schemas for multi-agent task and execution results."""

import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from yok_ai.llm.schemas import TokenUsage


class AgentRole(StrEnum):
    """Supported agent roles within the Agentic Software Factory."""

    REQUIREMENTS = "requirements"
    ARCHITECT = "architect"
    DEVELOPER = "developer"
    QA = "qa"
    DEBUGGER = "debugger"
    DOCUMENTATION = "documentation"
    DIAGNOSTIC = "diagnostic"


class TaskExecutionStatus(StrEnum):
    """Task states and outcomes; existing terminal values retain their meaning."""

    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    BLOCKED = "BLOCKED"


class AgentTask(BaseModel):
    """Specification of a discrete task assigned to an agent."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default_factory=lambda: f"task_{uuid.uuid4().hex[:8]}")
    parent_task_id: str | None = None
    assigned_role: str
    objective: str
    input_data: dict[str, Any] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    timeout_seconds: float | None = None
    attempt_number: int = 1

    @field_validator("assigned_role")
    @classmethod
    def validate_assigned_role(cls, v: str) -> str:
        """Validate assigned role is a non-empty string."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("assigned_role cannot be empty.")
        return v.strip().lower()

    @field_validator("objective")
    @classmethod
    def validate_objective(cls, v: str) -> str:
        """Validate task objective is non-empty."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("objective cannot be empty.")
        return v.strip()


class AgentResult(BaseModel):
    """Validated result returned by an agent upon completing or failing a task.

    Distinguishes successful agent execution from verified software correctness.
    An agent returning SUCCESS must never automatically mark the entire project VERIFIED.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str
    agent_id: str
    status: TaskExecutionStatus
    structured_output: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    error: str | None = None
    execution_duration: float = 0.0
    provider: str | None = None
    model: str | None = None
    token_usage: TokenUsage | None = None
    evidence_references: list[str] = Field(default_factory=list)

    @field_validator("task_id", "agent_id")
    @classmethod
    def validate_identifiers(cls, v: str, info: Any) -> str:
        """Validate identifier strings are non-empty."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{info.field_name} cannot be empty.")
        return v.strip()

    @property
    def is_success(self) -> bool:
        """Return True if the task execution completed successfully."""
        return self.status == TaskExecutionStatus.SUCCESS
