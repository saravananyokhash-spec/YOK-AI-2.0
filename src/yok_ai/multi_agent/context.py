"""Shared contextual memory and state container for multi-agent workflows."""

import json
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.multi_agent.handoff import DependencyHandoff
from yok_ai.multi_agent.protocol import AgentResult


class AgentContext(BaseModel):
    """Shared, typed execution context coordinating tasks across specialized agents.

    Provides controlled mutation methods ensuring agents do not overwrite
    unrelated fields or modify verification evidence without authorization.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:8]}")
    project_id: str = "default_project"
    workspace: Path = Field(default_factory=Path.cwd)
    user_request: str = ""
    requirements: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    architecture: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    task_results: dict[str, AgentResult] = Field(default_factory=dict)
    verification_evidence: list[dict[str, Any]] = Field(default_factory=list)
    error_history: list[dict[str, Any]] = Field(default_factory=list)
    shared_metadata: dict[str, Any] = Field(default_factory=dict)
    dependency_handoffs: dict[str, DependencyHandoff] = Field(default_factory=dict)

    def add_requirement(self, requirement: str) -> None:
        """Add a requirement item safely."""
        req_clean = requirement.strip()
        if req_clean and req_clean not in self.requirements:
            self.requirements.append(req_clean)

    def add_acceptance_criteria(self, criteria: str | list[str]) -> None:
        """Add acceptance criteria."""
        items = [criteria] if isinstance(criteria, str) else criteria
        for item in items:
            cleaned = item.strip()
            if cleaned and cleaned not in self.acceptance_criteria:
                self.acceptance_criteria.append(cleaned)

    def set_architecture(self, architecture_data: dict[str, Any]) -> None:
        """Update architecture specification with dictionary merging."""
        self.architecture.update(architecture_data)

    def record_task_result(self, result: AgentResult) -> None:
        """Record task execution result under its task identifier."""
        self.task_results[result.task_id] = result
        for art in result.artifacts:
            self.artifacts[art] = art

    def add_artifact(self, name: str, path: str | Path) -> None:
        """Register an output artifact reference."""
        self.artifacts[name.strip()] = str(path)

    def add_verification_evidence(
        self,
        evidence: dict[str, Any],
        authorized_by: str,
    ) -> None:
        """Record verification evidence with mandatory caller authorization audit."""
        auth_clean = authorized_by.strip()
        if not auth_clean:
            raise PermissionError("Adding verification evidence requires an authorizing role.")

        entry = dict(evidence)
        entry["authorized_by"] = auth_clean
        self.verification_evidence.append(entry)

    def record_error(self, error: dict[str, Any]) -> None:
        """Record diagnostic error record in context history."""
        self.error_history.append(error)

    def update_metadata(self, key: str, value: Any) -> None:
        """Store shared metadata value safely."""
        self.shared_metadata[key.strip()] = value

    def get_dependency_handoff(self, task_id: str) -> DependencyHandoff:
        """Retrieve the dependency handoff for a declared upstream task.

        Returns a deep copy to ensure immutability of context data.
        """
        clean_id = task_id.strip()
        if clean_id not in self.dependency_handoffs:
            raise KeyError(f"No dependency handoff found for task '{clean_id}'.")
        return self.dependency_handoffs[clean_id].model_copy(deep=True)

    def get_dependency_handoffs(self) -> dict[str, DependencyHandoff]:
        """Retrieve all dependency handoffs for the current task context."""
        return {k: v.model_copy(deep=True) for k, v in self.dependency_handoffs.items()}

    def to_dict(self) -> dict[str, Any]:
        """Serialize context to dictionary for persistence or checkpointing."""
        raw = self.model_dump()
        raw["workspace"] = str(self.workspace)
        # Convert task_results to serialized dictionaries
        raw["task_results"] = {
            tid: res.model_dump() for tid, res in self.task_results.items()
        }
        # Convert dependency_handoffs to serialized dictionaries
        raw["dependency_handoffs"] = {
            tid: h.model_dump() for tid, h in self.dependency_handoffs.items()
        }
        # Sanitize any credentials before serialization
        return json.loads(sanitize_secret(json.dumps(raw)))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentContext":
        """Reconstruct AgentContext from serialized dictionary."""
        d = dict(data)
        if "workspace" in d:
            d["workspace"] = Path(d["workspace"])
        if "task_results" in d:
            d["task_results"] = {
                tid: AgentResult.model_validate(res)
                for tid, res in d["task_results"].items()
            }
        if "dependency_handoffs" in d:
            d["dependency_handoffs"] = {
                tid: DependencyHandoff.model_validate(h)
                for tid, h in d["dependency_handoffs"].items()
            }
        return cls.model_validate(d)

    def to_json(self) -> str:
        """Serialize context to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "AgentContext":
        """Reconstruct context from JSON string."""
        return cls.from_dict(json.loads(json_str))


# Alias for explicit clarity
SharedAgentContext = AgentContext
