"""Transactional shared context manager for multi-agent workflows (Phase 3.3 Milestone 2 & 3).

Enforces BEGIN, EXECUTE, VALIDATE, COMMIT, and ROLLBACK semantics with an explicit field
ownership matrix, artifact path security, and failure telemetry preservation.
"""

import json
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime

from jsonschema import Draft202012Validator

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.failure import ContextTransactionError
from yok_ai.multi_agent.handoff import build_dependency_handoffs
from yok_ai.multi_agent.protocol import AgentResult
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status
from yok_ai.multi_agent.workflow import (
    WorkflowAssignment,
    WorkflowTask,
    WorkflowValidationError,
)
from yok_ai.tools.sandbox import WorkspaceSecurityError, validate_workspace_path


class ContextTransaction:
    """Manages transactional execution context boundaries for an assigned workflow task.

    Isolates provisional context mutations from the committed context, validates ownership
    boundaries and artifact references, commits validated outputs atomically, and rolls
    back provisional modifications on any task failure while preserving failure telemetry.
    """

    def __init__(
        self,
        committed_context: AgentContext,
        task: WorkflowTask,
        assignment: WorkflowAssignment,
        verification_authorizers: frozenset[str] = frozenset(),
    ) -> None:
        self.committed_context = committed_context
        self.task = WorkflowTask.model_validate(task.model_dump())
        self.assignment = assignment
        self.verification_authorizers = frozenset(verification_authorizers)
        self._baseline_evidence = deepcopy(committed_context.verification_evidence)
        self.provisional_context: AgentContext | None = None
        self._committed = False
        self._rolled_back = False

        # Baseline snapshot of immutable identity fields
        self._baseline_run_id = committed_context.run_id
        self._baseline_project_id = committed_context.project_id
        self._baseline_workspace = committed_context.workspace.resolve()
        self._baseline_user_request = committed_context.user_request
        self._baseline_task_results_count = len(committed_context.task_results)
        self._baseline_evidence_count = len(committed_context.verification_evidence)

    def begin(self) -> AgentContext:
        """Initiate the transaction, creating an isolated provisional execution context.

        Populates provisional dependency handoffs from committed results and prepares
        isolated mutable copies of context fields.
        """
        # Create provisional context with deep copies of mutable fields
        self.provisional_context = self.committed_context.model_copy(deep=True)

        # Inject validated, immutable dependency handoffs for declared dependencies
        handoffs = build_dependency_handoffs(self.task, self.committed_context)
        self.provisional_context.dependency_handoffs = handoffs

        return self.provisional_context

    def validate(self, raw_result: object) -> AgentResult:
        """Validate provisional context state, artifact security, and agent execution result.

        Raises:
            WorkflowValidationError: On identity tampering, unauthorized result injection,
                unauthorized verification evidence, schema mismatch, or missing artifacts.
            WorkspaceSecurityError: On artifact path traversal, ADS, or escaping workspace.
        """
        if self.provisional_context is None:
            raise WorkflowValidationError("Transaction has not been initiated with begin().")

        # 1. Validate immutable orchestrator-owned identity fields
        if self.provisional_context.run_id != self._baseline_run_id:
            raise ContextTransactionError("Context run identity changed during task execution")
        if self.provisional_context.project_id != self._baseline_project_id:
            raise ContextTransactionError("Context project identity changed during task execution")
        if self.provisional_context.workspace.resolve() != self._baseline_workspace:
            raise ContextTransactionError("Context workspace changed during task execution")
        if self.provisional_context.user_request != self._baseline_user_request:
            raise ContextTransactionError("Context user request changed during task execution")

        if (
            self.provisional_context.verification_evidence[: self._baseline_evidence_count]
            != self._baseline_evidence
        ):
            raise ContextTransactionError("Existing verification evidence is immutable")
        # 2. Validate verification evidence authorization
        new_evidence = self.provisional_context.verification_evidence[
            self._baseline_evidence_count :
        ]
        for entry in new_evidence:
            authorizer = entry.get("authorized_by")
            if not isinstance(authorizer, str) or authorizer not in self.verification_authorizers:
                raise ContextTransactionError(
                    "Unauthorized verification evidence: trusted authorizer grant is required"
                )

        # 4. Validate artifact references security (Milestone 3)
        ws = self.committed_context.workspace
        for art_name, art_path in self.provisional_context.artifacts.items():
            if (
                art_name not in self.committed_context.artifacts
                or self.committed_context.artifacts[art_name] != art_path
            ):
                try:
                    validate_workspace_path(ws, art_path)
                except WorkspaceSecurityError as exc:
                    raise WorkflowValidationError(
                        f"Artifact '{art_name}' security violation: {exc}"
                    ) from exc

        # 5. Validate the agent result itself
        if not isinstance(raw_result, AgentResult):
            raise WorkflowValidationError("Agent returned an invalid result type")
        result = AgentResult.model_validate(raw_result.model_dump(warnings="error"))
        if result.task_id != self.task.task_id or result.agent_id != self.assignment.agent_id:
            raise WorkflowValidationError("Result task or agent identity mismatch")
        if result.status not in {Status.SUCCESS, Status.FAILED, Status.CANCELLED, Status.TIMEOUT}:
            raise WorkflowValidationError("Agent returned a nonterminal execution result")

        # Validate result artifacts paths against workspace sandbox
        for art in result.artifacts:
            try:
                validate_workspace_path(ws, art)
            except WorkspaceSecurityError as exc:
                raise WorkflowValidationError(
                    f"Result artifact '{art}' security violation: {exc}"
                ) from exc

        if result.is_success:
            json.dumps(result.structured_output, allow_nan=False)
            if (
                self.task.expected_output_schema
                and "structured_output" not in raw_result.model_fields_set
            ):
                raise WorkflowValidationError("Missing required structured output")
            if self.task.expected_output_schema:
                Draft202012Validator(self.task.expected_output_schema).validate(
                    result.structured_output
                )
            if not set(self.task.expected_artifacts) <= set(result.artifacts):
                raise WorkflowValidationError("Missing declared output artifacts")
        elif not result.error:
            result.error = f"Agent returned {result.status.value}"

        return result

    def commit(self, result: AgentResult, before_publish: Callable[[], None] | None = None) -> None:
        """Stage all fallible work before one context-state replacement."""
        if self._committed:
            raise RuntimeError("Transaction has already been committed.")
        if self._rolled_back:
            raise RuntimeError("Cannot commit a rolled back transaction.")
        if self.provisional_context is None:
            raise RuntimeError("Transaction was not started.")
        if not result.is_success:
            raise ValueError("Cannot commit a non-successful agent result.")
        result = self.validate(result)
        try:
            staged = self.committed_context.model_copy(deep=True)
            for name in (
                "requirements",
                "acceptance_criteria",
                "architecture",
                "shared_metadata",
                "artifacts",
                "verification_evidence",
            ):
                setattr(staged, name, deepcopy(getattr(self.provisional_context, name)))
            staged.record_task_result(result.model_copy(deep=True))
            # Revalidate entire staged state before touching the committed object.
            staged = AgentContext.model_validate(staged.model_dump())
        except Exception as exc:
            raise ContextTransactionError(f"Context commit preparation failed: {exc}") from exc
        if before_publish is not None:
            before_publish()
        object.__setattr__(self.committed_context, "__dict__", staged.__dict__)
        self._committed = True

    def rollback(
        self,
        error: str | None = None,
        task_id: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        """Discard provisional context mutations and preserve failure telemetry."""
        if self._committed:
            raise RuntimeError("Cannot rollback an already committed transaction.")
        self.provisional_context = None
        self._rolled_back = True

        if error:
            error_record = {
                "task_id": task_id or self.task.task_id,
                "agent_id": agent_id or self.assignment.agent_id,
                "error": sanitize_secret(str(error)),
                "timestamp": datetime.now(UTC).isoformat(),
            }
            self.committed_context.record_error(error_record)
            self.committed_context.error_history = self.committed_context.error_history[-1000:]
