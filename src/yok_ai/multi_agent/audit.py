"""Auditing and ownership enforcement for multi-agent message bus communication."""

from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.multi_agent.bus import AgentMessage, AgentMessageType
from yok_ai.multi_agent.protocol import TaskExecutionStatus
from yok_ai.multi_agent.workflow import WorkflowAssignment, WorkflowValidationError


class WorkflowMessageAuditor:
    """Enforces sender/recipient ownership, correlation, and lifecycle auditing on messages.

    Guarantees:
    - TASK_ASSIGNMENT can only be sent by 'orchestrator' to the assigned agent.
    - TASK_RESULT, COMPLETION_NOTIFICATION, and ERROR_REPORTING can only be sent
      by the assigned agent to 'orchestrator'.
    - Correlation ID must match the assigned task ID.
    - Run ID must match the active workflow run.
    - Duplicate task assignments or terminal notifications are strictly rejected.
    - Premature agent success notifications are audited and reconciled against
      authoritative task outcomes.
    """

    def __init__(
        self,
        run_id: str,
        assignments: dict[str, WorkflowAssignment] | None = None,
        max_audit_log: int = 1000,
        strict_attempts: bool = False,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id cannot be empty.")
        self.run_id = run_id.strip()
        self.assignments: dict[str, WorkflowAssignment] = assignments or {}
        if type(max_audit_log) is not int or max_audit_log < 1:
            raise ValueError("max_audit_log must be positive")
        self.max_audit_log = max_audit_log
        self.strict_attempts = strict_attempts
        self._result_attempts: set[tuple[str, int]] = set()
        self._active_attempts: dict[str, int] = {}
        self._reconciled_attempts: set[tuple[str, int]] = set()
        self._logical_outcomes: set[str] = set()

        # Tracking state
        self._assigned_tasks: set[str] = set()
        self._completed_tasks: set[str] = set()
        self._assigned_attempts: set[tuple[str, int]] = set()
        self._completed_attempts: set[tuple[str, int]] = set()
        self._authoritative_successes: set[str] = set()
        self._provisional_completions: set[str] = set()
        self._provisional_attempt_completions: set[tuple[str, int]] = set()
        self._audit_log: list[dict[str, Any]] = []

    @property
    def audit_count(self) -> int:
        """Total number of audit events recorded."""
        return len(self._audit_log)

    def register_assignment(self, assignment: WorkflowAssignment) -> None:
        """Register a known task-to-agent assignment."""
        self.assignments[assignment.task_id] = assignment

    def audit_message(self, message: AgentMessage) -> None:
        """Validate an AgentMessage against ownership, correlation, and duplicate rules.

        Raises:
            WorkflowValidationError: If any ownership, routing, correlation, or duplicate
                policy is violated.
        """
        message.sanitize()

        # 1. Run ID match check
        if message.run_id != self.run_id:
            raise WorkflowValidationError(
                f"Message run_id '{message.run_id}' does not match workflow run_id '{self.run_id}'"
            )

        sender = message.sender.strip().lower()
        recipient = message.recipient.strip().lower()
        msg_type = message.message_type
        task_id = message.correlation_id.strip() if message.correlation_id else None

        # Determine attempt number
        attempt = 1
        if isinstance(message.payload, dict) and "attempt" in message.payload:
            val = message.payload["attempt"]
            if isinstance(val, int) and val >= 1:
                attempt = val
        elif task_id:
            assigned_for_task = [att for tid, att in self._assigned_attempts if tid == task_id]
            if assigned_for_task:
                attempt = max(assigned_for_task)

        if self.strict_attempts:
            if not task_id or task_id not in self.assignments:
                raise WorkflowValidationError("Unknown task correlation")
            active = self._active_attempts.get(task_id)
            supplied = message.payload.get("attempt", active)
            if type(supplied) is not int or supplied != active:
                raise WorkflowValidationError("Stale or invalid attempt identity")
            if (task_id, supplied) in self._reconciled_attempts:
                raise WorkflowValidationError("Attempt already reconciled")
            attempt = supplied
            if (msg_type == AgentMessageType.TASK_RESULT
                    and (task_id, attempt) in self._result_attempts):
                raise WorkflowValidationError("Duplicate task result notification")
            message.payload["attempt"] = attempt
            message.payload["attempt_id"] = f"{self.run_id}:{task_id}:{attempt}"

        # 2. Ownership and direction enforcement
        if msg_type == AgentMessageType.TASK_ASSIGNMENT:
            if sender != "orchestrator":
                raise WorkflowValidationError(
                    f"Unauthorized sender '{message.sender}': only 'orchestrator' may publish "
                    f"TASK_ASSIGNMENT."
                )
            if not task_id:
                raise WorkflowValidationError(
                    "TASK_ASSIGNMENT must include correlation_id (task_id)."
                )
            if task_id in self.assignments:
                expected_agent = self.assignments[task_id].agent_id.strip().lower()
                if recipient != expected_agent:
                    expected_id = self.assignments[task_id].agent_id
                    raise WorkflowValidationError(
                        f"TASK_ASSIGNMENT recipient '{message.recipient}' does not match "
                        f"assigned agent '{expected_id}' for task '{task_id}'."
                    )
            if task_id in self._authoritative_successes:
                raise WorkflowValidationError(
                    f"Duplicate TASK_ASSIGNMENT: task '{task_id}' has already completed "
                    "successfully."
                )
            # Duplicate assignment check for this attempt
            if (task_id, attempt) in self._assigned_attempts:
                raise WorkflowValidationError(
                    f"Duplicate TASK_ASSIGNMENT: task '{task_id}' has already been assigned."
                )
            self._assigned_tasks.add(task_id)
            self._assigned_attempts.add((task_id, attempt))

        elif msg_type in {
            AgentMessageType.TASK_RESULT,
            AgentMessageType.COMPLETION_NOTIFICATION,
            AgentMessageType.ERROR_REPORTING,
        }:
            if recipient != "orchestrator":
                raise WorkflowValidationError(
                    f"Unauthorized recipient '{message.recipient}': {msg_type.value} must be sent "
                    "to 'orchestrator'."
                )
            if sender == "orchestrator":
                raise WorkflowValidationError(
                    f"'orchestrator' cannot publish agent result message {msg_type.value}."
                )
            if not task_id:
                raise WorkflowValidationError(
                    f"{msg_type.value} must include correlation_id (task_id)."
                )
            if task_id in self.assignments:
                expected_agent = self.assignments[task_id].agent_id.strip().lower()
                if sender != expected_agent:
                    raise WorkflowValidationError(
                        f"Sender '{message.sender}' is not the assigned agent "
                        f"('{self.assignments[task_id].agent_id}') for task '{task_id}'."
                    )

            # Duplicate terminal notification check for this attempt
            if msg_type in {
                AgentMessageType.COMPLETION_NOTIFICATION,
                AgentMessageType.ERROR_REPORTING,
            }:
                if (task_id, attempt) in self._completed_attempts:
                    raise WorkflowValidationError(
                        f"Duplicate terminal notification for task '{task_id}': task has "
                        "already published a terminal completion or error notification."
                    )
                self._completed_tasks.add(task_id)
                self._completed_attempts.add((task_id, attempt))
                if msg_type == AgentMessageType.COMPLETION_NOTIFICATION:
                    self._provisional_completions.add(task_id)
                    self._provisional_attempt_completions.add((task_id, attempt))

        if self.strict_attempts and msg_type == AgentMessageType.TASK_RESULT:
            self._result_attempts.add((task_id, attempt))

        # 3. Record audited event in audit history
        self._record_audit_entry(
            event_type="MESSAGE_AUDITED",
            message_id=message.message_id,
            message_type=msg_type.value,
            sender=message.sender,
            recipient=message.recipient,
            task_id=task_id,
            details={
                "payload": sanitize_secret(str(message.payload)),
                "attempt": attempt,
            },
        )

    def reconcile_task_outcome(
        self,
        task_id: str,
        authoritative_status: TaskExecutionStatus,
        error: str | None = None,
        attempt: int = 1,
    ) -> None:
        """Reconcile agent-reported provisional notifications with authoritative task outcome.

        If an agent prematurely signaled COMPLETION_NOTIFICATION, but authoritative validation
        failed, records an audited reconciliation entry distinguishing the provisional
        claim from the final failure.
        """
        clean_task_id = task_id.strip()
        if (task_id, attempt) in self._reconciled_attempts:
            raise WorkflowValidationError("Attempt already reconciled")
        self._reconciled_attempts.add((task_id, attempt))
        premature_success = (
            (clean_task_id, attempt) in self._provisional_attempt_completions
        ) and authoritative_status != TaskExecutionStatus.SUCCESS
        if authoritative_status == TaskExecutionStatus.SUCCESS:
            self._authoritative_successes.add(clean_task_id)

        entry = {
            "event_type": "OUTCOME_RECONCILED",
            "task_id": clean_task_id,
            "attempt": attempt,
            "authoritative_status": authoritative_status.value,
            "agent_claimed_success": (
                (clean_task_id, attempt) in self._provisional_attempt_completions
            ),
            "superseded_premature_success": premature_success,
            "error": sanitize_secret(str(error)) if error else None,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._record_raw_entry(entry)

    def _record_audit_entry(
        self,
        event_type: str,
        message_id: str,
        message_type: str,
        sender: str,
        recipient: str,
        task_id: str | None,
        details: dict[str, Any],
    ) -> None:
        entry = {
            "event_type": event_type,
            "message_id": message_id,
            "message_type": message_type,
            "sender": sender,
            "recipient": recipient,
            "task_id": task_id,
            "timestamp": datetime.now(UTC).isoformat(),
            **details,
        }
        self._record_raw_entry(entry)

    def _record_raw_entry(self, entry: dict[str, Any]) -> None:
        if len(self._audit_log) >= self.max_audit_log:
            self._audit_log.pop(0)
        self._audit_log.append(
            {
                key: sanitize_secret(value)[:4000] if isinstance(value, str) else value
                for key, value in entry.items()
            }
        )

    def get_audit_log(self) -> list[dict[str, Any]]:
        """Return a deep copy of the recorded audit history."""
        return deepcopy(self._audit_log)

    def begin_attempt(self, task_id: str, attempt: int) -> None:
        if task_id in self._logical_outcomes:
            raise WorkflowValidationError("Logical task already finalized")
        self._active_attempts[task_id] = attempt

    def finalize_task(self, task_id: str, status: TaskExecutionStatus) -> None:
        if task_id in self._logical_outcomes:
            raise WorkflowValidationError("Duplicate authoritative logical outcome")
        self._logical_outcomes.add(task_id)
        self._active_attempts.pop(task_id, None)
        self._record_raw_entry(
            {
                "event_type": "TASK_FINALIZED",
                "task_id": task_id,
                "authoritative_status": status.value,
            }
        )

    def export_snapshot(self):
        """Export bounded, sanitized audit continuity state for checkpointing."""
        from yok_ai.multi_agent.checkpoint import CheckpointAuditSnapshot, sanitize_checkpoint_value

        return CheckpointAuditSnapshot(
            assigned_attempts=sorted(self._assigned_attempts),
            completed_attempts=sorted(self._completed_attempts),
            reconciled_attempts=sorted(self._reconciled_attempts),
            logical_outcomes=sorted(self._logical_outcomes),
            authoritative_successes=sorted(self._authoritative_successes),
            audit_log=sanitize_checkpoint_value(deepcopy(self._audit_log[-self.max_audit_log :])),
        )

    def restore_from_snapshot(self, snapshot) -> None:
        """Restore audit continuity without re-publishing historical messages."""
        self._assigned_attempts = {tuple(item) for item in snapshot.assigned_attempts}
        self._completed_attempts = {tuple(item) for item in snapshot.completed_attempts}
        self._reconciled_attempts = {tuple(item) for item in snapshot.reconciled_attempts}
        self._logical_outcomes = set(snapshot.logical_outcomes)
        self._authoritative_successes = set(snapshot.authoritative_successes)
        self._assigned_tasks = {tid for tid, _ in self._assigned_attempts}
        self._completed_tasks = {tid for tid, _ in self._completed_attempts}
        self._audit_log = []
        for entry in snapshot.audit_log[-self.max_audit_log :]:
            self._record_raw_entry(dict(entry))
