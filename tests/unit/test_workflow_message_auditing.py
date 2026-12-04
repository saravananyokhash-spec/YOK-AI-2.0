"""Unit tests for workflow message auditing and ownership rules (Phase 3.3 Milestone 4)."""

import pytest

from yok_ai.multi_agent.audit import WorkflowMessageAuditor
from yok_ai.multi_agent.bus import AgentMessage, AgentMessageType, MessageBus
from yok_ai.multi_agent.protocol import TaskExecutionStatus
from yok_ai.multi_agent.workflow import WorkflowAssignment, WorkflowValidationError


def _make_auditor_with_assignment(
    task_id: str = "task_1",
    agent_id: str = "worker_agent",
    run_id: str = "run_audit",
) -> WorkflowMessageAuditor:
    assignment = WorkflowAssignment(
        task_id=task_id,
        agent_id=agent_id,
        role="developer",
    )
    return WorkflowMessageAuditor(
        run_id=run_id,
        assignments={task_id: assignment},
    )


def test_audit_task_assignment_sender_must_be_orchestrator() -> None:
    """Only 'orchestrator' may publish a TASK_ASSIGNMENT message."""
    auditor = _make_auditor_with_assignment()

    # Valid assignment from orchestrator
    valid_msg = AgentMessage(
        sender="orchestrator",
        recipient="worker_agent",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    auditor.audit_message(valid_msg)

    # Invalid sender: agent attempting to send TASK_ASSIGNMENT
    auditor2 = _make_auditor_with_assignment(task_id="task_2")
    invalid_msg = AgentMessage(
        sender="worker_agent",
        recipient="worker_agent",
        run_id="run_audit",
        correlation_id="task_2",
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    with pytest.raises(WorkflowValidationError, match="only 'orchestrator' may publish"):
        auditor2.audit_message(invalid_msg)


def test_audit_task_assignment_recipient_must_match_assigned_agent() -> None:
    """TASK_ASSIGNMENT recipient must be the designated assigned agent."""
    auditor = _make_auditor_with_assignment()

    mismatched_msg = AgentMessage(
        sender="orchestrator",
        recipient="wrong_agent",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    with pytest.raises(WorkflowValidationError, match="recipient 'wrong_agent' does not match"):
        auditor.audit_message(mismatched_msg)


def test_audit_task_result_recipient_must_be_orchestrator() -> None:
    """TASK_RESULT must be addressed directly to 'orchestrator'."""
    auditor = _make_auditor_with_assignment()

    # Valid TASK_RESULT to orchestrator
    valid_res = AgentMessage(
        sender="worker_agent",
        recipient="orchestrator",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.TASK_RESULT,
    )
    auditor.audit_message(valid_res)

    # Invalid: sending TASK_RESULT to another worker
    invalid_res = AgentMessage(
        sender="worker_agent",
        recipient="other_agent",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.TASK_RESULT,
    )
    with pytest.raises(WorkflowValidationError, match="must be sent to 'orchestrator'"):
        auditor.audit_message(invalid_res)


def test_audit_run_id_mismatch_rejected() -> None:
    """Messages with a run_id different from active workflow run are rejected."""
    auditor = _make_auditor_with_assignment(run_id="run_expected")

    msg = AgentMessage(
        sender="orchestrator",
        recipient="worker_agent",
        run_id="run_alien",
        correlation_id="task_1",
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    with pytest.raises(WorkflowValidationError, match="does not match workflow run_id"):
        auditor.audit_message(msg)


def test_audit_missing_correlation_id_rejected() -> None:
    """Task-scoped messages without correlation_id are rejected."""
    auditor = _make_auditor_with_assignment()

    msg = AgentMessage(
        sender="orchestrator",
        recipient="worker_agent",
        run_id="run_audit",
        correlation_id=None,
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    with pytest.raises(WorkflowValidationError, match="must include correlation_id"):
        auditor.audit_message(msg)


def test_audit_duplicate_task_assignment_rejected() -> None:
    """A task cannot be assigned twice within the same workflow run."""
    auditor = _make_auditor_with_assignment()

    msg = AgentMessage(
        sender="orchestrator",
        recipient="worker_agent",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    auditor.audit_message(msg)

    with pytest.raises(WorkflowValidationError, match="Duplicate TASK_ASSIGNMENT"):
        auditor.audit_message(msg)


def test_audit_duplicate_terminal_notifications_rejected() -> None:
    """An agent cannot publish multiple terminal notifications for the same task."""
    auditor = _make_auditor_with_assignment()

    comp_msg = AgentMessage(
        sender="worker_agent",
        recipient="orchestrator",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.COMPLETION_NOTIFICATION,
    )
    auditor.audit_message(comp_msg)

    # Attempt second completion
    with pytest.raises(WorkflowValidationError, match="Duplicate terminal notification"):
        auditor.audit_message(comp_msg)

    # Attempt subsequent error notification for same task
    err_msg = AgentMessage(
        sender="worker_agent",
        recipient="orchestrator",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.ERROR_REPORTING,
    )
    with pytest.raises(WorkflowValidationError, match="Duplicate terminal notification"):
        auditor.audit_message(err_msg)


def test_audit_premature_success_reconciliation() -> None:
    """Reconciling task outcome distinguishes provisional notification from final failure."""
    auditor = _make_auditor_with_assignment()

    # Agent prematurely signals completion
    comp_msg = AgentMessage(
        sender="worker_agent",
        recipient="orchestrator",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.COMPLETION_NOTIFICATION,
    )
    auditor.audit_message(comp_msg)

    # Orchestrator / context validation failed
    auditor.reconcile_task_outcome(
        task_id="task_1",
        authoritative_status=TaskExecutionStatus.FAILED,
        error="Context artifact validation failed",
    )

    log = auditor.get_audit_log()
    reconciled = [e for e in log if e["event_type"] == "OUTCOME_RECONCILED"]
    assert len(reconciled) == 1
    entry = reconciled[0]
    assert entry["task_id"] == "task_1"
    assert entry["authoritative_status"] == TaskExecutionStatus.FAILED.value
    assert entry["agent_claimed_success"] is True
    assert entry["superseded_premature_success"] is True
    assert "artifact validation failed" in entry["error"]


def test_audit_integration_with_message_bus() -> None:
    """Attaching auditor to MessageBus intercepts and rejects invalid publications."""
    bus = MessageBus()
    auditor = _make_auditor_with_assignment()
    bus.auditor = auditor

    delivered = []
    bus.subscribe("worker_agent", lambda m: delivered.append(m))

    # Valid message
    valid_msg = AgentMessage(
        sender="orchestrator",
        recipient="worker_agent",
        run_id="run_audit",
        correlation_id="task_1",
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    bus.publish(valid_msg)
    assert len(delivered) == 1
    assert bus.message_count == 1

    # Rejected message: wrong sender
    bad_msg = AgentMessage(
        sender="intruder",
        recipient="worker_agent",
        run_id="run_audit",
        correlation_id="task_2",
        message_type=AgentMessageType.TASK_ASSIGNMENT,
    )
    with pytest.raises(WorkflowValidationError, match="only 'orchestrator' may publish"):
        bus.publish(bad_msg)

    # Verify rejected message was not added to bus history or delivered to subscriber
    assert len(delivered) == 1
    assert bus.message_count == 1
