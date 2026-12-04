"""Unit tests for transactional shared context and artifact security (Phase 3.3)."""

from pathlib import Path

import pytest

from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.protocol import AgentResult, TaskExecutionStatus
from yok_ai.multi_agent.transaction import ContextTransaction
from yok_ai.multi_agent.workflow import (
    WorkflowAssignment,
    WorkflowTask,
    WorkflowValidationError,
)


def _make_task_and_assignment(
    task_id: str = "task_tx",
    agent_id: str = "agent_worker",
    dependencies: list[str] | None = None,
    expected_artifacts: list[str] | None = None,
) -> tuple[WorkflowTask, WorkflowAssignment]:
    task = WorkflowTask(
        task_id=task_id,
        objective="Transactional task",
        assigned_role="developer",
        dependencies=dependencies or [],
        expected_artifacts=expected_artifacts or [],
    )
    assignment = WorkflowAssignment(
        task_id=task_id,
        agent_id=agent_id,
        role="developer",
    )
    return task, assignment


def test_transaction_success_atomic_commit(tmp_path: Path) -> None:
    """Successful execution commits all provisional domain fields and task result atomically."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()

    # Agent mutates provisional context
    provisional.add_requirement("Support UTF-8 encoding")
    provisional.add_acceptance_criteria("All strings parsed as UTF-8")
    provisional.set_architecture({"encoding": "utf-8", "buffers": 4096})
    provisional.update_metadata("confidence_score", 0.99)
    provisional.add_artifact("codec_file", "codec.py")

    # Committed context must remain completely unmutated before commit
    assert committed.requirements == []
    assert committed.acceptance_criteria == []
    assert committed.architecture == {}
    assert committed.shared_metadata == {}
    assert committed.artifacts == {}
    assert "task_tx" not in committed.task_results

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
        structured_output={"implemented": True},
        artifacts=["codec.py"],
    )

    validated = tx.validate(result)
    tx.commit(validated)

    # After commit, committed context reflects all changes atomically
    assert committed.requirements == ["Support UTF-8 encoding"]
    assert committed.acceptance_criteria == ["All strings parsed as UTF-8"]
    assert committed.architecture == {"encoding": "utf-8", "buffers": 4096}
    assert committed.shared_metadata == {"confidence_score": 0.99}
    assert committed.artifacts["codec_file"] == "codec.py"
    assert "task_tx" in committed.task_results
    assert committed.task_results["task_tx"].is_success


def test_transaction_rollback_on_agent_failure(tmp_path: Path) -> None:
    """Agent failure rolls back all provisional mutations while preserving failure telemetry."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()

    # Agent scribbles provisional changes
    provisional.add_requirement("Leaked requirement")
    provisional.update_metadata("leaked_key", "bad_value")
    provisional.add_artifact("leaked_artifact", "leak.txt")

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.FAILED,
        error="Agent execution crashed",
    )

    validated = tx.validate(result)
    assert not validated.is_success
    tx.rollback(error=validated.error)

    # Committed state has 0 provisional mutations
    assert committed.requirements == []
    assert committed.shared_metadata == {}
    assert committed.artifacts == {}
    assert "task_tx" not in committed.task_results

    # Failure telemetry is preserved in error_history
    assert len(committed.error_history) == 1
    err = committed.error_history[0]
    assert err["task_id"] == "task_tx"
    assert err["agent_id"] == "agent_worker"
    assert "crashed" in err["error"]


def test_transaction_rollback_on_cancellation(tmp_path: Path) -> None:
    """Cancellation discards provisional state and records cancellation telemetry."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()
    provisional.add_requirement("Should be rolled back")

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.CANCELLED,
        error="Task execution cancelled",
    )
    validated = tx.validate(result)
    tx.rollback(error=validated.error)

    assert committed.requirements == []
    assert len(committed.error_history) == 1
    assert "cancelled" in committed.error_history[0]["error"].lower()


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("run_id", "forged_run_id"),
        ("project_id", "hacked_project"),
        ("workspace", Path("C:/escaped")),
        ("user_request", "tampered user prompt"),
    ],
)
def test_transaction_rejects_identity_tampering(
    tmp_path: Path,
    field: str,
    bad_value: object,
) -> None:
    """Tampering with immutable orchestrator fields raises WorkflowValidationError."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_valid", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()

    setattr(provisional, field, bad_value)

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
    )
    with pytest.raises(
        WorkflowValidationError,
        match="identity changed|workspace changed|user request changed",
    ):
        tx.validate(result)


def test_transaction_unauthorized_verification_evidence_rejected(tmp_path: Path) -> None:
    """Verification evidence added without valid authorization is rejected during validation."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()

    # Tampering with verification_evidence by direct append without authorized_by
    provisional.verification_evidence.append({"test_pass": True})

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
    )
    with pytest.raises(WorkflowValidationError, match="Unauthorized verification evidence"):
        tx.validate(result)


def test_transaction_authorized_verification_evidence_committed(tmp_path: Path) -> None:
    """Legitimately authorized verification evidence is committed."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(
        committed, task, assignment, verification_authorizers=frozenset({"qa_verifier"})
    )
    provisional = tx.begin()

    provisional.add_verification_evidence(
        {"passed_cases": 12, "coverage": 95.0},
        authorized_by="qa_verifier",
    )

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
    )
    validated = tx.validate(result)
    tx.commit(validated)

    assert len(committed.verification_evidence) == 1
    assert committed.verification_evidence[0]["authorized_by"] == "qa_verifier"
    assert committed.verification_evidence[0]["passed_cases"] == 12


def test_artifact_security_path_traversal_rejected(tmp_path: Path) -> None:
    """Path traversal outside the workspace is caught and rejected."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()

    # Agent registers a path traversal artifact in context
    provisional.add_artifact("malicious", "../../shadow_passwords.txt")

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
    )
    with pytest.raises(WorkflowValidationError, match="security violation"):
        tx.validate(result)


def test_artifact_security_windows_reserved_names_rejected(tmp_path: Path) -> None:
    """Windows reserved DOS device names (CON, NUL, AUX) are rejected."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()
    provisional.add_artifact("dos_con", "con.txt")

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
    )
    with pytest.raises(WorkflowValidationError, match="security violation|reserved Windows"):
        tx.validate(result)


def test_artifact_security_ads_colon_rejected(tmp_path: Path) -> None:
    """NTFS Alternate Data Stream specifier ':' is rejected."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()
    provisional.add_artifact("ads_exploit", "myfile.txt:hidden_stream")

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
    )
    with pytest.raises(WorkflowValidationError, match="security violation|Alternate Data Stream"):
        tx.validate(result)


def test_artifact_security_result_artifacts_checked(tmp_path: Path) -> None:
    """Artifacts listed in AgentResult.artifacts are also validated against security sandbox."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    tx.begin()

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
        artifacts=["../escaped_from_result.py"],
    )
    with pytest.raises(WorkflowValidationError, match="Result artifact '.*' security violation"):
        tx.validate(result)


def test_artifact_security_safe_paths_accepted(tmp_path: Path) -> None:
    """Valid paths strictly inside workspace boundary are accepted and committed."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    provisional = tx.begin()

    provisional.add_artifact("module", "src/auth/service.py")
    provisional.add_artifact("doc", "docs/architecture.md")

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
        artifacts=["src/auth/service.py", "docs/architecture.md"],
    )
    validated = tx.validate(result)
    tx.commit(validated)

    assert "module" in committed.artifacts
    assert "doc" in committed.artifacts


def test_transaction_double_commit_or_rollback_guards(tmp_path: Path) -> None:
    """Guards prevent committing twice or committing after rollback."""
    task, assignment = _make_task_and_assignment()
    committed = AgentContext(run_id="run_tx", workspace=tmp_path)

    tx = ContextTransaction(committed, task, assignment)
    tx.begin()

    result = AgentResult(
        task_id="task_tx",
        agent_id="agent_worker",
        status=TaskExecutionStatus.SUCCESS,
    )
    validated = tx.validate(result)
    tx.commit(validated)

    # Second commit must raise RuntimeError
    with pytest.raises(RuntimeError, match="already been committed"):
        tx.commit(validated)

    # Rollback after commit must raise RuntimeError
    with pytest.raises(RuntimeError, match="Cannot rollback an already committed"):
        tx.rollback()
