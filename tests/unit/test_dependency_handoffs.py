"""Unit tests for typed, immutable dependency handoffs (Phase 3.3 Milestone 1)."""

import pytest
from pydantic import ValidationError

from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.handoff import DependencyHandoff, build_dependency_handoffs
from yok_ai.multi_agent.protocol import AgentResult, TaskExecutionStatus
from yok_ai.multi_agent.workflow import WorkflowTask, WorkflowValidationError


def _make_success_result(
    task_id: str,
    agent_id: str,
    structured_output: dict | None = None,
    artifacts: list[str] | None = None,
) -> AgentResult:
    return AgentResult(
        task_id=task_id,
        agent_id=agent_id,
        status=TaskExecutionStatus.SUCCESS,
        structured_output=structured_output or {},
        artifacts=artifacts or [],
    )


def test_handoff_schema_validation() -> None:
    """Verify DependencyHandoff validates required identifiers and enforces immutability."""
    handoff = DependencyHandoff(
        workflow_run_id="run_123",
        task_id="task_a",
        agent_id="agent_a",
        structured_output={"key": "value", "nested": {"count": 1}},
        artifacts={"spec": "docs/spec.md"},
    )
    assert handoff.workflow_run_id == "run_123"
    assert handoff.task_id == "task_a"
    assert handoff.agent_id == "agent_a"
    assert handoff.structured_output["key"] == "value"
    assert handoff.artifacts["spec"] == "docs/spec.md"

    # Frozen model: modifying fields raises ValidationError
    with pytest.raises(ValidationError):
        handoff.task_id = "task_b"  # type: ignore[misc]

    # Non-empty identifier validations
    with pytest.raises(ValidationError):
        DependencyHandoff(workflow_run_id="", task_id="t", agent_id="a")
    with pytest.raises(ValidationError):
        DependencyHandoff(workflow_run_id="r", task_id="  ", agent_id="a")
    with pytest.raises(ValidationError):
        DependencyHandoff(workflow_run_id="r", task_id="t", agent_id="")


def test_handoff_no_dependencies() -> None:
    """A task with no dependencies returns an empty handoff dictionary."""
    task = WorkflowTask(task_id="task_root", objective="Root task", assigned_role="developer")
    context = AgentContext(run_id="run_test")
    handoffs = build_dependency_handoffs(task, context)
    assert handoffs == {}


def test_handoff_linear_pipeline() -> None:
    """Linear pipeline (A -> B): B receives immutable handoff from A."""
    context = AgentContext(run_id="run_linear")
    res_a = _make_success_result(
        task_id="task_a",
        agent_id="agent_producer",
        structured_output={"module": "auth", "classes": ["AuthManager", "TokenStore"]},
        artifacts=["auth.py"],
    )
    context.record_task_result(res_a)

    task_b = WorkflowTask(
        task_id="task_b",
        objective="Consume auth",
        assigned_role="developer",
        dependencies=["task_a"],
    )
    handoffs = build_dependency_handoffs(task_b, context)

    assert "task_a" in handoffs
    assert len(handoffs) == 1
    h_a = handoffs["task_a"]
    assert h_a.workflow_run_id == "run_linear"
    assert h_a.task_id == "task_a"
    assert h_a.agent_id == "agent_producer"
    assert h_a.structured_output["module"] == "auth"
    assert h_a.artifacts["auth.py"] == "auth.py"


def test_handoff_multiple_dependencies_preserves_order() -> None:
    """Task C depending on A and B receives handoffs in declared order."""
    context = AgentContext(run_id="run_multi")
    res_a = _make_success_result("task_a", "agent_a", {"step": 1})
    res_b = _make_success_result("task_b", "agent_b", {"step": 2})
    context.record_task_result(res_a)
    context.record_task_result(res_b)

    task_c = WorkflowTask(
        task_id="task_c",
        objective="Combine A and B",
        assigned_role="developer",
        dependencies=["task_b", "task_a"],
    )
    handoffs = build_dependency_handoffs(task_c, context)

    assert list(handoffs.keys()) == ["task_b", "task_a"]
    assert handoffs["task_b"].structured_output == {"step": 2}
    assert handoffs["task_a"].structured_output == {"step": 1}


def test_handoff_direct_dependencies_only_isolation() -> None:
    """Transitive dependencies are excluded: C depending on B (which depends on A) gets only B."""
    context = AgentContext(run_id="run_iso")
    res_a = _make_success_result("task_a", "agent_a", {"data": "secret_a"})
    res_b = _make_success_result("task_b", "agent_b", {"data": "filtered_b"})
    context.record_task_result(res_a)
    context.record_task_result(res_b)

    task_c = WorkflowTask(
        task_id="task_c",
        objective="Only consume B",
        assigned_role="developer",
        dependencies=["task_b"],
    )
    handoffs = build_dependency_handoffs(task_c, context)

    assert "task_b" in handoffs
    assert "task_a" not in handoffs
    assert len(handoffs) == 1


def test_handoff_missing_dependency_result_raises_error() -> None:
    """Missing dependency result in context raises WorkflowValidationError."""
    context = AgentContext(run_id="run_missing")
    task_b = WorkflowTask(
        task_id="task_b",
        objective="Consume A",
        assigned_role="developer",
        dependencies=["task_a"],
    )
    with pytest.raises(WorkflowValidationError, match="no committed result in context"):
        build_dependency_handoffs(task_b, context)


def test_handoff_unsuccessful_dependency_raises_error() -> None:
    """Dependency with non-SUCCESS status raises WorkflowValidationError."""
    context = AgentContext(run_id="run_failed")
    res_a = AgentResult(
        task_id="task_a",
        agent_id="agent_a",
        status=TaskExecutionStatus.FAILED,
        error="Execution failed",
    )
    context.record_task_result(res_a)

    task_b = WorkflowTask(
        task_id="task_b",
        objective="Consume A",
        assigned_role="developer",
        dependencies=["task_a"],
    )
    with pytest.raises(WorkflowValidationError, match="did not succeed"):
        build_dependency_handoffs(task_b, context)


def test_handoff_nested_mutation_does_not_affect_committed_result() -> None:
    """Mutating handoff dicts does not affect the upstream committed result in context."""
    context = AgentContext(run_id="run_immutability")
    original_output = {"data": [1, 2, 3], "nested": {"val": "original"}}
    res_a = _make_success_result(
        task_id="task_a",
        agent_id="agent_a",
        structured_output=original_output,
    )
    context.record_task_result(res_a)

    task_b = WorkflowTask(
        task_id="task_b",
        objective="Consume A",
        assigned_role="developer",
        dependencies=["task_a"],
    )
    handoffs = build_dependency_handoffs(task_b, context)

    # Mutate the dictionary retrieved from handoff
    handoffs["task_a"].structured_output["data"].append(4)
    handoffs["task_a"].structured_output["nested"]["val"] = "mutated"
    handoffs["task_a"].structured_output["new_key"] = "injected"

    # Verify context.task_results[task_a] remains pristine
    committed_a = context.task_results["task_a"]
    assert committed_a.structured_output["data"] == [1, 2, 3]
    assert committed_a.structured_output["nested"]["val"] == "original"
    assert "new_key" not in committed_a.structured_output


def test_context_dependency_handoff_accessors() -> None:
    """AgentContext getters return safe copies and raise KeyError on missing keys."""
    context = AgentContext(run_id="run_ctx")
    handoff = DependencyHandoff(
        workflow_run_id="run_ctx",
        task_id="task_a",
        agent_id="agent_a",
        structured_output={"key": "val"},
    )
    context.dependency_handoffs["task_a"] = handoff

    retrieved = context.get_dependency_handoff("task_a")
    assert retrieved.task_id == "task_a"
    assert retrieved.structured_output == {"key": "val"}

    # Mutating returned copy does not affect context.dependency_handoffs
    retrieved.structured_output["key"] = "changed"
    assert context.dependency_handoffs["task_a"].structured_output["key"] == "val"

    # Missing task_id raises KeyError
    with pytest.raises(KeyError, match="No dependency handoff found for task 'task_unknown'"):
        context.get_dependency_handoff("task_unknown")

    # get_dependency_handoffs returns full copy
    all_handoffs = context.get_dependency_handoffs()
    assert "task_a" in all_handoffs
    all_handoffs["task_a"].structured_output["key"] = "changed_again"
    assert context.dependency_handoffs["task_a"].structured_output["key"] == "val"


def test_context_serialization_roundtrip_with_handoffs() -> None:
    """AgentContext with dependency_handoffs serializes and deserializes cleanly."""
    context = AgentContext(run_id="run_serial")
    handoff = DependencyHandoff(
        workflow_run_id="run_serial",
        task_id="task_a",
        agent_id="agent_a",
        structured_output={"score": 98.5},
        artifacts={"report": "reports/summary.json"},
    )
    context.dependency_handoffs["task_a"] = handoff

    serialized = context.to_dict()
    assert "dependency_handoffs" in serialized
    assert "task_a" in serialized["dependency_handoffs"]

    restored = AgentContext.from_dict(serialized)
    assert "task_a" in restored.dependency_handoffs
    assert restored.dependency_handoffs["task_a"].structured_output == {"score": 98.5}
    assert restored.dependency_handoffs["task_a"].artifacts == {"report": "reports/summary.json"}

    json_str = context.to_json()
    from_json_ctx = AgentContext.from_json(json_str)
    assert from_json_ctx.dependency_handoffs["task_a"].task_id == "task_a"
