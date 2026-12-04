"""Workflow contract and DAG tests: validation must never call agents or infrastructure."""

import itertools
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from yok_ai.multi_agent import (
    AgentContext,
    AgentLifecycleState,
    AgentRegistry,
    AgentResult,
    AgentTask,
    BaseAgent,
    MessageBus,
    TaskExecutionStatus,
    WorkflowDefinition,
    WorkflowLimits,
    WorkflowState,
    WorkflowTask,
    WorkflowValidationError,
    WorkflowValidationResult,
    validate_workflow,
)


class MetadataOnlyAgent(BaseAgent):
    """Validation has no reason to invoke this execution contract."""

    def __init__(self, agent_id="worker", role="diagnostic", **kwargs):
        super().__init__(agent_id=agent_id, name=agent_id, role=role, **kwargs)
        self.execute = MagicMock(side_effect=AssertionError("Agent execution is forbidden"))

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        raise AssertionError("Agent execution is forbidden")


def task(task_id, dependencies=(), **kwargs):
    return WorkflowTask(
        task_id=task_id,
        assigned_role="diagnostic",
        objective="Validate data",
        dependencies=list(dependencies),
        **kwargs,
    )


def registry_with(*agents):
    registry = AgentRegistry()
    for agent in agents or (MetadataOnlyAgent(),):
        registry.register(agent)
    return registry


def test_workflow_reuses_agent_task_and_preserves_contract_data():
    item = task(
        "first",
        assigned_agent_id=" WORKER ",
        input_data={"input": 3},
        constraints=["Read-only task"],
        acceptance_criteria=["Output contains answer"],
        expected_output_schema={"type": "object", "required": ["answer"]},
        expected_artifacts=["result.json"],
        timeout_seconds=15,
        required_tools=["read_file"],
    )
    assert isinstance(item, AgentTask)
    workflow = WorkflowDefinition(tasks=[item], metadata={"purpose": "diagnostic"})
    assert workflow.workflow_id.startswith("workflow_")
    assert workflow.run_id.startswith("run_")
    assert workflow.tasks[0].assigned_agent_id == "worker"
    assert workflow.tasks[0].input_data == {"input": 3}
    assert workflow.tasks[0].constraints == ["Read-only task"]
    assert workflow.tasks[0].expected_artifacts == ["result.json"]
    assert WorkflowDefinition.model_validate_json(workflow.model_dump_json()) == workflow


def test_legacy_agent_task_result_and_context_remain_compatible(tmp_path):
    legacy = AgentTask(assigned_role="diagnostic", objective="Existing task")
    result = AgentResult(
        task_id=legacy.task_id, agent_id="worker", status=TaskExecutionStatus.SUCCESS
    )
    context = AgentContext(workspace=tmp_path)
    context.record_task_result(result)
    assert context.task_results[legacy.task_id].is_success
    assert "run_id" not in legacy.model_dump()
    assert "run_id" not in result.model_dump()
    with pytest.raises(ValidationError):
        AgentTask(objective="Role still required in legacy contract")


def test_default_identifiers_are_distinct():
    workflows = [WorkflowDefinition(tasks=[task("first")]) for _ in range(20)]
    assert len({w.workflow_id for w in workflows}) == 20
    assert len({w.run_id for w in workflows}) == 20


@pytest.mark.parametrize(
    "tasks,message",
    [
        ([task("a"), task("a")], "Duplicate task IDs"),
        ([task("a"), task(" a ")], "Duplicate task IDs"),
        ([task("a", ["missing"])], "Missing dependencies"),
        ([task("a", ["a"])], "Self-dependency"),
        ([task("a", ["b"]), task("b", ["a"])], "Cyclic dependencies"),
        ([task("a", ["c"]), task("b", ["a"]), task("c", ["b"])], "Cyclic dependencies"),
        ([task("free"), task("a", ["b"]), task("b", ["a"])], "Cyclic dependencies"),
    ],
)
def test_invalid_graph_rejected_on_construction(tasks, message):
    with pytest.raises(ValueError, match=message):
        WorkflowDefinition(tasks=tasks)


@pytest.mark.parametrize("field", ["workflow_id", "run_id"])
@pytest.mark.parametrize("value", ["", " \t\n"])
def test_empty_workflow_identifiers_rejected(field, value):
    with pytest.raises(ValueError, match="cannot be empty"):
        WorkflowDefinition(tasks=[task("a")], **{field: value})


@pytest.mark.parametrize(
    "values",
    [
        {"task_id": " "},
        {"objective": " "},
        {"assigned_role": " "},
        {"assigned_agent_id": " "},
        {"dependencies": ["a", " a "]},
        {"dependencies": [""]},
        {"required_capabilities": ["Read", "read"]},
        {"required_tools": ["read_file", "read_file"]},
        {"expected_artifacts": [" "]},
        {"timeout_seconds": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": True},
        {"max_attempts": 0},
        {"max_attempts": 4},
        {"max_attempts": 1.5},
        {"max_attempts": True},
        {"max_attempts": 2},
        {"retry_safe": "true"},
        {"attempt_number": 2},
        {"attempt_number": True},
        {"unknown": "value"},
    ],
)
def test_invalid_task_constraints_rejected(values):
    fields = {"task_id": "a", "assigned_role": "diagnostic", "objective": "Test"}
    fields.update(values)
    with pytest.raises(ValueError):
        WorkflowTask(**fields)


@pytest.mark.parametrize(
    "values",
    [
        {"max_tasks": 0},
        {"max_tasks": 1001},
        {"max_tasks": True},
        {"max_attempts": 0},
        {"max_attempts": -1},
        {"max_attempts": "3"},
        {"max_steps": 0},
        {"max_steps": 2.1},
        {"max_steps": False},
        {"timeout_seconds": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": True},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": float("nan")},
        {"max_output_tokens": 0},
        {"max_output_tokens": 0.5},
        {"unknown": 1},
    ],
)
def test_invalid_workflow_limits_rejected(values):
    with pytest.raises(ValueError):
        WorkflowLimits(**values)


@pytest.mark.parametrize("limit", ["max_tasks", "max_attempts", "max_steps"])
def test_workflow_must_fit_minimum_declared_limits(limit):
    with pytest.raises(ValueError):
        WorkflowDefinition(tasks=[task("a"), task("b")], limits=WorkflowLimits(**{limit: 1}))


def test_no_empty_workflow_or_unassigned_task():
    with pytest.raises(ValueError):
        WorkflowDefinition(tasks=[])
    with pytest.raises(ValueError, match="assigned role or explicit"):
        WorkflowTask(task_id="a", objective="Test")


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "not-a-json-type"},
        {"required": "answer"},
        {"$ref": "https://example.invalid/private-schema"},
        {"$ref": "#/$defs/local"},
        {"properties": {"a": {"$dynamicRef": "#x"}}},
        {"anyOf": [{"$recursiveRef": "#"}]},
        {"minimum": float("nan")},
        {"default": object()},
    ],
)
def test_invalid_or_referenced_output_schemas_rejected_without_fetching(schema):
    with pytest.raises(ValueError):
        task("a", expected_output_schema=schema)


def test_linear_topological_order():
    workflow = WorkflowDefinition(
        tasks=[task("third", ["second"]), task("first"), task("second", ["first"])]
    )
    assert workflow.topological_order() == ("first", "second", "third")


def test_diamond_branch_and_merge_order_is_independent_of_input_order():
    nodes = [task("d", ["c", "b"]), task("c", ["a"]), task("b", ["a"]), task("a")]
    for permutation in itertools.permutations(nodes):
        workflow = WorkflowDefinition(tasks=permutation)
        assert workflow.topological_order() == ("a", "b", "c", "d")


def test_newly_ready_tasks_use_the_same_lexicographic_tie_breaker():
    workflow = WorkflowDefinition(tasks=[task("z"), task("b", ["a"]), task("a")])
    assert workflow.topological_order() == ("a", "b", "z")


def test_disconnected_components_and_multiple_roots():
    workflow = WorkflowDefinition(
        tasks=[task("join", ["a", "b"]), task("z"), task("b"), task("a"), task("tail", ["join"])]
    )
    assert workflow.topological_order() == ("a", "b", "join", "tail", "z")


def test_long_chain_uses_iterative_ordering():
    nodes = [task(f"t{i:03}", [f"t{i - 1:03}"] if i else []) for i in range(200)]
    workflow = WorkflowDefinition(
        tasks=list(reversed(nodes)),
        limits=WorkflowLimits(
            max_tasks=200,
            max_attempts=200,
            max_steps=200,
        ),
    )
    assert workflow.topological_order() == tuple(node.task_id for node in nodes)


def test_explicit_assignment_without_role_uses_existing_registry():
    agent = MetadataOnlyAgent("specialist", role="qa")
    workflow = WorkflowDefinition(
        tasks=[
            WorkflowTask(
                task_id="check",
                assigned_agent_id=" SPECIALIST ",
                objective="Inspect data",
            )
        ]
    )
    validated = validate_workflow(workflow, registry_with(agent))
    assert validated.topological_order == ("check",)
    assert validated.assignments[0].agent_id == "specialist"
    assert validated.assignments[0].role == "qa"
    assert validated.state == WorkflowState.VALIDATED
    agent.execute.assert_not_called()


def test_role_resolution_is_deterministic_and_skips_incompatible_candidates():
    disabled = MetadataOnlyAgent("a-disabled")
    disabled.enabled = False
    missing_capability = MetadataOnlyAgent("b-missing")
    eligible = [
        MetadataOnlyAgent("z-worker", capabilities=["Check"], allowed_tools=["read_file"]),
        MetadataOnlyAgent("c-worker", capabilities=["check"], allowed_tools=["read_file"]),
    ]
    workflow = WorkflowDefinition(
        tasks=[task("a", required_capabilities=[" CHECK "], required_tools=["read_file"])]
    )
    for permutation in itertools.permutations([disabled, missing_capability, *eligible]):
        result = validate_workflow(workflow, registry_with(*permutation))
        assert result.assignments[0].agent_id == "c-worker"


@pytest.mark.parametrize(
    "reason", ["missing", "disabled", "role", "capability", "permission", "running", "waiting"]
)
def test_registry_rejects_incompatible_explicit_assignment_without_fallback(reason):
    agent = MetadataOnlyAgent("selected")
    requested = {"assigned_agent_id": "selected"}
    if reason == "missing":
        requested["assigned_agent_id"] = "missing"
    elif reason == "disabled":
        agent.enabled = False
    elif reason == "role":
        agent.role = "qa"
    elif reason == "capability":
        requested["required_capabilities"] = ["not-supported"]
    elif reason == "permission":
        requested["required_tools"] = ["run_shell_command"]
    else:
        agent.state = (
            AgentLifecycleState.RUNNING if reason == "running" else AgentLifecycleState.WAITING
        )
    workflow = WorkflowDefinition(tasks=[task("a", **requested)])
    with pytest.raises(WorkflowValidationError):
        validate_workflow(workflow, registry_with(agent, MetadataOnlyAgent("fallback")))
    agent.execute.assert_not_called()


@pytest.mark.parametrize("agents", [[], [MetadataOnlyAgent(role="qa")]])
def test_missing_role_has_no_assignment(agents):
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    with pytest.raises(WorkflowValidationError):
        validate_workflow(WorkflowDefinition(tasks=[task("a")]), registry)


@pytest.mark.parametrize(
    "state",
    [
        AgentLifecycleState.IDLE,
        AgentLifecycleState.READY,
        AgentLifecycleState.COMPLETED,
        AgentLifecycleState.FAILED,
        AgentLifecycleState.CANCELLED,
    ],
)
def test_available_lifecycle_states_are_read_without_transitions(state):
    agent = MetadataOnlyAgent()
    agent.state = state
    validate_workflow(WorkflowDefinition(tasks=[task("a")]), registry_with(agent))
    assert agent.state == state


@pytest.mark.parametrize("invalid", [False, True])
def test_validation_cannot_execute_agents_providers_tools_or_change_shared_context(
    tmp_path, invalid
):
    router = MagicMock()
    bus = MessageBus()
    context = AgentContext(workspace=tmp_path, requirements=["Preserve requirements"])
    original_context = context.model_dump()
    agent = MetadataOnlyAgent(router=router, message_bus=bus)
    tools = MagicMock()
    agent.tools = tools
    workflow = WorkflowDefinition(
        tasks=[
            task("first"),
            task(
                "last",
                ["first"],
                assigned_agent_id="missing" if invalid else "worker",
            ),
        ]
    )
    original_workflow = workflow.model_dump()
    if invalid:
        with pytest.raises(WorkflowValidationError):
            validate_workflow(workflow, registry_with(agent))
    else:
        validate_workflow(workflow, registry_with(agent))
    assert not agent.execute.mock_calls
    assert not router.mock_calls
    assert not tools.mock_calls
    assert bus.message_count == 0
    assert agent.state == AgentLifecycleState.IDLE
    assert context.model_dump() == original_context
    assert workflow.model_dump() == original_workflow
    assert list(tmp_path.iterdir()) == []


def test_mutated_nested_graph_is_revalidated_by_both_public_validation_apis():
    workflow = WorkflowDefinition(tasks=[task("a")])
    workflow.tasks[0].dependencies.append("missing")
    with pytest.raises(ValueError, match="Missing dependencies"):
        workflow.topological_order()
    with pytest.raises(ValueError, match="Missing dependencies"):
        validate_workflow(workflow, registry_with())


def test_model_copy_cannot_bypass_constraint_validation():
    unsafe = task("a").model_copy(update={"max_attempts": -5})
    workflow = WorkflowDefinition.model_construct(tasks=(unsafe,), limits=WorkflowLimits())
    with pytest.raises(ValueError):
        validate_workflow(workflow, registry_with())


def test_workflow_construction_revalidates_existing_task_and_limit_instances():
    unsafe_task = task("a").model_copy(update={"max_attempts": -1})
    with pytest.raises(ValueError):
        WorkflowDefinition(tasks=[unsafe_task])
    unsafe_limits = WorkflowLimits.model_construct(max_output_tokens=-1)
    with pytest.raises(ValueError):
        WorkflowDefinition(tasks=[task("a")], limits=unsafe_limits)


def test_valid_retry_constraints_are_declarations_only():
    agent = MetadataOnlyAgent()
    workflow = WorkflowDefinition(tasks=[task("a", max_attempts=3, retry_safe=True)])
    result = validate_workflow(workflow, registry_with(agent))
    assert result.state == WorkflowState.VALIDATED
    assert workflow.tasks[0].max_attempts == 3
    agent.execute.assert_not_called()


def test_changed_registry_requires_revalidation():
    agent = MetadataOnlyAgent()
    registry = registry_with(agent)
    workflow = WorkflowDefinition(tasks=[task("a")])
    result = validate_workflow(workflow, registry)
    registry.disable_agent("worker")
    with pytest.raises(WorkflowValidationError):
        validate_workflow(workflow, registry)
    assert result.assignments[0].agent_id == "worker"
    with pytest.raises(ValidationError):
        result.assignments[0].agent_id = "changed"


def test_typed_states_and_validation_result_do_not_claim_execution_or_verification():
    assert {"CREATED", "VALIDATED", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"} == {
        state.value for state in WorkflowState
    }
    assert {"PENDING", "READY", "RUNNING", "SUCCESS", "FAILED", "BLOCKED", "CANCELLED"} <= {
        state.value for state in TaskExecutionStatus
    }
    result = validate_workflow(WorkflowDefinition(tasks=[task("a")]), registry_with())
    assert isinstance(result, WorkflowValidationResult)
    assert result.state == WorkflowState.VALIDATED
    assert not hasattr(result, "verification_status")
    assert not hasattr(result, "execute")
    assert not hasattr(result, "save_checkpoint")
    assert WorkflowValidationResult.model_validate_json(result.model_dump_json()) == result


def test_future_orchestrator_commands_are_not_installed():
    from yok_ai.cli import cli

    # Phase 3.6 exposes diagnostic 'orchestration' group, but not production resume/multi-agent.
    assert "orchestration" in cli.commands
    assert "resume" not in cli.commands
    run_cmd = cli.commands.get("run")
    assert run_cmd is not None
    assert not any(p.name == "multi_agent" for p in run_cmd.params)
