"""Unit and adversarial schema tests for Phase 4.1 requirements contracts (Scenarios A-AV)."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from yok_ai.multi_agent import (
    AgentContext,
    AgentResult,
    AgentTask,
    AtomicCheckpointStore,
    TaskExecutionStatus,
    WorkflowDefinition,
    WorkflowTask,
)
from yok_ai.multi_agent.checkpoint import CheckpointBoundary
from yok_ai.multi_agent.checkpoint_recovery import build_workflow_checkpoint
from yok_ai.multi_agent.specialists.requirements import (
    MAX_COLLECTION_ITEMS,
    MAX_USER_REQUEST_CHARS,
    REQUIREMENTS_AGENT_CAPABILITY,
    REQUIREMENTS_AGENT_ID,
    REQUIREMENTS_AGENT_ROLE,
    REQUIREMENTS_ALLOWED_TOOLS,
    AcceptanceCriterion,
    ClarificationAnswer,
    ClarificationQuestion,
    ConstraintCategory,
    FunctionalRequirement,
    NonFunctionalRequirement,
    ProjectAssumption,
    ProjectConstraint,
    ProjectScope,
    QuestionImportance,
    RequestIntent,
    RequirementCategory,
    RequirementOrigin,
    RequirementPriority,
    RequirementsAgentContract,
    RequirementsInput,
    RequirementsSpecification,
    RequirementsValidationError,
    SourceKind,
    SourceReference,
    SpecificationStatus,
    UserStory,
    parse_requirements_input_json,
    parse_requirements_specification_json,
    serialize_requirements_specification,
    validate_requirements_specification,
)


def _sample_input() -> RequirementsInput:
    return RequirementsInput(
        user_request="Build an expense tracker CLI using Python with CSV export.",
        project_name="Expense Tracker",
        project_description="Track personal expenses locally.",
        existing_project_context={"language": "Python 3.12"},
        user_constraints=("Use Python standard library where possible",),
        clarification_answers=(
            ClarificationAnswer(question_id="Q-001", answer="Store data in local SQLite."),
        ),
    )


def _sample_complete_spec() -> RequirementsSpecification:
    return RequirementsSpecification(
        project_name="Expense Tracker",
        project_summary="Local Python CLI expense tracker with CSV export.",
        request_intent=RequestIntent.CREATE_PROJECT,
        specification_status=SpecificationStatus.READY,
        objectives=("Record expenses", "Export expenses to CSV"),
        functional_requirements=(
            FunctionalRequirement(
                id="FR-001",
                title="Add expense",
                description="Allow adding an expense with amount and category.",
                priority=RequirementPriority.MUST,
                origin=RequirementOrigin.EXPLICIT,
                rationale="Core tracker capability.",
                source_reference=SourceReference(
                    source_kind=SourceKind.USER_REQUEST,
                    source_id="user_request",
                    excerpt="Build an expense tracker",
                    start_offset=0,
                    end_offset=24,
                ),
            ),
            FunctionalRequirement(
                id="FR-002",
                title="Export CSV",
                description="Export recorded expenses to a CSV file.",
                priority=RequirementPriority.MUST,
                origin=RequirementOrigin.EXPLICIT,
                rationale="Requested by user.",
                source_reference=SourceReference(
                    source_kind=SourceKind.USER_REQUEST,
                    source_id="user_request",
                    excerpt="CSV export",
                ),
                dependencies=("FR-001",),
            ),
            FunctionalRequirement(
                id="FR-003",
                title="Cloud sync",
                description="Synchronize expenses to a remote server.",
                priority=RequirementPriority.WONT,
                origin=RequirementOrigin.INFERRED,
                rationale="Excluded from initial local scope.",
            ),
        ),
        non_functional_requirements=(
            NonFunctionalRequirement(
                id="NFR-001",
                title="Fast CLI startup",
                description="CLI commands respond promptly for typical local datasets.",
                category=RequirementCategory.PERFORMANCE,
                priority=RequirementPriority.SHOULD,
                origin=RequirementOrigin.INFERRED,
                measurable_target=None,
            ),
        ),
        acceptance_criteria=(
            AcceptanceCriterion(
                id="AC-001",
                requirement_ids=("FR-001",),
                description="Adding an expense persists it.",
                preconditions=("Initialized database",),
                action="Run add command with amount 12.50 and category food",
                expected_result="Expense is persisted and listed",
                verification_method="pytest",
            ),
            AcceptanceCriterion(
                id="AC-002",
                requirement_ids=("FR-002",),
                description="Exporting produces valid CSV.",
                action="Run export command",
                expected_result="CSV file contains header and expense row",
            ),
        ),
        user_stories=(
            UserStory(
                id="US-001",
                actor="CLI user",
                goal="record daily expenses",
                benefit="I can track my spending",
                requirement_ids=("FR-001", "FR-002"),
            ),
        ),
        constraints=(
            ProjectConstraint(
                id="CON-001",
                category=ConstraintCategory.TECHNOLOGY,
                description="Use Python standard library where possible",
                origin=RequirementOrigin.EXPLICIT,
                source_reference=SourceReference(
                    source_kind=SourceKind.USER_CONSTRAINT,
                    source_id="constraint:0",
                    excerpt="Python standard library",
                ),
            ),
        ),
        assumptions=(
            ProjectAssumption(
                id="ASM-001",
                description="Single-user local execution",
                rationale="No multi-user auth requested",
                impact="No authentication module required",
                related_requirement_ids=("FR-001",),
            ),
        ),
        clarification_questions=(
            ClarificationQuestion(
                id="Q-002",
                question="Should currency symbols be configurable?",
                importance=QuestionImportance.NON_BLOCKING,
                rationale="Defaults to USD if unspecified",
                related_requirement_ids=("FR-001",),
            ),
        ),
        scope=ProjectScope(
            in_scope=("Expense entry", "CSV export"),
            out_of_scope=("Cloud synchronization",),
            deferred_items=("Multi-currency conversion",),
        ),
    )


# ==============================================================================
# Scenarios A-I: Valid Models and Incomplete NEEDS_CLARIFICATION Spec
# ==============================================================================


def test_scenarios_a_to_i_valid_models_and_incomplete_spec() -> None:
    """Scenarios A-I: Valid minimal input, complete spec, entities, and incomplete spec."""
    # A: Minimal RequirementsInput
    minimal_in = RequirementsInput(user_request="Build me an app.")
    assert minimal_in.user_request == "Build me an app."
    assert minimal_in.schema_version == "1.0.0"

    # B-H: Complete valid specification with source_input validation
    src_in = _sample_input()
    spec = validate_requirements_specification(_sample_complete_spec(), source_input=src_in)
    assert spec.specification_status == SpecificationStatus.READY
    assert len(spec.functional_requirements) == 3
    assert len(spec.non_functional_requirements) == 1
    assert len(spec.acceptance_criteria) == 2
    assert len(spec.user_stories) == 1
    assert len(spec.constraints) == 1
    assert len(spec.assumptions) == 1

    # I: Valid incomplete NEEDS_CLARIFICATION specification without invented stack
    incomplete = RequirementsSpecification(
        project_name="Unspecified App",
        project_summary="User requested an app without specifying domain or platform.",
        request_intent=RequestIntent.UNKNOWN,
        specification_status=SpecificationStatus.NEEDS_CLARIFICATION,
        clarification_questions=(
            ClarificationQuestion(
                id="Q-001",
                question="What problem domain and target platform should the app address?",
                importance=QuestionImportance.BLOCKING,
                rationale="Cannot invent domain, tech stack, or requirements.",
            ),
        ),
    )
    validated_incomplete = validate_requirements_specification(incomplete)
    assert validated_incomplete.specification_status == SpecificationStatus.NEEDS_CLARIFICATION
    assert validated_incomplete.functional_requirements == ()


# ==============================================================================
# Scenarios J-Q: Input, Identifier, Enum, Extra-Field, and Version Rejections
# ==============================================================================


@pytest.mark.parametrize("bad_req", ["", "   \n\t  "])
def test_scenarios_j_k_empty_or_whitespace_request_rejected(bad_req: str) -> None:
    """Scenarios J, K: Empty and whitespace-only user requests are rejected."""
    with pytest.raises(ValidationError):
        RequirementsInput(user_request=bad_req)


@pytest.mark.parametrize(
    ("model_cls", "kwargs"),
    [
        (
            FunctionalRequirement,
            {
                "id": "REQ-1",
                "title": "T",
                "description": "D",
                "priority": "MUST",
                "origin": "INFERRED",
            },
        ),
        (
            NonFunctionalRequirement,
            {
                "id": "FR-001",
                "title": "T",
                "description": "D",
                "category": "SECURITY",
                "priority": "MUST",
                "origin": "INFERRED",
            },
        ),
        (
            AcceptanceCriterion,
            {
                "id": "BAD-001",
                "requirement_ids": ["FR-001"],
                "description": "D",
                "action": "A",
                "expected_result": "E",
            },
        ),
        (
            UserStory,
            {
                "id": "U-1",
                "actor": "User",
                "goal": "G",
                "benefit": "B",
                "requirement_ids": ["FR-001"],
            },
        ),
        (
            ProjectConstraint,
            {
                "id": "C-1",
                "category": "TECHNOLOGY",
                "description": "D",
                "origin": "INFERRED",
            },
        ),
        (
            ProjectAssumption,
            {"id": "A-1", "description": "D", "rationale": "R", "impact": "I"},
        ),
        (
            ClarificationQuestion,
            {"id": "Q-1", "question": "?", "importance": "BLOCKING", "rationale": "R"},
        ),
    ],
)
def test_scenario_l_invalid_identifier_rejected(model_cls, kwargs: dict) -> None:
    """Scenario L: Invalid entity identifiers are rejected."""
    with pytest.raises(ValidationError):
        model_cls(**kwargs)


def test_scenarios_m_to_q_duplicates_enums_extra_fields_and_version() -> None:
    """Scenarios M-Q: Duplicate IDs, unknown enums, extra fields, nested bad fields, version."""
    base = _sample_complete_spec()

    # M: Duplicate identifier
    dup_fr = base.functional_requirements[0].model_copy(
        update={"id": "FR-001", "dependencies": ()}
    )
    dup_spec = base.model_copy(
        update={"functional_requirements": (base.functional_requirements[0], dup_fr)}
    )
    with pytest.raises(RequirementsValidationError, match="Duplicate"):
        validate_requirements_specification(dup_spec)

    # N: Unknown enum value rejected (no silent coercion)
    with pytest.raises(ValidationError):
        FunctionalRequirement(
            id="FR-001",
            title="T",
            description="D",
            priority="CRITICAL",  # type: ignore[arg-type]
            origin=RequirementOrigin.INFERRED,
        )

    # O: Unexpected extra field on root & input
    with pytest.raises(ValidationError):
        RequirementsInput(user_request="Build CLI", admin_override=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        RequirementsSpecification.model_validate({**base.model_dump(mode="json"), "extra_k": 1})

    # P: Invalid nested field (bool coerced to str or extra field on nested model)
    with pytest.raises(ValidationError):
        ProjectScope(in_scope=("x",), out_of_scope=("x",))  # Contradictory scope
    with pytest.raises(ValidationError):
        FunctionalRequirement.model_validate(
            {**base.functional_requirements[0].model_dump(mode="json"), "unknown_nested": 1}
        )

    # Q: Unsupported schema_version
    with pytest.raises(ValidationError):
        RequirementsInput(user_request="Build CLI", schema_version="2.0.0")
    with pytest.raises(ValidationError):
        RequirementsSpecification.model_validate(
            {**base.model_dump(mode="json"), "schema_version": "9.9.9"}
        )


# ==============================================================================
# Scenarios R-X: Referential Integrity, Self-Dependencies, and Cycles
# ==============================================================================


def test_scenarios_r_to_x_referential_integrity_and_cycles() -> None:
    """Scenarios R-X: Dangling AC/US/dep/ASM/Q refs, self-dependency, and cycles rejected."""
    base = _sample_complete_spec()

    # R: Dangling AC reference
    bad_ac = base.acceptance_criteria[0].model_copy(update={"requirement_ids": ("FR-999",)})
    with pytest.raises(RequirementsValidationError, match="FR-999"):
        validate_requirements_specification(
            base.model_copy(update={"acceptance_criteria": (bad_ac, base.acceptance_criteria[1])})
        )

    # S: Dangling UserStory reference
    bad_us = base.user_stories[0].model_copy(update={"requirement_ids": ("FR-999",)})
    with pytest.raises(RequirementsValidationError, match="FR-999"):
        validate_requirements_specification(base.model_copy(update={"user_stories": (bad_us,)}))

    # T: Dangling dependency
    bad_dep = base.functional_requirements[1].model_copy(update={"dependencies": ("FR-999",)})
    with pytest.raises(RequirementsValidationError, match="FR-999"):
        validate_requirements_specification(
            base.model_copy(
                update={
                    "functional_requirements": (
                        base.functional_requirements[0],
                        bad_dep,
                        base.functional_requirements[2],
                    )
                }
            )
        )

    # U: Self-dependency
    self_dep = base.functional_requirements[0].model_copy(update={"dependencies": ("FR-001",)})
    with pytest.raises(RequirementsValidationError, match="itself"):
        validate_requirements_specification(
            base.model_copy(
                update={
                    "functional_requirements": (
                        self_dep,
                        base.functional_requirements[1],
                        base.functional_requirements[2],
                    )
                }
            )
        )

    # V: Cyclic dependency (FR-001 -> FR-002 -> FR-001)
    cyc_1 = base.functional_requirements[0].model_copy(update={"dependencies": ("FR-002",)})
    with pytest.raises(RequirementsValidationError, match="Cyclic"):
        validate_requirements_specification(
            base.model_copy(
                update={
                    "functional_requirements": (
                        cyc_1,
                        base.functional_requirements[1],
                        base.functional_requirements[2],
                    )
                }
            )
        )

    # W: Invalid assumption reference
    bad_asm = base.assumptions[0].model_copy(update={"related_requirement_ids": ("FR-999",)})
    with pytest.raises(RequirementsValidationError, match="FR-999"):
        validate_requirements_specification(base.model_copy(update={"assumptions": (bad_asm,)}))

    # X: Invalid clarification reference
    bad_q = base.clarification_questions[0].model_copy(
        update={"related_requirement_ids": ("NFR-999",)}
    )
    with pytest.raises(RequirementsValidationError, match="NFR-999"):
        validate_requirements_specification(
            base.model_copy(update={"clarification_questions": (bad_q,)})
        )


# ==============================================================================
# Scenarios Y-AF: Readiness, Coverage, Excluded WONT, Source Refs, Unknown Intent
# ==============================================================================


def test_scenarios_y_to_af_readiness_coverage_origin_and_unknown_intent() -> None:
    """Scenarios Y-AF: Readiness rules, AC coverage, WONT, source refs, UNKNOWN intent."""
    base = _sample_complete_spec()
    src_in = _sample_input()

    # Y: READY with BLOCKING question rejected
    blocking_q = ClarificationQuestion(
        id="Q-010",
        question="Which DB?",
        importance=QuestionImportance.BLOCKING,
        rationale="Blocking",
    )
    with pytest.raises(RequirementsValidationError, match="BLOCKING"):
        validate_requirements_specification(
            base.model_copy(update={"clarification_questions": (blocking_q,)})
        )

    # Z: NEEDS_CLARIFICATION without blocking question or unresolved_conditions rejected
    with pytest.raises(RequirementsValidationError, match="NEEDS_CLARIFICATION"):
        validate_requirements_specification(
            base.model_copy(
                update={
                    "specification_status": SpecificationStatus.NEEDS_CLARIFICATION,
                    "clarification_questions": (),
                    "unresolved_conditions": (),
                }
            )
        )

    # AA: Mandatory active MUST requirement without AC coverage rejected
    with pytest.raises(RequirementsValidationError, match="coverage"):
        validate_requirements_specification(
            base.model_copy(update={"acceptance_criteria": (base.acceptance_criteria[0],)})
        )

    # AB: WONT requirement (FR-003) does NOT require acceptance coverage
    assert all(
        "FR-003" not in ac.requirement_ids for ac in base.acceptance_criteria
    )
    validate_requirements_specification(base, source_input=src_in)

    # AC: EXPLICIT requirement without source_reference rejected
    no_ref_fr = base.functional_requirements[0].model_copy(update={"source_reference": None})
    with pytest.raises(RequirementsValidationError, match="source_reference"):
        validate_requirements_specification(
            base.model_copy(
                update={
                    "functional_requirements": (
                        no_ref_fr,
                        base.functional_requirements[1],
                        base.functional_requirements[2],
                    )
                }
            )
        )

    # AD: Invalid source reference (excerpt not in user_request / span out of bounds)
    bad_span = base.functional_requirements[0].model_copy(
        update={
            "source_reference": SourceReference(
                source_kind=SourceKind.USER_REQUEST,
                source_id="user_request",
                excerpt="nonexistent phrase",
            )
        }
    )
    with pytest.raises(RequirementsValidationError, match="excerpt"):
        validate_requirements_specification(
            base.model_copy(
                update={
                    "functional_requirements": (
                        bad_span,
                        base.functional_requirements[1],
                        base.functional_requirements[2],
                    )
                }
            ),
            source_input=src_in,
        )

    # AE: Inferred and assumed requirements remain distinct from EXPLICIT
    origins = {fr.origin for fr in base.functional_requirements}
    assert RequirementOrigin.EXPLICIT in origins
    assert RequirementOrigin.INFERRED in origins

    # AF: UNKNOWN intent cannot be READY
    with pytest.raises(RequirementsValidationError, match="UNKNOWN"):
        validate_requirements_specification(
            base.model_copy(update={"request_intent": RequestIntent.UNKNOWN})
        )


# ==============================================================================
# Scenarios AG-AO: Bounds, Strict JSON Parsing, Round-Trip, Schema, Copy Safety
# ==============================================================================


def test_scenarios_ag_to_ao_bounds_strict_json_and_serialization() -> None:
    """Scenarios AG-AO: Size bounds, duplicate/NaN/non-object JSON, round-trip, JSON Schema."""
    # AG: Oversized request rejected
    with pytest.raises(ValidationError):
        RequirementsInput(user_request="x" * (MAX_USER_REQUEST_CHARS + 1))

    # AH: Oversized nested collection rejected
    with pytest.raises(ValidationError):
        RequirementsInput(
            user_request="Build app",
            user_constraints=[f"c-{i}" for i in range(MAX_COLLECTION_ITEMS + 1)],
        )

    # AI: Duplicate JSON key rejection
    with pytest.raises(RequirementsValidationError, match="Duplicate JSON key"):
        parse_requirements_input_json('{"user_request": "a", "user_request": "b"}')

    # AJ: Non-finite JSON numeric rejection
    with pytest.raises(RequirementsValidationError, match="non-finite"):
        parse_requirements_input_json(
            '{"user_request": "a", "existing_project_context": {"x": NaN}}'
        )

    # AK: Non-object JSON root rejection
    with pytest.raises(RequirementsValidationError, match="JSON root must be an object"):
        parse_requirements_specification_json("[1, 2, 3]")

    # AL & AM: JSON round-trip & deterministic serialization
    spec = _sample_complete_spec()
    s1 = serialize_requirements_specification(spec)
    s2 = serialize_requirements_specification(spec)
    assert s1 == s2
    reparsed = parse_requirements_specification_json(s1, source_input=_sample_input())
    assert reparsed == spec

    # AN: JSON Schema generation
    in_schema = RequirementsAgentContract.input_json_schema()
    out_schema = RequirementsAgentContract.output_json_schema()
    assert "properties" in in_schema and "user_request" in in_schema["properties"]
    assert "properties" in out_schema and "functional_requirements" in out_schema["properties"]

    # AO: Defensive copying & nested mutation protection
    ctx_dict = {"nested": {"flag": True}}
    req_in = RequirementsInput(user_request="Build app", existing_project_context=ctx_dict)
    ctx_dict["nested"]["flag"] = False
    assert req_in.existing_project_context["nested"]["flag"] is True


# ==============================================================================
# Scenarios AP-AV: Orchestration, Security, No Side Effects, Checkpoint Compat
# ==============================================================================


def test_scenarios_ap_to_av_orchestration_security_and_checkpoint_compat(tmp_path: Path) -> None:
    """Scenarios AP-AV: AgentTask/Result, WorkflowTask schema, zero side effects, checkpoints."""
    contract = RequirementsAgentContract()
    spec = _sample_complete_spec()
    spec_dict = spec.model_dump(mode="json")

    # AP: Existing AgentTask & AgentResult compatibility
    task = AgentTask(
        assigned_role=REQUIREMENTS_AGENT_ROLE,
        objective="Analyze requirements",
        input_data=_sample_input().model_dump(mode="json"),
    )
    res = AgentResult(
        task_id=task.task_id,
        agent_id=REQUIREMENTS_AGENT_ID,
        status=TaskExecutionStatus.SUCCESS,
        structured_output=spec_dict,
        artifacts=[contract.output_artifact],
    )
    assert res.is_success
    assert RequirementsSpecification.model_validate(res.structured_output) == spec

    # AQ: Existing WorkflowTask JSON Schema compatibility (self-contained, no $ref)
    wf_schema = RequirementsAgentContract.workflow_output_schema()
    assert "$ref" not in json.dumps(wf_schema)
    wf_task = WorkflowTask(
        task_id="requirements",
        assigned_role=REQUIREMENTS_AGENT_ROLE,
        required_capabilities=[REQUIREMENTS_AGENT_CAPABILITY],
        objective="Produce requirements specification",
        expected_output_schema=wf_schema,
        expected_artifacts=[contract.output_artifact],
    )
    assert wf_task.assigned_role == "requirements"

    # AR & AS: No provider/network/filesystem/shell calls during validation
    assert REQUIREMENTS_ALLOWED_TOOLS == ()
    assert contract.allows_filesystem_mutation is False
    assert contract.allows_shell_execution is False
    assert list(tmp_path.iterdir()) == []
    validate_requirements_specification(spec, source_input=_sample_input())
    assert list(tmp_path.iterdir()) == []

    # AT: No permission escalation through unexpected metadata
    with pytest.raises(ValidationError):
        RequirementsSpecification.model_validate(
            {**spec_dict, "allowed_tools": ["run_shell_command"]}
        )

    # AU & AV: Checkpoint serialization compatibility
    from yok_ai.llm.registry import ModelRouter, ProviderRegistry
    from yok_ai.multi_agent.audit import WorkflowMessageAuditor
    from yok_ai.multi_agent.budget import ExecutionBudget
    from yok_ai.multi_agent.workflow import WorkflowAssignment, WorkflowState

    wf_def = WorkflowDefinition(tasks=(wf_task,))
    ctx = AgentContext(run_id=wf_def.run_id, workspace=tmp_path, user_request="Build tracker")
    store = AtomicCheckpointStore(tmp_path)
    budget = ExecutionBudget(wf_def.limits, ModelRouter(ProviderRegistry()))
    budget.bind_run(wf_def.run_id, wf_def.limits, 1)
    ckpt = build_workflow_checkpoint(
        checkpoint_id="ckpt_req_test",
        generation=1,
        boundary=CheckpointBoundary.VALIDATED,
        snapshot=wf_def,
        topological_order=("requirements",),
        assignments={
            "requirements": WorkflowAssignment(
                task_id="requirements",
                agent_id=REQUIREMENTS_AGENT_ID,
                role=REQUIREMENTS_AGENT_ROLE,
            )
        },
        states=[WorkflowState.CREATED, WorkflowState.VALIDATED],
        outcomes={},
        execution_order=[],
        attempt_history_by_task={},
        context=ctx,
        budget=budget,
        auditor=WorkflowMessageAuditor(wf_def.run_id),
    )
    store.save(ckpt)
    loaded = store.load(wf_def.run_id)
    assert loaded.workflow_id == wf_def.workflow_id
