"""Deterministic cross-field validation, traceability, and strict JSON parsing (Phase 4.1)."""

import heapq
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from yok_ai.multi_agent.checkpoint import (
    CheckpointIntegrityError,
    canonical_json_bytes,
    parse_strict_json,
)
from yok_ai.multi_agent.specialists.requirements.enums import (
    QuestionImportance,
    RequestIntent,
    RequirementOrigin,
    RequirementPriority,
    SourceKind,
    SpecificationStatus,
)
from yok_ai.multi_agent.specialists.requirements.schemas import (
    MAX_SPEC_PAYLOAD_BYTES,
    RequirementsInput,
    RequirementsSpecification,
    SourceReference,
)
from yok_ai.multi_agent.workflow import WorkflowValidationError


class RequirementsValidationIssue(BaseModel):
    """Structured validation issue for requirements domain verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    field: str
    message: str


class RequirementsValidationError(WorkflowValidationError):
    """Raised when requirements input or specification violates domain invariants."""

    def __init__(
        self,
        message: str,
        *,
        issues: tuple[RequirementsValidationIssue, ...] = (),
    ) -> None:
        super().__init__(message)
        self.issues = issues


def _validate_source_ref(
    ref: SourceReference | None,
    origin: RequirementOrigin,
    entity_id: str,
    source_input: RequirementsInput | None,
    issues: list[RequirementsValidationIssue],
) -> None:
    if origin == RequirementOrigin.EXPLICIT and ref is None:
        issues.append(
            RequirementsValidationIssue(
                code="MISSING_SOURCE_REFERENCE",
                field=entity_id,
                message=f"EXPLICIT item '{entity_id}' must include a source_reference",
            )
        )
        return
    if ref is None or source_input is None:
        return

    if ref.source_kind == SourceKind.USER_REQUEST:
        text = source_input.user_request
        if ref.end_offset is not None and ref.end_offset > len(text):
            issues.append(
                RequirementsValidationIssue(
                    code="INVALID_SOURCE_SPAN",
                    field=entity_id,
                    message=(
                        f"Source span ({ref.start_offset}, {ref.end_offset}) exceeds "
                        f"user_request length ({len(text)})"
                    ),
                )
            )
        elif (
            ref.start_offset is not None
            and ref.end_offset is not None
            and ref.excerpt is not None
            and text[ref.start_offset : ref.end_offset] != ref.excerpt
        ):
            issues.append(
                RequirementsValidationIssue(
                    code="SOURCE_EXCERPT_MISMATCH",
                    field=entity_id,
                    message=f"Source excerpt does not match user_request span for '{entity_id}'",
                )
            )
        elif ref.excerpt is not None and ref.excerpt not in text:
            issues.append(
                RequirementsValidationIssue(
                    code="SOURCE_EXCERPT_NOT_FOUND",
                    field=entity_id,
                    message=f"Source excerpt not found in user_request for '{entity_id}'",
                )
            )

    elif ref.source_kind == SourceKind.USER_CONSTRAINT:
        if not source_input.user_constraints:
            issues.append(
                RequirementsValidationIssue(
                    code="MISSING_USER_CONSTRAINT_SOURCE",
                    field=entity_id,
                    message=f"No user_constraints supplied to ground '{entity_id}'",
                )
            )
            return
        if ref.source_id.startswith("constraint:"):
            idx_str = ref.source_id.split(":", 1)[1]
            if not idx_str.isdigit() or int(idx_str) >= len(source_input.user_constraints):
                issues.append(
                    RequirementsValidationIssue(
                        code="INVALID_CONSTRAINT_REFERENCE",
                        field=entity_id,
                        message=f"Constraint reference '{ref.source_id}' is out of range",
                    )
                )
                return
            target = source_input.user_constraints[int(idx_str)]
            if ref.excerpt is not None and ref.excerpt not in target:
                issues.append(
                    RequirementsValidationIssue(
                        code="SOURCE_EXCERPT_MISMATCH",
                        field=entity_id,
                        message=f"Excerpt not found in {ref.source_id} for '{entity_id}'",
                    )
                )
        elif ref.excerpt is not None and not any(
            ref.excerpt in c for c in source_input.user_constraints
        ):
            issues.append(
                RequirementsValidationIssue(
                    code="SOURCE_EXCERPT_NOT_FOUND",
                    field=entity_id,
                    message=f"Excerpt not found in user_constraints for '{entity_id}'",
                )
            )

    elif ref.source_kind == SourceKind.PROJECT_CONTEXT:
        if not source_input.existing_project_context:
            issues.append(
                RequirementsValidationIssue(
                    code="MISSING_PROJECT_CONTEXT_SOURCE",
                    field=entity_id,
                    message=f"No existing_project_context supplied to ground '{entity_id}'",
                )
            )
            return
        if ref.source_id.startswith("context:"):
            key = ref.source_id.split(":", 1)[1]
            if key not in source_input.existing_project_context:
                issues.append(
                    RequirementsValidationIssue(
                        code="INVALID_CONTEXT_REFERENCE",
                        field=entity_id,
                        message=f"Context key '{key}' not found in existing_project_context",
                    )
                )

    elif ref.source_kind == SourceKind.CLARIFICATION_ANSWER:
        answers_by_qid = {a.question_id: a.answer for a in source_input.clarification_answers}
        if not answers_by_qid:
            issues.append(
                RequirementsValidationIssue(
                    code="MISSING_CLARIFICATION_SOURCE",
                    field=entity_id,
                    message=f"No clarification_answers supplied to ground '{entity_id}'",
                )
            )
            return
        if ref.source_id.startswith("answer:"):
            qid = ref.source_id.split(":", 1)[1]
            if qid not in answers_by_qid:
                issues.append(
                    RequirementsValidationIssue(
                        code="INVALID_CLARIFICATION_REFERENCE",
                        field=entity_id,
                        message=f"Clarification answer '{qid}' not found in supplied answers",
                    )
                )
                return
            if ref.excerpt is not None and ref.excerpt not in answers_by_qid[qid]:
                issues.append(
                    RequirementsValidationIssue(
                        code="SOURCE_EXCERPT_MISMATCH",
                        field=entity_id,
                        message=f"Excerpt not found in answer '{qid}' for '{entity_id}'",
                    )
                )


def _check_dependency_cycles(
    req_deps: dict[str, tuple[str, ...]],
    issues: list[RequirementsValidationIssue],
) -> None:
    """Detect self-dependencies and cyclic dependency graphs using Kahn's algorithm."""
    known = set(req_deps.keys())
    indegree: dict[str, int] = dict.fromkeys(known, 0)
    followers: dict[str, list[str]] = {rid: [] for rid in known}

    for rid, deps in req_deps.items():
        for dep in deps:
            if dep == rid:
                issues.append(
                    RequirementsValidationIssue(
                        code="SELF_DEPENDENCY",
                        field=rid,
                        message=f"Requirement '{rid}' cannot depend on itself",
                    )
                )
                return
            if dep not in known:
                issues.append(
                    RequirementsValidationIssue(
                        code="DANGLING_DEPENDENCY",
                        field=rid,
                        message=f"Requirement '{rid}' depends on unknown requirement '{dep}'",
                    )
                )
            else:
                indegree[rid] += 1
                followers[dep].append(rid)

    ready = [rid for rid, deg in indegree.items() if deg == 0]
    heapq.heapify(ready)
    visited = 0
    while ready:
        cur = heapq.heappop(ready)
        visited += 1
        for nxt in followers[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)

    if visited != len(known):
        unresolved = sorted(rid for rid, deg in indegree.items() if deg > 0)
        issues.append(
            RequirementsValidationIssue(
                code="CYCLIC_DEPENDENCY",
                field="dependencies",
                message=f"Cyclic requirement dependencies detected: {unresolved}",
            )
        )


def validate_requirements_specification(
    spec: RequirementsSpecification,
    *,
    source_input: RequirementsInput | None = None,
) -> RequirementsSpecification:
    """Validate structural, referential, traceability, and readiness invariants.

    Returns the validated RequirementsSpecification without mutating inputs.
    Raises RequirementsValidationError if any invariant is violated.
    """
    issues: list[RequirementsValidationIssue] = []

    # 1. Unique identifiers across all entities
    seen_ids: set[str] = set()
    all_entities: list[tuple[str, str]] = []
    for fr in spec.functional_requirements:
        all_entities.append((fr.id, "functional_requirements"))
    for nfr in spec.non_functional_requirements:
        all_entities.append((nfr.id, "non_functional_requirements"))
    for ac in spec.acceptance_criteria:
        all_entities.append((ac.id, "acceptance_criteria"))
    for us in spec.user_stories:
        all_entities.append((us.id, "user_stories"))
    for con in spec.constraints:
        all_entities.append((con.id, "constraints"))
    for asm in spec.assumptions:
        all_entities.append((asm.id, "assumptions"))
    for q in spec.clarification_questions:
        all_entities.append((q.id, "clarification_questions"))

    for eid, section in all_entities:
        if eid in seen_ids:
            issues.append(
                RequirementsValidationIssue(
                    code="DUPLICATE_IDENTIFIER",
                    field=section,
                    message=f"Duplicate entity identifier '{eid}'",
                )
            )
        seen_ids.add(eid)

    # 2. Requirement registry and dependency graph
    req_deps: dict[str, tuple[str, ...]] = {}
    mandatory_active_req_ids: set[str] = set()
    for fr in spec.functional_requirements:
        req_deps[fr.id] = fr.dependencies
        if fr.priority == RequirementPriority.MUST:
            mandatory_active_req_ids.add(fr.id)
        _validate_source_ref(fr.source_reference, fr.origin, fr.id, source_input, issues)

    for nfr in spec.non_functional_requirements:
        req_deps[nfr.id] = nfr.dependencies
        if nfr.priority == RequirementPriority.MUST:
            mandatory_active_req_ids.add(nfr.id)
        _validate_source_ref(nfr.source_reference, nfr.origin, nfr.id, source_input, issues)

    for con in spec.constraints:
        _validate_source_ref(con.source_reference, con.origin, con.id, source_input, issues)

    req_ids = set(req_deps.keys())
    _check_dependency_cycles(req_deps, issues)

    # 3. Referential integrity for AC, UserStory, Assumption, ClarificationQuestion
    covered_req_ids: set[str] = set()
    for ac in spec.acceptance_criteria:
        for rid in ac.requirement_ids:
            if rid not in req_ids:
                issues.append(
                    RequirementsValidationIssue(
                        code="DANGLING_ACCEPTANCE_REFERENCE",
                        field=ac.id,
                        message=f"AcceptanceCriterion '{ac.id}' references unknown '{rid}'",
                    )
                )
            else:
                covered_req_ids.add(rid)

    for us in spec.user_stories:
        for rid in us.requirement_ids:
            if rid not in req_ids:
                issues.append(
                    RequirementsValidationIssue(
                        code="DANGLING_USER_STORY_REFERENCE",
                        field=us.id,
                        message=f"UserStory '{us.id}' references unknown '{rid}'",
                    )
                )

    for asm in spec.assumptions:
        for rid in asm.related_requirement_ids:
            if rid not in req_ids:
                issues.append(
                    RequirementsValidationIssue(
                        code="DANGLING_ASSUMPTION_REFERENCE",
                        field=asm.id,
                        message=f"ProjectAssumption '{asm.id}' references unknown '{rid}'",
                    )
                )

    for q in spec.clarification_questions:
        for rid in q.related_requirement_ids:
            if rid not in req_ids:
                issues.append(
                    RequirementsValidationIssue(
                        code="DANGLING_CLARIFICATION_REFERENCE",
                        field=q.id,
                        message=f"ClarificationQuestion '{q.id}' references unknown '{rid}'",
                    )
                )

    # 4. Readiness and coverage rules
    blocking_questions = [
        q for q in spec.clarification_questions if q.importance == QuestionImportance.BLOCKING
    ]
    if spec.specification_status == SpecificationStatus.READY:
        if blocking_questions:
            issues.append(
                RequirementsValidationIssue(
                    code="READY_WITH_BLOCKING_QUESTIONS",
                    field="specification_status",
                    message=(
                        "READY specification cannot contain BLOCKING clarification questions: "
                        f"{[q.id for q in blocking_questions]}"
                    ),
                )
            )
        if spec.request_intent == RequestIntent.UNKNOWN:
            issues.append(
                RequirementsValidationIssue(
                    code="READY_WITH_UNKNOWN_INTENT",
                    field="request_intent",
                    message="Specification with UNKNOWN request_intent cannot be READY",
                )
            )
        uncovered = sorted(mandatory_active_req_ids - covered_req_ids)
        if uncovered:
            issues.append(
                RequirementsValidationIssue(
                    code="MISSING_ACCEPTANCE_COVERAGE",
                    field="acceptance_criteria",
                    message=(
                        "Active MUST requirements in READY specification lack acceptance "
                        f"criteria coverage: {uncovered}"
                    ),
                )
            )
    elif (
        spec.specification_status == SpecificationStatus.NEEDS_CLARIFICATION
        and not blocking_questions
        and not spec.unresolved_conditions
    ):
        issues.append(
            RequirementsValidationIssue(
                code="NEEDS_CLARIFICATION_WITHOUT_REASON",
                field="specification_status",
                message=(
                    "NEEDS_CLARIFICATION specification must include at least one BLOCKING "
                    "question or an explicit unresolved_conditions entry"
                ),
            )
        )

    if issues:
        summary = "; ".join(issue.message for issue in issues[:3])
        if len(issues) > 3:
            summary += f" (+{len(issues) - 3} more)"
        raise RequirementsValidationError(summary, issues=tuple(issues))

    return spec


def _parse_json_object(raw_json: str, *, max_bytes: int = MAX_SPEC_PAYLOAD_BYTES) -> dict[str, Any]:
    if type(raw_json) is not str:
        raise RequirementsValidationError("JSON payload must be a string")
    if len(raw_json.encode("utf-8")) > max_bytes:
        raise RequirementsValidationError(
            f"JSON payload exceeds maximum allowed size of {max_bytes} bytes"
        )
    try:
        parsed = parse_strict_json(raw_json)
    except CheckpointIntegrityError as exc:
        raise RequirementsValidationError(
            str(exc),
            issues=(
                RequirementsValidationIssue(
                    code="STRICT_JSON_ERROR",
                    field="root",
                    message=str(exc),
                ),
            ),
        ) from exc
    if not isinstance(parsed, dict):
        raise RequirementsValidationError(
            "JSON root must be an object",
            issues=(
                RequirementsValidationIssue(
                    code="NON_OBJECT_JSON_ROOT",
                    field="root",
                    message="JSON root must be an object",
                ),
            ),
        )
    return parsed


def parse_requirements_input_json(raw_json: str) -> RequirementsInput:
    """Strictly parse and validate a JSON string into RequirementsInput."""
    data = _parse_json_object(raw_json)
    try:
        return RequirementsInput.model_validate(data)
    except ValidationError as exc:
        raise RequirementsValidationError(f"Invalid RequirementsInput: {exc}") from exc


def parse_requirements_specification_json(
    raw_json: str,
    *,
    source_input: RequirementsInput | None = None,
) -> RequirementsSpecification:
    """Strictly parse, schema-validate, and cross-field-validate RequirementsSpecification."""
    data = _parse_json_object(raw_json)
    try:
        spec = RequirementsSpecification.model_validate(data)
    except ValidationError as exc:
        raise RequirementsValidationError(f"Invalid RequirementsSpecification: {exc}") from exc
    return validate_requirements_specification(spec, source_input=source_input)


def serialize_requirements_specification(spec: RequirementsSpecification) -> str:
    """Deterministically serialize a validated RequirementsSpecification to canonical JSON."""
    return canonical_json_bytes(spec.model_dump(mode="json")).decode("utf-8")
