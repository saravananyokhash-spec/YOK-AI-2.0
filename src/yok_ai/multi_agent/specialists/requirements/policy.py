"""Deterministic requirements analysis policy and readiness enforcement (Phase 4.3)."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.multi_agent.specialists.requirements.ambiguity import (
    AmbiguityFinding,
    AssumptionAssessment,
    ConstraintConflict,
    assess_assumptions,
    assess_input_ambiguities,
    detect_constraint_conflicts,
)
from yok_ai.multi_agent.specialists.requirements.enums import (
    QuestionImportance,
    RequestIntent,
    RequirementPriority,
    SpecificationStatus,
)
from yok_ai.multi_agent.specialists.requirements.intent import (
    IntentAnalysis,
    analyze_request_intent,
)
from yok_ai.multi_agent.specialists.requirements.schemas import (
    ClarificationQuestion,
    RequirementsInput,
    RequirementsSpecification,
)
from yok_ai.multi_agent.specialists.requirements.validation import (
    RequirementsValidationError,
    RequirementsValidationIssue,
    validate_requirements_specification,
)


class PolicyIssue(BaseModel):
    """Typed policy issue record (non-authoritative diagnostic detail)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    severity: Literal["ERROR", "WARNING", "INFO"]
    blocking: bool
    affected_ids: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    description: str
    recommended_resolution: str = ""


class RequirementsPreAnalysis(BaseModel):
    """Deterministic pre-analysis derived from trusted RequirementsInput."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    intent_analysis: IntentAnalysis
    ambiguities: tuple[AmbiguityFinding, ...] = ()
    input_conflicts: tuple[ConstraintConflict, ...] = ()
    prior_question_context_available: bool = False
    clarification_answer_notes: tuple[str, ...] = ()


class PolicyEvaluationResult(BaseModel):
    """Result of deterministic policy & readiness evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    specification: RequirementsSpecification
    pre_analysis: RequirementsPreAnalysis
    issues: tuple[PolicyIssue, ...] = ()
    conflicts: tuple[ConstraintConflict, ...] = ()
    assumption_assessments: tuple[AssumptionAssessment, ...] = ()
    policy_outcome: Literal[
        "ACCEPTED_READY",
        "ACCEPTED_NEEDS_CLARIFICATION",
        "DOWNGRADED_TO_NEEDS_CLARIFICATION",
    ]
    telemetry: dict[str, Any]


class RequirementsPolicyError(RequirementsValidationError):
    """Raised when a specification violates non-recoverable deterministic policy rules."""

    def __init__(
        self,
        message: str,
        *,
        policy_issues: tuple[PolicyIssue, ...] = (),
        issues: tuple[RequirementsValidationIssue, ...] = (),
    ) -> None:
        super().__init__(sanitize_secret(message), issues=issues)
        self.policy_issues = policy_issues


def evaluate_clarification_answers(
    req_input: RequirementsInput,
    prior_questions: tuple[ClarificationQuestion, ...] = (),
) -> tuple[bool, tuple[str, ...]]:
    """Evaluate supplied clarification answers without fabricating resolution."""
    if not req_input.clarification_answers:
        return bool(prior_questions), ()
    notes: list[str] = []
    has_prior = len(prior_questions) > 0
    if not has_prior:
        notes.append("no_prior_question_context:answers_unverified_against_prior_questions")
    else:
        prior_ids = {q.id for q in prior_questions}
        for ans in req_input.clarification_answers:
            if ans.question_id not in prior_ids:
                notes.append(f"unknown_question_id:{ans.question_id}")
            else:
                notes.append(f"matched_question_id:{ans.question_id}")
    return has_prior, tuple(notes)


def prioritize_and_dedup_questions(
    questions: tuple[ClarificationQuestion, ...],
    req_input: RequirementsInput,
) -> tuple[ClarificationQuestion, ...]:
    """Deterministically deduplicate identical questions and sort BLOCKING first."""
    answered_ids = {a.question_id for a in req_input.clarification_answers}
    seen_texts: set[str] = set()
    kept: list[ClarificationQuestion] = []
    for q in questions:
        if q.id in answered_ids:
            # Skip only exact-ID questions already answered in supplied input
            continue
        norm = " ".join(q.question.lower().split())
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        kept.append(q)

    kept.sort(
        key=lambda q: (
            0 if q.importance == QuestionImportance.BLOCKING else 1,
            q.id,
        )
    )
    return tuple(kept)


def pre_analyze_requirements_input(
    req_input: RequirementsInput,
    *,
    prior_questions: tuple[ClarificationQuestion, ...] = (),
) -> RequirementsPreAnalysis:
    """Run deterministic, side-effect-free pre-analysis on trusted RequirementsInput."""
    intent_analysis = analyze_request_intent(req_input)
    ambiguities = assess_input_ambiguities(req_input, intent_analysis)
    input_conflicts = detect_constraint_conflicts(req_input, spec=None)
    has_prior, notes = evaluate_clarification_answers(req_input, prior_questions)
    return RequirementsPreAnalysis(
        intent_analysis=intent_analysis,
        ambiguities=ambiguities,
        input_conflicts=input_conflicts,
        prior_question_context_available=has_prior,
        clarification_answer_notes=notes,
    )


def evaluate_intent_policy(
    spec: RequirementsSpecification,
    intent_analysis: IntentAnalysis,
) -> tuple[PolicyIssue, ...]:
    """Enforce intent-specific structural/policy invariants."""
    issues: list[PolicyIssue] = []
    if spec.request_intent == RequestIntent.EXPLAIN:
        active_must = [
            fr.id
            for fr in spec.functional_requirements
            if fr.priority == RequirementPriority.MUST
        ]
        if active_must:
            issues.append(
                PolicyIssue(
                    code="EXPLAIN_WITH_IMPLEMENTATION_OBLIGATIONS",
                    severity="ERROR",
                    blocking=True,
                    affected_ids=tuple(active_must),
                    description=(
                        "EXPLAIN request cannot produce active MUST implementation "
                        "requirements or grant implementation authority."
                    ),
                    recommended_resolution="Remove implementation obligations for EXPLAIN intent.",
                )
            )
    mixed_set = (intent_analysis.primary_intent, *intent_analysis.secondary_intents)
    if (
        intent_analysis.is_mixed_intent
        and spec.request_intent not in mixed_set
        and spec.request_intent == RequestIntent.CREATE_PROJECT
        and RequestIntent.FIX_BUG in mixed_set
    ):
        issues.append(
            PolicyIssue(
                code="MIXED_INTENT_UNREFLECTED",
                severity="WARNING",
                blocking=False,
                description="Input contained mixed/bug-fix intent signals alongside creation.",
            )
        )
    return tuple(issues)


def _next_question_id(existing: tuple[ClarificationQuestion, ...]) -> str:
    used = {q.id for q in existing}
    for idx in range(900, 999):
        candidate = f"Q-{idx:03d}"
        if candidate not in used:
            return candidate
    return "Q-999"


def evaluate_requirements_policy(
    spec: RequirementsSpecification,
    req_input: RequirementsInput,
    *,
    pre_analysis: RequirementsPreAnalysis | None = None,
) -> PolicyEvaluationResult:
    """Validate specification, enforce deterministic policies, and determine readiness."""
    # 1. Existing Phase 4.1 structural + source-reference validation
    validated = validate_requirements_specification(spec, source_input=req_input)
    pre = pre_analysis or pre_analyze_requirements_input(req_input)

    issues: list[PolicyIssue] = []
    conflicts = detect_constraint_conflicts(req_input, validated)
    assumptions = assess_assumptions(validated)

    for amb in pre.ambiguities:
        issues.append(
            PolicyIssue(
                code=f"AMBIGUITY_{amb.category.value}",
                severity="ERROR" if amb.blocking else "INFO",
                blocking=amb.blocking,
                sources=(amb.source_evidence,) if amb.source_evidence else (),
                description=sanitize_secret(amb.description),
                recommended_resolution=amb.recommended_resolution,
            )
        )

    for conf in conflicts:
        issues.append(
            PolicyIssue(
                code=f"CONSTRAINT_CONFLICT_{conf.conflict_type}",
                severity="ERROR" if conf.blocking else "WARNING",
                blocking=conf.blocking,
                sources=conf.sources,
                description=sanitize_secret(conf.description),
                recommended_resolution="Ask the user to resolve the conflicting constraints.",
            )
        )

    for asm_eval in assumptions:
        if asm_eval.requires_scrutiny:
            issues.append(
                PolicyIssue(
                    code=f"ASSUMPTION_{asm_eval.category.value}",
                    severity="WARNING",
                    blocking=False,
                    affected_ids=(asm_eval.assumption_id,),
                    description=asm_eval.reason,
                )
            )

    issues.extend(evaluate_intent_policy(validated, pre.intent_analysis))

    # Non-recoverable policy violations (e.g. EXPLAIN fabricating MUST obligations)
    non_recoverable = [
        i for i in issues if i.code == "EXPLAIN_WITH_IMPLEMENTATION_OBLIGATIONS"
    ]
    if non_recoverable:
        raise RequirementsPolicyError(
            non_recoverable[0].description,
            policy_issues=tuple(non_recoverable),
        )

    blocking_issues = [i for i in issues if i.blocking]
    final_spec = validated
    outcome: Literal[
        "ACCEPTED_READY",
        "ACCEPTED_NEEDS_CLARIFICATION",
        "DOWNGRADED_TO_NEEDS_CLARIFICATION",
    ]

    if validated.specification_status == SpecificationStatus.READY:
        if blocking_issues:
            # Conservative deterministic downgrade: preserve all original obligations,
            # attach blocking unresolved conditions / question, and revalidate.
            new_questions = list(validated.clarification_questions)
            new_conditions = list(validated.unresolved_conditions)
            for bi in blocking_issues:
                if bi.description not in new_conditions:
                    new_conditions.append(bi.description)
            if not any(q.importance == QuestionImportance.BLOCKING for q in new_questions):
                qid = _next_question_id(tuple(new_questions))
                new_questions.append(
                    ClarificationQuestion(
                        id=qid,
                        question=blocking_issues[0].recommended_resolution
                        or f"Please clarify: {blocking_issues[0].description}",
                        importance=QuestionImportance.BLOCKING,
                        rationale=blocking_issues[0].description,
                    )
                )
            transformed = validated.model_copy(
                update={
                    "specification_status": SpecificationStatus.NEEDS_CLARIFICATION,
                    "clarification_questions": tuple(new_questions),
                    "unresolved_conditions": tuple(new_conditions),
                }
            )
            final_spec = validate_requirements_specification(transformed, source_input=req_input)
            outcome = "DOWNGRADED_TO_NEEDS_CLARIFICATION"
        else:
            outcome = "ACCEPTED_READY"
    else:
        outcome = "ACCEPTED_NEEDS_CLARIFICATION"

    telemetry = {
        "interpreted_intent": final_spec.request_intent.value,
        "pre_analysis_primary_intent": pre.intent_analysis.primary_intent.value,
        "is_mixed_intent": pre.intent_analysis.is_mixed_intent,
        "ambiguity_count": len(pre.ambiguities),
        "blocking_ambiguity_count": sum(1 for a in pre.ambiguities if a.blocking),
        "constraint_conflict_count": len(conflicts),
        "assumption_count": len(final_spec.assumptions),
        "clarification_question_count": len(final_spec.clarification_questions),
        "policy_outcome": outcome,
        "specification_status": final_spec.specification_status.value,
    }

    return PolicyEvaluationResult(
        specification=final_spec,
        pre_analysis=pre,
        issues=tuple(issues),
        conflicts=conflicts,
        assumption_assessments=assumptions,
        policy_outcome=outcome,
        telemetry=telemetry,
    )
