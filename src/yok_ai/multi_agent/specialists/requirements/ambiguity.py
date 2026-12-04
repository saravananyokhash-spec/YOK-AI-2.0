"""Deterministic ambiguity, constraint-conflict, and assumption policies (Phase 4.3)."""

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from yok_ai.multi_agent.specialists.requirements.enums import (
    RequestIntent,
    RequirementPriority,
)
from yok_ai.multi_agent.specialists.requirements.intent import IntentAnalysis
from yok_ai.multi_agent.specialists.requirements.schemas import (
    RequirementsInput,
    RequirementsSpecification,
)


class AmbiguityCategory(StrEnum):
    """Typed categories for requirements ambiguities."""

    UNKNOWN_OBJECTIVE = "UNKNOWN_OBJECTIVE"
    UNCLEAR_SCOPE = "UNCLEAR_SCOPE"
    MISSING_PROJECT_CONTEXT = "MISSING_PROJECT_CONTEXT"
    MISSING_ERROR_CONTEXT = "MISSING_ERROR_CONTEXT"
    CONFLICTING_CONSTRAINTS = "CONFLICTING_CONSTRAINTS"
    UNCLEAR_TARGET_PLATFORM = "UNCLEAR_TARGET_PLATFORM"
    UNCLEAR_USER_ROLE = "UNCLEAR_USER_ROLE"
    UNCLEAR_ACCEPTANCE_CRITERIA = "UNCLEAR_ACCEPTANCE_CRITERIA"
    UNSPECIFIED_CRITICAL_DEPENDENCY = "UNSPECIFIED_CRITICAL_DEPENDENCY"
    UNRESOLVED_USER_DECISION = "UNRESOLVED_USER_DECISION"


class AmbiguityFinding(BaseModel):
    """Structured deterministic ambiguity observation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: AmbiguityCategory
    blocking: bool
    description: str
    source_evidence: str = ""
    recommended_resolution: str = ""


class ConstraintConflict(BaseModel):
    """Conservative deterministic constraint conflict record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    conflict_type: Literal["CONFIRMED", "POTENTIAL"]
    blocking: bool
    description: str
    sources: tuple[str, ...] = ()


class AssumptionCategory(StrEnum):
    """Risk and impact classification for agent assumptions."""

    LOW_IMPACT_REVERSIBLE = "LOW_IMPACT_REVERSIBLE"
    HIGH_IMPACT_ARCHITECTURAL = "HIGH_IMPACT_ARCHITECTURAL"
    SECURITY_SENSITIVE = "SECURITY_SENSITIVE"
    COST_SENSITIVE = "COST_SENSITIVE"
    EXPLICITLY_DELEGATED = "EXPLICITLY_DELEGATED"
    UNRESOLVED_MANDATORY = "UNRESOLVED_MANDATORY"


class AssumptionAssessment(BaseModel):
    """Policy assessment of a ProjectAssumption."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assumption_id: str
    category: AssumptionCategory
    requires_scrutiny: bool
    blocking: bool = False
    reason: str


_VAGUE_APP_RE = re.compile(
    r"^\s*(?:build|create|make|develop)\s+(?:me\s+)?(?:an?|the)\s+"
    r"(?:app|application|software|project|program|tool|system)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_VAGUE_FIX_RE = re.compile(
    r"^\s*(?:fix|debug|repair)\s+(?:my|the|this)?\s*(?:code|app|bug|error|issue|program)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_DELEGATED_RE = re.compile(
    r"\b(?:you\s+(?:can|may)\s+choose|your\s+choice|"
    r"any\s+(?:framework|stack|database|language)|up\s+to\s+you|agent\s+(?:choice|decides))\b",
    re.IGNORECASE,
)
_CONDITIONAL_CLAUSE_RE = re.compile(
    r"\b(?:if|unless|when|in\s+case|provided\s+that)\b", re.IGNORECASE
)

_PYTHON_ONLY_GLOBAL_RE = re.compile(
    r"\buse\s+python\s+only\b|\bpython\s+only\b"
    r"(?!\s+(?:for|in|on)\s+(?:the\s+)?(?:backend|server|api|cli|scripts?))",
    re.IGNORECASE,
)
_NODE_TECH_RE = re.compile(
    r"\b(?:node\.js|nodejs|express\.js|typescript\s+backend)\b", re.IGNORECASE
)
_NO_DB_RE = re.compile(
    r"\b(?:do\s+not\s+use\s+(?:a\s+)?database|no\s+database|without\s+(?:a\s+)?database)\b",
    re.IGNORECASE,
)
_DB_TECH_RE = re.compile(
    r"\b(?:postgresql|postgres|mysql|sqlite|mongodb|relational\s+database|sql\s+database)\b",
    re.IGNORECASE,
)
_OFFLINE_ONLY_RE = re.compile(
    r"\b(?:entirely\s+offline|offline\s+only|must\s+work\s+(?:completely\s+)?offline|"
    r"no\s+internet)\b",
    re.IGNORECASE,
)
_CLOUD_API_RE = re.compile(
    r"\b(?:external\s+cloud\s+api|remote\s+cloud\s+api|online\s+api|requires?\s+internet|"
    r"cloud\s+api\s+at\s+runtime)\b",
    re.IGNORECASE,
)


def assess_input_ambiguities(
    req_input: RequirementsInput,
    intent_analysis: IntentAnalysis,
) -> tuple[AmbiguityFinding, ...]:
    """Deterministically detect obvious blocking/non-blocking ambiguities in input."""
    findings: list[AmbiguityFinding] = []
    text = req_input.user_request.strip()
    is_delegated = bool(_DELEGATED_RE.search(text))

    if _VAGUE_APP_RE.match(text) or (
        intent_analysis.primary_intent == RequestIntent.UNKNOWN
        and len(text.split()) <= 6
        and not req_input.existing_project_context
    ):
        findings.append(
            AmbiguityFinding(
                category=AmbiguityCategory.UNKNOWN_OBJECTIVE,
                blocking=True,
                description="User request lacks a concrete software objective or problem domain.",
                source_evidence="user_request",
                recommended_resolution="Ask what problem the application should solve.",
            )
        )

    if (
        intent_analysis.primary_intent == RequestIntent.FIX_BUG
        and _VAGUE_FIX_RE.match(text)
        and not req_input.existing_project_context
    ):
        findings.append(
            AmbiguityFinding(
                category=AmbiguityCategory.MISSING_ERROR_CONTEXT,
                blocking=True,
                description=(
                    "Bug-fix request does not identify the affected component, "
                    "observed behavior, or error."
                ),
                source_evidence="user_request",
                recommended_resolution=(
                    "Ask which component is failing and what behavior is observed vs expected."
                ),
            )
        )

    if (
        intent_analysis.primary_intent in {RequestIntent.MODIFY_PROJECT, RequestIntent.REFACTOR}
        and not req_input.existing_project_context
        and len(text.split()) <= 4
    ):
        findings.append(
            AmbiguityFinding(
                category=AmbiguityCategory.MISSING_PROJECT_CONTEXT,
                blocking=True,
                description=(
                    "Modification/refactoring request lacks target component or "
                    "existing context."
                ),
                source_evidence="user_request",
                recommended_resolution="Ask which module or behavior should be modified.",
            )
        )

    if is_delegated:
        findings.append(
            AmbiguityFinding(
                category=AmbiguityCategory.UNRESOLVED_USER_DECISION,
                blocking=False,
                description=(
                    "Technology/implementation choices were explicitly delegated "
                    "by the user."
                ),
                source_evidence="user_request",
                recommended_resolution="Preserve delegation for Architect Agent without blocking.",
            )
        )

    return tuple(findings)


def detect_constraint_conflicts(
    req_input: RequirementsInput,
    spec: RequirementsSpecification | None = None,
) -> tuple[ConstraintConflict, ...]:
    """Conservatively detect confirmed or potential constraint conflicts."""
    statements: list[tuple[str, str]] = [("user_request", req_input.user_request)]
    for idx, c in enumerate(req_input.user_constraints):
        statements.append((f"constraint:{idx}", c))
    for ans in req_input.clarification_answers:
        statements.append((f"answer:{ans.question_id}", ans.answer))

    if spec is not None:
        for con in spec.constraints:
            statements.append((con.id, con.description))
        for fr in spec.functional_requirements:
            if fr.priority != RequirementPriority.WONT:
                statements.append((fr.id, f"{fr.title} {fr.description}"))
        for nfr in spec.non_functional_requirements:
            if nfr.priority != RequirementPriority.WONT:
                statements.append((nfr.id, f"{nfr.title} {nfr.description}"))

    conflicts: list[ConstraintConflict] = []

    def _find_matches(pattern: re.Pattern[str]) -> list[tuple[str, str, bool]]:
        hits: list[tuple[str, str, bool]] = []
        for src_id, text in statements:
            if pattern.search(text):
                is_cond = bool(_CONDITIONAL_CLAUSE_RE.search(text))
                hits.append((src_id, text, is_cond))
        return hits

    # 1. Global Python-only vs Node.js/JS backend
    py_only_hits = _find_matches(_PYTHON_ONLY_GLOBAL_RE)
    node_hits = _find_matches(_NODE_TECH_RE)
    if py_only_hits and node_hits:
        is_cond = any(h[2] for h in py_only_hits + node_hits)
        conflicts.append(
            ConstraintConflict(
                conflict_type="POTENTIAL" if is_cond else "CONFIRMED",
                blocking=not is_cond,
                description=(
                    "Conflicting technology constraints: Python-only vs Node.js/JS backend."
                ),
                sources=tuple(dict.fromkeys([h[0] for h in py_only_hits + node_hits])),
            )
        )

    # 2. No-database vs mandatory database technology
    no_db_hits = _find_matches(_NO_DB_RE)
    db_hits = _find_matches(_DB_TECH_RE)
    if no_db_hits and db_hits:
        is_cond = any(h[2] for h in no_db_hits + db_hits)
        conflicts.append(
            ConstraintConflict(
                conflict_type="POTENTIAL" if is_cond else "CONFIRMED",
                blocking=not is_cond,
                description=(
                    "Conflicting persistence constraints: no database allowed vs database required."
                ),
                sources=tuple(dict.fromkeys([h[0] for h in no_db_hits + db_hits])),
            )
        )

    # 3. Entirely offline vs mandatory runtime cloud/external API
    offline_hits = _find_matches(_OFFLINE_ONLY_RE)
    cloud_hits = _find_matches(_CLOUD_API_RE)
    if offline_hits and cloud_hits:
        is_cond = any(h[2] for h in offline_hits + cloud_hits)
        conflicts.append(
            ConstraintConflict(
                conflict_type="POTENTIAL" if is_cond else "CONFIRMED",
                blocking=not is_cond,
                description=(
                    "Conflicting connectivity constraints: offline-only vs runtime "
                    "external/cloud API."
                ),
                sources=tuple(dict.fromkeys([h[0] for h in offline_hits + cloud_hits])),
            )
        )

    return tuple(conflicts)


def assess_assumptions(spec: RequirementsSpecification) -> tuple[AssumptionAssessment, ...]:
    """Classify assumptions into low-impact, high-impact, security, cost, or delegated."""
    assessments: list[AssumptionAssessment] = []
    for asm in spec.assumptions:
        text = f"{asm.description} {asm.rationale} {asm.impact}".lower()
        if any(k in text for k in ("aws", "gcp", "azure", "paid", "cloud deployment", "hosted")):
            assessments.append(
                AssumptionAssessment(
                    assumption_id=asm.id,
                    category=AssumptionCategory.COST_SENSITIVE,
                    requires_scrutiny=True,
                    blocking=False,
                    reason=(
                        "Cost-sensitive cloud or paid service assumption requires "
                        "explicit user confirmation."
                    ),
                )
            )
        elif any(
            k in text
            for k in (
                "oauth",
                "password",
                "pii",
                "personal data",
                "delete permanently",
                "authentication",
            )
        ):
            assessments.append(
                AssumptionAssessment(
                    assumption_id=asm.id,
                    category=AssumptionCategory.SECURITY_SENSITIVE,
                    requires_scrutiny=True,
                    blocking=False,
                    reason=(
                        "Security-sensitive assumption cannot grant permissions or "
                        "imply user approval."
                    ),
                )
            )
        elif any(
            k in text
            for k in ("postgresql", "mysql", "replace architecture", "external api", "microservice")
        ):
            assessments.append(
                AssumptionAssessment(
                    assumption_id=asm.id,
                    category=AssumptionCategory.HIGH_IMPACT_ARCHITECTURAL,
                    requires_scrutiny=True,
                    blocking=False,
                    reason=(
                        "High-impact architectural assumption should remain visible for "
                        "Architect/User review."
                    ),
                )
            )
        elif "delegated" in text:
            assessments.append(
                AssumptionAssessment(
                    assumption_id=asm.id,
                    category=AssumptionCategory.EXPLICITLY_DELEGATED,
                    requires_scrutiny=False,
                    blocking=False,
                    reason="Explicitly delegated choice preserved for Architect Agent.",
                )
            )
        else:
            assessments.append(
                AssumptionAssessment(
                    assumption_id=asm.id,
                    category=AssumptionCategory.LOW_IMPACT_REVERSIBLE,
                    requires_scrutiny=False,
                    blocking=False,
                    reason="Low-impact reversible assumption.",
                )
            )
    return tuple(assessments)
