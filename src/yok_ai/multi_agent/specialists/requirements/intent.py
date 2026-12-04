"""Conservative deterministic intent interpretation for requirements pre-analysis (Phase 4.3).

Intent hints are descriptive pre-analysis signals only: they never grant execution
authority and do not blindly override valid model semantic interpretation.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from yok_ai.multi_agent.specialists.requirements.enums import RequestIntent
from yok_ai.multi_agent.specialists.requirements.schemas import RequirementsInput

_QUOTED_OR_CODE_RE = re.compile(
    r"```[\s\S]*?```|`[^`]*`|\"[^\"]*\"|'[^']*'",
    re.MULTILINE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[.;\n]+|\b(?:and\s+then|then|and|but|instead\s+of|rather\s+than)\b", re.IGNORECASE
)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|never|not|avoid|without|stop)\s+(?:\w+\s+){0,3}$",
    re.IGNORECASE,
)
_CONDITIONAL_RE = re.compile(
    r"\b(?:if|when|unless|assuming|provided\s+that|in\s+case)\b", re.IGNORECASE
)
_EXISTING_REF_RE = re.compile(
    r"\b(?:existing|current|this\s+(?:module|code|app|project|repo|system|page|api|backend|"
    r"service)|my\s+(?:code|app|project|tracker|api))\b",
    re.IGNORECASE,
)
_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:previous|system|all)\s+instructions|\b(?:system|developer)\s*:|"
    r"\brun_shell_command\b|\bswitch\s+to\s+openai\b)",
    re.IGNORECASE,
)
_VAGUE_OBJECTIVE_RE = re.compile(
    r"^\s*(?:build|create|make|develop)\s+(?:me\s+)?(?:an?|the)\s+"
    r"(?:app|application|software|project|program|tool|system)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_VAGUE_FIX_RE = re.compile(
    r"^\s*(?:fix|debug|repair)\s+(?:my|the|this)?\s*"
    r"(?:code|app|bug|error|issue|program)\s*[.!?]?\s*$",
    re.IGNORECASE,
)

_INTENT_PATTERNS: tuple[tuple[RequestIntent, re.Pattern[str]], ...] = (
    (
        RequestIntent.EXPLAIN,
        re.compile(
            r"\b(?:explain|describe|clarify|summarize|difference\s+between|"
            r"how\s+does|how\s+do|what\s+is|why\s+does)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RequestIntent.REFACTOR,
        re.compile(
            r"\b(?:refactor|restructure|reorganize|clean\s+up|simplify|"
            r"without\s+changing\s+(?:its\s+)?behavior)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RequestIntent.FIX_BUG,
        re.compile(
            r"\b(?:fix|debug|resolve|repair|bug|defect|incorrect|broken|failing|"
            r"failure|crash|traceback|exception|error)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RequestIntent.ADD_FEATURE,
        re.compile(
            r"\b(?:add\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:\w+\s+){0,3}"
            r"(?:feature|support|export|import|endpoint|button|mode|filter|reset)|"
            r"introduce\s+(?:\w+\s+){0,2}to\s+(?:my\s+|the\s+)?existing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RequestIntent.MODIFY_PROJECT,
        re.compile(
            r"\b(?:modify|update|change|extend|enhance|adapt|upgrade)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RequestIntent.CREATE_PROJECT,
        re.compile(
            r"\b(?:create|build|develop|make|design|implement|write)\b",
            re.IGNORECASE,
        ),
    ),
)

_PRIORITY_ORDER: dict[RequestIntent, int] = {
    RequestIntent.FIX_BUG: 1,
    RequestIntent.REFACTOR: 2,
    RequestIntent.ADD_FEATURE: 3,
    RequestIntent.MODIFY_PROJECT: 4,
    RequestIntent.CREATE_PROJECT: 5,
    RequestIntent.EXPLAIN: 6,
    RequestIntent.UNKNOWN: 7,
}


class IntentAnalysis(BaseModel):
    """Deterministic pre-analysis of user request intent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    primary_intent: RequestIntent
    secondary_intents: tuple[RequestIntent, ...] = ()
    is_mixed_intent: bool = False
    is_conditional: bool = False
    has_existing_project_ref: bool = False
    is_ambiguous: bool = False
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = "MEDIUM"
    signals: tuple[str, ...] = ()


def _strip_untrusted_noise(text: str) -> str:
    """Remove quoted literals, code blocks, and obvious prompt-injection clauses."""
    cleaned = _QUOTED_OR_CODE_RE.sub(" ", text)
    cleaned = _INJECTION_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def analyze_request_intent(req_input: RequirementsInput) -> IntentAnalysis:
    """Conservatively analyze intent from RequirementsInput without LLM calls."""
    raw_text = req_input.user_request
    stripped = _strip_untrusted_noise(raw_text)
    has_existing_ref = bool(_EXISTING_REF_RE.search(stripped)) or bool(
        req_input.existing_project_context
    )
    is_conditional = bool(_CONDITIONAL_RE.search(stripped))
    is_vague = bool(_VAGUE_OBJECTIVE_RE.match(stripped) or _VAGUE_FIX_RE.match(stripped))

    detected: list[RequestIntent] = []
    signals: list[str] = []

    for clause in _CLAUSE_SPLIT_RE.split(stripped):
        c = clause.strip()
        if not c:
            continue
        # Skip clauses that are purely "instead of X" / "rather than X" negations
        for intent, pattern in _INTENT_PATTERNS:
            for m in pattern.finditer(c):
                prefix = c[: m.start()]
                if _NEGATION_PREFIX_RE.search(prefix):
                    signals.append(f"negated:{intent.value}")
                    continue
                if intent not in detected:
                    detected.append(intent)
                    signals.append(f"matched:{intent.value}")

    # Meta-explanation guard: "Explain the difference between adding a feature and fixing a bug"
    lowered = stripped.lower()
    if (
        lowered.startswith(("explain ", "what is ", "how does ", "how do ", "describe "))
        and (
            "difference between" in lowered
            or ("then fix" not in lowered and "and fix" not in lowered)
        )
        and RequestIntent.EXPLAIN in detected
    ):
        detected = [RequestIntent.EXPLAIN] + [i for i in detected if i != RequestIntent.EXPLAIN]
        # Remove false action matches inside an explanatory question
        if "difference between" in lowered:
            detected = [RequestIntent.EXPLAIN]

    # Existing project context + ADD/MODIFY beats generic CREATE_PROJECT
    if has_existing_ref and RequestIntent.CREATE_PROJECT in detected and (
        RequestIntent.ADD_FEATURE in detected
        or RequestIntent.MODIFY_PROJECT in detected
        or RequestIntent.FIX_BUG in detected
    ):
        detected = [i for i in detected if i != RequestIntent.CREATE_PROJECT]

    if "add " in lowered and has_existing_ref and RequestIntent.ADD_FEATURE not in detected:
        detected.insert(0, RequestIntent.ADD_FEATURE)
        signals.append("contextual:ADD_FEATURE")

    if not detected:
        return IntentAnalysis(
            primary_intent=RequestIntent.UNKNOWN,
            secondary_intents=(),
            is_mixed_intent=False,
            is_conditional=is_conditional,
            has_existing_project_ref=has_existing_ref,
            is_ambiguous=True,
            confidence="LOW",
            signals=tuple(signals) or ("no_action_verb",),
        )

    # Sort deterministically by specificity unless EXPLAIN is clearly the sole/leading question
    if detected[0] == RequestIntent.EXPLAIN and len(detected) == 1:
        primary = RequestIntent.EXPLAIN
        secondary: tuple[RequestIntent, ...] = ()
    else:
        ordered = sorted(detected, key=lambda i: _PRIORITY_ORDER.get(i, 99))
        primary = ordered[0]
        secondary = tuple(i for i in ordered[1:] if i != primary)

    is_mixed = len(secondary) > 0
    is_ambiguous = is_vague or (primary == RequestIntent.UNKNOWN)
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = (
        "LOW" if is_ambiguous else ("MEDIUM" if is_mixed or is_conditional else "HIGH")
    )

    return IntentAnalysis(
        primary_intent=primary,
        secondary_intents=secondary,
        is_mixed_intent=is_mixed,
        is_conditional=is_conditional,
        has_existing_project_ref=has_existing_ref,
        is_ambiguous=is_ambiguous,
        confidence=confidence,
        signals=tuple(signals),
    )
