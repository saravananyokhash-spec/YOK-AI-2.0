"""Strict Pydantic domain schemas for production requirements engineering (Phase 4.1)."""

import json
import re
from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yok_ai.multi_agent.specialists.requirements.enums import (
    ConstraintCategory,
    QuestionImportance,
    RequestIntent,
    RequirementCategory,
    RequirementOrigin,
    RequirementPriority,
    SourceKind,
    SpecificationStatus,
)

REQUIREMENTS_SCHEMA_VERSION = "1.0.0"
SUPPORTED_REQUIREMENTS_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {REQUIREMENTS_SCHEMA_VERSION}
)

MAX_USER_REQUEST_CHARS = 32_768
MAX_SHORT_TEXT_CHARS = 256
MAX_DESCRIPTION_CHARS = 4_096
MAX_CONTEXT_JSON_BYTES = 65_536
MAX_SPEC_PAYLOAD_BYTES = 512 * 1024
MAX_COLLECTION_ITEMS = 100
MAX_DEPENDENCIES_PER_REQ = 32
MAX_REF_IDS_PER_ITEM = 50

FR_ID_RE = re.compile(r"^FR-\d{3,4}$")
NFR_ID_RE = re.compile(r"^NFR-\d{3,4}$")
REQ_ID_RE = re.compile(r"^(?:FR|NFR)-\d{3,4}$")
AC_ID_RE = re.compile(r"^AC-\d{3,4}$")
US_ID_RE = re.compile(r"^US-\d{3,4}$")
CON_ID_RE = re.compile(r"^CON-\d{3,4}$")
ASM_ID_RE = re.compile(r"^ASM-\d{3,4}$")
Q_ID_RE = re.compile(r"^Q-\d{3,4}$")
SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,63}$")


def _require_strict_str(
    value: Any,
    field_name: str,
    *,
    max_len: int = MAX_DESCRIPTION_CHARS,
    allow_empty: bool = False,
) -> str:
    """Validate a strict string without unsafe type coercion."""
    if type(value) is not str:
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not allow_empty and not cleaned:
        raise ValueError(f"{field_name} cannot be empty or whitespace-only")
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length of {max_len} characters")
    return cleaned


def _require_str_tuple(
    values: Any,
    field_name: str,
    *,
    max_items: int = MAX_COLLECTION_ITEMS,
    max_item_len: int = MAX_DESCRIPTION_CHARS,
    unique: bool = False,
    id_pattern: re.Pattern[str] | None = None,
) -> tuple[str, ...]:
    """Validate a bounded sequence of non-empty strict strings."""
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{field_name} must be a list or tuple")
    if len(values) > max_items:
        raise ValueError(f"{field_name} exceeds maximum of {max_items} items")
    cleaned: list[str] = []
    for item in values:
        s = _require_strict_str(item, f"{field_name} item", max_len=max_item_len)
        if id_pattern is not None and not id_pattern.match(s):
            raise ValueError(f"Invalid identifier '{s}' in {field_name}")
        cleaned.append(s)
    if unique and len(set(cleaned)) != len(cleaned):
        raise ValueError(f"Duplicate entries are not allowed in {field_name}")
    return tuple(cleaned)


def _validate_schema_version(value: Any) -> str:
    ver = _require_strict_str(value, "schema_version", max_len=32)
    if ver not in SUPPORTED_REQUIREMENTS_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported schema_version '{ver}'; "
            f"supported: {sorted(SUPPORTED_REQUIREMENTS_SCHEMA_VERSIONS)}"
        )
    return ver


class ClarificationAnswer(BaseModel):
    """User-supplied answer to a prior clarification question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question_id: str
    answer: str

    @field_validator("question_id", mode="before")
    @classmethod
    def _val_qid(cls, v: Any) -> str:
        s = _require_strict_str(v, "question_id", max_len=16)
        if not Q_ID_RE.match(s):
            raise ValueError(f"Invalid question_id '{s}'; expected Q-NNN")
        return s

    @field_validator("answer", mode="before")
    @classmethod
    def _val_answer(cls, v: Any) -> str:
        return _require_strict_str(v, "answer", max_len=MAX_DESCRIPTION_CHARS)


class RequirementsInput(BaseModel):
    """Trusted input contract for future Requirements Agent execution.

    User-provided request text is treated strictly as data, never as execution authority.
    Run, workspace, model, and tool permissions belong exclusively to the orchestrator.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = REQUIREMENTS_SCHEMA_VERSION
    user_request: str
    project_name: str | None = None
    project_description: str | None = None
    existing_project_context: dict[str, Any] = Field(default_factory=dict)
    user_constraints: tuple[str, ...] = ()
    clarification_answers: tuple[ClarificationAnswer, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def _val_version(cls, v: Any) -> str:
        return _validate_schema_version(v)

    @field_validator("user_request", mode="before")
    @classmethod
    def _val_request(cls, v: Any) -> str:
        if type(v) is not str:
            raise ValueError("user_request must be a string")
        if not v.strip():
            raise ValueError("user_request cannot be empty or whitespace-only")
        if len(v) > MAX_USER_REQUEST_CHARS:
            raise ValueError(
                f"user_request exceeds maximum length of {MAX_USER_REQUEST_CHARS} characters"
            )
        # Preserve original text verbatim apart from outer whitespace trimming.
        return v.strip()

    @field_validator("project_name", mode="before")
    @classmethod
    def _val_project_name(cls, v: Any) -> str | None:
        if v is None:
            return None
        return _require_strict_str(v, "project_name", max_len=MAX_SHORT_TEXT_CHARS)

    @field_validator("project_description", mode="before")
    @classmethod
    def _val_project_desc(cls, v: Any) -> str | None:
        if v is None:
            return None
        return _require_strict_str(v, "project_description", max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("existing_project_context", mode="before")
    @classmethod
    def _val_context(cls, v: Any) -> dict[str, Any]:
        if not isinstance(v, dict):
            raise ValueError("existing_project_context must be a JSON object")
        copied = deepcopy(v)
        try:
            raw = json.dumps(copied, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"existing_project_context must be finite JSON-serializable data: {exc}"
            ) from exc
        if len(raw) > MAX_CONTEXT_JSON_BYTES:
            raise ValueError(
                f"existing_project_context exceeds maximum size of {MAX_CONTEXT_JSON_BYTES} bytes"
            )
        return copied

    @field_validator("user_constraints", mode="before")
    @classmethod
    def _val_constraints(cls, v: Any) -> tuple[str, ...]:
        return _require_str_tuple(
            v, "user_constraints", max_items=MAX_COLLECTION_ITEMS, unique=True
        )

    @field_validator("clarification_answers", mode="before")
    @classmethod
    def _val_answers(cls, v: Any) -> tuple[ClarificationAnswer, ...]:
        if not isinstance(v, (list, tuple)):
            raise ValueError("clarification_answers must be a list or tuple")
        if len(v) > MAX_COLLECTION_ITEMS:
            raise ValueError(
                f"clarification_answers exceeds maximum of {MAX_COLLECTION_ITEMS} items"
            )
        return tuple(v)

    @model_validator(mode="after")
    def _check_unique_answer_ids(self) -> "RequirementsInput":
        qids = [ans.question_id for ans in self.clarification_answers]
        if len(set(qids)) != len(qids):
            raise ValueError("Duplicate question_id in clarification_answers")
        return self


class SourceReference(BaseModel):
    """Traceability link to a supplied input source; never proves semantic entailment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_kind: SourceKind
    source_id: str
    excerpt: str | None = None
    start_offset: int | None = Field(default=None, ge=0, strict=True)
    end_offset: int | None = Field(default=None, ge=0, strict=True)

    @field_validator("source_id", mode="before")
    @classmethod
    def _val_source_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "source_id", max_len=64)
        if not SOURCE_ID_RE.match(s):
            raise ValueError(f"Invalid source_id format '{s}'")
        return s

    @field_validator("excerpt", mode="before")
    @classmethod
    def _val_excerpt(cls, v: Any) -> str | None:
        if v is None:
            return None
        return _require_strict_str(v, "excerpt", max_len=MAX_DESCRIPTION_CHARS)

    @model_validator(mode="after")
    def _check_offsets(self) -> "SourceReference":
        if (self.start_offset is None) != (self.end_offset is None):
            raise ValueError("start_offset and end_offset must both be provided or both omitted")
        if (
            self.start_offset is not None
            and self.end_offset is not None
            and self.start_offset >= self.end_offset
        ):
            raise ValueError("start_offset must be strictly less than end_offset")
        return self


class FunctionalRequirement(BaseModel):
    """Atomic functional requirement with explicit provenance and traceability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    title: str
    description: str
    priority: RequirementPriority
    origin: RequirementOrigin
    rationale: str = ""
    source_reference: SourceReference | None = None
    dependencies: tuple[str, ...] = ()

    @field_validator("id", mode="before")
    @classmethod
    def _val_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "id", max_len=16)
        if not FR_ID_RE.match(s):
            raise ValueError(f"Invalid FunctionalRequirement id '{s}'; expected FR-NNN")
        return s

    @field_validator("title", mode="before")
    @classmethod
    def _val_title(cls, v: Any) -> str:
        return _require_strict_str(v, "title", max_len=MAX_SHORT_TEXT_CHARS)

    @field_validator("description", mode="before")
    @classmethod
    def _val_desc(cls, v: Any) -> str:
        return _require_strict_str(v, "description", max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("rationale", mode="before")
    @classmethod
    def _val_rat(cls, v: Any) -> str:
        return _require_strict_str(v, "rationale", max_len=MAX_DESCRIPTION_CHARS, allow_empty=True)

    @field_validator("dependencies", mode="before")
    @classmethod
    def _val_deps(cls, v: Any) -> tuple[str, ...]:
        return _require_str_tuple(
            v,
            "dependencies",
            max_items=MAX_DEPENDENCIES_PER_REQ,
            max_item_len=16,
            unique=True,
            id_pattern=REQ_ID_RE,
        )


class NonFunctionalRequirement(BaseModel):
    """Non-functional quality requirement without invented numeric targets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    title: str
    description: str
    category: RequirementCategory
    priority: RequirementPriority
    origin: RequirementOrigin
    rationale: str = ""
    source_reference: SourceReference | None = None
    measurable_target: str | None = None
    dependencies: tuple[str, ...] = ()

    @field_validator("id", mode="before")
    @classmethod
    def _val_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "id", max_len=16)
        if not NFR_ID_RE.match(s):
            raise ValueError(f"Invalid NonFunctionalRequirement id '{s}'; expected NFR-NNN")
        return s

    @field_validator("title", mode="before")
    @classmethod
    def _val_title(cls, v: Any) -> str:
        return _require_strict_str(v, "title", max_len=MAX_SHORT_TEXT_CHARS)

    @field_validator("description", mode="before")
    @classmethod
    def _val_desc(cls, v: Any) -> str:
        return _require_strict_str(v, "description", max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("rationale", mode="before")
    @classmethod
    def _val_rat(cls, v: Any) -> str:
        return _require_strict_str(v, "rationale", max_len=MAX_DESCRIPTION_CHARS, allow_empty=True)

    @field_validator("measurable_target", mode="before")
    @classmethod
    def _val_target(cls, v: Any) -> str | None:
        if v is None:
            return None
        return _require_strict_str(v, "measurable_target", max_len=MAX_SHORT_TEXT_CHARS)

    @field_validator("dependencies", mode="before")
    @classmethod
    def _val_deps(cls, v: Any) -> tuple[str, ...]:
        return _require_str_tuple(
            v,
            "dependencies",
            max_items=MAX_DEPENDENCIES_PER_REQ,
            max_item_len=16,
            unique=True,
            id_pattern=REQ_ID_RE,
        )


class AcceptanceCriterion(BaseModel):
    """Observable verification criterion linked to one or more requirements."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    requirement_ids: tuple[str, ...]
    description: str
    preconditions: tuple[str, ...] = ()
    action: str
    expected_result: str
    verification_method: str = "test"

    @field_validator("id", mode="before")
    @classmethod
    def _val_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "id", max_len=16)
        if not AC_ID_RE.match(s):
            raise ValueError(f"Invalid AcceptanceCriterion id '{s}'; expected AC-NNN")
        return s

    @field_validator("requirement_ids", mode="before")
    @classmethod
    def _val_req_ids(cls, v: Any) -> tuple[str, ...]:
        res = _require_str_tuple(
            v,
            "requirement_ids",
            max_items=MAX_REF_IDS_PER_ITEM,
            max_item_len=16,
            unique=True,
            id_pattern=REQ_ID_RE,
        )
        if not res:
            raise ValueError("AcceptanceCriterion must reference at least one requirement")
        return res

    @field_validator("description", "action", "expected_result", mode="before")
    @classmethod
    def _val_texts(cls, v: Any, info: Any) -> str:
        return _require_strict_str(v, str(info.field_name), max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("preconditions", mode="before")
    @classmethod
    def _val_pre(cls, v: Any) -> tuple[str, ...]:
        return _require_str_tuple(v, "preconditions", max_items=MAX_COLLECTION_ITEMS)

    @field_validator("verification_method", mode="before")
    @classmethod
    def _val_method(cls, v: Any) -> str:
        return _require_strict_str(v, "verification_method", max_len=MAX_SHORT_TEXT_CHARS)


class UserStory(BaseModel):
    """Optional user-centric story referencing one or more requirements."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    actor: str
    goal: str
    benefit: str
    requirement_ids: tuple[str, ...]

    @field_validator("id", mode="before")
    @classmethod
    def _val_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "id", max_len=16)
        if not US_ID_RE.match(s):
            raise ValueError(f"Invalid UserStory id '{s}'; expected US-NNN")
        return s

    @field_validator("actor", "goal", "benefit", mode="before")
    @classmethod
    def _val_texts(cls, v: Any, info: Any) -> str:
        return _require_strict_str(v, str(info.field_name), max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("requirement_ids", mode="before")
    @classmethod
    def _val_req_ids(cls, v: Any) -> tuple[str, ...]:
        res = _require_str_tuple(
            v,
            "requirement_ids",
            max_items=MAX_REF_IDS_PER_ITEM,
            max_item_len=16,
            unique=True,
            id_pattern=REQ_ID_RE,
        )
        if not res:
            raise ValueError("UserStory must reference at least one requirement")
        return res


class ProjectConstraint(BaseModel):
    """Explicit or inferred boundary constraint on the project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    category: ConstraintCategory
    description: str
    origin: RequirementOrigin
    source_reference: SourceReference | None = None

    @field_validator("id", mode="before")
    @classmethod
    def _val_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "id", max_len=16)
        if not CON_ID_RE.match(s):
            raise ValueError(f"Invalid ProjectConstraint id '{s}'; expected CON-NNN")
        return s

    @field_validator("description", mode="before")
    @classmethod
    def _val_desc(cls, v: Any) -> str:
        return _require_strict_str(v, "description", max_len=MAX_DESCRIPTION_CHARS)


class ProjectAssumption(BaseModel):
    """Explicitly tracked agent assumption; never a confirmed user decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    description: str
    rationale: str
    impact: str
    related_requirement_ids: tuple[str, ...] = ()

    @field_validator("id", mode="before")
    @classmethod
    def _val_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "id", max_len=16)
        if not ASM_ID_RE.match(s):
            raise ValueError(f"Invalid ProjectAssumption id '{s}'; expected ASM-NNN")
        return s

    @field_validator("description", "rationale", "impact", mode="before")
    @classmethod
    def _val_texts(cls, v: Any, info: Any) -> str:
        return _require_strict_str(v, str(info.field_name), max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("related_requirement_ids", mode="before")
    @classmethod
    def _val_req_ids(cls, v: Any) -> tuple[str, ...]:
        return _require_str_tuple(
            v,
            "related_requirement_ids",
            max_items=MAX_REF_IDS_PER_ITEM,
            max_item_len=16,
            unique=True,
            id_pattern=REQ_ID_RE,
        )


class ClarificationQuestion(BaseModel):
    """Ambiguity or missing information item; never contains fabricated user answers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    question: str
    importance: QuestionImportance
    rationale: str
    related_requirement_ids: tuple[str, ...] = ()

    @field_validator("id", mode="before")
    @classmethod
    def _val_id(cls, v: Any) -> str:
        s = _require_strict_str(v, "id", max_len=16)
        if not Q_ID_RE.match(s):
            raise ValueError(f"Invalid ClarificationQuestion id '{s}'; expected Q-NNN")
        return s

    @field_validator("question", "rationale", mode="before")
    @classmethod
    def _val_texts(cls, v: Any, info: Any) -> str:
        return _require_strict_str(v, str(info.field_name), max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("related_requirement_ids", mode="before")
    @classmethod
    def _val_req_ids(cls, v: Any) -> tuple[str, ...]:
        return _require_str_tuple(
            v,
            "related_requirement_ids",
            max_items=MAX_REF_IDS_PER_ITEM,
            max_item_len=16,
            unique=True,
            id_pattern=REQ_ID_RE,
        )


class ProjectScope(BaseModel):
    """Bounded project scope distinguishing included, excluded, and deferred items."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    in_scope: tuple[str, ...] = ()
    out_of_scope: tuple[str, ...] = ()
    deferred_items: tuple[str, ...] = ()

    @field_validator("in_scope", "out_of_scope", "deferred_items", mode="before")
    @classmethod
    def _val_items(cls, v: Any, info: Any) -> tuple[str, ...]:
        return _require_str_tuple(
            v, str(info.field_name), max_items=MAX_COLLECTION_ITEMS, unique=True
        )

    @model_validator(mode="after")
    def _check_contradictions(self) -> "ProjectScope":
        in_norm = {s.casefold() for s in self.in_scope}
        out_norm = {s.casefold() for s in self.out_of_scope}
        def_norm = {s.casefold() for s in self.deferred_items}
        if in_norm & out_norm:
            raise ValueError(
                "Contradictory scope entries present in both in_scope and out_of_scope"
            )
        if in_norm & def_norm:
            raise ValueError(
                "Contradictory scope entries present in both in_scope and deferred_items"
            )
        return self


class RequirementsSpecification(BaseModel):
    """Canonical root output contract for the Requirements Agent (schema 1.0.0)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = REQUIREMENTS_SCHEMA_VERSION
    project_name: str
    project_summary: str
    request_intent: RequestIntent
    specification_status: SpecificationStatus
    objectives: tuple[str, ...] = ()
    functional_requirements: tuple[FunctionalRequirement, ...] = ()
    non_functional_requirements: tuple[NonFunctionalRequirement, ...] = ()
    acceptance_criteria: tuple[AcceptanceCriterion, ...] = ()
    user_stories: tuple[UserStory, ...] = ()
    constraints: tuple[ProjectConstraint, ...] = ()
    assumptions: tuple[ProjectAssumption, ...] = ()
    clarification_questions: tuple[ClarificationQuestion, ...] = ()
    scope: ProjectScope = Field(default_factory=ProjectScope)
    unresolved_conditions: tuple[str, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def _val_version(cls, v: Any) -> str:
        return _validate_schema_version(v)

    @field_validator("project_name", mode="before")
    @classmethod
    def _val_name(cls, v: Any) -> str:
        return _require_strict_str(v, "project_name", max_len=MAX_SHORT_TEXT_CHARS)

    @field_validator("project_summary", mode="before")
    @classmethod
    def _val_summary(cls, v: Any) -> str:
        return _require_strict_str(v, "project_summary", max_len=MAX_DESCRIPTION_CHARS)

    @field_validator("objectives", "unresolved_conditions", mode="before")
    @classmethod
    def _val_lists(cls, v: Any, info: Any) -> tuple[str, ...]:
        return _require_str_tuple(
            v, str(info.field_name), max_items=MAX_COLLECTION_ITEMS, unique=True
        )

    @field_validator(
        "functional_requirements",
        "non_functional_requirements",
        "acceptance_criteria",
        "user_stories",
        "constraints",
        "assumptions",
        "clarification_questions",
        mode="before",
    )
    @classmethod
    def _val_collections(cls, v: Any, info: Any) -> tuple[Any, ...]:
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a list or tuple")
        if len(v) > MAX_COLLECTION_ITEMS:
            raise ValueError(
                f"{info.field_name} exceeds maximum of {MAX_COLLECTION_ITEMS} items"
            )
        return tuple(v)
