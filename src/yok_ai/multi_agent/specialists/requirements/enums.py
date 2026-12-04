"""Typed domain enumerations for production requirements engineering (Phase 4.1)."""

from enum import StrEnum


class RequirementPriority(StrEnum):
    """MoSCoW priority levels for requirements.

    WONT indicates an explicitly excluded or deferred requirement for the current scope;
    it must not be treated as an active implementation obligation.
    """

    MUST = "MUST"
    SHOULD = "SHOULD"
    COULD = "COULD"
    WONT = "WONT"


class RequirementOrigin(StrEnum):
    """Provenance classification distinguishing explicit user obligations from inferences."""

    EXPLICIT = "EXPLICIT"
    INFERRED = "INFERRED"
    ASSUMED = "ASSUMED"


class RequirementCategory(StrEnum):
    """Quality and capability categories for requirements."""

    FUNCTIONAL = "FUNCTIONAL"
    PERFORMANCE = "PERFORMANCE"
    SECURITY = "SECURITY"
    RELIABILITY = "RELIABILITY"
    USABILITY = "USABILITY"
    ACCESSIBILITY = "ACCESSIBILITY"
    MAINTAINABILITY = "MAINTAINABILITY"
    COMPATIBILITY = "COMPATIBILITY"
    PRIVACY = "PRIVACY"
    OTHER = "OTHER"


class ConstraintCategory(StrEnum):
    """Categories for project constraints."""

    TECHNOLOGY = "TECHNOLOGY"
    PLATFORM = "PLATFORM"
    BUDGET = "BUDGET"
    TIME = "TIME"
    RESOURCE = "RESOURCE"
    SECURITY = "SECURITY"
    COMPLIANCE = "COMPLIANCE"
    DEPLOYMENT = "DEPLOYMENT"
    OTHER = "OTHER"


class SpecificationStatus(StrEnum):
    """Structural readiness status of a requirements specification.

    READY indicates structural validity with zero unresolved blocking clarifications.
    READY does not imply semantic correctness, user approval, or implementation completion.
    """

    READY = "READY"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"


class QuestionImportance(StrEnum):
    """Severity of a clarification question."""

    BLOCKING = "BLOCKING"
    NON_BLOCKING = "NON_BLOCKING"


class RequestIntent(StrEnum):
    """Classified software-development intent of a user request."""

    CREATE_PROJECT = "CREATE_PROJECT"
    MODIFY_PROJECT = "MODIFY_PROJECT"
    FIX_BUG = "FIX_BUG"
    ADD_FEATURE = "ADD_FEATURE"
    REFACTOR = "REFACTOR"
    EXPLAIN = "EXPLAIN"
    UNKNOWN = "UNKNOWN"


class SourceKind(StrEnum):
    """Trusted input source categories for requirement traceability."""

    USER_REQUEST = "USER_REQUEST"
    USER_CONSTRAINT = "USER_CONSTRAINT"
    PROJECT_CONTEXT = "PROJECT_CONTEXT"
    CLARIFICATION_ANSWER = "CLARIFICATION_ANSWER"
