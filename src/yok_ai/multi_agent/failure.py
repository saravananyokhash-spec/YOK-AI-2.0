"""Typed, fail-closed recovery classification. Text never authorizes replay."""

from asyncio import CancelledError
from enum import StrEnum
from typing import Any

from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from pydantic import BaseModel, ConfigDict, ValidationError

from yok_ai.llm.exceptions import (
    AuthenticationError,
    CloudInferenceNotPermittedError,
    LLMError,
    QuotaExceededError,
    StructuredOutputError,
    TokenExhaustionError,
    TokenRepeatError,
    sanitize_secret,
)
from yok_ai.multi_agent.budget import (
    ExecutionStoppedError,
    ToolAuthorizationError,
    WorkflowBudgetExceededError,
)
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status
from yok_ai.multi_agent.workflow import WorkflowValidationError
from yok_ai.tools.sandbox import WorkspaceSecurityError


class ContextTransactionError(WorkflowValidationError):
    """Failure to validate or atomically publish provisional context."""


class FailureCategory(StrEnum):
    TRANSIENT_PROVIDER = "TRANSIENT_PROVIDER"
    TOKEN_REPEAT = "TOKEN_REPEAT"
    PERMANENT_PROVIDER = "PERMANENT_PROVIDER"
    AUTHENTICATION = "AUTHENTICATION"
    AUTHORIZATION = "AUTHORIZATION"
    TOOL_AUTHORIZATION = "TOOL_AUTHORIZATION"
    CLOUD_QUOTA_EXHAUSTION = "CLOUD_QUOTA_EXHAUSTION"
    WORKFLOW_BUDGET_EXHAUSTION = "WORKFLOW_BUDGET_EXHAUSTION"
    INVALID_STRUCTURED_OUTPUT = "INVALID_STRUCTURED_OUTPUT"
    INVALID_AGENT_RESULT = "INVALID_AGENT_RESULT"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"
    CONTEXT_TRANSACTION_FAILURE = "CONTEXT_TRANSACTION_FAILURE"
    TIMEOUT = "TIMEOUT"
    WORKFLOW_TIMEOUT = "WORKFLOW_TIMEOUT"
    CANCELLATION = "CANCELLATION"
    WORKFLOW_CANCELLATION = "WORKFLOW_CANCELLATION"
    UNEXPECTED_EXCEPTION = "UNEXPECTED_EXCEPTION"


class FailureClassification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    category: FailureCategory
    is_retry_eligible: bool
    sanitized_reason: str


def classify_failure(exc_or_error: Any, status: Status | None = None) -> FailureClassification:
    exc = exc_or_error
    eligible = False
    if isinstance(exc, ExecutionStoppedError):
        category = (
            (
                FailureCategory.WORKFLOW_CANCELLATION
                if exc.cancelled
                else FailureCategory.WORKFLOW_TIMEOUT
            )
            if exc.scope == "workflow"
            else (FailureCategory.CANCELLATION if exc.cancelled else FailureCategory.TIMEOUT)
        )
    elif isinstance(exc, WorkspaceSecurityError):
        category = FailureCategory.SECURITY_VIOLATION
    elif isinstance(exc, ToolAuthorizationError):
        category = FailureCategory.TOOL_AUTHORIZATION
    elif isinstance(exc, AuthenticationError) or (
        isinstance(exc, LLMError) and exc.status_code == 401
    ):
        category = FailureCategory.AUTHENTICATION
    elif isinstance(exc, (CloudInferenceNotPermittedError, PermissionError)) or (
        isinstance(exc, LLMError) and exc.status_code == 403
    ):
        category = FailureCategory.AUTHORIZATION
    elif isinstance(exc, QuotaExceededError):
        category = FailureCategory.CLOUD_QUOTA_EXHAUSTION
    elif isinstance(exc, WorkflowBudgetExceededError):
        category = FailureCategory.WORKFLOW_BUDGET_EXHAUSTION
    elif isinstance(exc, ContextTransactionError):
        category = FailureCategory.CONTEXT_TRANSACTION_FAILURE
    elif isinstance(exc, TokenExhaustionError):
        category = FailureCategory.PERMANENT_PROVIDER
    elif isinstance(exc, TokenRepeatError):
        category, eligible = FailureCategory.TOKEN_REPEAT, True
    elif isinstance(exc, (JsonSchemaValidationError, StructuredOutputError)):
        category = FailureCategory.INVALID_STRUCTURED_OUTPUT
    elif isinstance(exc, LLMError):
        eligible = exc.retryable is True
        category = (
            FailureCategory.TRANSIENT_PROVIDER if eligible else FailureCategory.PERMANENT_PROVIDER
        )
    elif isinstance(exc, (CancelledError, KeyboardInterrupt)) or status == Status.CANCELLED:
        category = FailureCategory.CANCELLATION
    elif isinstance(exc, TimeoutError) or status == Status.TIMEOUT:
        category = FailureCategory.TIMEOUT
    elif isinstance(exc, (WorkflowValidationError, ValidationError)):
        category = FailureCategory.INVALID_AGENT_RESULT
    else:
        category = FailureCategory.UNEXPECTED_EXCEPTION
    # Wrapped sandbox errors retain their typed cause through compatibility wrappers.
    if isinstance(exc, BaseException) and isinstance(exc.__cause__, WorkspaceSecurityError):
        category, eligible = FailureCategory.SECURITY_VIOLATION, False
    return FailureClassification(
        category=category,
        is_retry_eligible=eligible,
        sanitized_reason=sanitize_secret(str(exc or "Unknown execution failure"))[:4000],
    )
