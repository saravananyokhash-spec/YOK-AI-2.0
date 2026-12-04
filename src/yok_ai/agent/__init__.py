"""Autonomous agent package for YOK AI 2.0."""

from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint
from yok_ai.agent.context import AgentContext
from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.failure import (
    FailureCategory,
    FailureOrigin,
    FailureRecord,
    classify_failure,
    redact_sensitive_data,
)
from yok_ai.agent.planner import PlanValidationError, TaskPlan, TaskPlanner
from yok_ai.agent.progress import ProgressCheckpoint, ProgressTracker
from yok_ai.agent.prompts import build_system_prompt
from yok_ai.agent.recovery import generate_recovery_directive
from yok_ai.agent.results import (
    AgentRunResult,
    StepDiagnosticRecord,
    ToolExecutionRecord,
    VerificationEvidence,
)
from yok_ai.agent.stagnation import StagnationDetector, StagnationReport
from yok_ai.agent.state import AgentState

__all__ = [
    "AgentContext",
    "AgentRunResult",
    "AgentState",
    "CheckpointManager",
    "FailureCategory",
    "FailureOrigin",
    "FailureRecord",
    "PlanValidationError",
    "ProgressCheckpoint",
    "ProgressTracker",
    "ReActAgent",
    "StepDiagnosticRecord",
    "StagnationDetector",
    "StagnationReport",
    "TaskCheckpoint",
    "TaskPlan",
    "TaskPlanner",
    "ToolExecutionRecord",
    "VerificationEvidence",
    "build_system_prompt",
    "classify_failure",
    "generate_recovery_directive",
    "redact_sensitive_data",
]
