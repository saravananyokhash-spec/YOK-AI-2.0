"""Execution results and evidence tracking for autonomous agent runs."""

from dataclasses import dataclass, field
from typing import Any

from yok_ai.agent.state import AgentState


@dataclass
class ToolExecutionRecord:
    """Record of an individual tool execution."""

    step: int
    tool_name: str
    arguments: dict[str, Any]
    success: bool
    output_summary: str
    error: str | None = None
    duration_seconds: float = 0.0


@dataclass
class VerificationEvidence:
    """Evidence collected to verify deliverable correctness."""

    files_created: set[str] = field(default_factory=set)
    files_modified: set[str] = field(default_factory=set)
    files_restored: set[str] = field(default_factory=set)
    pre_existing_files: set[str] = field(default_factory=set)
    behavioral_checks: list[dict[str, Any]] = field(default_factory=list)
    test_commands_run: list[str] = field(default_factory=list)
    tests_passed: bool = False
    test_exit_code: int | None = None
    test_output_summary: str = ""
    # Allowed values: TESTS_PASSED, ZERO_TESTS_COLLECTED, TEST_COLLECTION_ERROR,
    # TESTS_FAILED, TESTS_NOT_EXECUTED, NO_TEST_EVIDENCE
    test_status: str = "TESTS_NOT_EXECUTED"
    execution_commands_run: list[str] = field(default_factory=list)
    # Allowed values: PASSED, FAILED, NOT_RUN
    execution_status: str = "NOT_RUN"
    execution_exit_code: int | None = None
    # Allowed values: VERIFIED, PARTIALLY_VERIFIED, UNVERIFIED, FAILED, BLOCKED,
    # STALLED, VERIFICATION_INCOMPLETE, FILESYSTEM_VERIFIED, STATICALLY_VERIFIED,
    # GENERATED, GENERATED_WITH_WARNINGS
    verification_status: str = "UNVERIFIED"
    stalled_reason: str | None = None
    recovery_attempts: int = 0
    unverified_requirements: list[str] = field(default_factory=list)
    verified_file_hashes: dict[str, str] = field(default_factory=dict)
    files_read: dict[str, str] = field(default_factory=dict)
    requirement_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    invalid_tool_retries: int = 0
    failed_command_retries: int = 0
    text_only_retries: int = 0
    empty_response_retries: int = 0
    verification_nudges: int = 0
    contract_violations: list[str] = field(default_factory=list)
    api_verified: bool = False
    files_verified: bool = False
    contract_status: str = "UNCHECKED"
    failure_records: list[Any] = field(default_factory=list)
    planning_attempts: int = 1
    recovery_decisions: list[str] = field(default_factory=list)
    replanning_events: list[str] = field(default_factory=list)
    pending_execution_command: str | None = None
    pending_execution_mode: str = "captured"
    pending_stdin_payload: str | None = None
    authorization_blocked: bool = False
    authorization_reason: str | None = None
    authorization_source: str | None = None

    def __post_init__(self) -> None:
        if (
            self.tests_passed
            and self.test_exit_code == 0
            and self.test_status == "TESTS_NOT_EXECUTED"
        ):
            self.test_status = "TESTS_PASSED"


@dataclass
class StepDiagnosticRecord:
    """Structured diagnostic record for an individual agent reasoning step."""

    step: int
    model: str
    response_type: str  # "tool_calls", "text", "empty", "error"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_execution_outcomes: list[dict[str, Any]] = field(default_factory=list)
    recovery_counters: dict[str, int] = field(default_factory=dict)
    verification_state: str = "UNVERIFIED"
    controller_injected_instruction: bool = False
    injected_instruction_summary: str = ""
    model_followed_instruction: bool | None = None
    token_usage: dict[str, Any] = field(default_factory=dict)
    context_message_count: int = 0
    failure_category: str | None = None


@dataclass
class AgentRunResult:
    """Final outcome of an autonomous agent task execution."""

    task: str
    workspace: str
    final_state: AgentState
    step_count: int
    max_steps: int
    final_message: str = ""
    evidence: VerificationEvidence = field(default_factory=VerificationEvidence)
    tool_history: list[ToolExecutionRecord] = field(default_factory=list)
    step_diagnostics: list[StepDiagnosticRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    planner_model: str | None = None
    coder_model: str | None = None
    plan: dict[str, Any] | None = None
    checkpoint_saved: bool = False
    resumed_from_checkpoint: bool = False

    @property
    def is_success(self) -> bool:
        """True if task completed with verified deliverables."""
        return (
            self.final_state == AgentState.COMPLETED
            and self.evidence.verification_status
            in {"VERIFIED", "FILESYSTEM_OPERATIONS_VERIFIED", "ANALYZED"}
        )

    @property
    def outcome_label(self) -> str:
        """Standardized meaningful completion outcome label according to YOK AI 2.0 policy."""
        if (
            self.final_state == AgentState.COMPLETED
            and self.evidence.verification_status == "VERIFIED"
        ):
            return "COMPLETED (VERIFIED)"
        if (
            self.final_state == AgentState.COMPLETED
            and self.evidence.verification_status
            in {"STATICALLY_VERIFIED", "GENERATED", "GENERATED_WITH_WARNINGS"}
        ):
            return f"COMPLETED ({self.evidence.verification_status})"
        if (
            self.final_state == AgentState.COMPLETED
            and self.evidence.verification_status == "VERIFICATION_INCOMPLETE"
        ):
            return "COMPLETED (VERIFICATION_INCOMPLETE)"
        if self.final_state == AgentState.BLOCKED:
            return "BLOCKED (RESUMABLE)"
        if self.final_state in (
            AgentState.STOPPED,
            AgentState.STALLED,
            AgentState.INCOMPLETE,
        ):
            return "INCOMPLETE (RESUMABLE)"
        if self.final_state == AgentState.FAILED:
            return "FAILED (UNRECOVERABLE)"
        return f"{self.final_state} ({self.evidence.verification_status})"
