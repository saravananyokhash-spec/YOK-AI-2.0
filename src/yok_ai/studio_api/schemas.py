"""Pydantic schemas for the YOK-AI 2.0 Studio local API."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class StructuredAgentEvent(BaseModel):
    """Extensible structured event streamed for Studio Chat, Plan, and Build runs."""

    id: str
    seq: int = 0
    timestamp: str
    agent: str
    event_type: Literal[
        "status",
        "chat_started",
        "chat_completed",
        "chat_cancelled",
        "chat_error",
        "file_read",
        "file_saved",
        "workspace_changed",
        "mode_unavailable",
        "plan_started",
        "plan_ready",
        "build_started",
        "role_routed",
        "orchestrator_dispatch",
        "planner_telemetry",
        "generation_telemetry",
        "tool_started",
        "tool_result",
        "approval_required",
        "approval_resolved",
        "file_diff",
        "terminal_line",
        "run_completed",
        "run_partial",
        "run_cancelled",
        "run_failed",
    ]
    summary: str
    phase: str = "studio"
    detail: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Backend health and metadata payload."""

    status: Literal["ok"] = "ok"
    service: str = "yok-ai-studio-api"
    version: str
    phase: str = "phase-2"
    workspace_path: str
    ollama_url: str
    configured_default_model: str


class OllamaStatusResponse(BaseModel):
    """Local Ollama daemon connectivity check."""

    connected: bool
    base_url: str
    installed_models: list[str] = Field(default_factory=list)
    error: str | None = None


class ModelSummary(BaseModel):
    """Model metadata surfaced to the Studio model selector."""

    id: str
    name: str
    provider: str = "ollama"
    is_cloud: bool = False
    installed: bool = True
    size_bytes: int | None = None
    modified_at: str | None = None
    roles: list[str] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    """Installed and configured local models."""

    models: list[ModelSummary] = Field(default_factory=list)
    default_model: str
    configured_roles: dict[str, str] = Field(default_factory=dict)
    role_assignments: dict[str, dict[str, str]] = Field(default_factory=dict)
    ollama_connected: bool
    error: str | None = None


class WorkspaceSelectRequest(BaseModel):
    """Request to switch the active workspace directory."""

    path: str = Field(..., min_length=1)


class WorkspaceInfoResponse(BaseModel):
    """Active workspace metadata."""

    workspace_path: str
    workspace_name: str
    git_branch: str | None = None
    file_count: int = 0


class DirectoryEntry(BaseModel):
    """Single directory or file entry inside a workspace folder."""

    name: str
    path: str
    kind: Literal["directory", "file"]
    size_bytes: int | None = None
    language: str | None = None


class DirectoryListResponse(BaseModel):
    """Listing for one authorized workspace directory."""

    workspace_path: str
    current_path: str
    entries: list[DirectoryEntry] = Field(default_factory=list)


class WorkspaceTreeNode(BaseModel):
    """Hierarchical workspace tree node for the Studio explorer."""

    name: str
    path: str
    kind: Literal["directory", "file"]
    language: str | None = None
    size_bytes: int | None = None
    children: list["WorkspaceTreeNode"] | None = None


WorkspaceTreeNode.model_rebuild()


class WorkspaceTreeResponse(BaseModel):
    """Complete filtered workspace tree for the Studio explorer."""

    workspace_path: str
    workspace_name: str
    git_branch: str | None = None
    truncated: bool = False
    tree: list[WorkspaceTreeNode] = Field(default_factory=list)


class FileReadResponse(BaseModel):
    """Authorized read result for a UTF-8 workspace file."""

    path: str
    content: str
    size_bytes: int
    sha256: str
    language: str


class FileSaveRequest(BaseModel):
    """Explicit user save or create request for an authorized workspace file."""

    path: str = Field(..., min_length=1)
    content: str
    explicit_user_action: bool = False
    expected_sha256: str | None = None
    create_if_missing: bool = False


class FileSaveResponse(BaseModel):
    """Result after an explicit workspace file save."""

    path: str
    size_bytes: int
    sha256: str
    saved: bool = True
    created: bool = False


class ChatMessagePayload(BaseModel):
    """Single message in a Studio chat conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequestPayload(BaseModel):
    """Read-only local Ollama chat request."""

    request_id: str | None = None
    model: str | None = None
    messages: list[ChatMessagePayload] = Field(..., min_length=1)
    attached_paths: list[str] = Field(default_factory=list)
    workspace_path: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)


class ChatResponsePayload(BaseModel):
    """Response returned by the local Ollama chat endpoint."""

    request_id: str
    model: str
    message: ChatMessagePayload
    thinking: str | None = None
    latency_seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    events: list[StructuredAgentEvent] = Field(default_factory=list)


class CancelChatResponse(BaseModel):
    """Cancellation acknowledgement for an active chat request."""

    request_id: str
    cancelled: bool


class ModeUnavailableResponse(BaseModel):
    """Explicit unavailable response for unimplemented operations."""

    mode: Literal["plan", "build"]
    available: bool = False
    detail: str
    events: list[StructuredAgentEvent] = Field(default_factory=list)


class PlanStepItem(BaseModel):
    """Checklist item surfaced from TaskPlanner."""

    id: str
    title: str
    detail: str
    phase: Literal["analyze", "plan", "code", "validate", "debug"] = "plan"
    status: Literal["pending", "active", "done", "skipped", "error"] = "pending"
    file_ref: str | None = None


class PlanSummary(BaseModel):
    """Structured plan generated in read-only Plan mode."""

    objective: str
    technology_stack: list[str] = Field(default_factory=list)
    required_files: list[str] = Field(default_factory=list)
    required_directories: list[str] = Field(default_factory=list)
    entry_point: str | None = None
    steps: list[str] = Field(default_factory=list)
    verification_criteria: list[str] = Field(default_factory=list)
    module_contracts: list[dict[str, Any]] = Field(default_factory=list)
    shared_data_contracts: list[str] = Field(default_factory=list)
    inspected_files: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checklist: list[PlanStepItem] = Field(default_factory=list)
    plan_markdown: str = ""


class PlanRequestPayload(BaseModel):
    """Read-only planning request payload."""

    prompt: str = Field(..., min_length=1)
    attached_paths: list[str] = Field(default_factory=list)


class BuildRequestPayload(BaseModel):
    """Build execution request connected to YOK-AI run_multi_model."""

    prompt: str = Field(..., min_length=1)
    approval_scope: Literal["manual", "safe-auto"] = "manual"
    max_steps: int = Field(default=40, ge=1, le=100)
    quick: bool = False
    unsaved_paths: list[str] = Field(default_factory=list)


class RunStartResponse(BaseModel):
    """Initial response when starting a Plan or Build run."""

    run_id: str
    mode: Literal["plan", "build"]
    status: str
    workspace_path: str
    events_url: str


class ApprovalRequestDetail(BaseModel):
    """Interactive operation approval request awaiting user decision."""

    approval_id: str
    run_id: str
    operation: str
    paths: list[str] = Field(default_factory=list)
    summary: str
    created_at: str


class ApprovalDecisionRequest(BaseModel):
    """User decision for a pending interactive approval."""

    approval_id: str = Field(..., min_length=1)
    approved: bool


class ApprovalDecisionResponse(BaseModel):
    """Confirmation that an approval decision was delivered."""

    run_id: str
    approval_id: str
    approved: bool
    status: str


class FileDiffSummary(BaseModel):
    """Real file diff captured from workspace execution."""

    id: str
    file_path: str
    title: str
    summary: str
    before_content: str
    after_content: str
    before_sha256: str | None = None
    after_sha256: str | None = None
    additions: int = 0
    deletions: int = 0
    commit_state: Literal["committed", "staged"] = "committed"
    status: Literal["committed", "pending", "accepted", "rejected"] = "committed"


class RunCancelResponse(BaseModel):
    """Cancellation acknowledgement while awaiting actual thread stop."""

    run_id: str
    status: str
    cancel_requested: bool
    message: str


class RunStatusResponse(BaseModel):
    """Complete snapshot of a Plan or Build run."""

    run_id: str
    mode: Literal["plan", "build"]
    status: Literal[
        "running",
        "waiting_approval",
        "stopping",
        "completed",
        "partial",
        "cancelled",
        "failed",
    ]
    workspace_path: str
    verification_status: str | None = None
    final_message: str = ""
    cancel_requested: bool = False
    read_only_enforced: bool = False
    plan: PlanSummary | None = None
    delivery: dict[str, Any] = Field(default_factory=dict)
    routes: list[dict[str, str]] = Field(default_factory=list)
    telemetry: dict[str, Any] = Field(default_factory=dict)
    diffs: list[FileDiffSummary] = Field(default_factory=list)
    pending_approval: ApprovalRequestDetail | None = None
    events: list[StructuredAgentEvent] = Field(default_factory=list)
