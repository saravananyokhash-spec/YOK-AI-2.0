"""Real Phase 2 Plan & Build run orchestration, SSE streaming, approvals, and diffs."""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from yok_ai.agent.controller import extract_task_requirements
from yok_ai.agent.multi_model import (
    MultiModelResult,
    RoleClient,
    fingerprint,
    normalize_workspace_rel_path,
    run_multi_model,
)
from yok_ai.agent.planner import (
    TaskPlan,
    TaskPlanner,
    validate_and_reconcile_plan,
)
from yok_ai.agent.state import AgentState
from yok_ai.config import YokConfig, resolve_role_model
from yok_ai.execution_control import active_execution
from yok_ai.llm.exceptions import (
    CloudInferenceNotPermittedError,
    LLMError,
    sanitize_secret,
)
from yok_ai.llm.registry import ModelRouter, create_default_registry
from yok_ai.multi_agent.budget import ExecutionBudget
from yok_ai.multi_agent.workflow import WorkflowLimits, WorkflowTask
from yok_ai.studio_api.schemas import (
    ApprovalDecisionResponse,
    ApprovalRequestDetail,
    BuildRequestPayload,
    FileDiffSummary,
    PlanRequestPayload,
    PlanStepItem,
    PlanSummary,
    RunCancelResponse,
    RunStartResponse,
    RunStatusResponse,
    StructuredAgentEvent,
)
from yok_ai.studio_api.security import validate_studio_shell_command
from yok_ai.tools.base import BaseTool, ToolContext, ToolResult
from yok_ai.tools.mvp import (
    IGNORED,
    MAX_FILE_BYTES,
    Approval,
    create_mvp_registry,
    entries,
    protected,
    safe_path,
)
from yok_ai.tools.sandbox import WorkspaceSecurityError

STUDIO_HIDDEN_DIRS = frozenset(
    {
        ".mvp",
        ".mvp_cache",
        ".checkpoint",
        ".checkpoints",
        ".mypy_cache",
        ".cache",
        ".tox",
        ".nox",
        ".eggs",
        ".parcel-cache",
        ".vite",
        ".turbo",
    }
)

TERMINAL_RUN_STATUSES = frozenset({"completed", "partial", "cancelled", "failed"})
SOURCE_EXTS = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".html",
        ".htm",
        ".css",
        ".json",
        ".toml",
        ".md",
        ".yaml",
        ".yml",
        ".sql",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class StudioConflictRunError(Exception):
    """Raised when a conflicting run is already active in a workspace."""


class StudioRunNotFoundError(Exception):
    """Raised when a run ID or approval ID is unknown."""


class StudioCancellableRouter(ModelRouter):
    """ModelRouter subclass that enforces local-only inference and cooperative cancellation."""

    def __init__(
        self,
        registry: Any,
        config: YokConfig,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__(registry, config)
        self._cancel_event = cancel_event

    def route(
        self,
        model: str | None = None,
        provider: str | None = None,
        is_cloud: bool = False,
    ) -> tuple[Any, str]:
        if self._cancel_event.is_set():
            raise LLMError("Execution cancelled by user.")
        if is_cloud or (provider and provider.strip().lower() != "ollama"):
            raise CloudInferenceNotPermittedError(
                "Cloud inference is disabled in Studio Phase 2; local Ollama only.",
                provider=provider or "cloud",
                model=model or "",
            )
        prov, chosen_model = super().route(model=model, provider="ollama", is_cloud=False)
        if getattr(prov, "is_cloud", False):
            raise CloudInferenceNotPermittedError(
                "Cloud provider rejected by Studio local-only policy.",
                provider=getattr(prov, "provider_id", "cloud"),
                model=chosen_model,
            )
        return prov, chosen_model

    def chat(self, request: Any, allow_fallback: bool = True) -> Any:
        if self._cancel_event.is_set():
            raise LLMError("Execution cancelled by user.")
        response = super().chat(request, allow_fallback=False)
        if self._cancel_event.is_set():
            raise LLMError("Execution cancelled by user.")
        return response


class StudioRestrictedCommandTool(BaseTool):
    """Guarded command runner blocking unrestricted shells and generated-app launches."""

    def __init__(self, approve: Approval, cancel_event: threading.Event) -> None:
        self._approve = approve
        self._cancel_event = cancel_event

    @property
    def name(self) -> str:
        return "run_shell_command"

    @property
    def description(self) -> str:
        return (
            "Run an explicitly approved non-launching verification command "
            "(pytest, unittest, py_compile, node --check) inside the workspace."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        from yok_ai.tools.command_utils import STANDARD_COMMAND_PARAMETERS

        return STANDARD_COMMAND_PARAMETERS

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        from yok_ai.tools.command_utils import (
            build_isolated_command_env,
            execute_bounded_argv,
            resolve_permitted_executable,
            resolve_workspace_working_dir,
            split_command_tokens,
        )

        if self._cancel_event.is_set():
            return ToolResult(
                success=False,
                error="Execution cancelled by user.",
                metadata={"failure_category": "cancelled"},
            )
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return ToolResult(
                success=False,
                error="Invalid tool arguments: 'command' must be a non-empty string.",
                metadata={"failure_category": "invalid_arguments"},
            )
        command = command.strip()
        raw_mode = str(arguments.get("execution_mode") or "captured").strip().lower()
        if raw_mode == "interactive":
            return ToolResult(
                success=False,
                error="Interactive execution mode is disabled in Studio automated builds.",
                metadata={
                    "failure_category": "invalid_arguments",
                    "restricted_command_blocked": True,
                },
            )
        allowed, reason = validate_studio_shell_command(command)
        if not allowed:
            return ToolResult(
                success=False,
                error=reason,
                metadata={
                    "restricted_command_blocked": True,
                    "failure_category": "unsupported_command",
                },
            )
        if not self._approve("command", (command,)):
            return ToolResult(
                success=False,
                error="Command execution denied by user.",
                metadata={
                    "authorized": False,
                    "approval_denied": True,
                    "failure_category": "authorization_denied",
                },
            )
        try:
            argv = split_command_tokens(command)
        except ValueError as exc:
            return ToolResult(
                success=False,
                error=f"Malformed command syntax: {exc}",
                metadata={"failure_category": "invalid_arguments", "authorized": True},
            )
        cwd, cwd_cat, cwd_err = resolve_workspace_working_dir(
            context.workspace, arguments.get("working_directory") or arguments.get("cwd")
        )
        if cwd is None:
            return ToolResult(
                success=False,
                error=cwd_err or "Invalid working directory.",
                metadata={
                    "failure_category": cwd_cat or "invalid_working_directory",
                    "authorized": True,
                },
            )
        allowed_stems = frozenset({"python", "python3", "py", "pytest", "py.test", "node"})
        resolved_argv, res_cat, res_err = resolve_permitted_executable(
            argv, context.workspace, allowed_stems=allowed_stems
        )
        if resolved_argv is None:
            return ToolResult(
                success=False,
                error=res_err or "Command executable unavailable.",
                metadata={
                    "failure_category": res_cat or "executable_not_found",
                    "authorized": True,
                    "cwd": str(cwd),
                },
            )
        timeout_arg = arguments.get("timeout_seconds")
        if timeout_arg is None:
            timeout_arg = arguments.get("timeout")
        timeout = min(
            30.0,
            max(0.5, float(timeout_arg if timeout_arg is not None else (context.timeout or 20.0))),
        )
        stdin_val = arguments.get("stdin_data")
        if stdin_val is None:
            stdin_val = arguments.get("stdin")
        if stdin_val is None:
            stdin_val = arguments.get("input")
        stdin_text = str(stdin_val) if stdin_val is not None else None
        env = build_isolated_command_env(resolved_argv[0], inherit_pythonpath=True)
        outcome = execute_bounded_argv(
            resolved_argv,
            cwd=cwd,
            env=env,
            stdin_text=stdin_text,
            timeout=timeout,
            cancel_event=self._cancel_event,
            max_output_bytes=200_000,
        )
        combined = "\n".join(p for p in (outcome.stdout, outcome.stderr) if p).strip()[:6000]
        return ToolResult(
            success=outcome.success,
            output=combined,
            error=outcome.error,
            metadata={
                "exit_code": outcome.exit_code,
                "failure_category": outcome.failure_category,
                "resolved_executable": outcome.resolved_executable,
                "cwd": outcome.cwd,
                "has_stdout": bool(outcome.stdout.strip()),
                "has_stderr": bool(outcome.stderr.strip()),
                "timed_out": outcome.timed_out,
                "authorized": True,
                "isolated": False,
            },
        )


@dataclass
class StudioRunRecord:
    """Thread-safe live state for one Studio Plan or Build execution."""

    run_id: str
    mode: str
    workspace: Path
    prompt: str
    status: str = "running"
    verification_status: str | None = None
    final_message: str = ""
    cancel_requested: bool = False
    read_only_enforced: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[StructuredAgentEvent] = field(default_factory=list)
    next_seq: int = 1
    plan: PlanSummary | None = None
    delivery: dict[str, Any] = field(default_factory=dict)
    routes: list[dict[str, str]] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    diffs: list[FileDiffSummary] = field(default_factory=list)
    thread: threading.Thread | None = None
    providers_ref: Any = None
    role_client_ref: RoleClient | None = None
    pending_approval: ApprovalRequestDetail | None = None
    approval_event: threading.Event | None = None
    approval_decision: bool | None = None

    def emit(
        self,
        agent: str,
        event_type: str,
        summary: str,
        *,
        phase: str | None = None,
        detail: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> StructuredAgentEvent:
        with self.cond:
            evt = StructuredAgentEvent(
                id=f"evt-{self.run_id[-6:]}-{self.next_seq}",
                seq=self.next_seq,
                timestamp=_utc_now_iso(),
                agent=agent,
                event_type=event_type,  # type: ignore[arg-type]
                summary=summary,
                phase=phase or self.mode,
                detail=detail,
                data=data or {},
            )
            self.next_seq += 1
            self.events.append(evt)
            self.cond.notify_all()
            return evt

    def finish(
        self,
        *,
        status: str,
        event_type: str,
        summary: str,
        verification_status: str | None = None,
        final_message: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        with self.cond:
            self.status = status
            if verification_status is not None:
                self.verification_status = verification_status
            if final_message is not None:
                self.final_message = final_message
            self.pending_approval = None
            evt = StructuredAgentEvent(
                id=f"evt-{self.run_id[-6:]}-{self.next_seq}",
                seq=self.next_seq,
                timestamp=_utc_now_iso(),
                agent="Studio Coordinator",
                event_type=event_type,  # type: ignore[arg-type]
                summary=summary,
                phase=self.mode,
                detail=self.final_message or None,
                data=data or {},
            )
            self.next_seq += 1
            self.events.append(evt)
            self.cond.notify_all()

    def snapshot(self) -> RunStatusResponse:
        with self.cond:
            return RunStatusResponse(
                run_id=self.run_id,
                mode=self.mode,  # type: ignore[arg-type]
                status=self.status,  # type: ignore[arg-type]
                workspace_path=str(self.workspace),
                verification_status=self.verification_status,
                final_message=self.final_message,
                cancel_requested=self.cancel_requested,
                read_only_enforced=self.read_only_enforced,
                plan=self.plan,
                delivery=dict(self.delivery),
                routes=list(self.routes),
                telemetry=dict(self.telemetry),
                diffs=list(self.diffs),
                pending_approval=self.pending_approval,
                events=list(self.events),
            )


def _snapshot_workspace_texts(workspace: Path) -> dict[str, tuple[str, str]]:
    """Capture workspace-relative UTF-8 files (sha256, content) excluding internal dirs."""
    snap: dict[str, tuple[str, str]] = {}
    root = workspace.resolve()
    try:
        for item in entries(root):
            if not item.is_file():
                continue
            rel_obj = item.relative_to(root)
            if any(
                part in IGNORED or part in STUDIO_HIDDEN_DIRS or protected(part)
                for part in rel_obj.parts
            ):
                continue
            try:
                raw = item.read_bytes()
            except OSError:
                continue
            if len(raw) > MAX_FILE_BYTES or b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            snap[rel_obj.as_posix()] = (digest, text)
    except (OSError, WorkspaceSecurityError):
        pass
    return snap


def _compute_committed_diffs(
    before: dict[str, tuple[str, str]],
    after: dict[str, tuple[str, str]],
) -> list[FileDiffSummary]:
    """Build real committed file diffs between pre-run and post-run workspace snapshots."""
    diffs: list[FileDiffSummary] = []
    for path in sorted(before.keys() | after.keys()):
        before_entry = before.get(path)
        after_entry = after.get(path)
        if before_entry == after_entry:
            continue
        before_sha, before_text = before_entry if before_entry else (None, "")
        after_sha, after_text = after_entry if after_entry else (None, "")
        old_lines = before_text.splitlines()
        new_lines = after_text.splitlines()
        additions = 0
        deletions = 0
        for line in difflib.unified_diff(old_lines, new_lines, lineterm="", n=0):
            if line.startswith(("+++", "---", "@@")):
                continue
            if line.startswith("+"):
                additions += 1
            elif line.startswith("-"):
                deletions += 1

        if before_entry is None:
            title = f"Created {path}"
            summary = f"New file (+{additions} lines)"
        elif after_entry is None:
            title = f"Deleted {path}"
            summary = f"Removed file (-{deletions} lines)"
        else:
            title = f"Modified {path}"
            summary = f"+{additions} / -{deletions} lines"

        diffs.append(
            FileDiffSummary(
                id=f"diff-{hashlib.sha256(path.encode()).hexdigest()[:10]}-{uuid.uuid4().hex[:6]}",
                file_path=path,
                title=title,
                summary=summary,
                before_content=before_text,
                after_content=after_text,
                before_sha256=before_sha,
                after_sha256=after_sha,
                additions=additions,
                deletions=deletions,
                commit_state="committed",
                status="committed",
            )
        )
    return diffs


def _format_plan_markdown(plan: TaskPlan, inspected: list[str], warnings: list[str]) -> str:
    lines: list[str] = [f"### Plan: {plan.objective}"]

    lines.append("\n**Architecture:**")
    if plan.technology_stack:
        lines.append(f"- Stack: {', '.join(plan.technology_stack)}")
    if plan.entry_point:
        lines.append(f"- Entry point: `{plan.entry_point}`")
    if plan.module_contracts:
        for mc in plan.module_contracts:
            exp = f" (exports: {', '.join(mc.exports[:6])})" if mc.exports else ""
            lines.append(f"- `{mc.file}`: {mc.responsibility}{exp}")
    if plan.shared_data_contracts:
        lines.append("- Data contracts: " + "; ".join(plan.shared_data_contracts))

    lines.append("\n**Affected Files:**")
    if plan.required_files:
        lines.append("- Target files: " + ", ".join(f"`{f}`" for f in plan.required_files))
    else:
        lines.append("- Target files: none specified")
    if plan.required_directories:
        lines.append(
            "- Directories: " + ", ".join(f"`{d}`" for d in plan.required_directories)
        )
    if inspected:
        lines.append(
            "- Inspected read-only: " + ", ".join(f"`{f}`" for f in inspected)
        )

    lines.append("\n**Tasks:**")
    for idx, step in enumerate(plan.steps, 1):
        lines.append(f"{idx}. {step}")

    lines.append("\n**Validation Approach:**")
    if plan.verification_criteria:
        for crit in plan.verification_criteria:
            lines.append(f"- {crit}")
    else:
        lines.append("- Static syntax & dependency verification")

    if warnings:
        lines.append("\n**Planner Notes:** " + "; ".join(warnings))
    return "\n".join(lines)


def _select_plan_inspection_files(
    workspace: Path,
    prompt: str,
    attached_paths: list[str],
) -> list[str]:
    root = workspace.resolve()
    candidates: list[str] = []
    seen: set[str] = set()

    def add_rel(rel: str) -> None:
        norm = normalize_workspace_rel_path(rel)
        if norm and norm not in seen:
            seen.add(norm)
            candidates.append(norm)

    for rel in attached_paths:
        add_rel(rel)
    for ref in extract_task_requirements(prompt).get("files", []):
        add_rel(ref)

    all_files: list[str] = []
    try:
        for item in entries(root):
            if not item.is_file():
                continue
            rel_obj = item.relative_to(root)
            if any(
                part in IGNORED or part in STUDIO_HIDDEN_DIRS or protected(part)
                for part in rel_obj.parts
            ):
                continue
            if item.suffix.lower() in SOURCE_EXTS:
                all_files.append(rel_obj.as_posix())
    except (OSError, WorkspaceSecurityError):
        pass

    priority = {"main.py", "app.py", "cli.py", "index.html", "package.json", "pyproject.toml"}
    all_files.sort(key=lambda p: (Path(p).name.lower() not in priority, p.count("/"), p))
    for path in all_files:
        if len(candidates) >= 6:
            break
        add_rel(path)
    return [c for c in candidates if c in set(all_files)][:6]


def _classify_terminal_tool_line(tool_name: str, data: dict[str, Any], root: Path) -> str:
    clean_tool = re.sub(r"[^a-z_]", "", tool_name)[:40]
    raw_path = data.get("path", data.get("arguments", {}).get("path", ""))
    rel_disp = ""
    if raw_path:
        try:
            rel_disp = safe_path(root, str(raw_path)).relative_to(root).as_posix()
        except (ValueError, PermissionError, WorkspaceSecurityError):
            rel_disp = "<blocked path>"
    if "success" not in data:
        step = data.get("step", "?")
        suffix = f": {rel_disp}" if rel_disp else ""
        return f"[Step {step}] {clean_tool}{suffix}"
    outcome = "SUCCESS" if data.get("success") else "FAILED"
    err = data.get("error") or ""
    tail = f" — {sanitize_secret(str(err)).splitlines()[0][:140]}" if err else ""
    return f"[Tool Result] {clean_tool}: {outcome}{tail}"


class StudioRunManager:
    """Manages active Plan & Build runs, concurrency locks, approvals, and SSE feeds."""

    def __init__(
        self,
        *,
        registry_factory: Callable[[YokConfig], Any] | None = None,
        build_executor: Callable[..., MultiModelResult] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, StudioRunRecord] = {}
        self._active_build_by_ws: dict[Path, str] = {}
        self._registry_factory = registry_factory or create_default_registry
        self._build_executor = build_executor or run_multi_model

    def has_active_build(self, workspace: Path) -> bool:
        resolved = workspace.resolve()
        with self._lock:
            run_id = self._active_build_by_ws.get(resolved)
            if not run_id:
                return False
            rec = self._runs.get(run_id)
            return bool(rec and rec.status not in TERMINAL_RUN_STATUSES)

    def get_run(self, run_id: str) -> StudioRunRecord:
        with self._lock:
            rec = self._runs.get(run_id)
        if rec is None:
            raise StudioRunNotFoundError(f"Unknown run ID: {run_id}")
        return rec

    def get_live_role_telemetry(self) -> dict[str, Any]:
        """Return genuine active run role telemetry, or idle defaults when no run is active."""
        with self._lock:
            candidates = list(self._runs.values())

        for rec in reversed(candidates):
            with rec.cond:
                if rec.status in TERMINAL_RUN_STATUSES:
                    continue
                active_role: str | None = None
                for evt in reversed(rec.events):
                    if evt.event_type == "role_routed":
                        raw = str(evt.data.get("role") or "").strip().lower()
                        if raw:
                            active_role = raw
                            break
                if active_role is None and rec.routes:
                    raw = str(rec.routes[-1].get("role") or "").strip().lower()
                    if raw:
                        active_role = raw
                return {
                    "run_id": rec.run_id,
                    "mode": rec.mode,
                    "active_role": active_role,
                }
        return {"run_id": None, "mode": None, "active_role": None}

    def _validate_local_config(self, cfg: YokConfig) -> dict[str, Any]:
        assignments = {
            role: resolve_role_model(role, cfg)
            for role in ("requirements", "architect", "developer", "debugger", "qa")
        }
        for role, assignment in assignments.items():
            if role != "qa" and assignment.provider != "ollama":
                raise ValueError(
                    f"Role '{role}' uses non-local provider '{assignment.provider}'; "
                    "Studio Phase 2 requires local Ollama for implementation roles."
                )
        return assignments

    def start_plan_run(
        self,
        workspace: Path,
        cfg: YokConfig,
        payload: PlanRequestPayload,
    ) -> StudioRunRecord:
        ws = workspace.resolve()
        self._validate_local_config(cfg)
        run_id = f"plan-{uuid.uuid4().hex[:10]}"
        rec = StudioRunRecord(
            run_id=run_id,
            mode="plan",
            workspace=ws,
            prompt=payload.prompt,
            read_only_enforced=True,
        )
        with self._lock:
            self._runs[run_id] = rec

        rec.emit(
            "Studio Planner",
            "plan_started",
            "Inspecting workspace source read-only before planning",
            phase="plan",
        )

        def worker() -> None:
            providers = None
            try:
                assignments = self._validate_local_config(cfg)
                providers = self._registry_factory(cfg)
                rec.providers_ref = providers
                router = StudioCancellableRouter(providers, cfg, rec.cancel_event)

                # Backend read-only enforcement
                ro_registry = create_mvp_registry(lambda *_: False, None)
                ro_registry.read_only = True
                ro_registry.disallowed_tools.update(
                    {
                        "write_file",
                        "edit_file",
                        "create_directory",
                        "delete_file",
                        "delete_directory",
                        "move_path",
                        "run_shell_command",
                    }
                )
                baseline_fp = fingerprint(ws)
                listing = ro_registry.execute("list_directory", {"path": "."}, ToolContext(ws))

                inspected_paths = _select_plan_inspection_files(
                    ws, payload.prompt, payload.attached_paths
                )
                excerpts: list[str] = []
                total_chars = 0
                for rel in inspected_paths:
                    if rec.cancel_event.is_set():
                        raise LLMError("Plan cancelled by user.")
                    read_res = ro_registry.execute(
                        "read_file", {"path": rel}, ToolContext(ws)
                    )
                    if read_res.success and read_res.output:
                        snippet = read_res.output[:5000]
                        if total_chars + len(snippet) > 16000 and excerpts:
                            break
                        total_chars += len(snippet)
                        excerpts.append(f"--- {rel} ---\n{snippet}")
                        rec.emit(
                            "Workspace Reader",
                            "file_read",
                            f"Inspected {rel} (read-only)",
                            phase="plan",
                            data={"path": rel},
                        )

                role_client = RoleClient(router, assignments, think=False)
                rec.role_client_ref = role_client

                def planner_observer(tel: dict[str, Any]) -> None:
                    rec.telemetry = dict(tel)
                    rec.emit(
                        "Architect",
                        "planner_telemetry",
                        f"Planner attempt {tel.get('attempt')} on {tel.get('model')}",
                        phase="plan",
                        data=dict(tel),
                    )
                    rec.routes = list(role_client.routes)

                limits = WorkflowLimits(
                    max_tasks=5,
                    max_attempts=3,
                    max_steps=10,
                    timeout_seconds=180.0,
                    max_output_tokens=4096,
                    max_request_output_tokens=1024,
                )
                budget = ExecutionBudget(limits, router)
                plan_task = WorkflowTask(objective=payload.prompt, assigned_role="architect")
                plan_owner = SimpleNamespace(
                    supports_controlled_replay=False,
                    is_tool_allowed=lambda _name: False,
                )
                budget.bind_run(plan_task.task_id, limits, 1)
                budget.begin_attempt(plan_task, plan_owner, ws, budget.clock())
                budget.record_dispatch_attempt(plan_task.task_id)

                planner_prompt = (
                    f"{payload.prompt.strip()}\n\n"
                    f"Workspace files (read-only snapshot):\n{listing.output[:4000]}"
                )
                if excerpts:
                    planner_prompt += "\n\nInspected existing files:\n" + "\n".join(excerpts)

                tok = active_execution.set(budget)
                try:
                    rec.emit(
                        "Architect",
                        "role_routed",
                        f"Routing planning to architect ({assignments['architect'].model})",
                        phase="plan",
                        data={
                            "role": "architect",
                            "provider": assignments["architect"].provider,
                            "model": assignments["architect"].model,
                        },
                    )
                    planner = TaskPlanner(
                        client=role_client,
                        model=assignments["architect"].model,
                        observer=planner_observer,
                    )
                    raw_plan = planner.generate_plan(planner_prompt)
                    plan, warnings = validate_and_reconcile_plan(raw_plan)
                finally:
                    active_execution.reset(tok)

                after_fp = fingerprint(ws)
                if after_fp != baseline_fp:
                    raise RuntimeError(
                        "Read-only invariant violation detected during Plan execution."
                    )

                budget_tel = budget.get_telemetry().model_dump()
                rec.telemetry = budget_tel
                rec.routes = list(role_client.routes)
                checklist = [
                    PlanStepItem(
                        id=f"plan-step-{idx}",
                        title=step,
                        detail=f"Target: {', '.join(plan.required_files[:3])}"
                        if plan.required_files
                        else "Planned implementation step",
                        phase="plan",
                        status="pending",
                        file_ref=(
                            plan.required_files[0]
                            if idx == 1 and plan.required_files
                            else None
                        ),
                    )
                    for idx, step in enumerate(plan.steps, 1)
                ]
                plan_md = _format_plan_markdown(plan, inspected_paths, warnings)
                plan_summary = PlanSummary(
                    objective=plan.objective,
                    technology_stack=list(plan.technology_stack),
                    required_files=list(plan.required_files),
                    required_directories=list(plan.required_directories),
                    entry_point=plan.entry_point,
                    steps=list(plan.steps),
                    verification_criteria=list(plan.verification_criteria),
                    module_contracts=[mc.model_dump() for mc in plan.module_contracts],
                    shared_data_contracts=list(plan.shared_data_contracts),
                    inspected_files=inspected_paths,
                    warnings=warnings,
                    checklist=checklist,
                    plan_markdown=plan_md,
                )
                with rec.cond:
                    rec.plan = plan_summary
                rec.emit(
                    "Architect",
                    "plan_ready",
                    f"Generated {len(plan.steps)}-step read-only plan",
                    phase="plan",
                    data={"plan": plan_summary.model_dump(), "telemetry": budget_tel},
                )
                rec.finish(
                    status="completed",
                    event_type="run_completed",
                    summary="Read-only plan completed with zero workspace mutations.",
                    verification_status="READ_ONLY_PLANNED",
                    final_message=plan_md,
                    data={"telemetry": budget_tel, "routes": rec.routes},
                )
            except Exception as exc:
                if rec.cancel_event.is_set():
                    rec.finish(
                        status="cancelled",
                        event_type="run_cancelled",
                        summary="Plan cancelled cleanly after execution stopped.",
                        verification_status="CANCELLED",
                        final_message="Plan execution cancelled by user.",
                    )
                else:
                    msg = sanitize_secret(str(exc))
                    rec.finish(
                        status="failed",
                        event_type="run_failed",
                        summary=f"Plan failed: {msg[:180]}",
                        verification_status="FAILED",
                        final_message=msg,
                    )
            finally:
                if providers is not None:
                    with contextlib.suppress(Exception):
                        providers.close_all()

        t = threading.Thread(target=worker, name=f"studio-{run_id}", daemon=True)
        rec.thread = t
        t.start()
        return rec

    def start_build_run(
        self,
        workspace: Path,
        cfg: YokConfig,
        payload: BuildRequestPayload,
    ) -> StudioRunRecord:
        ws = workspace.resolve()
        self._validate_local_config(cfg)

        run_id = f"build-{uuid.uuid4().hex[:10]}"
        rec = StudioRunRecord(
            run_id=run_id,
            mode="build",
            workspace=ws,
            prompt=payload.prompt,
            read_only_enforced=False,
        )

        with self._lock:
            existing_id = self._active_build_by_ws.get(ws)
            if existing_id:
                existing = self._runs.get(existing_id)
                if existing and existing.status not in TERMINAL_RUN_STATUSES:
                    raise StudioConflictRunError(
                        f"Workspace already has active build run '{existing_id}'. "
                        "Wait for completion or stop it before starting another build."
                    )
            self._active_build_by_ws[ws] = run_id
            self._runs[run_id] = rec

        rec.emit(
            "Studio Coordinator",
            "build_started",
            f"Starting YOK-AI Build run ({payload.approval_scope} approvals)",
            phase="build",
        )

        unsaved_set = {
            normalize_workspace_rel_path(p)
            for p in payload.unsaved_paths
            if p and p.strip()
        }
        approved_plan_files = {
            normalize_workspace_rel_path(p)
            for p in payload.approved_files
            if p and p.strip()
        }

        def worker() -> None:
            providers = None
            before_snapshots = _snapshot_workspace_texts(ws)
            try:
                providers = self._registry_factory(cfg)
                rec.providers_ref = providers
                router = StudioCancellableRouter(providers, cfg, rec.cancel_event)

                def approve(operation: str, paths: tuple[str, ...]) -> bool:
                    if rec.cancel_event.is_set():
                        return False

                    if operation != "command":
                        try:
                            norm_paths = [normalize_workspace_rel_path(p) for p in paths]
                            for np in norm_paths:
                                safe_path(ws, np, root_ok=False)
                        except (ValueError, WorkspaceSecurityError):
                            return False
                    else:
                        norm_paths = list(paths)

                    has_unsaved_conflict = any(np in unsaved_set for np in norm_paths)
                    is_test_path = any(
                        Path(np).name.startswith("test_")
                        or Path(np).name.endswith("_test.py")
                        or "tests" in Path(np).parts
                        for np in norm_paths
                    )
                    plan_authorized = (
                        operation == "modify"
                        and bool(approved_plan_files)
                        and all(np in approved_plan_files for np in norm_paths)
                    )

                    if (
                        (payload.approval_scope == "safe-auto" and operation == "modify")
                        or plan_authorized
                    ) and not has_unsaved_conflict and not is_test_path:
                        source_label = "Plan-approved" if plan_authorized else "Auto-approved"
                        rec.emit(
                            "Approval Guard",
                            "approval_resolved",
                            f"{source_label} modify on {', '.join(norm_paths)}",
                            phase="build",
                            data={
                                "operation": operation,
                                "paths": norm_paths,
                                "approved": True,
                                "auto": not plan_authorized,
                                "plan_authorized": plan_authorized,
                            },
                        )
                        return True

                    approval_id = f"apr-{uuid.uuid4().hex[:8]}"
                    wait_evt = threading.Event()
                    reason_prefix = (
                        "[Unsaved Editor Conflict] " if has_unsaved_conflict else ""
                    )
                    req_detail = ApprovalRequestDetail(
                        approval_id=approval_id,
                        run_id=run_id,
                        operation=operation,
                        paths=norm_paths,
                        summary=f"{reason_prefix}Approve {operation}: {', '.join(norm_paths)}",
                        created_at=_utc_now_iso(),
                    )
                    with rec.cond:
                        rec.status = "waiting_approval"
                        rec.pending_approval = req_detail
                        rec.approval_event = wait_evt
                        rec.approval_decision = None
                        rec.cond.notify_all()

                    rec.emit(
                        "Approval Guard",
                        "approval_required",
                        req_detail.summary,
                        phase="build",
                        data=req_detail.model_dump(),
                    )

                    # Wait cleanly until user decides or run is cancelled
                    while not wait_evt.wait(timeout=0.5):
                        if rec.cancel_event.is_set():
                            return False

                    with rec.cond:
                        decision = bool(rec.approval_decision)
                        rec.pending_approval = None
                        rec.approval_event = None
                        if not rec.cancel_requested:
                            rec.status = "running"
                        rec.cond.notify_all()

                    rec.emit(
                        "Approval Guard",
                        "approval_resolved",
                        f"{'Approved' if decision else 'Rejected'} {operation}: "
                        f"{', '.join(norm_paths)}",
                        phase="build",
                        data={
                            "approval_id": approval_id,
                            "operation": operation,
                            "paths": norm_paths,
                            "approved": decision,
                            "auto": False,
                        },
                    )
                    return decision

                seen_routes: list[dict[str, str]] = []

                def observer(state: AgentState, data: dict[str, Any]) -> None:
                    if rec.cancel_event.is_set():
                        return
                    if "orchestrator_dispatch" in data:
                        orch = data["orchestrator_dispatch"]
                        line = (
                            f"[Orchestrator] workflow={orch.get('workflow_id')} "
                            f"strategy={orch.get('strategy')} "
                            f"dispatches={orch.get('dispatch_count')} "
                            f"state={orch.get('state')}"
                        )
                        rec.emit(
                            "CentralOrchestrator",
                            "orchestrator_dispatch",
                            line,
                            phase="build",
                            data=dict(orch),
                        )
                        rec.emit(
                            "Studio CLI",
                            "terminal_line",
                            line,
                            phase="build",
                            data={"line": line},
                        )

                    if "planner_telemetry" in data:
                        tel = data["planner_telemetry"]
                        rec.emit(
                            "Architect",
                            "planner_telemetry",
                            f"Planner attempt {tel.get('attempt')} ({tel.get('model')})",
                            phase="build",
                            data=dict(tel),
                        )

                    if "generation_diagnostic" in data:
                        diag = data["generation_diagnostic"]
                        rec.emit(
                            str(diag.get("role") or "Developer").title(),
                            "generation_telemetry",
                            f"Model call ({diag.get('role')}) · "
                            f"prompt={diag.get('prompt_tokens') or 0} tok · "
                            f"completion={diag.get('completion_tokens') or 0} tok",
                            phase="build",
                            data=dict(diag),
                        )

                    if "role" in data:
                        route_item = {
                            "role": str(data["role"]),
                            "provider": str(data.get("provider", "ollama")),
                            "model": str(data.get("model", "")),
                        }
                        seen_routes.append(route_item)
                        with rec.cond:
                            rec.routes = list(seen_routes)
                        line = (
                            f"[{route_item['role'].title()}] "
                            f"{route_item['provider']}/{route_item['model']}"
                        )
                        rec.emit(
                            route_item["role"].title(),
                            "role_routed",
                            line,
                            phase="build",
                            data=route_item,
                        )
                        rec.emit(
                            "Studio CLI",
                            "terminal_line",
                            line,
                            phase="build",
                            data={"line": line},
                        )

                    if "tool" in data:
                        term_line = _classify_terminal_tool_line(str(data["tool"]), data, ws)
                        if "success" not in data:
                            rec.emit(
                                "Tool Runner",
                                "tool_started",
                                term_line,
                                phase="build",
                                data={
                                    "tool": data.get("tool"),
                                    "path": data.get("path", ""),
                                    "step": data.get("step"),
                                },
                            )
                        else:
                            rec.emit(
                                "Tool Runner",
                                "tool_result",
                                term_line,
                                phase="build",
                                data={
                                    "tool": data.get("tool"),
                                    "path": data.get("path", ""),
                                    "success": bool(data.get("success")),
                                    "progress": bool(data.get("progress")),
                                    "error": sanitize_secret(str(data.get("error") or "")),
                                },
                            )
                        rec.emit(
                            "Studio CLI",
                            "terminal_line",
                            term_line,
                            phase="build",
                            data={"line": term_line},
                        )

                cmd_tool = StudioRestrictedCommandTool(approve, rec.cancel_event)
                effective_obj = (payload.original_objective or "").strip()
                if not effective_obj and payload.prompt.lstrip().startswith("### Plan:"):
                    first_line = payload.prompt.strip().splitlines()[0]
                    effective_obj = first_line.removeprefix("### Plan:").strip()
                effective_task = payload.prompt
                if (
                    effective_obj
                    and effective_obj not in payload.prompt
                ):
                    effective_task = (
                        f"{effective_obj}\n\n"
                        f"Approved plan notes: {payload.prompt.strip()}"
                    )
                outcome = self._build_executor(
                    effective_task,
                    ws,
                    cfg,
                    router,
                    approve,
                    max_steps=payload.max_steps,
                    local_only=True,
                    cloud_review=False,
                    share_files=(),
                    quick=payload.quick,
                    command_tool=cmd_tool,
                    observer=observer,
                    **(
                        {"original_objective": effective_obj}
                        if effective_obj else {}
                    ),
                    **({"approved_files": tuple(sorted(approved_plan_files))}
                       if approved_plan_files else {}),
                )

                after_snapshots = _snapshot_workspace_texts(ws)
                diffs = _compute_committed_diffs(before_snapshots, after_snapshots)
                with rec.cond:
                    rec.diffs = diffs
                    rec.routes = list(outcome.routes)
                    rec.delivery = dict(outcome.delivery or {})
                    rec.telemetry = dict(outcome.budget or {})

                for d in diffs:
                    rec.emit(
                        "Workspace Diff",
                        "file_diff",
                        f"{d.title} ({d.summary})",
                        phase="build",
                        data=d.model_dump(),
                    )

                if rec.cancel_event.is_set():
                    rec.finish(
                        status="cancelled",
                        event_type="run_cancelled",
                        summary="Build cancelled cleanly after stopping execution.",
                        verification_status="CANCELLED",
                        final_message="Build execution stopped by user.",
                        data={"diffs_count": len(diffs), "telemetry": rec.telemetry},
                    )
                    return

                v_status = outcome.execution.evidence.verification_status
                delivered_statuses = {
                    "VERIFIED",
                    "ANALYZED",
                    "STATICALLY_VERIFIED",
                    "GENERATED",
                    "GENERATED_WITH_WARNINGS",
                    "FILESYSTEM_VERIFIED",
                    "FILESYSTEM_OPERATIONS_VERIFIED",
                }
                final_msg = sanitize_secret(outcome.execution.final_message)
                warnings = list((outcome.delivery or {}).get("warnings") or [])

                if v_status in {"PARTIAL", "VERIFICATION_INCOMPLETE"} or (
                    outcome.execution.final_state
                    in {
                        AgentState.STOPPED,
                        AgentState.STALLED,
                        AgentState.INCOMPLETE,
                        AgentState.BLOCKED,
                    }
                    and v_status not in delivered_statuses
                ):
                    run_status = "partial"
                    evt_type = "run_partial"
                    summary = f"Build finished with {v_status}."
                elif (
                    outcome.execution.is_success
                    or outcome.filesystem_verified
                    or v_status in delivered_statuses
                ):
                    run_status = "completed"
                    evt_type = "run_completed"
                    summary = (
                        f"Build completed ({v_status})"
                        + (f" with {len(warnings)} warning(s)." if warnings else ".")
                    )
                else:
                    run_status = "failed"
                    evt_type = "run_failed"
                    summary = f"Build failed ({v_status}): {final_msg[:140]}"

                rec.finish(
                    status=run_status,
                    event_type=evt_type,
                    summary=summary,
                    verification_status=v_status,
                    final_message=final_msg,
                    data={
                        "verification_status": v_status,
                        "delivery": rec.delivery,
                        "routes": rec.routes,
                        "telemetry": rec.telemetry,
                        "diffs_count": len(diffs),
                    },
                )
            except Exception as exc:
                after_snapshots = _snapshot_workspace_texts(ws)
                diffs = _compute_committed_diffs(before_snapshots, after_snapshots)
                with rec.cond:
                    rec.diffs = diffs
                for d in diffs:
                    rec.emit(
                        "Workspace Diff",
                        "file_diff",
                        f"{d.title} ({d.summary})",
                        phase="build",
                        data=d.model_dump(),
                    )
                if rec.cancel_event.is_set():
                    rec.finish(
                        status="cancelled",
                        event_type="run_cancelled",
                        summary="Build cancelled cleanly after execution stopped.",
                        verification_status="CANCELLED",
                        final_message="Build cancelled by user.",
                        data={"diffs_count": len(diffs)},
                    )
                else:
                    msg = sanitize_secret(str(exc))
                    rec.finish(
                        status="failed",
                        event_type="run_failed",
                        summary=f"Build failed: {msg[:180]}",
                        verification_status="FAILED",
                        final_message=msg,
                        data={"diffs_count": len(diffs)},
                    )
            finally:
                if providers is not None:
                    with contextlib.suppress(Exception):
                        providers.close_all()
                with self._lock:
                    if self._active_build_by_ws.get(ws) == run_id:
                        self._active_build_by_ws.pop(ws, None)

        t = threading.Thread(target=worker, name=f"studio-{run_id}", daemon=True)
        rec.thread = t
        t.start()
        return rec

    def resolve_approval(
        self, run_id: str, approval_id: str, approved: bool
    ) -> ApprovalDecisionResponse:
        rec = self.get_run(run_id)
        with rec.cond:
            pending = rec.pending_approval
            wait_evt = rec.approval_event
            if pending is None or pending.approval_id != approval_id or wait_evt is None:
                raise StudioRunNotFoundError(
                    f"No matching pending approval '{approval_id}' on run '{run_id}'."
                )
            rec.approval_decision = approved
            wait_evt.set()
            rec.cond.notify_all()
            cur_status = rec.status
        return ApprovalDecisionResponse(
            run_id=run_id,
            approval_id=approval_id,
            approved=approved,
            status=cur_status,
        )

    def cancel_run(self, run_id: str) -> RunCancelResponse:
        rec = self.get_run(run_id)
        with rec.cond:
            if rec.status in TERMINAL_RUN_STATUSES:
                return RunCancelResponse(
                    run_id=run_id,
                    status=rec.status,
                    cancel_requested=rec.cancel_requested,
                    message=f"Run already finished with status '{rec.status}'.",
                )
            rec.cancel_requested = True
            rec.cancel_event.set()
            rec.status = "stopping"
            if rec.approval_event is not None:
                rec.approval_decision = False
                rec.approval_event.set()
            role_client = rec.role_client_ref
            providers = rec.providers_ref
            rec.cond.notify_all()

        if role_client is not None:
            role_client.stop_reason = "Cancelled by user."
        if providers is not None:
            with contextlib.suppress(Exception):
                providers.close_all()

        return RunCancelResponse(
            run_id=run_id,
            status="stopping",
            cancel_requested=True,
            message="Cancellation requested; waiting for worker execution to stop.",
        )

    @staticmethod
    def build_start_response(rec: StudioRunRecord) -> RunStartResponse:
        return RunStartResponse(
            run_id=rec.run_id,
            mode=rec.mode,  # type: ignore[arg-type]
            status=rec.status,
            workspace_path=str(rec.workspace),
            events_url=f"/api/runs/{rec.run_id}/events",
        )
