"""Backend service wrapping existing YOK-AI 2.0 configuration, workspace safety, and Ollama."""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yok_ai import __version__
from yok_ai.capabilities import build_system_capability_report
from yok_ai.config import YokConfig, get_config_path, load_config
from yok_ai.llm.exceptions import LLMConnectionError, LLMError, LLMTimeoutError
from yok_ai.llm.ollama import OllamaClient
from yok_ai.llm.schemas import ChatMessage, ChatRequest, Role
from yok_ai.studio_api.runs import (
    STUDIO_HIDDEN_DIRS,
    StudioConflictRunError,
    StudioRunManager,
    StudioRunNotFoundError,
    StudioRunRecord,
)
from yok_ai.studio_api.schemas import (
    AgentsStatusResponse,
    ApprovalDecisionResponse,
    BuildRequestPayload,
    ChatMessagePayload,
    ChatRequestPayload,
    ChatResponsePayload,
    DirectoryEntry,
    DirectoryListResponse,
    FileReadResponse,
    FileSaveRequest,
    FileSaveResponse,
    HealthResponse,
    ModelsResponse,
    ModelSummary,
    OllamaStatusResponse,
    PlanRequestPayload,
    RunCancelResponse,
    StructuredAgentEvent,
    TerminalActionResponse,
    TerminalCreateRequest,
    TerminalCreateResponse,
    TerminalListResponse,
    TerminalResizeRequest,
    TerminalSessionSummary,
    WorkspaceInfoResponse,
    WorkspaceTreeNode,
    WorkspaceTreeResponse,
)
from yok_ai.studio_api.security import (
    detect_language,
    reject_cloud_model,
    validate_local_ollama_url,
)
from yok_ai.studio_api.terminal import (
    StudioTerminalManager,
    TerminalSessionRecord,
)
from yok_ai.tools.mvp import IGNORED, MAX_FILE_BYTES, entries, protected, safe_path
from yok_ai.tools.sandbox import WorkspaceSecurityError, validate_workspace_path

MAX_ATTACHED_FILES = 6
MAX_ATTACHMENT_BYTES = 24_000
MAX_TOTAL_ATTACHMENT_BYTES = 48_000

CHAT_SYSTEM_PROMPT = (
    "You are YOK-AI Studio Chat running strictly locally via Ollama in read-only mode. "
    "Answer the user's question accurately and concisely based only on the conversation and any "
    "read-only workspace file excerpts explicitly attached in this request. "
    "You cannot modify files, execute terminal commands, or access external services."
)


class StudioError(Exception):
    """Base error mapped cleanly to HTTP responses."""

    status_code: int = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class StudioForbiddenError(StudioError):
    """Raised on workspace containment or protected path violations."""

    status_code = 403


class StudioNotFoundError(StudioError):
    """Raised when an expected workspace directory or file does not exist."""

    status_code = 404


class StudioConflictError(StudioError):
    """Raised on stale SHA-256 save conflicts."""

    status_code = 409


class StudioPayloadTooLargeError(StudioError):
    """Raised when a file exceeds Studio size bounds."""

    status_code = 413


class StudioUpstreamError(StudioError):
    """Raised when local Ollama inference fails or times out."""

    status_code = 502


class StudioCancelledError(StudioError):
    """Raised when an in-flight chat request is cancelled by the user."""

    status_code = 409


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_event(
    agent: str,
    event_type: str,
    summary: str,
    *,
    phase: str = "studio",
    detail: str | None = None,
) -> StructuredAgentEvent:
    return StructuredAgentEvent(
        id=f"evt-{uuid.uuid4().hex[:10]}",
        timestamp=_utc_now_iso(),
        agent=agent,
        event_type=event_type,  # type: ignore[arg-type]
        summary=summary,
        phase=phase,
        detail=detail,
    )


class StudioBackendService:
    """Stateful Phase 2 service managing active workspace, local Ollama, and runs."""

    def __init__(
        self,
        initial_workspace: Path | None = None,
        ollama_client_factory: Callable[..., OllamaClient] | None = None,
        run_manager: StudioRunManager | None = None,
        terminal_manager: StudioTerminalManager | None = None,
    ) -> None:
        root = (initial_workspace or Path.cwd()).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            root = Path.cwd().resolve()
        self._workspace_lock = threading.Lock()
        self._workspace_root = root
        self._cancel_lock = threading.Lock()
        self._active_clients: dict[str, OllamaClient] = {}
        self._cancelled_ids: set[str] = set()
        self._ollama_client_factory = ollama_client_factory or (
            lambda **kwargs: OllamaClient(**kwargs)
        )
        self._run_manager = run_manager or StudioRunManager()
        self._terminal_manager = terminal_manager or StudioTerminalManager()

    @property
    def workspace_root(self) -> Path:
        with self._workspace_lock:
            return self._workspace_root

    def _load_yok_config(self) -> YokConfig:
        try:
            if get_config_path().is_file():
                return load_config()
        except Exception:
            pass
        return YokConfig()

    def _validated_ollama_url(self, cfg: YokConfig) -> str:
        raw_url = (cfg.models.ollama_url or "http://127.0.0.1:11434").strip()
        try:
            return validate_local_ollama_url(raw_url)
        except ValueError as exc:
            raise StudioForbiddenError(str(exc)) from exc

    def _read_git_branch(self, ws: Path) -> str | None:
        head_file = ws / ".git" / "HEAD"
        try:
            if not head_file.is_file():
                return None
            raw = head_file.read_text(encoding="utf-8", errors="replace").strip()
            if raw.startswith("ref: "):
                ref = raw[5:].strip()
                prefix = "refs/heads/"
                return ref[len(prefix) :] if ref.startswith(prefix) else ref
            return raw[:12] if raw else None
        except OSError:
            return None

    def _resolve_workspace_target(self, rel_path: str, *, root_ok: bool) -> tuple[Path, str]:
        ws = self.workspace_root
        candidate_input = (rel_path or "").strip()
        if not candidate_input:
            if root_ok:
                return ws, "."
            raise StudioError("Path cannot be empty.")

        candidate_path = Path(candidate_input)
        if candidate_path.is_absolute():
            raise StudioForbiddenError(
                f"Absolute paths are forbidden; path must stay relative to workspace: {rel_path}"
            )

        try:
            resolved = safe_path(ws, candidate_input, root_ok=root_ok)
            validate_workspace_path(ws, resolved)
        except (ValueError, WorkspaceSecurityError, PermissionError) as exc:
            raise StudioForbiddenError(str(exc)) from exc

        rel = resolved.relative_to(ws)
        for part in rel.parts:
            if part in IGNORED or part in STUDIO_HIDDEN_DIRS or protected(part):
                raise StudioForbiddenError(
                    f"Access to ignored or protected path '{part}' is denied."
                )

        posix_rel = "." if not rel.parts else rel.as_posix()
        return resolved, posix_rel

    def get_health(self) -> HealthResponse:
        cfg = self._load_yok_config()
        ollama_url = self._validated_ollama_url(cfg)
        default_model = (cfg.models.coder or cfg.models.local.model or "qwen2.5-coder:7b").strip()
        return HealthResponse(
            version=__version__,
            workspace_path=str(self.workspace_root),
            ollama_url=ollama_url,
            configured_default_model=default_model,
        )

    def get_ollama_status(self) -> OllamaStatusResponse:
        cfg = self._load_yok_config()
        base_url = self._validated_ollama_url(cfg)
        client = self._ollama_client_factory(base_url=base_url, timeout=5.0, max_retries=0)
        try:
            models = client.list_models()
            names = [m.name for m in models if getattr(m, "name", None)]
            return OllamaStatusResponse(
                connected=True,
                base_url=base_url,
                installed_models=names,
            )
        except Exception as exc:
            return OllamaStatusResponse(
                connected=False,
                base_url=base_url,
                installed_models=[],
                error=str(exc),
            )
        finally:
            with contextlib.suppress(Exception):
                client.close()

    def _probe_ollama_infos(self, base_url: str) -> tuple[bool, list[Any], str | None]:
        client = self._ollama_client_factory(base_url=base_url, timeout=5.0, max_retries=0)
        try:
            infos = client.list_models()
            return True, list(infos or []), None
        except Exception as exc:
            return False, [], str(exc)
        finally:
            with contextlib.suppress(Exception):
                client.close()

    def get_agents_status(self) -> AgentsStatusResponse:
        cfg = self._load_yok_config()
        base_url = self._validated_ollama_url(cfg)
        connected, installed_infos, err_msg = self._probe_ollama_infos(base_url)
        installed_names = [
            (getattr(info, "name", None) or getattr(info, "model", None) or "").strip()
            for info in installed_infos
        ]
        cap = build_system_capability_report(
            cfg,
            local_only=True,
            ollama_connected=connected,
            installed_models=[n for n in installed_names if n],
            ollama_error=err_msg,
            ollama_url_override=base_url,
            live_telemetry=self._run_manager.get_live_role_telemetry(),
        )
        return AgentsStatusResponse.model_validate(cap.model_dump())

    def get_models(self) -> ModelsResponse:
        cfg = self._load_yok_config()
        base_url = self._validated_ollama_url(cfg)
        connected, installed_infos, err_msg = self._probe_ollama_infos(base_url)
        installed_names = [
            (getattr(info, "name", None) or getattr(info, "model", None) or "").strip()
            for info in installed_infos
        ]
        cap = build_system_capability_report(
            cfg,
            local_only=True,
            ollama_connected=connected,
            installed_models=[n for n in installed_names if n],
            ollama_error=err_msg,
            ollama_url_override=base_url,
            live_telemetry=self._run_manager.get_live_role_telemetry(),
        )

        configured_roles: dict[str, str] = {
            "planner": cfg.models.planner,
            "coder": cfg.models.coder,
            "local": cfg.models.local.model,
        }
        role_assignments: dict[str, dict[str, str]] = {}
        for role_item in cap.roles:
            role_assignments[role_item.role] = {
                "provider": role_item.provider,
                "model": role_item.model,
                "is_cloud": "true" if role_item.is_cloud else "false",
                "implemented": "true" if role_item.implemented else "false",
                "implementation_level": role_item.implementation_level,
                "readiness_status": role_item.readiness_status,
                "config_enabled": "true" if role_item.config_enabled else "false",
                "model_available": (
                    "unknown"
                    if role_item.model_available is None
                    else ("true" if role_item.model_available else "false")
                ),
                "cloud_policy": role_item.cloud_policy,
                "execution_mechanism": role_item.execution_mechanism,
                "live_state": role_item.live_state,
            }
            if not role_item.is_cloud:
                configured_roles[role_item.role] = role_item.model

        roles_by_model: dict[str, list[str]] = {}
        for role_name, model_name in configured_roles.items():
            clean = (model_name or "").strip()
            if clean:
                roles_by_model.setdefault(clean, []).append(role_name)

        summaries: list[ModelSummary] = []
        seen: set[str] = set()
        for info in installed_infos:
            model_id = (info.name or info.model or "").strip()
            if not model_id:
                continue
            try:
                reject_cloud_model(model_id)
            except ValueError:
                continue
            seen.add(model_id)
            summaries.append(
                ModelSummary(
                    id=model_id,
                    name=model_id,
                    provider="ollama",
                    is_cloud=False,
                    installed=True,
                    size_bytes=info.size,
                    modified_at=info.modified_at,
                    roles=roles_by_model.get(model_id, []),
                )
            )

        for model_id, roles in roles_by_model.items():
            if model_id in seen:
                continue
            try:
                reject_cloud_model(model_id)
            except ValueError:
                continue
            seen.add(model_id)
            summaries.append(
                ModelSummary(
                    id=model_id,
                    name=model_id,
                    provider="ollama",
                    is_cloud=False,
                    installed=False,
                    roles=roles,
                )
            )

        installed_ids = [m.id for m in summaries if m.installed]
        preferred_candidates = [
            cfg.models.coder,
            cfg.models.planner,
            cfg.models.local.model,
        ]
        default_model = ""
        for cand in preferred_candidates:
            clean = (cand or "").strip()
            if clean and clean in installed_ids:
                default_model = clean
                break
        if not default_model:
            default_model = (
                installed_ids[0]
                if installed_ids
                else (cfg.models.local.model or "qwen2.5:3b")
            )

        return ModelsResponse(
            models=summaries,
            default_model=default_model,
            configured_roles=configured_roles,
            role_assignments=role_assignments,
            ollama_connected=connected,
            error=err_msg,
        )

    def get_workspace_info(self) -> WorkspaceInfoResponse:
        ws = self.workspace_root
        count = 0
        try:
            for _ in entries(ws):
                count += 1
                if count >= 2000:
                    break
        except OSError:
            pass
        return WorkspaceInfoResponse(
            workspace_path=str(ws),
            workspace_name=ws.name or str(ws),
            git_branch=self._read_git_branch(ws),
            file_count=count,
        )

    def select_workspace(self, path_str: str) -> WorkspaceInfoResponse:
        if self._run_manager.has_active_build(self.workspace_root):
            raise StudioConflictError(
                "Cannot switch workspace while an active Build run is modifying files."
            )
        raw = (path_str or "").strip()
        if not raw:
            raise StudioError("Workspace path cannot be empty.")
        try:
            candidate = Path(raw).expanduser().resolve()
        except OSError as exc:
            raise StudioError(f"Invalid workspace path '{raw}': {exc}") from exc

        if not candidate.exists() or not candidate.is_dir():
            raise StudioNotFoundError(f"Workspace directory does not exist: {candidate}")
        if candidate.parent == candidate:
            raise StudioForbiddenError(
                "Selecting a filesystem drive root directly as workspace is forbidden."
            )

        with self._workspace_lock:
            self._workspace_root = candidate
        return self.get_workspace_info()

    def _is_visible_child(self, child: Path) -> bool:
        name = child.name
        if name in IGNORED or name in STUDIO_HIDDEN_DIRS or protected(name):
            return False
        try:
            if child.is_symlink():
                validate_workspace_path(self.workspace_root, child)
        except WorkspaceSecurityError:
            return False
        except OSError:
            return False
        return True

    def list_directory(self, rel_path: str = ".") -> DirectoryListResponse:
        target, norm_rel = self._resolve_workspace_target(rel_path, root_ok=True)
        if not target.exists():
            raise StudioNotFoundError(f"Directory does not exist: {norm_rel}")
        if not target.is_dir():
            raise StudioError(f"Path is not a directory: {norm_rel}")

        items: list[DirectoryEntry] = []
        ws = self.workspace_root
        try:
            children = sorted(
                target.iterdir(),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError as exc:
            raise StudioError(f"Unable to list directory '{norm_rel}': {exc}") from exc

        for child in children:
            if not self._is_visible_child(child):
                continue
            child_rel = child.relative_to(ws).as_posix()
            if child.is_dir():
                items.append(
                    DirectoryEntry(name=child.name, path=child_rel, kind="directory")
                )
            elif child.is_file():
                try:
                    size = child.stat().st_size
                except OSError:
                    size = None
                items.append(
                    DirectoryEntry(
                        name=child.name,
                        path=child_rel,
                        kind="file",
                        size_bytes=size,
                        language=detect_language(child_rel),
                    )
                )

        return DirectoryListResponse(
            workspace_path=str(ws),
            current_path=norm_rel,
            entries=items,
        )

    def get_workspace_tree(
        self, max_depth: int = 5, max_entries: int = 800
    ) -> WorkspaceTreeResponse:
        ws = self.workspace_root
        counter = 0
        truncated = False

        def build_dir(dir_path: Path, depth: int) -> list[WorkspaceTreeNode]:
            nonlocal counter, truncated
            if depth > max_depth or truncated:
                return []
            nodes: list[WorkspaceTreeNode] = []
            try:
                children = sorted(
                    dir_path.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError:
                return []

            for child in children:
                if counter >= max_entries:
                    truncated = True
                    break
                if not self._is_visible_child(child):
                    continue
                child_rel = child.relative_to(ws).as_posix()
                counter += 1
                if child.is_dir():
                    nodes.append(
                        WorkspaceTreeNode(
                            name=child.name,
                            path=child_rel,
                            kind="directory",
                            children=build_dir(child, depth + 1),
                        )
                    )
                elif child.is_file():
                    try:
                        size = child.stat().st_size
                    except OSError:
                        size = None
                    nodes.append(
                        WorkspaceTreeNode(
                            name=child.name,
                            path=child_rel,
                            kind="file",
                            language=detect_language(child_rel),
                            size_bytes=size,
                        )
                    )
            return nodes

        tree = build_dir(ws, 0)
        return WorkspaceTreeResponse(
            workspace_path=str(ws),
            workspace_name=ws.name or str(ws),
            git_branch=self._read_git_branch(ws),
            truncated=truncated,
            tree=tree,
        )

    def read_file(self, rel_path: str) -> FileReadResponse:
        target, norm_rel = self._resolve_workspace_target(rel_path, root_ok=False)
        if not target.exists():
            raise StudioNotFoundError(f"File not found: {norm_rel}")
        if not target.is_file():
            raise StudioError(f"Path is not a file: {norm_rel}")

        try:
            raw_bytes = target.read_bytes()
        except OSError as exc:
            raise StudioError(f"Failed to read file '{norm_rel}': {exc}") from exc

        if len(raw_bytes) > MAX_FILE_BYTES:
            raise StudioPayloadTooLargeError(
                f"File '{norm_rel}' exceeds maximum allowed size of {MAX_FILE_BYTES} bytes."
            )

        if b"\x00" in raw_bytes:
            raise StudioError(
                f"Binary file '{norm_rel}' cannot be opened in the text editor.",
                status_code=415,
            )

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise StudioError(
                f"File '{norm_rel}' is not valid UTF-8 text.",
                status_code=415,
            ) from exc

        digest = hashlib.sha256(raw_bytes).hexdigest()
        return FileReadResponse(
            path=norm_rel,
            content=text,
            size_bytes=len(raw_bytes),
            sha256=digest,
            language=detect_language(norm_rel),
        )

    def save_file(self, req: FileSaveRequest) -> FileSaveResponse:
        if self._run_manager.has_active_build(self.workspace_root):
            raise StudioConflictError(
                "Workspace has an active Build run in progress; wait or stop it before saving."
            )
        if not req.explicit_user_action:
            raise StudioError(
                "Refusing file write without explicit_user_action=true.",
                status_code=400,
            )

        target, norm_rel = self._resolve_workspace_target(req.path, root_ok=False)
        encoded = req.content.encode("utf-8")
        if len(encoded) > MAX_FILE_BYTES:
            raise StudioPayloadTooLargeError(
                f"Content exceeds maximum allowed file size of {MAX_FILE_BYTES} bytes."
            )

        created = False
        if target.exists():
            if not target.is_file():
                raise StudioError(f"Target path is not a regular file: {norm_rel}")
            try:
                existing_bytes = target.read_bytes()
            except OSError as exc:
                raise StudioError(f"Failed to check existing file '{norm_rel}': {exc}") from exc
            current_sha = hashlib.sha256(existing_bytes).hexdigest()
            if not req.expected_sha256 or req.expected_sha256 != current_sha:
                raise StudioConflictError(
                    f"File '{norm_rel}' changed on disk or expected_sha256 does not match. "
                    "Reload the file before saving."
                )
        else:
            if not req.create_if_missing:
                raise StudioNotFoundError(
                    f"File '{norm_rel}' does not exist and create_if_missing is false."
                )
            created = True
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                validate_workspace_path(self.workspace_root, target.parent)
            except (OSError, WorkspaceSecurityError) as exc:
                raise StudioForbiddenError(
                    f"Cannot create parent directory for '{norm_rel}': {exc}"
                ) from exc

        try:
            with target.open("wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            raise StudioError(f"Failed to save file '{norm_rel}': {exc}") from exc

        new_sha = hashlib.sha256(encoded).hexdigest()
        return FileSaveResponse(
            path=norm_rel,
            size_bytes=len(encoded),
            sha256=new_sha,
            saved=True,
            created=created,
        )

    def _build_attachment_context(self, attached_paths: list[str]) -> tuple[str, list[str]]:
        if not attached_paths:
            return "", []
        sections: list[str] = []
        used_paths: list[str] = []
        total_bytes = 0
        for rel in attached_paths[:MAX_ATTACHED_FILES]:
            file_resp = self.read_file(rel)
            raw = file_resp.content
            if len(raw.encode("utf-8")) > MAX_ATTACHMENT_BYTES:
                raw = raw[: MAX_ATTACHMENT_BYTES // 2] + "\n... [truncated for context budget]"
            chunk = f"--- Read-only workspace file: {file_resp.path} ---\n{raw}\n"
            chunk_bytes = len(chunk.encode("utf-8"))
            if total_bytes + chunk_bytes > MAX_TOTAL_ATTACHMENT_BYTES and sections:
                break
            total_bytes += chunk_bytes
            sections.append(chunk)
            used_paths.append(file_resp.path)
        return "\n".join(sections), used_paths

    def cancel_chat(self, request_id: str) -> bool:
        clean_id = (request_id or "").strip()
        if not clean_id:
            return False
        client: OllamaClient | None = None
        with self._cancel_lock:
            self._cancelled_ids.add(clean_id)
            client = self._active_clients.get(clean_id)
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
            return True
        return False

    def chat(self, req: ChatRequestPayload) -> ChatResponsePayload:
        cfg = self._load_yok_config()
        ollama_url = self._validated_ollama_url(cfg)
        req_id = (req.request_id or "").strip() or f"chat-{uuid.uuid4().hex[:12]}"

        chosen_model = (
            req.model or cfg.models.coder or cfg.models.local.model or "qwen2.5:3b"
        ).strip()
        try:
            chosen_model = reject_cloud_model(chosen_model)
        except ValueError as exc:
            raise StudioForbiddenError(str(exc)) from exc

        events: list[StructuredAgentEvent] = [
            _new_event(
                "Studio Chat",
                "chat_started",
                f"Sending read-only chat request to local model {chosen_model}",
                phase="chat",
                detail=f"request_id={req_id}",
            )
        ]

        attachment_text, used_files = self._build_attachment_context(req.attached_paths)
        system_parts = [CHAT_SYSTEM_PROMPT]
        if used_files:
            events.append(
                _new_event(
                    "Workspace Reader",
                    "file_read",
                    f"Attached {len(used_files)} read-only file(s): {', '.join(used_files)}",
                    phase="chat",
                )
            )
            system_parts.append(
                "Attached workspace files (read-only excerpts):\n" + attachment_text
            )

        history_messages: list[ChatMessage] = []
        for msg in req.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                history_messages.append(ChatMessage(role=Role(msg.role), content=msg.content))

        if not history_messages:
            raise StudioError("At least one user or assistant message is required.")

        chat_request = ChatRequest(
            model=chosen_model,
            messages=history_messages,
            system_prompt="\n\n".join(system_parts),
            provider="ollama",
            tools=None,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            timeout_seconds=120.0,
        )

        client = self._ollama_client_factory(
            base_url=ollama_url,
            timeout=120.0,
            max_retries=0,
        )

        with self._cancel_lock:
            if req_id in self._cancelled_ids:
                self._cancelled_ids.discard(req_id)
                with contextlib.suppress(Exception):
                    client.close()
                raise StudioCancelledError("Chat request cancelled before dispatch.")
            self._active_clients[req_id] = client

        try:
            response = client.chat(chat_request)
        except (LLMConnectionError, LLMTimeoutError, LLMError) as exc:
            with self._cancel_lock:
                was_cancelled = req_id in self._cancelled_ids
            if was_cancelled:
                raise StudioCancelledError("Chat request cancelled by user.") from exc
            raise StudioUpstreamError(str(exc)) from exc
        except Exception as exc:
            with self._cancel_lock:
                was_cancelled = req_id in self._cancelled_ids
            if was_cancelled:
                raise StudioCancelledError("Chat request cancelled by user.") from exc
            raise StudioUpstreamError(f"Unexpected Ollama error: {exc}") from exc
        finally:
            with self._cancel_lock:
                self._active_clients.pop(req_id, None)
                was_cancelled = req_id in self._cancelled_ids
                self._cancelled_ids.discard(req_id)
            with contextlib.suppress(Exception):
                client.close()

        if was_cancelled:
            raise StudioCancelledError("Chat request cancelled by user.")

        prompt_tok = response.token_usage.prompt_tokens if response.token_usage else None
        completion_tok = response.token_usage.completion_tokens if response.token_usage else None
        total_tok = response.token_usage.total_tokens if response.token_usage else None

        events.append(
            _new_event(
                "Studio Chat",
                "chat_completed",
                f"Received response from {response.model or chosen_model}",
                phase="chat",
                detail=(
                    f"tokens={total_tok}" if total_tok is not None else None
                ),
            )
        )

        return ChatResponsePayload(
            request_id=req_id,
            model=response.model or chosen_model,
            message=ChatMessagePayload(role="assistant", content=response.content),
            thinking=response.message.thinking,
            latency_seconds=response.latency_seconds,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            total_tokens=total_tok,
            events=events,
        )

    def start_plan(self, payload: PlanRequestPayload) -> StudioRunRecord:
        cfg = self._load_yok_config()
        self._validated_ollama_url(cfg)
        try:
            return self._run_manager.start_plan_run(self.workspace_root, cfg, payload)
        except ValueError as exc:
            raise StudioForbiddenError(str(exc)) from exc

    def start_build(self, payload: BuildRequestPayload) -> StudioRunRecord:
        cfg = self._load_yok_config()
        self._validated_ollama_url(cfg)
        try:
            return self._run_manager.start_build_run(self.workspace_root, cfg, payload)
        except StudioConflictRunError as exc:
            raise StudioConflictError(str(exc)) from exc
        except ValueError as exc:
            raise StudioForbiddenError(str(exc)) from exc

    def get_run(self, run_id: str) -> StudioRunRecord:
        try:
            return self._run_manager.get_run(run_id)
        except StudioRunNotFoundError as exc:
            raise StudioNotFoundError(str(exc)) from exc

    def cancel_run(self, run_id: str) -> RunCancelResponse:
        try:
            return self._run_manager.cancel_run(run_id)
        except StudioRunNotFoundError as exc:
            raise StudioNotFoundError(str(exc)) from exc

    def resolve_approval(
        self, run_id: str, approval_id: str, approved: bool
    ) -> ApprovalDecisionResponse:
        try:
            return self._run_manager.resolve_approval(run_id, approval_id, approved)
        except StudioRunNotFoundError as exc:
            raise StudioNotFoundError(str(exc)) from exc

    # ---- Manual User Terminal Subsystem (strictly separate from AI agents) ----

    def list_terminals(self) -> TerminalListResponse:
        sessions = [
            TerminalSessionSummary(**item) for item in self._terminal_manager.list_sessions()
        ]
        return TerminalListResponse(
            sessions=sessions,
            active_workspace_path=str(self.workspace_root),
        )

    def create_terminal(self, payload: TerminalCreateRequest) -> TerminalCreateResponse:
        rec = self._terminal_manager.create_session(
            self.workspace_root,
            cols=payload.cols,
            rows=payload.rows,
            title=payload.title,
        )
        summary = rec.to_summary_dict()
        return TerminalCreateResponse(
            **summary,
            ws_token=rec.ws_token,
            ws_path=f"/api/terminals/{rec.session_id}/ws",
        )

    def get_terminal_record(self, session_id: str) -> TerminalSessionRecord:
        return self._terminal_manager.get_session(session_id)

    def resize_terminal(
        self, session_id: str, payload: TerminalResizeRequest
    ) -> TerminalActionResponse:
        cols, rows = self._terminal_manager.resize(session_id, payload.cols, payload.rows)
        return TerminalActionResponse(
            session_id=session_id,
            status="resized",
            detail=f"{cols}x{rows}",
        )

    def interrupt_terminal(self, session_id: str) -> TerminalActionResponse:
        self._terminal_manager.interrupt(session_id)
        return TerminalActionResponse(
            session_id=session_id,
            status="interrupted",
            detail="Sent Ctrl+C interrupt signal.",
        )

    def write_terminal_input(self, session_id: str, data: str) -> None:
        self._terminal_manager.write_input(session_id, data)

    def close_terminal(self, session_id: str) -> TerminalActionResponse:
        res = self._terminal_manager.close_session(session_id)
        return TerminalActionResponse(**res)

    def close(self) -> None:
        self._terminal_manager.shutdown()
