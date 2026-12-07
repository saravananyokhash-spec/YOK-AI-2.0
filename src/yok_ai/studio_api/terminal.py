"""Native ConPTY terminal subsystem for YOK-AI 2.0 Studio.

Manages persistent user-controlled Windows PowerShell sessions scoped to explicit
workspace directories. Strictly isolated from autonomous Chat, Plan, and Build agents.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import hmac
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

MAX_TERMINAL_SESSIONS = 12
MAX_SCROLLBACK_CHARS = 250_000
MAX_INPUT_CHARS = 65_536

MANUAL_TERMINAL_SANDBOX_NOTICE = (
    "Manual PowerShell terminal executes commands with the current Windows user's "
    "permissions and is not an OS sandbox."
)


class TerminalError(Exception):
    """Base error for Studio terminal lifecycle operations."""

    status_code: int = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class TerminalNotFoundError(TerminalError):
    """Raised when a terminal session ID does not exist."""

    status_code = 404


class TerminalUnauthorizedError(TerminalError):
    """Raised when WebSocket/session authentication fails."""

    status_code = 403


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _clamp_cols(cols: int) -> int:
    return max(20, min(500, int(cols)))


def _clamp_rows(rows: int) -> int:
    return max(5, min(200, int(rows)))


def resolve_powershell_executable() -> str:
    """Resolve the native Windows PowerShell 5.1 executable path."""
    system_root = os.environ.get("SYSTEMROOT") or os.environ.get("WINDIR") or r"C:\Windows"
    candidate = (
        Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    )
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("powershell.exe") or shutil.which("powershell")
    if found:
        return found
    raise TerminalError("Windows PowerShell executable (powershell.exe) not found.", 500)


def _ensure_cli_shim_dir(python_exe: Path) -> Path:
    """Create a per-process shim folder so 'yok' inside Studio terminals invokes SELFDEV."""
    shim_dir = Path(tempfile.mkdtemp(prefix="yok_studio_term_bin_"))
    py_str = str(python_exe)
    (shim_dir / "yok.ps1").write_text(
        f'& "{py_str}" -m yok_ai.cli @args\r\n',
        encoding="utf-8",
    )
    (shim_dir / "yok.cmd").write_text(
        f'@echo off\r\n"{py_str}" -m yok_ai.cli %*\r\n',
        encoding="utf-8",
    )
    return shim_dir


def _build_terminal_env(shim_dir: Path) -> dict[str, str]:
    """Build PowerShell environment wired to venv Python and SELFDEV source."""
    env: dict[str, str] = {
        str(k): str(v) for k, v in os.environ.items() if k and v is not None
    }
    py_exe = Path(sys.executable).resolve()
    venv_scripts = py_exe.parent
    venv_root = venv_scripts.parent
    selfdev_src = Path(__file__).resolve().parents[2]

    path_parts = [str(shim_dir), str(venv_scripts)]
    existing_path = env.get("PATH", "")
    if existing_path:
        path_parts.append(existing_path)
    env["PATH"] = os.pathsep.join(dict.fromkeys(p for p in path_parts if p))

    if (venv_root / "pyvenv.cfg").is_file() or venv_scripts.name.lower() == "scripts":
        env["VIRTUAL_ENV"] = str(venv_root)

    if (selfdev_src / "yok_ai" / "__init__.py").is_file():
        existing_py_path = env.get("PYTHONPATH", "").strip()
        if existing_py_path:
            parts = [str(selfdev_src), *existing_py_path.split(os.pathsep)]
            env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for p in parts if p))
        else:
            env["PYTHONPATH"] = str(selfdev_src)

    env["PYTHONIOENCODING"] = "utf-8"
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    env["YOK_STUDIO_TERMINAL"] = "1"
    # Never inherit privilege flags or override user profile security.
    return env


def _spawn_conpty(
    argv: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    rows: int,
    cols: int,
) -> Any:
    """Spawn a Windows ConPTY process via pywinpty."""
    if os.name != "nt":
        raise TerminalError("ConPTY PowerShell sessions require Windows.", 501)
    try:
        import winpty
    except ImportError as exc:
        raise TerminalError(
            "pywinpty is not installed in the active Python environment.",
            500,
        ) from exc

    return winpty.PtyProcess.spawn(
        argv,
        cwd=cwd,
        env=env,
        dimensions=(rows, cols),
    )


def _terminate_pid_tree(pid: int | None) -> None:
    """Terminate a ConPTY shell and its child process tree cleanly on Windows."""
    if not isinstance(pid, int) or pid <= 0 or os.name != "nt":
        return
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with contextlib.suppress(Exception):
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=creationflags,
        )


@dataclass
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[dict[str, Any]]


@dataclass
class TerminalSessionRecord:
    """Single live or exited ConPTY PowerShell terminal session."""

    session_id: str
    title: str
    workspace_path: str
    workspace_name: str
    shell: str
    created_at: str
    cols: int
    rows: int
    ws_token: str
    pty: Any
    status: Literal["running", "exited"] = "running"
    exit_code: int | None = None
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    scrollback: deque[tuple[int, str]] = field(default_factory=deque)
    scrollback_chars: int = 0
    output_seq: int = 0
    subscribers: list[_Subscriber] = field(default_factory=list)
    reader_thread: threading.Thread | None = None

    def append_output(self, chunk: str) -> None:
        if not chunk:
            return
        with self.lock:
            self.output_seq += 1
            seq = self.output_seq
            self.scrollback.append((seq, chunk))
            self.scrollback_chars += len(chunk)
            while self.scrollback_chars > MAX_SCROLLBACK_CHARS and self.scrollback:
                _, dropped = self.scrollback.popleft()
                self.scrollback_chars -= len(dropped)
            subs = list(self.subscribers)
        msg = {"type": "output", "seq": seq, "data": chunk}
        for sub in subs:
            with contextlib.suppress(RuntimeError):
                sub.loop.call_soon_threadsafe(sub.queue.put_nowait, msg)

    def mark_exited(self, exit_code: int | None) -> None:
        with self.lock:
            if self.status == "exited":
                return
            self.status = "exited"
            self.exit_code = exit_code
            subs = list(self.subscribers)
        msg = {
            "type": "status",
            "status": "exited",
            "exit_code": exit_code,
            "workspace_path": self.workspace_path,
        }
        for sub in subs:
            with contextlib.suppress(RuntimeError):
                sub.loop.call_soon_threadsafe(sub.queue.put_nowait, msg)

    def attach(
        self, loop: asyncio.AbstractEventLoop
    ) -> tuple[list[dict[str, Any]], asyncio.Queue[dict[str, Any]]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=2048)
        with self.lock:
            replay = [
                {"type": "output", "seq": seq, "data": chunk}
                for seq, chunk in self.scrollback
            ]
            status_msg = {
                "type": "status",
                "status": self.status,
                "exit_code": self.exit_code,
                "workspace_path": self.workspace_path,
            }
            sub = _Subscriber(loop=loop, queue=queue)
            self.subscribers.append(sub)
        return [status_msg, *replay], queue

    def detach(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self.lock:
            self.subscribers = [s for s in self.subscribers if s.queue is not queue]

    def to_summary_dict(self) -> dict[str, Any]:
        with self.lock:
            return {
                "session_id": self.session_id,
                "title": self.title,
                "workspace_path": self.workspace_path,
                "workspace_name": self.workspace_name,
                "shell": self.shell,
                "status": self.status,
                "exit_code": self.exit_code,
                "cols": self.cols,
                "rows": self.rows,
                "created_at": self.created_at,
                "sandbox_notice": MANUAL_TERMINAL_SANDBOX_NOTICE,
            }


class StudioTerminalManager:
    """Thread-safe manager for persistent native PowerShell ConPTY sessions."""

    def __init__(
        self,
        *,
        pty_spawner: Callable[..., Any] | None = None,
        powershell_resolver: Callable[[], str] | None = None,
    ) -> None:
        self._pty_spawner = pty_spawner or _spawn_conpty
        self._powershell_resolver = powershell_resolver or resolve_powershell_executable
        self._lock = threading.RLock()
        self._sessions: dict[str, TerminalSessionRecord] = {}
        self._counter = 0
        self._shim_dir: Path | None = None
        atexit.register(self.shutdown)

    def _get_shim_dir(self) -> Path:
        with self._lock:
            if self._shim_dir is None or not self._shim_dir.is_dir():
                self._shim_dir = _ensure_cli_shim_dir(Path(sys.executable).resolve())
            return self._shim_dir

    def create_session(
        self,
        workspace_root: Path,
        *,
        cols: int = 100,
        rows: int = 28,
        title: str | None = None,
    ) -> TerminalSessionRecord:
        ws = workspace_root.resolve()
        if not ws.exists() or not ws.is_dir():
            raise TerminalError(f"Invalid terminal workspace directory: {ws}", 400)

        safe_cols = _clamp_cols(cols)
        safe_rows = _clamp_rows(rows)

        with self._lock:
            running = [s for s in self._sessions.values() if s.status == "running" and not s.closed]
            if len(running) >= MAX_TERMINAL_SESSIONS:
                raise TerminalError(
                    f"Maximum active terminal limit ({MAX_TERMINAL_SESSIONS}) reached. "
                    "Close an existing terminal session first.",
                    429,
                )
            self._counter += 1
            session_num = self._counter
            default_title = f"PowerShell {session_num}"
            session_title = (title or default_title).strip() or default_title
            shim_dir = self._get_shim_dir()

        ps_exe = self._powershell_resolver()
        argv = [ps_exe, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass"]
        env = _build_terminal_env(shim_dir)

        try:
            pty = self._pty_spawner(
                argv,
                cwd=str(ws),
                env=env,
                rows=safe_rows,
                cols=safe_cols,
            )
        except TerminalError:
            raise
        except Exception as exc:
            raise TerminalError(f"Failed to start PowerShell ConPTY session: {exc}", 500) from exc

        record = TerminalSessionRecord(
            session_id=f"term-{uuid.uuid4().hex[:10]}",
            title=session_title[:64],
            workspace_path=str(ws),
            workspace_name=ws.name or str(ws),
            shell=Path(ps_exe).name,
            created_at=_utc_now_iso(),
            cols=safe_cols,
            rows=safe_rows,
            ws_token=secrets.token_urlsafe(24),
            pty=pty,
        )

        reader = threading.Thread(
            target=self._read_loop,
            args=(record,),
            name=f"yok-pty-{record.session_id}",
            daemon=True,
        )
        record.reader_thread = reader
        with self._lock:
            self._sessions[record.session_id] = record
        reader.start()
        return record

    def _read_loop(self, record: TerminalSessionRecord) -> None:
        pty = record.pty
        try:
            while not record.closed:
                try:
                    data = pty.read(4096)
                except EOFError:
                    break
                except OSError:
                    break
                if data:
                    if isinstance(data, bytes):
                        text = data.decode("utf-8", errors="replace")
                    else:
                        text = str(data)
                    record.append_output(text)
                else:
                    if hasattr(pty, "isalive") and not pty.isalive():
                        break
        finally:
            exit_code = None
            with contextlib.suppress(Exception):
                raw_code = getattr(pty, "exitstatus", None)
                if raw_code is None and hasattr(pty, "isalive") and not pty.isalive():
                    raw_code = getattr(pty, "exitstatus", None)
                if isinstance(raw_code, int):
                    exit_code = raw_code
            record.mark_exited(exit_code)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._sessions.values())
        return [s.to_summary_dict() for s in sessions]

    def get_session(self, session_id: str) -> TerminalSessionRecord:
        clean_id = (session_id or "").strip()
        with self._lock:
            rec = self._sessions.get(clean_id)
        if rec is None:
            raise TerminalNotFoundError(f"Terminal session not found: {clean_id}")
        return rec

    def verify_ws_session(self, session_id: str, provided_token: str) -> TerminalSessionRecord:
        rec = self.get_session(session_id)
        if not provided_token or not hmac.compare_digest(provided_token, rec.ws_token):
            raise TerminalUnauthorizedError("Invalid terminal session authentication token.")
        return rec

    def write_input(self, session_id: str, data: str) -> None:
        rec = self.get_session(session_id)
        if rec.closed or rec.status != "running":
            raise TerminalError("Terminal session is no longer running.", 409)
        if not data:
            return
        payload = data[:MAX_INPUT_CHARS]
        try:
            rec.pty.write(payload)
        except Exception as exc:
            rec.mark_exited(None)
            raise TerminalError(f"Failed to write to terminal session: {exc}", 409) from exc

    def resize(self, session_id: str, cols: int, rows: int) -> tuple[int, int]:
        rec = self.get_session(session_id)
        safe_cols = _clamp_cols(cols)
        safe_rows = _clamp_rows(rows)
        with rec.lock:
            rec.cols = safe_cols
            rec.rows = safe_rows
        if not rec.closed and rec.status == "running":
            with contextlib.suppress(Exception):
                rec.pty.setwinsize(safe_rows, safe_cols)
        return safe_cols, safe_rows

    def interrupt(self, session_id: str) -> None:
        rec = self.get_session(session_id)
        if rec.closed or rec.status != "running":
            return
        try:
            rec.pty.write("\x03")
        except Exception as exc:
            raise TerminalError(f"Failed to send interrupt signal: {exc}", 409) from exc

    def close_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self._sessions.pop(session_id.strip(), None)
        if rec is None:
            raise TerminalNotFoundError(f"Terminal session not found: {session_id}")

        rec.closed = True
        pid = getattr(rec.pty, "pid", None)
        if hasattr(rec.pty, "isalive") and rec.pty.isalive():
            _terminate_pid_tree(pid)
        with contextlib.suppress(Exception):
            rec.pty.close(force=True)
        with contextlib.suppress(Exception):
            if hasattr(rec.pty, "terminate"):
                rec.pty.terminate(force=True)
        rec.mark_exited(rec.exit_code)
        return {
            "session_id": rec.session_id,
            "status": "closed",
            "detail": f"Closed terminal session '{rec.title}'.",
        }

    def shutdown(self) -> None:
        with self._lock:
            session_ids = list(self._sessions.keys())
            shim_dir = self._shim_dir
            self._shim_dir = None
        for sid in session_ids:
            with contextlib.suppress(Exception):
                self.close_session(sid)
        if shim_dir is not None and shim_dir.is_dir():
            with contextlib.suppress(OSError):
                shutil.rmtree(shim_dir, ignore_errors=True)
