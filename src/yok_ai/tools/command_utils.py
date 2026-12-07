"""Shared native Windows-safe command parsing, executable resolution, and env helpers."""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.tools.sandbox import WorkspaceSecurityError, validate_workspace_path

SHELL_ONLY_COMMANDS = frozenset(
    {
        "dir",
        "cls",
        "copy",
        "xcopy",
        "robocopy",
        "move",
        "del",
        "erase",
        "type",
        "echo",
        "set",
        "cd",
        "chdir",
        "mkdir",
        "md",
        "rmdir",
        "rd",
        "ren",
        "rename",
        "assoc",
        "ftype",
        "ver",
        "vol",
        "path",
        "pushd",
        "popd",
        "call",
        "start",
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "bash",
        "bash.exe",
        "sh",
        "zsh",
        "fish",
        "get-childitem",
        "set-location",
        "select-string",
        "write-output",
        "get-content",
        "set-content",
        "remove-item",
        "copy-item",
        "move-item",
        "invoke-webrequest",
        "invoke-restmethod",
        "ls",
        "cat",
        "pwd",
        "rm",
        "cp",
        "mv",
        "export",
        "source",
        "which",
    }
)

WINDOWS_SAFE_ENV_KEYS = frozenset(
    {
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "TEMP",
        "TMP",
        "COMSPEC",
        "PATHEXT",
        "OS",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
    }
)


def split_command_tokens(command: str) -> list[str]:
    """Parse a command string safely on Windows without stripping path backslashes."""
    raw = (command or "").strip()
    if not raw:
        raise ValueError("Argument 'command' must be a non-empty string.")
    if "\n" in raw or "\r" in raw:
        raise ValueError("Multi-line commands are not supported.")
    tokens = shlex.split(raw, posix=False)
    cleaned: list[str] = []
    for tok in tokens:
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in {'"', "'"}:
            inner = tok[1:-1]
            if tok[0] == '"':
                inner = inner.replace('\\"', '"')
            cleaned.append(inner)
        else:
            cleaned.append(tok)
    if not cleaned or not cleaned[0].strip():
        raise ValueError("Executable name cannot be empty.")
    return cleaned


def has_unsafe_shell_syntax(command: str, *, allow_quoted_semicolons: bool = False) -> bool:
    """Return True if command contains shell chaining, redirection, or command substitution."""
    raw = command or ""
    if any(ch in raw for ch in "\r\n`"):
        return True
    if "$(" in raw:
        return True
    in_single = False
    in_double = False
    for idx, ch in enumerate(raw):
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single and (idx == 0 or raw[idx - 1] != "\\"):
            in_double = not in_double
            continue
        if in_single or in_double:
            if ch in {"|"} and not allow_quoted_semicolons:
                return True
            if ch == ";" and not allow_quoted_semicolons:
                return True
            if ch in {"&", ">", "<"} and not allow_quoted_semicolons:
                return True
            continue
        if ch in {"|", "&", ";", ">", "<", "$"}:
            return True
    return False


def resolve_workspace_working_dir(
    workspace: Path, working_directory: str | None
) -> tuple[Path | None, str | None, str | None]:
    """Validate optional relative working_directory inside workspace."""
    root = workspace.resolve()
    if not working_directory or str(working_directory).strip() in {"", "."}:
        if not root.is_dir():
            return (
                None,
                "invalid_working_directory",
                f"Workspace root directory does not exist: '{root}'.",
            )
        return root, None, None
    raw_dir = str(working_directory).strip()
    try:
        resolved = validate_workspace_path(root, raw_dir)
    except WorkspaceSecurityError as exc:
        return (
            None,
            "workspace_violation",
            f"Workspace Security Error: Working directory '{raw_dir}' is outside or protected in "
            f"workspace '{root}': {exc}",
        )
    if not resolved.exists() or not resolved.is_dir():
        return (
            None,
            "invalid_working_directory",
            f"Working directory '{raw_dir}' does not exist inside workspace '{root}'.",
        )
    return resolved.resolve(), None, None


def resolve_python_executable(workspace: Path) -> str | None:
    """Resolve the active workspace, VIRTUAL_ENV, current interpreter, or PATH Python."""
    root = workspace.resolve()
    candidates: list[Path] = []
    if os.name == "nt":
        candidates.extend(
            [
                root / ".venv" / "Scripts" / "python.exe",
                root / "venv" / "Scripts" / "python.exe",
            ]
        )
    else:
        candidates.extend(
            [
                root / ".venv" / "bin" / "python",
                root / "venv" / "bin" / "python",
            ]
        )
    venv_env = os.environ.get("VIRTUAL_ENV")
    if venv_env:
        vp = Path(venv_env)
        candidates.append(
            vp / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
    if sys.executable:
        candidates.append(Path(sys.executable))
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return shutil.which("python") or shutil.which("python3")


def resolve_node_executable() -> str | None:
    """Resolve Node.js executable from PATH or standard Windows install directories."""
    found = shutil.which("node") or shutil.which("node.exe")
    if found:
        return found
    if os.name == "nt":
        for base_env in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(base_env)
            if not base:
                continue
            for rel in ("nodejs/node.exe", "Programs/nodejs/node.exe"):
                cand = Path(base) / rel
                if cand.is_file():
                    return str(cand)
    return None


def resolve_permitted_executable(
    argv: list[str],
    workspace: Path,
    *,
    allowed_stems: frozenset[str],
) -> tuple[list[str] | None, str | None, str | None]:
    """Resolve an allowed command executable and normalize Windows `.exe`/venv targets."""
    raw_exe = argv[0]
    exe_name = Path(raw_exe).name.lower()
    exe_stem = exe_name[:-4] if exe_name.endswith(".exe") else exe_name
    if exe_stem not in allowed_stems and exe_name not in allowed_stems:
        if exe_stem in SHELL_ONLY_COMMANDS or exe_name in SHELL_ONLY_COMMANDS:
            return (
                None,
                "unsupported_command",
                f"Unsupported command '{raw_exe}': shell builtins and terminal aliases cannot "
                "run without a shell. Use python, pytest, or node directly.",
            )
        return (
            None,
            "unsupported_command",
            f"Unsupported executable '{raw_exe}'. Permitted executables: "
            f"{', '.join(sorted(allowed_stems))}.",
        )

    has_sep = "/" in raw_exe or "\\" in raw_exe or (len(raw_exe) >= 2 and raw_exe[1] == ":")
    if has_sep:
        p = Path(raw_exe)
        if ".." in p.parts:
            return (
                None,
                "workspace_violation",
                f"Executable path '{raw_exe}' cannot use parent directory traversal ('..').",
            )
        cand = p if p.is_absolute() else (workspace.resolve() / p).resolve()
        if not p.is_absolute() and not cand.is_relative_to(workspace.resolve()):
            return (
                None,
                "workspace_violation",
                f"Relative executable path '{raw_exe}' escapes authorized workspace.",
            )
        if not cand.is_file() and os.name == "nt" and not cand.suffix:
            exe_cand = cand.with_suffix(".exe")
            if exe_cand.is_file():
                cand = exe_cand
        if not cand.is_file():
            return (
                None,
                "executable_not_found",
                f"Executable not found at path '{raw_exe}'. Verify Python/venv/Node installation.",
            )
        if exe_stem in {"pytest", "py.test"}:
            # Prefer running via paired venv python -m pytest to avoid Windows launcher issues.
            paired_py = cand.with_name("python.exe" if os.name == "nt" else "python")
            if paired_py.is_file():
                return [str(paired_py), "-m", "pytest", *argv[1:]], None, None
        return [str(cand), *argv[1:]], None, None

    if exe_stem in {"python", "python3", "py"}:
        py_args = list(argv[1:])
        if exe_stem == "py" and py_args and re.fullmatch(r"-[23](?:\.\d+)?", py_args[0]):
            py_args = py_args[1:]
        py_exe = resolve_python_executable(workspace)
        if not py_exe:
            return (
                None,
                "executable_not_found",
                f"Python executable '{raw_exe}' not found in workspace .venv, active "
                "VIRTUAL_ENV, sys.executable, or PATH.",
            )
        return [py_exe, *py_args], None, None

    if exe_stem in {"pytest", "py.test"}:
        py_exe = resolve_python_executable(workspace)
        if py_exe:
            return [py_exe, "-m", "pytest", *argv[1:]], None, None
        pytest_bin = shutil.which(exe_name) or shutil.which("pytest")
        if not pytest_bin:
            return (
                None,
                "executable_not_found",
                f"Pytest executable '{raw_exe}' and backing Python interpreter were not found.",
            )
        return [pytest_bin, *argv[1:]], None, None

    if exe_stem == "node":
        node_exe = resolve_node_executable()
        if not node_exe:
            return (
                None,
                "executable_not_found",
                "Node.js executable ('node') not found on PATH or standard install locations.",
            )
        return [node_exe, *argv[1:]], None, None

    found = shutil.which(raw_exe)
    if not found:
        return None, "executable_not_found", f"Executable '{raw_exe}' not found on PATH."
    return [found, *argv[1:]], None, None


def build_isolated_command_env(
    resolved_exe: str | None = None,
    *,
    inherit_pythonpath: bool = False,
) -> dict[str, str]:
    """Construct a sanitized Windows-compatible environment without leaking host secrets."""
    env = {k: v for k, v in os.environ.items() if k.upper() in WINDOWS_SAFE_ENV_KEYS}
    path_parts: list[str] = []
    if resolved_exe:
        exe_dir = str(Path(resolved_exe).parent)
        if exe_dir:
            path_parts.append(exe_dir)
    if os.environ.get("PATH"):
        path_parts.append(os.environ["PATH"])
    if path_parts:
        env["PATH"] = os.pathsep.join(path_parts)

    venv_root: Path | None = None
    if resolved_exe:
        parent = Path(resolved_exe).parent
        if parent.name.lower() in {"scripts", "bin"} and (parent.parent / "pyvenv.cfg").is_file():
            venv_root = parent.parent
    if venv_root is not None:
        env["VIRTUAL_ENV"] = str(venv_root)
    elif os.environ.get("VIRTUAL_ENV") and Path(os.environ["VIRTUAL_ENV"]).is_dir():
        env["VIRTUAL_ENV"] = os.environ["VIRTUAL_ENV"]

    if inherit_pythonpath and os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]

    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8:replace",
        PYTHONNOUSERSITE="1",
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    return env


def terminate_process_tree(pid: int) -> None:
    """Terminate a process and any child processes it spawned on Windows or POSIX."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                check=False,
                timeout=5.0,
            )
    with contextlib.suppress(Exception):
        import signal

        os.kill(pid, signal.SIGTERM)


@dataclass
class BoundedSubprocessResult:
    """Structured result from bounded direct-argv subprocess execution."""

    success: bool
    exit_code: int | None
    stdout: str
    stderr: str
    error: str | None
    failure_category: str
    resolved_executable: str
    cwd: str
    timed_out: bool = False
    cancelled: bool = False


def execute_bounded_argv(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdin_text: str | None = None,
    timeout: float = 30.0,
    cancel_event: threading.Event | None = None,
    max_output_bytes: int = 1_000_000,
) -> BoundedSubprocessResult:
    """Execute argv without a shell, capturing UTF-8 stdout/stderr and cleaning timeouts."""
    resolved_exe = argv[0]
    cwd_str = str(cwd)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    with (
        tempfile.TemporaryFile() as out_f,
        tempfile.TemporaryFile() as err_f,
        tempfile.TemporaryFile() as in_f,
    ):
        if stdin_text is not None:
            in_f.write(stdin_text.encode("utf-8", errors="replace"))
            in_f.seek(0)
        try:
            process = subprocess.Popen(
                argv,
                cwd=cwd_str,
                env=env,
                stdin=in_f if stdin_text is not None else subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                shell=False,
                creationflags=creationflags,
            )
        except FileNotFoundError as exc:
            return BoundedSubprocessResult(
                success=False,
                exit_code=None,
                stdout="",
                stderr="",
                error=f"Executable not found for '{resolved_exe}': {exc}",
                failure_category="executable_not_found",
                resolved_executable=resolved_exe,
                cwd=cwd_str,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return BoundedSubprocessResult(
                success=False,
                exit_code=None,
                stdout="",
                stderr="",
                error=f"Process startup failed for '{resolved_exe}': {exc}",
                failure_category="process_startup_failed",
                resolved_executable=resolved_exe,
                cwd=cwd_str,
            )

        deadline = time.monotonic() + max(0.05, float(timeout))
        timed_out = False
        cancelled = False
        reason: str | None = None
        failure_category = "success"

        while process.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                reason = "Execution cancelled by user."
                failure_category = "cancelled"
                terminate_process_tree(process.pid)
                if process.poll() is None:
                    with contextlib.suppress(Exception):
                        process.kill()
                break
            if time.monotonic() >= deadline:
                timed_out = True
                reason = f"Command timed out after {timeout:g} seconds"
                failure_category = "timeout"
                terminate_process_tree(process.pid)
                if process.poll() is None:
                    with contextlib.suppress(Exception):
                        process.kill()
                break
            if out_f.tell() + err_f.tell() > max_output_bytes:
                timed_out = True
                reason = "Command output limit exceeded"
                failure_category = "output_limit_exceeded"
                terminate_process_tree(process.pid)
                if process.poll() is None:
                    with contextlib.suppress(Exception):
                        process.kill()
                break
            time.sleep(0.03)

        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=5)
        if process.poll() is None:
            terminate_process_tree(process.pid)
            with contextlib.suppress(Exception):
                process.kill()

        out_f.seek(0)
        err_f.seek(0)
        stdout = sanitize_secret(out_f.read(max_output_bytes).decode("utf-8", errors="replace"))
        stderr = sanitize_secret(err_f.read(max_output_bytes).decode("utf-8", errors="replace"))

        rc = process.returncode
        if cancelled:
            return BoundedSubprocessResult(
                success=False,
                exit_code=rc,
                stdout=stdout,
                stderr=stderr,
                error=reason,
                failure_category="cancelled",
                resolved_executable=resolved_exe,
                cwd=cwd_str,
                cancelled=True,
            )
        if timed_out:
            return BoundedSubprocessResult(
                success=False,
                exit_code=124,
                stdout=stdout,
                stderr=stderr,
                error=reason,
                failure_category=failure_category,
                resolved_executable=resolved_exe,
                cwd=cwd_str,
                timed_out=True,
            )
        if rc != 0:
            return BoundedSubprocessResult(
                success=False,
                exit_code=rc,
                stdout=stdout,
                stderr=stderr,
                error=f"Command exited with status {rc}",
                failure_category="nonzero_exit",
                resolved_executable=resolved_exe,
                cwd=cwd_str,
            )
        return BoundedSubprocessResult(
            success=True,
            exit_code=0,
            stdout=stdout,
            stderr=stderr,
            error=None,
            failure_category="success",
            resolved_executable=resolved_exe,
            cwd=cwd_str,
        )


STANDARD_COMMAND_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "description": "Permitted verification or runtime command to execute cleanly.",
        },
        "timeout_seconds": {
            "type": "number",
            "description": "Maximum execution time in seconds.",
            "maximum": 300.0,
        },
        "timeout": {
            "type": "number",
            "description": "Alias for timeout_seconds.",
        },
        "working_directory": {
            "type": "string",
            "description": "Optional working directory relative to workspace root.",
        },
        "execution_mode": {
            "type": "string",
            "enum": ["captured", "interactive"],
            "description": "Optional execution mode ('captured' supported in automated workflows).",
        },
        "stdin_data": {
            "type": "string",
            "description": "Optional stdin text for captured execution.",
        },
        "stdin": {
            "type": "string",
            "description": "Alias for stdin_data.",
        },
        "input": {
            "type": "string",
            "description": "Alias for stdin_data.",
        },
    },
    "required": ["command"],
    "additionalProperties": False,
}
