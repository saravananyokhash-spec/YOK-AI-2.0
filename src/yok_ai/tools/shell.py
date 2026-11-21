"""Shell command execution tool with safety controls, authorization, and process management."""

import contextlib
import logging
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import click

from yok_ai.tools.base import BaseTool, CommandAuthorizer, ToolContext, ToolResult
from yok_ai.tools.sandbox import WorkspaceSecurityError, validate_workspace_path

logger = logging.getLogger("yok_ai.tools.shell")

# Sanity blocklist for blatantly destructive commands.
# NOTE: This blocklist is NOT a security boundary or sandbox. It serves merely
# as a secondary defense-in-depth warning. Centralized authorization is mandatory.
BLOCKED_COMMAND_SUBSTRINGS = [
    "format ",
    "rmdir /s /q c:\\",
    "del /f /s /q c:\\",
    "shutdown ",
    ":(){ :|:& };:",
]


class DenyAllAuthorizer:
    """Default authorizer that rejects all shell command executions."""

    def is_authorized(self, command: str, context: ToolContext) -> bool:
        """Deny all command executions by default."""
        return False


class AllowAllAuthorizer:
    """Authorizer that allows all commands (for testing or explicit bypass)."""

    def is_authorized(self, command: str, context: ToolContext) -> bool:
        """Allow all command executions."""
        return True


class CallbackAuthorizer:
    """Authorizer delegating authorization to a custom callback function."""

    def __init__(self, callback: Callable[[str, ToolContext], bool]) -> None:
        self._callback = callback

    def is_authorized(self, command: str, context: ToolContext) -> bool:
        return bool(self._callback(command, context))


class InteractiveAuthorizer:
    """Authorizer prompting an interactive human operator for confirmation."""

    def is_authorized(self, command: str, context: ToolContext) -> bool:
        prompt_msg = (
            f"\n[SECURITY APPROVAL REQUIRED]\n"
            f"Workspace: {context.workspace}\n"
            f"Command:   {command}\n"
            f"Authorize execution?"
        )
        if os.environ.get("YOK_SHELL_APPROVE") == "1":
            click.echo(prompt_msg)
            click.secho(
                "Execution approved via YOK_SHELL_APPROVE environment policy.",
                fg="green",
            )
            return True

        try:
            return click.confirm(prompt_msg, default=False)
        except Exception:
            # If interactive input is unavailable (e.g. non-TTY), fail closed
            return False


class SafeTestCommandAuthorizer:
    """Tightly restricted authorization policy for autonomous testing on Windows host.

    Security Boundaries and Design:
    - Default-Deny: Rejects all commands by default unless strictly matching the test policy.
    - Metacharacter Rejection: Blocks chaining, redirection, pipes, expansion, subshells
      (&, |, ;, >, <, ^, %, $, `, \\r, \\n).
    - Executable Whitelist: Only permits python / pytest within workspace.
    - Argument Enforcement: Blocks arbitrary code execution (-c, -o, dangerous modules,
      UNC/traversal paths).
    - Defense-in-Depth Notice: A command whitelist is a process-level policy gate and does NOT
      provide kernel-level isolation, filesystem virtualization, or an OS sandbox.
    """

    ALLOWED_EXECUTABLES = {
        "pytest",
        "pytest.exe",
        "python",
        "python.exe",
        "py",
        "py.exe",
        ".venv\\scripts\\pytest",
        ".venv\\scripts\\pytest.exe",
        ".venv\\scripts\\python",
        ".venv\\scripts\\python.exe",
    }

    FORBIDDEN_METACHARS = set("&|;><^%$`\r\n")

    FORBIDDEN_PYTEST_OPTIONS = {
        "-o",
        "--override-ini",
        "-p",
        "--plugin",
        "-c",
        "--config-file",
        "--import-mode",
    }

    def is_authorized(self, command: str, context: ToolContext) -> bool:
        """Evaluate command against safe testing whitelist and strict security controls."""
        cleaned = command.strip()
        if not cleaned:
            return False

        # 1. Block command chaining, redirection, piping, and shell metacharacters
        for char in self.FORBIDDEN_METACHARS:
            if char in cleaned:
                logger.warning(
                    "Command '%s' rejected: contains forbidden shell metacharacter '%s'",
                    command,
                    char,
                )
                return False

        # 2. Block UNC paths, drive jumps, and directory traversal
        if "\\\\" in cleaned or "//" in cleaned or ".." in cleaned:
            logger.warning(
                "Command '%s' rejected: contains UNC path or directory traversal",
                command,
            )
            return False

        # 3. Tokenize command arguments safely
        try:
            tokens = shlex.split(cleaned, posix=False)
        except Exception as exc:
            logger.warning("Command '%s' rejected: failed to tokenize: %s", command, exc)
            return False

        if not tokens:
            return False

        raw_exe = tokens[0].strip().strip('"').strip("'").lower()
        if raw_exe.startswith(".\\") or raw_exe.startswith("./"):
            raw_exe = raw_exe[2:]

        exe_base = os.path.basename(raw_exe)
        if raw_exe not in self.ALLOWED_EXECUTABLES and exe_base not in self.ALLOWED_EXECUTABLES:
            logger.warning(
                "Command '%s' rejected: executable '%s' not in test whitelist",
                command,
                tokens[0],
            )
            return False

        is_python = "python" in exe_base or exe_base in ("py", "py.exe")
        is_pytest = "pytest" in exe_base

        args = tokens[1:]

        # 4. Enforce Python execution restrictions
        if is_python:
            if not args:
                logger.warning(
                    "Command '%s' rejected: interactive Python shell is not permitted",
                    command,
                )
                return False

            first_arg = args[0].strip().strip('"').strip("'")
            if first_arg == "-c":
                logger.warning(
                    "Command '%s' rejected: inline code execution (-c) is forbidden",
                    command,
                )
                return False

            if first_arg == "-m":
                if len(args) < 2:
                    logger.warning("Command '%s' rejected: missing module after -m", command)
                    return False
                module_name = args[1].strip().strip('"').strip("'").lower()
                if module_name != "pytest":
                    logger.warning(
                        "Command '%s' rejected: only '-m pytest' is authorized, got '-m %s'",
                        command,
                        module_name,
                    )
                    return False
                pytest_args = args[2:]
            elif first_arg.endswith(".py"):
                try:
                    script_path = (context.workspace / first_arg).resolve()
                    if not script_path.is_relative_to(context.workspace.resolve()):
                        logger.warning("Command '%s' rejected: script escapes workspace", command)
                        return False
                except Exception:
                    return False
                pytest_args = args[1:]
            else:
                logger.warning(
                    "Command '%s' rejected: python argument must be '-m pytest' or a '.py' script",
                    command,
                )
                return False
        elif is_pytest:
            pytest_args = args
        else:
            return False

        # 5. Enforce Pytest argument restrictions
        for arg in pytest_args:
            clean_arg = arg.strip().strip('"').strip("'")
            opt_key = clean_arg.split("=")[0].strip()
            if opt_key in self.FORBIDDEN_PYTEST_OPTIONS:
                logger.warning(
                    "Command '%s' rejected: forbidden pytest option '%s'",
                    command,
                    opt_key,
                )
                return False
            if clean_arg.endswith(".py") or ".py::" in clean_arg:
                file_part = clean_arg.split("::")[0].strip()
                try:
                    test_path = (context.workspace / file_part).resolve()
                    if not test_path.is_relative_to(context.workspace.resolve()):
                        logger.warning(
                            "Command '%s' rejected: test path '%s' escapes workspace",
                            command,
                            file_part,
                        )
                        return False
                except Exception:
                    return False

        return True


def _terminate_process_tree(pid: int) -> None:
    """Terminate a process and all child processes it spawned on Windows.

    Uses Windows taskkill /F /T /PID to tear down the entire process subtree.

    Documented Limitations of Process-Tree Termination:
    1. If a descendant process detached itself via CREATE_NEW_PROCESS_GROUP,
       DETACHED_PROCESS, or Windows Job Breakaway flags, process hierarchy tracking
       by taskkill may fail to associate the detached child.
    2. In extremely high-churn systems, if a PID is recycled immediately before taskkill
       executes, an unrelated newly spawned process could receive the termination signal.
    3. If a child process is elevated via UAC with higher integrity than the agent,
       standard user privileges are insufficient to terminate it.
    """
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                check=False,
                timeout=5.0,
            )
        except Exception as exc:
            logger.warning("Failed to taskkill process tree for PID %d: %s", pid, exc)
    with contextlib.suppress(Exception):
        import os
        import signal

        os.kill(pid, signal.SIGTERM)


class RunShellCommandTool(BaseTool):
    """Tool to execute shell commands inside the workspace directory.

    SECURITY ARCHITECTURE NOTICE:
    - Setting `cwd=workspace` DOES NOT sandbox the process. Child processes inherit
      host system access and can read, write, or execute files anywhere on the system.
    - Shell execution is DENIED BY DEFAULT unless an authorizer explicitly approves it.
    - Command approval is permission for a specific command line, NOT proof of OS-level containment.
    """

    def __init__(
        self,
        authorizer: CommandAuthorizer | Callable[[str, ToolContext], bool] | None = None,
    ) -> None:
        self._authorizer = authorizer

    @property
    def name(self) -> str:
        return "run_shell_command"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command inside the workspace directory. "
            "Requires explicit security authorization. "
            "Returns standard output, standard error, and process exit code."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command line to execute.",
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        "Maximum execution time in seconds (default: 30.0, maximum: 300.0)."
                    ),
                    "default": 30.0,
                    "maximum": 300.0,
                },
                "working_directory": {
                    "type": "string",
                    "description": (
                        "Optional working directory relative to the workspace "
                        "(e.g., 'task_manager'). Defaults to workspace root."
                    ),
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        }

    def _check_authorization(self, command: str, context: ToolContext) -> bool:
        """Determine authorization via context or tool authorizer, defaulting to False."""
        # 1. Check context authorizer first
        if context.authorizer is not None:
            if callable(context.authorizer):
                return bool(context.authorizer(command, context))
            return bool(context.authorizer.is_authorized(command, context))

        # 2. Check tool-level authorizer
        if self._authorizer is not None:
            if callable(self._authorizer):
                return bool(self._authorizer(command, context))
            return bool(self._authorizer.is_authorized(command, context))

        # 3. Denied by default
        return False

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        command = arguments.get("command")
        if not command or not str(command).strip():
            return ToolResult(success=False, error="Argument 'command' is required.")

        cmd_str = str(command).strip()
        cmd_lower = cmd_str.lower()

        # Sanity check against blatant sabotage sequences (defense-in-depth, not sandbox)
        for blocked in BLOCKED_COMMAND_SUBSTRINGS:
            if blocked in cmd_lower:
                return ToolResult(
                    success=False,
                    error=(
                        f"Security Violation: Command contains prohibited sequence "
                        f"'{blocked.strip()}'."
                    ),
                    metadata={"command": cmd_str, "blocked_substring": blocked.strip()},
                )

        # Enforce centralized authorization: DENIED BY DEFAULT
        if not self._check_authorization(cmd_str, context):
            logger.warning("Shell execution denied by authorization policy: '%s'", cmd_str)
            escape_guidance = ""
            if ".." in cmd_str or "\\\\" in cmd_str or "//" in cmd_str:
                escape_guidance = (
                    f"\nNotice: Command attempted to access paths outside workspace.\n"
                    f"Authorized workspace: '{context.workspace}'.\n"
                    "How to fix: Use relative paths inside workspace "
                    "(e.g. 'pytest task_manager/test_main.py')."
                )
            return ToolResult(
                success=False,
                error=(
                    f"Security Error: Shell command execution denied for '{cmd_str}'. "
                    f"Explicit authorization is required.{escape_guidance}"
                ),
                metadata={"command": cmd_str, "authorized": False},
            )

        # Validate working directory if requested (Requirement 5)
        working_dir_arg = arguments.get("working_directory") or arguments.get("cwd")
        effective_cwd = context.workspace.resolve()

        if working_dir_arg:
            try:
                resolved_dir = validate_workspace_path(context.workspace, str(working_dir_arg))
                if not resolved_dir.exists() or not resolved_dir.is_dir():
                    return ToolResult(
                        success=False,
                        error=(
                            f"Directory Error: Working directory '{working_dir_arg}' does not "
                            f"exist in workspace.\nAuthorized workspace: '{context.workspace}'.\n"
                            "How to fix: Create directory first or use relative workspace path."
                        ),
                        metadata={"working_directory": str(working_dir_arg), "authorized": True},
                    )
                effective_cwd = resolved_dir.resolve()
            except WorkspaceSecurityError:
                return ToolResult(
                    success=False,
                    error=(
                        f"Workspace Security Error: Working directory '{working_dir_arg}' is "
                        f"outside the authorized workspace.\n"
                        f"Authorized workspace: '{context.workspace}'.\n"
                        "How to fix: Use a relative path inside the workspace "
                        "(e.g., 'task_manager' or '.'), or omit 'working_directory' to execute "
                        "from the workspace root."
                    ),
                    metadata={
                        "working_directory": str(working_dir_arg),
                        "workspace_escape": True,
                        "authorized": False,
                    },
                )

        timeout = min(300.0, max(1.0, float(arguments.get("timeout", context.timeout))))

        sub_env = os.environ.copy()
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        sub_env["PYTHONUNBUFFERED"] = "1"

        try:
            process = subprocess.Popen(
                cmd_str,
                shell=True,
                cwd=str(effective_cwd),
                env=sub_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=f"Failed to start subprocess for command '{cmd_str}': {exc}",
                metadata={"command": cmd_str, "authorized": True},
            )

        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate_process_tree(process.pid)
            with contextlib.suppress(Exception):
                process.kill()
            # Drain remaining output and close pipes cleanly
            stdout, stderr = process.communicate()
            return ToolResult(
                success=False,
                error=f"Command timed out after {timeout} seconds: '{cmd_str}'",
                metadata={
                    "timeout": timeout,
                    "command": cmd_str,
                    "timed_out": True,
                    "authorized": True,
                },
            )
        except Exception as exc:
            _terminate_process_tree(process.pid)
            return ToolResult(
                success=False,
                error=f"Subprocess execution error for '{cmd_str}': {exc}",
                metadata={"command": cmd_str, "authorized": True},
            )

        exit_code = process.returncode
        stdout = stdout or ""
        stderr = stderr or ""

        # Enforce bounded output size for LLM context consumption
        max_stream_len = 1500
        if len(stdout) > max_stream_len:
            stdout = stdout[:max_stream_len] + "\n... [STDOUT truncated to bounded size]"
        if len(stderr) > max_stream_len:
            stderr = stderr[:max_stream_len] + "\n... [STDERR truncated to bounded size]"

        output_parts: list[str] = [f"Command: {cmd_str}", f"Exit code: {exit_code}"]
        if stdout.strip():
            output_parts.append(f"STDOUT:\n{stdout.strip()}")
        if stderr.strip():
            output_parts.append(f"STDERR:\n{stderr.strip()}")

        full_output = "\n\n".join(output_parts)

        err_msg = None
        if exit_code != 0:
            if "pytest" in cmd_lower:
                if exit_code == 5:
                    err_msg = (
                        f"Pytest Error (Exit code 5: NO TESTS COLLECTED): "
                        f"Pytest found no discoverable tests for '{cmd_str}'. "
                        f"Ensure test files are named 'test_*.py' and test functions "
                        f"are named 'test_*()'. Do not use bare top-level assertions."
                    )
                elif exit_code == 1:
                    err_msg = (
                        "Pytest Error (Exit code 1: TESTS FAILED): "
                        "Tests were collected and executed, but one or more tests failed. "
                        "Inspect the STDOUT traceback below and fix the implementation "
                        "or test expectations."
                    )
                    if "name 'pytest' is not defined" in stdout:
                        err_msg += (
                            " HINT: NameError 'pytest' is not defined. "
                            "Add 'import pytest' to the top of the test file."
                        )
                    err_msg += (
                        " Next Step: Do not respond with text alone. Invoke tools: use 'read_file' "
                        "to inspect the failing file, then use 'edit_file' or 'write_file' to "
                        "fix the issue, and re-run pytest."
                    )
                elif exit_code == 2:
                    if "ModuleNotFoundError:" in stdout:
                        mod_m = re.search(
                            r"ModuleNotFoundError:\s*No module named\s*['\"]([^'\"]+)['\"]",
                            stdout,
                        )
                        missing = mod_m.group(1) if mod_m else "module"
                        # Check if a matching module file exists in workspace
                        loc_hint = ""
                        try:
                            ws = context.workspace
                            matches = list(ws.rglob(f"{missing}.py"))
                            if matches:
                                rel_match = matches[0].relative_to(ws).as_posix()
                                import_pkg = rel_match[:-3].replace("/", ".")
                                loc_hint = (
                                    f" Module '{missing}' exists on disk at '{rel_match}'. "
                                    f"In test files, change import to "
                                    f"'from {import_pkg} import ...' instead of 'import {missing}'."
                                )
                        except Exception:
                            pass
                        err_msg = (
                            f"Pytest Error (Exit code 2: TEST COLLECTION ERROR - "
                            f"ModuleNotFoundError): No module named '{missing}'. An imported "
                            f"module could not be found.{loc_hint} "
                            "Check module search paths and imports. Inspect the traceback below."
                        )
                    elif "ImportError:" in stdout:
                        imp_m = re.search(r"ImportError:\s*([^\n]+)", stdout)
                        detail = imp_m.group(1).strip() if imp_m else "Import failed"
                        err_msg = (
                            f"Pytest Error (Exit code 2: TEST COLLECTION ERROR - ImportError): "
                            f"{detail}. Check imports and exported names. "
                            f"Inspect the traceback below."
                        )
                    elif "SyntaxError:" in stdout:
                        syn_m = re.search(r"SyntaxError:\s*([^\n]+)", stdout)
                        detail = syn_m.group(1).strip() if syn_m else "Invalid syntax"
                        err_msg = (
                            f"Pytest Error (Exit code 2: TEST COLLECTION ERROR - SyntaxError): "
                            f"{detail}. Fix syntax errors in the affected file. "
                            f"Inspect the traceback below."
                        )
                    elif "AssertionError" in stdout:
                        err_msg = (
                            "Pytest Error (Exit code 2: TEST COLLECTION ERROR - AssertionError): "
                            "An assertion executed at module scope outside test functions. "
                            "Wrap module-level assertions inside 'def test_*():' functions."
                        )
                    else:
                        err_msg = (
                            "Pytest Error (Exit code 2: TEST COLLECTION ERROR): "
                            "Pytest failed during test collection. Inspect the traceback below."
                        )

                    if "name 'pytest' is not defined" in stdout:
                        err_msg += (
                            " HINT: NameError 'pytest' is not defined. "
                            "Add 'import pytest' to the top of the test file."
                        )
                    err_msg += (
                        " Next Step: Do not respond with text alone. Invoke tools: use 'read_file' "
                        "to inspect the failing file, then use 'edit_file' or 'write_file' to "
                        "apply a corrective fix, and re-run pytest."
                    )
                elif exit_code == 4:
                    err_msg = (
                        "Pytest Error (Exit code 4: CLI USAGE ERROR): "
                        "Invalid command-line arguments passed to pytest."
                    )
                else:
                    err_msg = f"Pytest command '{cmd_str}' exited with status code {exit_code}."
            else:
                err_msg = f"Command '{cmd_str}' exited with non-zero status code {exit_code}."

        return ToolResult(
            success=(exit_code == 0),
            output=full_output,
            error=err_msg,
            metadata={
                "exit_code": exit_code,
                "command": cmd_str,
                "has_stdout": bool(stdout.strip()),
                "has_stderr": bool(stderr.strip()),
                "authorized": True,
            },
        )
