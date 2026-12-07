"""Shell command execution tool with safety controls, authorization, and process management."""

import contextlib
import io
import logging
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

import click

from yok_ai.tools.base import BaseTool, CommandAuthorizer, ToolContext, ToolResult
from yok_ai.tools.command_utils import (
    resolve_python_executable,
)
from yok_ai.tools.command_utils import (
    terminate_process_tree as _terminate_process_tree,
)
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


class AuthorizationState(StrEnum):
    """Explicit states of the command execution authorization state machine."""

    # Preserve the public string representation of the former str/Enum class.
    __str__ = Enum.__str__

    AUTHORIZED = "AUTHORIZED"
    AUTHORIZATION_REQUIRED = "AUTHORIZATION_REQUIRED"
    OPERATOR_DENIED = "OPERATOR_DENIED"
    INPUT_UNAVAILABLE = "INPUT_UNAVAILABLE"


@dataclass
class AuthorizationDecision:
    """Structured decision returned by an authorization broker."""

    state: AuthorizationState
    command: str
    workspace: Path | str
    source: str  # "stdin", "environment", "allowlist", "operator", "policy", "none"
    rejection_reason: str | None = None
    prompt_displayed: bool = False

    @property
    def authorized(self) -> bool:
        return self.state == AuthorizationState.AUTHORIZED

    @property
    def input_available(self) -> bool:
        return self.state in (AuthorizationState.AUTHORIZED, AuthorizationState.OPERATOR_DENIED)

    @property
    def input_source(self) -> str:
        return self.source


class AuthorizationStatus(tuple):
    """Backward-compatible tuple (is_authorized, input_available) with input_source metadata."""

    def __new__(
        cls,
        is_authorized: bool,
        input_available: bool,
        input_source: str = "none",
        state: AuthorizationState = AuthorizationState.AUTHORIZATION_REQUIRED,
    ) -> "AuthorizationStatus":
        instance = super().__new__(cls, (bool(is_authorized), bool(input_available)))
        instance.is_authorized = bool(is_authorized)
        instance.input_available = bool(input_available)
        instance.input_source = input_source
        instance.state = state
        return instance

    def __repr__(self) -> str:
        return (
            f"AuthorizationStatus(is_authorized={self.is_authorized}, "
            f"input_available={self.input_available}, input_source={self.input_source!r}, "
            f"state={self.state.value!r})"
        )


class CLIAuthorizationBroker:
    """CLI-owned broker managing interactive authorization and terminal prompts.

    Security Boundaries:
    - Default-Deny: Commands are denied unless explicitly authorized by policy or operator.
    - CLI Ownership: Low-level tools defer authorization decisions to the top-level CLI,
      avoiding unexpected terminal I/O from deep within the execution loop.
    - Safe Fail-Closed: When noninteractive (EOFError, closed stdin, headless), cleanly fails
      closed without hanging, busy-waiting, or retrying.
    - Deterministic Testability: Accepts an optional `input_handler` callable for headless
      or unit test injection without monkeypatching OS handles.
    """

    def __init__(
        self,
        input_handler: Callable[[str], str] | None = None,
    ) -> None:
        self._input_handler = input_handler

    def request_authorization(
        self,
        command: str,
        workspace: Path | str,
        execution_mode: str = "captured",
        stdin_payload: str | None = None,
    ) -> AuthorizationDecision:
        """Evaluate authorization policy or defer to top-level CLI."""
        # 1. Environment policy check (opt-in override for automated pipelines)
        if os.environ.get("YOK_SHELL_APPROVE") == "1":
            return AuthorizationDecision(
                state=AuthorizationState.AUTHORIZED,
                command=command,
                workspace=workspace,
                source="environment",
                prompt_displayed=False,
            )

        # Build prompt banner with execution mode and stdin preview
        prompt_lines = [
            "",
            "[SECURITY APPROVAL REQUIRED]",
            f"Workspace: {workspace}",
            f"Command:   {command}",
            f"Mode:      {execution_mode}",
        ]
        if stdin_payload:
            preview = stdin_payload[:80].replace("\r", "").replace("\n", "\\n")
            if len(stdin_payload) > 80:
                preview += "..."
            prompt_lines.append(f"Stdin:     Supplied ({len(stdin_payload)} chars): '{preview}'")
        else:
            prompt_lines.append("Stdin:     None")
        prompt_lines.append("Authorize execution? [y/N]: ")
        prompt_banner = "\n".join(prompt_lines)

        # 2. If a deterministic test handler was injected, use it
        if self._input_handler is not None:
            try:
                response = self._input_handler(prompt_banner)
                cleaned = (response or "").strip().lower()
                if cleaned in ("y", "yes"):
                    return AuthorizationDecision(
                        state=AuthorizationState.AUTHORIZED,
                        command=command,
                        workspace=workspace,
                        source="stdin",
                        prompt_displayed=True,
                    )
                elif cleaned in ("n", "no"):
                    return AuthorizationDecision(
                        state=AuthorizationState.OPERATOR_DENIED,
                        command=command,
                        workspace=workspace,
                        source="stdin",
                        rejection_reason="User denied execution at interactive prompt.",
                        prompt_displayed=True,
                    )
                else:
                    return AuthorizationDecision(
                        state=AuthorizationState.INPUT_UNAVAILABLE,
                        command=command,
                        workspace=workspace,
                        source="none",
                        rejection_reason="No explicit response received.",
                        prompt_displayed=True,
                    )
            except (EOFError, click.exceptions.Abort):
                return AuthorizationDecision(
                    state=AuthorizationState.INPUT_UNAVAILABLE,
                    command=command,
                    workspace=workspace,
                    source="none",
                    rejection_reason="Noninteractive test stream reached EOF.",
                    prompt_displayed=False,
                )
            except KeyboardInterrupt:
                return AuthorizationDecision(
                    state=AuthorizationState.INPUT_UNAVAILABLE,
                    command=command,
                    workspace=workspace,
                    source="none",
                    rejection_reason="User canceled authorization prompt via interrupt.",
                    prompt_displayed=False,
                )
            except Exception as exc:
                logger.debug("Authorization broker input failed: %s", exc)
                return AuthorizationDecision(
                    state=AuthorizationState.INPUT_UNAVAILABLE,
                    command=command,
                    workspace=workspace,
                    source="none",
                    rejection_reason=f"Terminal interaction failed: {exc}",
                    prompt_displayed=False,
                )

        # 3. In test environments where sys.stdin is an io.StringIO, read line
        if isinstance(sys.stdin, io.StringIO):
            line = sys.stdin.readline()
            cleaned = (line or "").strip().lower()
            if cleaned in ("y", "yes"):
                return AuthorizationDecision(
                    state=AuthorizationState.AUTHORIZED,
                    command=command,
                    workspace=workspace,
                    source="stdin",
                    prompt_displayed=True,
                )
            elif cleaned in ("n", "no"):
                return AuthorizationDecision(
                    state=AuthorizationState.OPERATOR_DENIED,
                    command=command,
                    workspace=workspace,
                    source="stdin",
                    rejection_reason="User denied execution at interactive prompt.",
                    prompt_displayed=True,
                )
            else:
                return AuthorizationDecision(
                    state=AuthorizationState.INPUT_UNAVAILABLE,
                    command=command,
                    workspace=workspace,
                    source="none",
                    rejection_reason="No explicit response in StringIO stream.",
                    prompt_displayed=True,
                )

        # 4. Default: Shell tool does NOT prompt inside execution loop.
        # Defers authorization to top-level CLI handoff.
        return AuthorizationDecision(
            state=AuthorizationState.AUTHORIZATION_REQUIRED,
            command=command,
            workspace=workspace,
            source="policy",
            rejection_reason="Authorization required from top-level CLI.",
            prompt_displayed=False,
        )


class ScopedCommandAuthorizer:
    """One-time authorization decision scoped strictly to an exact command and workspace.

    Security Boundaries:
    - Scoped: Only approves the exact command string within the exact workspace path.
    - Mode Enforcement: Enforces approved execution_mode ('captured' vs 'interactive').
    - Stdin Enforcement: Enforces approved stdin payload, preventing altered stdin execution.
    - One-Time: Consumes the authorization token on first execution, preventing reuse.
    - Non-Transferable: Cannot be used for any other command, directory traversal, or mutation.
    """

    def __init__(
        self,
        command: str,
        workspace: Path | str,
        execution_mode: str = "captured",
        stdin_payload: str | None = None,
    ) -> None:
        self.target_command = command.strip()
        self.target_workspace = Path(workspace).resolve()
        self.target_execution_mode = (execution_mode or "captured").strip().lower()
        self.target_stdin_payload = stdin_payload
        self._consumed = False

    def is_authorized(
        self,
        command: str,
        context: ToolContext,
        execution_mode: str = "captured",
        stdin_payload: str | None = None,
    ) -> bool:
        if self._consumed:
            logger.warning("ScopedCommandAuthorizer: token already consumed for '%s'", command)
            return False

        cmd_clean = command.strip()
        ws_resolved = Path(context.workspace).resolve()
        exec_mode_clean = (execution_mode or "captured").strip().lower()

        if cmd_clean != self.target_command or ws_resolved != self.target_workspace:
            logger.warning(
                "ScopedCommandAuthorizer mismatch: expected ('%s', '%s'), got ('%s', '%s')",
                self.target_command,
                self.target_workspace,
                cmd_clean,
                ws_resolved,
            )
            return False

        if exec_mode_clean != self.target_execution_mode:
            logger.warning(
                "ScopedCommandAuthorizer mode mismatch: expected '%s', got '%s'",
                self.target_execution_mode,
                exec_mode_clean,
            )
            return False

        if self.target_stdin_payload != stdin_payload:
            logger.warning(
                "ScopedCommandAuthorizer stdin payload mismatch: expected %r, got %r",
                self.target_stdin_payload,
                stdin_payload,
            )
            return False

        self._consumed = True
        logger.info(
            "ScopedCommandAuthorizer: authorized one-time execution of '%s' (mode=%s)",
            cmd_clean,
            exec_mode_clean,
        )
        return True


class InteractiveAuthorizer:
    """Authorizer prompting an interactive human operator for confirmation via CLI broker.

    Security Boundaries and Design:
    - Default-Deny: Commands are denied unless explicitly authorized by the human operator.
    - CLI Ownership: Delegates terminal interaction entirely to the CLIAuthorizationBroker.
    - Safe Fail-Closed: If interactive terminal input is unavailable (headless, CI, EOF),
      fails closed safely and returns structured status without hanging or crashing.
    - Never silently approves any command.
    """

    def __init__(self, broker: CLIAuthorizationBroker | None = None) -> None:
        self.broker = broker or CLIAuthorizationBroker()

    def is_authorized(self, command: str, context: ToolContext) -> bool:
        """Check if command execution is approved by the human operator."""
        status = self.check_authorization_with_status(command, context)
        return status.is_authorized

    def check_authorization_with_status(
        self,
        command: str,
        context: ToolContext,
        execution_mode: str = "captured",
        stdin_payload: str | None = None,
    ) -> AuthorizationStatus:
        """Check authorization returning AuthorizationStatus(is_approved, is_input_available)."""
        decision = self.broker.request_authorization(
            command=command,
            workspace=context.workspace,
            execution_mode=execution_mode,
            stdin_payload=stdin_payload,
        )
        return AuthorizationStatus(
            is_authorized=decision.authorized,
            input_available=decision.input_available,
            input_source=decision.source,
            state=decision.state,
        )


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
                "timeout_seconds": {
                    "type": "number",
                    "description": (
                        "Maximum execution time in seconds (default: 30.0, maximum: 300.0)."
                    ),
                    "default": 30.0,
                    "maximum": 300.0,
                },
                "timeout": {
                    "type": "number",
                    "description": "Alias for timeout_seconds.",
                },
                "working_directory": {
                    "type": "string",
                    "description": (
                        "Optional working directory relative to the workspace "
                        "(e.g., 'task_manager'). Defaults to workspace root."
                    ),
                },
                "execution_mode": {
                    "type": "string",
                    "enum": ["captured", "interactive"],
                    "description": (
                        "Execution mode: 'captured' (default, captures stdout/stderr, supports "
                        "stdin_data) or 'interactive' (connects to console streams)."
                    ),
                    "default": "captured",
                },
                "stdin_data": {
                    "type": "string",
                    "description": (
                        "Optional standard input text to supply to process stdin. "
                        "Used for interactive CLI applications that read from input()."
                    ),
                },
                "stdin": {
                    "type": "string",
                    "description": "Alias for stdin_data text to supply to process stdin.",
                },
                "input": {
                    "type": "string",
                    "description": "Alias for stdin_data text to supply to process stdin.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        }

    def _check_authorization_detailed(
        self,
        command: str,
        context: ToolContext,
        execution_mode: str = "captured",
        stdin_payload: str | None = None,
    ) -> AuthorizationStatus:
        """Determine authorization, input availability, and source via authorizer.

        Returns:
            AuthorizationStatus(is_authorized, input_available, input_source)
        """
        # 1. Check context authorizer first
        if context.authorizer is not None:
            if isinstance(context.authorizer, ScopedCommandAuthorizer):
                approved = bool(
                    context.authorizer.is_authorized(
                        command,
                        context,
                        execution_mode=execution_mode,
                        stdin_payload=stdin_payload,
                    )
                )
                return AuthorizationStatus(approved, True, "operator" if approved else "policy")
            if isinstance(context.authorizer, SafeTestCommandAuthorizer):
                approved = bool(context.authorizer.is_authorized(command, context))
                return AuthorizationStatus(approved, True, "allowlist" if approved else "policy")
            if isinstance(context.authorizer, AllowAllAuthorizer):
                return AuthorizationStatus(True, True, "allowlist")
            if isinstance(context.authorizer, InteractiveAuthorizer):
                res = context.authorizer.check_authorization_with_status(
                    command,
                    context,
                    execution_mode=execution_mode,
                    stdin_payload=stdin_payload,
                )
                if isinstance(res, AuthorizationStatus):
                    return res
                if isinstance(res, tuple) and len(res) == 2:
                    return AuthorizationStatus(res[0], res[1], "stdin" if res[1] else "policy")
                return AuthorizationStatus(bool(res), True, "stdin")
            if callable(context.authorizer):
                approved = bool(context.authorizer(command, context))
                return AuthorizationStatus(approved, True, "callback" if approved else "policy")
            if hasattr(context.authorizer, "is_authorized"):
                approved = bool(context.authorizer.is_authorized(command, context))
                return AuthorizationStatus(approved, True, "authorizer" if approved else "policy")
            return AuthorizationStatus(False, False, "policy")

        # 2. Check tool-level authorizer
        if self._authorizer is not None:
            if isinstance(self._authorizer, ScopedCommandAuthorizer):
                approved = bool(
                    self._authorizer.is_authorized(
                        command,
                        context,
                        execution_mode=execution_mode,
                        stdin_payload=stdin_payload,
                    )
                )
                return AuthorizationStatus(approved, True, "operator" if approved else "policy")
            if isinstance(self._authorizer, SafeTestCommandAuthorizer):
                approved = bool(self._authorizer.is_authorized(command, context))
                return AuthorizationStatus(approved, True, "allowlist" if approved else "policy")
            if isinstance(self._authorizer, AllowAllAuthorizer):
                return AuthorizationStatus(True, True, "allowlist")
            if isinstance(self._authorizer, InteractiveAuthorizer):
                res = self._authorizer.check_authorization_with_status(
                    command,
                    context,
                    execution_mode=execution_mode,
                    stdin_payload=stdin_payload,
                )
                if isinstance(res, AuthorizationStatus):
                    return res
                if isinstance(res, tuple) and len(res) == 2:
                    return AuthorizationStatus(res[0], res[1], "stdin" if res[1] else "policy")
                return AuthorizationStatus(bool(res), True, "stdin")
            if callable(self._authorizer):
                approved = bool(self._authorizer(command, context))
                return AuthorizationStatus(approved, True, "callback" if approved else "policy")
            if hasattr(self._authorizer, "is_authorized"):
                approved = bool(self._authorizer.is_authorized(command, context))
                return AuthorizationStatus(approved, True, "authorizer" if approved else "policy")
            return AuthorizationStatus(False, False, "policy")

        # 3. Denied by default
        return AuthorizationStatus(False, False, "policy")

    def _check_authorization(self, command: str, context: ToolContext) -> bool:
        """Determine authorization via context or tool authorizer, defaulting to False."""
        auth_status = self._check_authorization_detailed(command, context)
        return auth_status.is_authorized

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        command = arguments.get("command")
        if not command or not str(command).strip():
            return ToolResult(success=False, error="Argument 'command' is required.")

        cmd_str = str(command).strip()
        cmd_lower = cmd_str.lower()

        # Parse execution mode ('captured' by default, or 'interactive')
        raw_mode = arguments.get("execution_mode") or "captured"
        execution_mode = str(raw_mode).strip().lower()
        if execution_mode not in ("captured", "interactive"):
            execution_mode = "captured"

        # Parse timeout (support timeout_seconds or timeout alias)
        timeout_arg = arguments.get("timeout_seconds")
        if timeout_arg is None:
            timeout_arg = arguments.get("timeout")
        timeout = min(
            300.0,
            max(1.0, float(timeout_arg if timeout_arg is not None else context.timeout)),
        )

        # Parse stdin payload (support stdin_data, stdin, input aliases)
        stdin_val = arguments.get("stdin_data")
        if stdin_val is None:
            stdin_val = arguments.get("stdin")
        if stdin_val is None:
            stdin_val = arguments.get("input")
        stdin_str: str | None = str(stdin_val) if stdin_val is not None else None
        if execution_mode == "interactive":
            # Interactive execution connects to terminal streams; do not supply stdin
            stdin_str = None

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
        auth_status = self._check_authorization_detailed(
            cmd_str,
            context,
            execution_mode=execution_mode,
            stdin_payload=stdin_str,
        )
        is_authorized = auth_status.is_authorized
        input_available = auth_status.input_available
        if not is_authorized:
            if auth_status.state == AuthorizationState.AUTHORIZATION_REQUIRED:
                logger.info("Shell execution authorization required for '%s'", cmd_str)
                return ToolResult(
                    success=False,
                    error=(
                        f"Authorization Required: Security Error: Shell command execution denied "
                        f"for '{cmd_str}'. Requires operator approval."
                    ),
                    metadata={
                        "command": cmd_str,
                        "execution_mode": execution_mode,
                        "stdin_supplied": stdin_str is not None,
                        "authorized": False,
                        "authorization_required": True,
                        "authorization_state": AuthorizationState.AUTHORIZATION_REQUIRED.value,
                        "input_source": auth_status.input_source,
                        "input_unavailable": not input_available,
                    },
                )

            logger.warning(
                "Shell execution denied by authorization policy: '%s' (source: %s)",
                cmd_str,
                auth_status.input_source,
            )
            escape_guidance = ""
            if ".." in cmd_str or "\\\\" in cmd_str or "//" in cmd_str:
                escape_guidance = (
                    f"\nNotice: Command attempted to access paths outside workspace.\n"
                    f"Authorized workspace: '{context.workspace}'.\n"
                    "How to fix: Use relative paths inside workspace "
                    "(e.g. 'pytest task_manager/test_main.py')."
                )
            error_reason = (
                f"Security Error: Shell command execution denied for '{cmd_str}'. "
                f"Explicit authorization is required.{escape_guidance}"
            )
            if not input_available:
                error_reason = (
                    f"Security Error: Shell execution authorization required for '{cmd_str}', "
                    "but interactive user input is unavailable in the current terminal session."
                )
            return ToolResult(
                success=False,
                error=error_reason,
                metadata={
                    "command": cmd_str,
                    "execution_mode": execution_mode,
                    "stdin_supplied": stdin_str is not None,
                    "authorized": False,
                    "authorization_required": True,
                    "authorization_state": auth_status.state.value,
                    "input_unavailable": not input_available,
                    "input_source": auth_status.input_source,
                },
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

        custom_env = (
            context.extra.get("subprocess_env") if isinstance(context.extra, dict) else None
        )
        if isinstance(custom_env, dict):
            sub_env = {str(k): str(v) for k, v in custom_env.items()}
        else:
            sub_env = os.environ.copy()
            py_exe = resolve_python_executable(context.workspace)
            if py_exe:
                py_dir = str(Path(py_exe).parent)
                cur_path = sub_env.get("PATH", "")
                if py_dir and py_dir not in cur_path.split(os.pathsep):
                    sub_env["PATH"] = f"{py_dir}{os.pathsep}{cur_path}" if cur_path else py_dir
                py_parent = Path(py_exe).parent
                if py_parent.name.lower() in {"scripts", "bin"} and (
                    py_parent.parent / "pyvenv.cfg"
                ).is_file():
                    sub_env.setdefault("VIRTUAL_ENV", str(py_parent.parent))
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        sub_env["PYTHONUNBUFFERED"] = "1"
        sub_env["PYTHONUTF8"] = "1"
        sub_env["PYTHONIOENCODING"] = "utf-8:replace"

        if execution_mode == "interactive":
            is_tty = bool(sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty())
            if not is_tty:
                return ToolResult(
                    success=False,
                    error=(
                        f"Interactive Execution Error: Command '{cmd_str}' requested interactive "
                        "mode, but no interactive terminal (TTY) is attached to the session. "
                        "Do NOT edit source code. To verify interactive programs in headless/"
                        "non-TTY sessions, use execution_mode='captured' and pass inputs via "
                        "'stdin_data' (e.g. stdin_data='0\\nC\\n')."
                    ),
                    metadata={
                        "command": cmd_str,
                        "execution_mode": "interactive",
                        "authorized": True,
                        "input_unavailable": True,
                    },
                )
            from yok_ai.execution_control import active_execution
            if active_execution.get() is not None:
                raise PermissionError("Interactive shell is unsupported in controlled workflows")
            try:
                proc = subprocess.run(
                    cmd_str,
                    shell=True,
                    cwd=str(effective_cwd),
                    env=sub_env,
                    timeout=timeout,
                )
                exit_code = proc.returncode
                return ToolResult(
                    success=(exit_code == 0),
                    output=(
                        f"Interactive command '{cmd_str}' completed with return code {exit_code}."
                    ),
                    error=(
                        None
                        if exit_code == 0
                        else f"Interactive command '{cmd_str}' failed with exit code {exit_code}."
                    ),
                    metadata={
                        "command": cmd_str,
                        "execution_mode": "interactive",
                        "exit_code": exit_code,
                        "authorized": True,
                        "stdin_supplied": False,
                        "input_source": auth_status.input_source,
                    },
                )
            except subprocess.TimeoutExpired:
                return ToolResult(
                    success=False,
                    error=f"Command timed out after {timeout} seconds: '{cmd_str}'",
                    metadata={
                        "timeout": timeout,
                        "command": cmd_str,
                        "timed_out": True,
                        "authorized": True,
                        "execution_mode": "interactive",
                    },
                )
            except Exception as exc:
                return ToolResult(
                    success=False,
                    error=f"Interactive execution failed for '{cmd_str}': {exc}",
                    metadata={
                        "command": cmd_str,
                        "authorized": True,
                        "execution_mode": "interactive",
                    },
                )

        from yok_ai.execution_control import active_execution
        control = active_execution.get()
        if control is not None:
            control.check()
            timeout = min(timeout, context.timeout,
                          control.remaining_task_time(control.task, control.task_start_time))
        try:
            process = subprocess.Popen(
                cmd_str,
                shell=True,
                cwd=str(effective_cwd),
                env=sub_env,
                stdin=subprocess.PIPE if stdin_str is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError as exc:
            return ToolResult(
                success=False,
                error=f"Executable not found for command '{cmd_str}': {exc}",
                metadata={
                    "command": cmd_str,
                    "authorized": True,
                    "failure_category": "executable_not_found",
                    "cwd": str(effective_cwd),
                },
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=f"Failed to start subprocess for command '{cmd_str}': {exc}",
                metadata={
                    "command": cmd_str,
                    "authorized": True,
                    "failure_category": "process_startup_failed",
                    "cwd": str(effective_cwd),
                },
            )

        try:
            stdout, stderr = (
                process.communicate(input=stdin_str, timeout=timeout)
                if stdin_str is not None
                else process.communicate(timeout=timeout)
            )
        except subprocess.TimeoutExpired:
            _terminate_process_tree(process.pid)
            with contextlib.suppress(Exception):
                process.kill()
            # Drain remaining output safely without risking an unbounded wait
            try:
                stdout, stderr = process.communicate(timeout=3.0)
            except Exception:
                stdout, stderr = "", ""
                with contextlib.suppress(Exception):
                    if process.stdout:
                        process.stdout.close()
                with contextlib.suppress(Exception):
                    if process.stderr:
                        process.stderr.close()
            return ToolResult(
                success=False,
                error=f"Command timed out after {timeout} seconds: '{cmd_str}'",
                metadata={
                    "timeout": timeout,
                    "command": cmd_str,
                    "exit_code": 124,
                    "timed_out": True,
                    "authorized": True,
                    "failure_category": "timeout",
                    "cwd": str(effective_cwd),
                },
            )
        except Exception as exc:
            _terminate_process_tree(process.pid)
            return ToolResult(
                success=False,
                error=f"Subprocess execution error for '{cmd_str}': {exc}",
                metadata={
                    "command": cmd_str,
                    "authorized": True,
                    "failure_category": "process_startup_failed",
                    "cwd": str(effective_cwd),
                },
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

        output_parts: list[str] = [f"Command: {cmd_str}"]
        if stdin_str is not None:
            output_parts.append(f"STDIN:\n{stdin_str.strip()}")
        output_parts.append(f"Exit code: {exit_code}")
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

        failure_category = "success" if exit_code == 0 else "nonzero_exit"
        if exit_code == 9009 or (
            exit_code != 0
            and "is not recognized as an internal or external command" in stderr
        ):
            failure_category = "executable_not_found"
        return ToolResult(
            success=(exit_code == 0),
            output=full_output,
            error=err_msg,
            metadata={
                "exit_code": exit_code,
                "failure_category": failure_category,
                "command": cmd_str,
                "cwd": str(effective_cwd),
                "execution_mode": execution_mode,
                "stdin": stdin_str,
                "stdin_supplied": stdin_str is not None,
                "has_stdout": bool(stdout.strip()),
                "has_stderr": bool(stderr.strip()),
                "authorized": True,
                "input_source": auth_status.input_source,
            },
        )
