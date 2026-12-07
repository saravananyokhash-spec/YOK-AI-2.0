"""Explicitly authorized native execution; this is not an OS-level sandbox."""

from pathlib import Path
from typing import Any

from yok_ai.tools.base import ToolResult
from yok_ai.tools.command_utils import (
    STANDARD_COMMAND_PARAMETERS,
    build_isolated_command_env,
    execute_bounded_argv,
    has_unsafe_shell_syntax,
    resolve_permitted_executable,
    resolve_workspace_working_dir,
    split_command_tokens,
)
from yok_ai.tools.isolated import IsolatedCommandTool

NATIVE_ALLOWED_EXECUTABLES = frozenset({"python", "python3", "py", "pytest", "py.test", "node"})


class NativeCommandTool(IsolatedCommandTool):
    description = "Run an explicitly approved native command. NOT an OS-level sandbox."
    parameters: dict[str, Any] = STANDARD_COMMAND_PARAMETERS

    def __init__(self, approve):
        self.approve = approve

    def execute(self, arguments, context):
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return ToolResult(
                success=False,
                error="Invalid tool arguments: 'command' must be a non-empty string.",
                metadata={
                    "failure_category": "invalid_arguments",
                    "isolated": False,
                    "native": True,
                },
            )
        raw_mode = str(arguments.get("execution_mode") or "captured").strip().lower()
        if raw_mode == "interactive":
            return ToolResult(
                success=False,
                error=(
                    "Unsupported execution mode 'interactive' in controlled native execution; "
                    "use execution_mode='captured'."
                ),
                metadata={
                    "failure_category": "invalid_arguments",
                    "execution_mode": "interactive",
                    "isolated": False,
                    "native": True,
                },
            )
        try:
            argv = split_command_tokens(command)
        except ValueError as exc:
            return ToolResult(
                success=False,
                error=f"Invalid command syntax: {exc}",
                metadata={
                    "failure_category": "invalid_arguments",
                    "isolated": False,
                    "native": True,
                },
            )
        if has_unsafe_shell_syntax(command, allow_quoted_semicolons=True):
            return ToolResult(
                success=False,
                error="Shell syntax is not supported in direct native execution.",
                metadata={
                    "failure_category": "unsupported_command",
                    "isolated": False,
                    "native": True,
                },
            )
        exe_name = Path(argv[0]).name.lower()
        exe_stem = exe_name[:-4] if exe_name.endswith(".exe") else exe_name
        if (
            exe_stem not in NATIVE_ALLOWED_EXECUTABLES
            and exe_name not in NATIVE_ALLOWED_EXECUTABLES
        ):
            return ToolResult(
                success=False,
                error=f"Unsupported native executable '{argv[0]}'.",
                metadata={
                    "failure_category": "unsupported_command",
                    "isolated": False,
                    "native": True,
                },
            )
        if not self.approve("native_execution", (command,)) or not self.approve(
            "command", (command,)
        ):
            return ToolResult(
                success=False,
                error="Explicit native execution and command approvals required",
                metadata={
                    "failure_category": "authorization_denied",
                    "authorized": False,
                    "isolated": False,
                    "native": True,
                },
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
                    "isolated": False,
                    "native": True,
                },
            )
        resolved_argv, res_cat, res_err = resolve_permitted_executable(
            argv, context.workspace, allowed_stems=NATIVE_ALLOWED_EXECUTABLES
        )
        if resolved_argv is None:
            return ToolResult(
                success=False,
                error=res_err or "Native executable unavailable",
                metadata={
                    "failure_category": res_cat or "executable_not_found",
                    "authorized": True,
                    "isolated": False,
                    "native": True,
                    "cwd": str(cwd),
                },
            )
        stdin_val = arguments.get("stdin_data")
        if stdin_val is None:
            stdin_val = arguments.get("stdin")
        if stdin_val is None:
            stdin_val = arguments.get("input")
        stdin_text = str(stdin_val) if stdin_val is not None else ""
        timeout_arg = arguments.get("timeout_seconds")
        if timeout_arg is None:
            timeout_arg = arguments.get("timeout")
        timeout = min(
            120.0,
            max(0.1, float(timeout_arg if timeout_arg is not None else (context.timeout or 30.0))),
        )
        env = build_isolated_command_env(resolved_argv[0], inherit_pythonpath=False)
        outcome = execute_bounded_argv(
            resolved_argv,
            cwd=cwd,
            env=env,
            stdin_text=stdin_text,
            timeout=timeout,
            max_output_bytes=1_000_000,
        )
        combined = "\n".join(part for part in (outcome.stdout, outcome.stderr) if part).strip()
        if combined:
            combined += "\n"
        err_msg = outcome.error
        if outcome.failure_category == "timeout":
            err_msg = "Native command timeout or output limit exceeded"
        return ToolResult(
            success=outcome.success,
            output=combined,
            error=err_msg,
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
                "native": True,
            },
        )
