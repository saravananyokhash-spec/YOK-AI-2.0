"""Unit tests for shell command execution tool, authorization policies, and process management."""

import sys
from pathlib import Path

from yok_ai.tools.base import ToolContext
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.shell import (
    AllowAllAuthorizer,
    CallbackAuthorizer,
    DenyAllAuthorizer,
    RunShellCommandTool,
    SafeTestCommandAuthorizer,
)


class TestRunShellCommandTool:
    """Test RunShellCommandTool functionality, authorization policies, and process safety."""

    def test_denied_by_default_without_authorizer(self, tmp_path: Path) -> None:
        """Verify shell command execution is denied by default without an authorizer."""
        tool = RunShellCommandTool()
        ctx = ToolContext(workspace=tmp_path)
        py = sys.executable
        result = tool.execute(
            {"command": f'"{py}" -c "print(\'unauthorized\')"', "timeout": 10.0},
            ctx,
        )

        assert result.success is False
        assert "Security Error: Shell command execution denied" in result.error
        assert result.metadata.get("authorized") is False

    def test_denied_by_deny_all_authorizer(self, tmp_path: Path) -> None:
        """Verify explicit DenyAllAuthorizer rejects execution."""
        tool = RunShellCommandTool(authorizer=DenyAllAuthorizer())
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"command": "echo test"}, ctx)

        assert result.success is False
        assert "Security Error: Shell command execution denied" in result.error

    def test_callback_authorizer_rejects_specific_command(self, tmp_path: Path) -> None:
        """Verify callback authorizer selectively allows or denies commands."""

        def policy(cmd: str, context: ToolContext) -> bool:
            return "approved" in cmd

        tool = RunShellCommandTool(authorizer=CallbackAuthorizer(policy))
        ctx = ToolContext(workspace=tmp_path)

        # Disallowed command
        res_bad = tool.execute({"command": "echo forbidden"}, ctx)
        assert res_bad.success is False
        assert "Security Error" in res_bad.error

        # Allowed command
        res_good = tool.execute({"command": "echo approved"}, ctx)
        assert res_good.success is True

    def test_run_successful_command_with_authorization(self, tmp_path: Path) -> None:
        """Verify executing an exit-zero command with explicit authorization."""
        tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
        ctx = ToolContext(workspace=tmp_path)
        py = sys.executable
        result = tool.execute(
            {"command": f'"{py}" -c "print(\'shell_output_ok\')"', "timeout": 10.0},
            ctx,
        )

        assert result.success is True
        assert result.error is None
        assert "Exit code: 0" in result.output
        assert "shell_output_ok" in result.output
        assert result.metadata.get("authorized") is True

    def test_run_failed_command_with_authorization(self, tmp_path: Path) -> None:
        """Verify command with non-zero exit code records failure."""
        tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
        ctx = ToolContext(workspace=tmp_path)
        py = sys.executable
        result = tool.execute(
            {"command": f'"{py}" -c "import sys; sys.exit(42)"'},
            ctx,
        )

        assert result.success is False
        assert "Exit code: 42" in result.output
        assert "exited with non-zero status code 42" in result.error

    def test_blocked_dangerous_command(self, tmp_path: Path) -> None:
        """Verify blacklisted destructive commands are rejected immediately."""
        tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {"command": "format c: /fs:ntfs"},
            ctx,
        )

        assert result.success is False
        assert "Security Violation" in result.error

    def test_command_timeout_terminates_process_tree(self, tmp_path: Path) -> None:
        """Verify command exceeding timeout terminates process tree and cleans up."""
        tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
        ctx = ToolContext(workspace=tmp_path)
        py = sys.executable

        # Command that spawns a child process and sleeps
        child_cmd = f'"{py}" -c "import time; time.sleep(15)"'
        result = tool.execute(
            {"command": child_cmd, "timeout": 1.0},
            ctx,
        )

        assert result.success is False
        assert "timed out after 1.0 seconds" in result.error
        assert result.metadata.get("timed_out") is True

    def test_registry_dispatch_denied_without_authorization(self, tmp_path: Path) -> None:
        """Verify shell command cannot be dispatched via ToolRegistry without authorization."""
        registry = ToolRegistry()
        registry.register(RunShellCommandTool())  # no authorizer
        ctx = ToolContext(workspace=tmp_path)  # no authorizer in context

        result = registry.execute("run_shell_command", {"command": "echo test"}, ctx)
        assert result.success is False
        assert "Security Error: Shell command execution denied" in result.error


class TestSafeTestCommandAuthorizer:
    """Security audit tests for SafeTestCommandAuthorizer Windows bypass prevention."""

    def test_authorized_pytest_commands(self, tmp_path: Path) -> None:
        """Legitimate pytest invocations are authorized."""
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        assert authorizer.is_authorized("pytest", ctx) is True
        assert authorizer.is_authorized("pytest -v -q", ctx) is True
        assert authorizer.is_authorized("pytest test_calc.py", ctx) is True
        assert authorizer.is_authorized("pytest test_calc.py::test_add", ctx) is True
        assert authorizer.is_authorized("python -m pytest", ctx) is True
        assert authorizer.is_authorized("python -m pytest test_calc.py", ctx) is True
        assert authorizer.is_authorized(".venv\\scripts\\pytest test_calc.py", ctx) is True

    def test_authorized_workspace_python_script(self, tmp_path: Path) -> None:
        """Legitimate script execution inside workspace is authorized."""
        (tmp_path / "run_tests.py").write_text("# script", encoding="utf-8")
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        assert authorizer.is_authorized("python run_tests.py", ctx) is True

    def test_rejected_command_chaining_and_metachars(self, tmp_path: Path) -> None:
        """Chaining operators and shell metacharacters are rejected."""
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        assert authorizer.is_authorized("pytest && whoami", ctx) is False
        assert authorizer.is_authorized("pytest ; rm -rf /", ctx) is False
        assert authorizer.is_authorized("pytest | cat", ctx) is False
        assert authorizer.is_authorized("pytest || calc.exe", ctx) is False
        assert authorizer.is_authorized("pytest > out.txt", ctx) is False
        assert authorizer.is_authorized("pytest < in.txt", ctx) is False
        assert authorizer.is_authorized("pytest %ENV_VAR%", ctx) is False
        assert authorizer.is_authorized("pytest `dir`", ctx) is False

    def test_rejected_inline_code_execution(self, tmp_path: Path) -> None:
        """Inline Python code execution (-c) is rejected."""
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        cmd_whoami = "python -c \"import os; os.system('whoami')\""
        assert authorizer.is_authorized(cmd_whoami, ctx) is False
        assert authorizer.is_authorized('python -c "print(1)"', ctx) is False

    def test_rejected_non_pytest_modules(self, tmp_path: Path) -> None:
        """Non-pytest Python modules are rejected."""
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        assert authorizer.is_authorized("python -m http.server", ctx) is False
        assert authorizer.is_authorized("python -m pip install requests", ctx) is False
        assert authorizer.is_authorized("python -m webbrowser", ctx) is False

    def test_rejected_directory_traversal_and_unc_paths(self, tmp_path: Path) -> None:
        """Path traversal and UNC paths are rejected."""
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        assert authorizer.is_authorized("python ..\\escape.py", ctx) is False
        assert authorizer.is_authorized("pytest ../../test.py", ctx) is False
        assert authorizer.is_authorized("python \\\\server\\share\\script.py", ctx) is False
        assert authorizer.is_authorized("pytest //server/share/test.py", ctx) is False

    def test_rejected_dangerous_pytest_options(self, tmp_path: Path) -> None:
        """Arbitrary config override or plugin flags are rejected."""
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        assert authorizer.is_authorized("pytest -o addopts=--evil", ctx) is False
        assert authorizer.is_authorized("pytest --override-ini=evil", ctx) is False
        assert authorizer.is_authorized("pytest -p evil_plugin", ctx) is False

    def test_rejected_alternate_executables(self, tmp_path: Path) -> None:
        """Executables not in whitelist are rejected."""
        authorizer = SafeTestCommandAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        assert authorizer.is_authorized("powershell Get-Process", ctx) is False
        assert authorizer.is_authorized("cmd.exe /c dir", ctx) is False
        assert authorizer.is_authorized("bash -c ls", ctx) is False
        assert authorizer.is_authorized("curl http://example.com", ctx) is False
