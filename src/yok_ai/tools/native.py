"""Explicitly authorized native execution; this is not an OS-level sandbox."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.tools.base import ToolResult
from yok_ai.tools.isolated import IsolatedCommandTool
from yok_ai.tools.shell import _terminate_process_tree


class NativeCommandTool(IsolatedCommandTool):
    description = "Run an explicitly approved native command. NOT an OS-level sandbox."

    def __init__(self, approve):
        self.approve = approve

    def execute(self, arguments, context):
        command = arguments["command"]
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            return ToolResult(success=False, error=str(exc))
        if not argv or argv[0] not in {"python", "python3", "pytest", "node"}:
            return ToolResult(success=False, error="Unsupported native executable")
        if any(c in command for c in "\n\r|&;`$><"):
            return ToolResult(success=False, error="Shell syntax is not supported")
        if not self.approve("native_execution", (command,)) or not self.approve(
            "command", (command,)
        ):
            return ToolResult(
                success=False, error="Explicit native execution and command approvals required"
            )
        root = context.workspace.resolve()
        python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if argv[0] in {"python", "python3", "pytest"}:
            prefix = [str(python) if python.is_file() else sys.executable]
            argv = prefix + (["-m", "pytest"] if argv[0] == "pytest" else []) + argv[1:]
        else:
            executable = shutil.which(argv[0])
            if not executable:
                return ToolResult(success=False, error="Native executable unavailable")
            argv[0] = executable
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC"}
        }
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            PYTHONNOUSERSITE="1",
            PIP_NO_INDEX="1",
            PIP_DISABLE_PIP_VERSION_CHECK="1",
        )
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as stdin:
            stdin.write(arguments.get("stdin_data", "").encode())
            stdin.seek(0)
            process = subprocess.Popen(
                argv,
                cwd=root,
                env=env,
                stdin=stdin,
                stdout=output,
                stderr=subprocess.STDOUT,
                shell=False,
            )
            deadline = time.monotonic() + min(context.timeout, 120)
            reason = None
            while process.poll() is None:
                if time.monotonic() >= deadline or output.tell() > 1_000_000:
                    reason = "Native command timeout or output limit exceeded"
                    _terminate_process_tree(process.pid)
                    if process.poll() is None:
                        process.kill()
                    break
                time.sleep(0.05)
            process.wait(timeout=10)
            output.seek(0)
            text = sanitize_secret(output.read(1_000_000).decode("utf-8", errors="replace"))
        return ToolResult(
            success=reason is None and process.returncode == 0,
            output=text,
            error=reason
            or (
                None
                if process.returncode == 0
                else f"Command exited with status {process.returncode}"
            ),
            metadata={
                "exit_code": 124 if reason else process.returncode,
                "authorized": True,
                "isolated": False,
                "native": True,
            },
        )
