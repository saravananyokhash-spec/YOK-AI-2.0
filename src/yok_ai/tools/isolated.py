"""Development commands in a disposable, network-disabled Docker workspace."""

import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.tools.base import BaseTool, ToolResult
from yok_ai.tools.mvp import Approval, copy_workspace, entries


class IsolatedCommandTool(BaseTool):
    name = "run_shell_command"
    description = (
        "Run an explicitly approved Python/pytest/node/npm command in an isolated workspace "
        "copy. No shell syntax, network, host environment, or persistent command writes. "
        "Use filesystem tools to change project files."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "minLength": 1, "maxLength": 4000},
            "stdin_data": {"type": "string", "maxLength": 10000},
            "execution_mode": {"type": "string", "enum": ["captured"]},
        },
        "required": ["command"],
        "additionalProperties": False,
    }

    def __init__(self, approve: Approval, image: str = "yok-python-mvp:latest"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/:@-]{0,200}", image):
            raise ValueError("Invalid execution image")
        self.approve, self.image = approve, image

    def execute(self, arguments, context):
        command = arguments["command"]
        argv = shlex.split(command, posix=True)
        if not argv or argv[0] not in {"python", "python3", "pytest", "node", "npm"}:
            return ToolResult(
                success=False, error="Only Python, pytest, node, npm executables supported"
            )
        if any(c in command for c in ("\n", "\r", "|", "&", ";", "`", "$", ">", "<")):
            return ToolResult(success=False, error="Shell syntax is not supported")
        if not self.approve("command", (command,)):
            return ToolResult(
                success=False,
                error="Explicit command approval required",
                metadata={"authorized": False},
            )
        docker = shutil.which("docker")
        if docker is None:
            return ToolResult(success=False, error="Docker is required; host execution is disabled")
        with tempfile.TemporaryDirectory(prefix="yok-mvp-") as temp:
            snapshot = Path(temp) / "workspace"
            snapshot.mkdir()
            copy_workspace(context.workspace.resolve(), snapshot)
            # Only the disposable copy is writable by the unprivileged container UID.
            snapshot.chmod(0o777)
            for item in entries(snapshot):
                item.chmod(0o777 if item.is_dir() else 0o666)
            name = "yok-mvp-" + uuid.uuid4().hex
            docker_args = [
                docker,
                "run",
                "--rm",
                "--pull=never",
                "--name",
                name,
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit=64",
                "--memory=512m",
                "--cpus=1",
                "--user=65534:65534",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "--mount",
                f"type=bind,src={snapshot},dst=/workspace",
                "--workdir",
                "/workspace",
                "--env",
                "PYTHONDONTWRITEBYTECODE=1",
                "--env",
                "HOME=/tmp",
                "--entrypoint",
                argv[0],
                "-i",
                self.image,
                *argv[1:],
            ]
            try:
                code, output = self._run(
                    docker_args, arguments.get("stdin_data", ""), min(context.timeout, 120.0)
                )
            finally:
                # Killing the client alone does not stop its container.
                subprocess.run(
                    [docker, "rm", "-f", name], capture_output=True, timeout=15, check=False
                )
            if code != 0:
                # Keep assertion evidence at the front, where bounded chat truncation retains it.
                details = "\n".join(
                    line
                    for line in output.splitlines()
                    if re.search(r"^\s*(?:E\s|>\s|FAILED\s)|\.py:\d+|AssertionError:", line)
                )[:1000]
                if details:
                    output = "[Runtime failure details]\n" + details + "\n\n" + output
            return ToolResult(
                success=code == 0,
                output=sanitize_secret(output),
                error=None if code == 0 else f"Command exited with status {code}",
                metadata={
                    "exit_code": code,
                    "authorized": True,
                    "isolated": True,
                    "command": command,
                },
            )

    @staticmethod
    def _run(argv, stdin, timeout):
        """Bound wall time and captured output; never invoke a host shell."""
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as input_file:
            input_file.write(stdin.encode("utf-8"))
            input_file.seek(0)
            process = subprocess.Popen(
                argv, stdin=input_file, stdout=output, stderr=subprocess.STDOUT, shell=False
            )
            deadline = time.monotonic() + timeout
            reason = None
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        reason = "Command time limit exceeded"
                        break
                    if output.tell() > 1_000_000:
                        reason = "Command output limit exceeded"
                        break
                    time.sleep(0.05)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
            output.seek(0)
            text = output.read(1_000_000).decode("utf-8", errors="replace")
            return (124, reason + "\n" + text) if reason else (process.returncode, text)
