"""MVP workflows use real files and pytest; inference is always mocked.

TrustedTestCommand is test-only: it executes only the fixed fixture pytest command.
Production CLI always constructs IsolatedCommandTool and has no host-execution flag.
"""

import json
import subprocess
import sys

from yok_ai.agent.multi_model import run_multi_model
from yok_ai.config import YokConfig
from yok_ai.llm.client import ModelProvider
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatResponse, TokenUsage, ToolCall, ToolCallFunction
from yok_ai.tools.base import BaseTool, ToolResult
from yok_ai.tools.isolated import IsolatedCommandTool


class ScriptProvider(ModelProvider):
    def __init__(self, provider_id, script=()):
        self._provider_id = provider_id
        self.script = list(script)
        self.requests = []

    @property
    def provider_id(self):
        return self._provider_id

    @property
    def is_cloud(self):
        return self._provider_id != "ollama"

    def chat(self, request):
        self.requests.append(request)
        if request.model == "qwen2.5:3b":
            message = ChatMessage(
                role="assistant",
                content=json.dumps(
                    {
                        "requirements": [
                            "Implement the requested changes and preserve existing behavior"
                        ],
                        "test_cases": ["Exercise the requested behavior and edge cases"],
                        "documentation": "Describe the public interface",
                    }
                ),
            )
        elif request.model == "qwen3:4b":
            message = ChatMessage(
                role="assistant",
                thinking="private reasoning",
                content="<think>Never execute this</think>"
                + json.dumps(
                    {
                        "objective": "Implement requested changes",
                        "required_files": [],
                        "steps": ["Inspect", "Implement", "Test"],
                        "verification_criteria": [],
                    }
                ),
            )
        elif self.is_cloud:
            message = ChatMessage(
                role="assistant",
                content=json.dumps(
                    {
                        "summary": "Selected source reviewed",
                        "issues": [],
                        "approved": True,
                    }
                ),
            )
        else:
            message = (
                self.script.pop(0)
                if self.script
                else ChatMessage(role="assistant", content="The requested changes are complete.")
            )
        return ChatResponse(
            message=message,
            provider=request.provider,
            model=request.model,
            token_usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )

    def list_models(self):
        return []

    def is_model_available(self, model_name):
        return True

    def close(self):
        pass


class TrustedTestCommand(BaseTool):
    name = IsolatedCommandTool.name
    description = "Fixture-only pytest execution"
    parameters = IsolatedCommandTool.parameters

    def __init__(self):
        self.exits = []

    def execute(self, arguments, context):
        assert arguments["command"] == "python -m pytest -q"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=context.workspace,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.exits.append(proc.returncode)
        return ToolResult(
            success=proc.returncode == 0,
            output=proc.stdout + proc.stderr,
            metadata={"exit_code": proc.returncode, "authorized": True},
        )


def call(name, **arguments):
    return ChatMessage(
        role="assistant",
        tool_calls=[ToolCall(function=ToolCallFunction(name=name, arguments=arguments))],
    )


def execute(tmp_path, script, task, *, cloud=False, quick=False, max_steps=15):
    config = YokConfig()
    config.models.cloud.enabled = cloud
    registry = ProviderRegistry()
    local = ScriptProvider("ollama", script)
    remote = ScriptProvider("openai")
    registry.register(local)
    registry.register(remote)
    commands = TrustedTestCommand()
    outcome = run_multi_model(
        task,
        tmp_path,
        config,
        ModelRouter(registry, config),
        lambda operation, paths: True,
        max_steps=max_steps,
        local_only=not cloud,
        cloud_review=cloud,
        share_files=("calculator.py",) if cloud else (),
        four_model_acceptance=cloud,
        quick=quick,
        command_tool=commands,
    )
    return outcome, local, remote, commands


SOURCE = "def add(a, b):\n    return a + b\n"
TESTS = "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def test_calculator_four_model_handoffs_and_real_verification(tmp_path):
    script = [
        call("write_file", path="calculator.py", content=SOURCE),
        call("write_file", path="test_calculator.py", content=TESTS),
        call("run_shell_command", command="python -m pytest -q"),
    ]
    outcome, local, cloud, commands = execute(
        tmp_path,
        script,
        "Create calculator.py with an add function and test_calculator.py with pytest tests.",
        cloud=True,
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert commands.exits == [0, 0]  # controller test, then independent rerun
    assert {r["model"] for r in outcome.routes} == {
        "qwen2.5:3b",
        "qwen3:4b",
        "qwen2.5-coder:7b",
        "gpt-6-luna",
    }
    assert [r["role"] for r in outcome.routes][:2] == ["requirements", "architect"]
    coder = next(r for r in local.requests if r.model == "qwen2.5-coder:7b")
    assert "preserve existing behavior" in str(coder.messages)
    assert "private reasoning" not in str(coder.messages)
    assert "Never execute this" not in str(coder.messages)
    assert len(cloud.requests) == 1
    assert (
        SOURCE.strip()
        in json.loads(cloud.requests[0].messages[0].content.split("\n", 1)[1])["calculator.py"]
    )
    assert "test_calculator.py" not in cloud.requests[0].messages[0].content
    assert outcome.budget["provider_attempts"] == len(local.requests) + len(cloud.requests)
    assert not (tmp_path / ".yok_ai").exists()
    scope = {}
    exec(compile((tmp_path / "calculator.py").read_text(), "calculator.py", "exec"), scope)
    assert scope["add"](-7, 2) == -5  # independent behavior, outside generated tests


def test_existing_feature_preserves_behavior(tmp_path):
    (tmp_path / "calculator.py").write_text(SOURCE)
    (tmp_path / "test_calculator.py").write_text(TESTS)
    extended = SOURCE + "\ndef subtract(a, b):\n    return a - b\n"
    tests = (
        TESTS + "\ndef test_subtract():\n    from calculator import subtract\n"
        "    assert subtract(9, 4) == 5\n"
    )
    outcome, _, cloud, commands = execute(
        tmp_path,
        [
            call("read_file", path="calculator.py"),
            call("write_file", path="calculator.py", content=extended),
            call("write_file", path="test_calculator.py", content=tests),
            call("run_shell_command", command="python -m pytest -q"),
        ],
        "Add subtract to calculator.py and preserve add. Extend test_calculator.py tests.",
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert SOURCE in (tmp_path / "calculator.py").read_text()
    assert commands.exits == [0, 0]
    assert not cloud.requests


def test_autonomous_repair_after_actual_failure(tmp_path):
    (tmp_path / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
    (tmp_path / "test_calculator.py").write_text(TESTS)
    outcome, _, _, commands = execute(
        tmp_path,
        [
            call("read_file", path="calculator.py"),
            call("run_shell_command", command="python -m pytest -q"),
            call(
                "edit_file", path="calculator.py", target="return a - b", replacement="return a + b"
            ),
            call("run_shell_command", command="python -m pytest -q"),
        ],
        "Fix add in calculator.py and ensure test_calculator.py tests pass.",
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert commands.exits == [1, 0, 0]
    assert (tmp_path / "calculator.py").read_text() == SOURCE


def test_filesystem_workflow_and_independent_final_state(tmp_path):
    script = [
        call("create_directory", path="notes/nested"),
        call("write_file", path="notes/nested/a.txt", content="hello"),
        call("read_file", path="notes/nested/a.txt"),
        call("edit_file", path="notes/nested/a.txt", target="hello", replacement="updated"),
        call("move_path", path="notes/nested/a.txt", destination="notes/nested/final.txt"),
        call("write_file", path="temporary.txt", content="temporary"),
        call("delete_file", path="temporary.txt"),
        call("path_exists", path="notes/nested/final.txt"),
    ]
    outcome, local, cloud, commands = execute(
        tmp_path,
        script,
        "Create notes/nested/a.txt, read it, change its text to updated, "
        "rename it to notes/nested/final.txt. Create and then delete temporary.txt.",
        quick=True,
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert (tmp_path / "notes/nested/final.txt").read_text() == "updated"
    assert not (tmp_path / "notes/nested/a.txt").exists()
    assert not (tmp_path / "temporary.txt").exists()
    assert {r.model for r in local.requests} == {"qwen2.5-coder:7b"}
    assert not cloud.requests and not commands.exits


def test_bounded_execution_preserves_legacy_checkpoint(tmp_path):
    checkpoint = tmp_path / ".yok_ai/checkpoint.json"
    checkpoint.parent.mkdir()
    checkpoint.write_text('{"legacy": "do not change"}')
    outcome, local, cloud, _ = execute(
        tmp_path,
        [
            call("write_file", path="one.txt", content="one"),
            call("write_file", path="two.txt", content="two"),
            call("write_file", path="three.txt", content="three"),
        ],
        "Create some notes",
        quick=True,
        max_steps=2,
    )
    assert len(local.requests) == 2 and not cloud.requests
    assert not (tmp_path / "three.txt").exists()
    assert outcome.execution.step_count <= 2
    assert checkpoint.read_text() == '{"legacy": "do not change"}'
    assert not outcome.execution.checkpoint_saved


def test_failed_destructive_operation_cannot_be_claimed_complete(tmp_path):
    (tmp_path / "preserve.txt").write_text("preserve")
    config = YokConfig()
    providers = ProviderRegistry()
    provider = ScriptProvider("ollama", [call("delete_file", path="preserve.txt")])
    providers.register(provider)
    outcome = run_multi_model(
        "Remove the obsolete note",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda *_: False,
        quick=True,
        command_tool=TrustedTestCommand(),
        max_steps=6,
    )
    assert not outcome.execution.is_success
    assert (tmp_path / "preserve.txt").read_text() == "preserve"
    assert len(provider.requests) <= 6


def test_invalid_requirements_handoff_never_reaches_tools(tmp_path):
    import pytest

    config = YokConfig()
    providers = ProviderRegistry()
    provider = ScriptProvider("ollama")
    provider.chat = lambda request: ChatResponse(
        provider="ollama",
        model=request.model,
        message=ChatMessage(role="assistant", content='{"requirements": []}'),
    )
    providers.register(provider)
    with pytest.raises(ValueError):
        run_multi_model(
            "Create an application",
            tmp_path,
            config,
            ModelRouter(providers, config),
            lambda *_: True,
            command_tool=TrustedTestCommand(),
        )
    assert not list(tmp_path.iterdir())
