"""Regressions for observed local tool loops and structured handoff failures."""

import json
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from tests.acceptance.test_working_mvp import ScriptProvider, call
from yok_ai.agent.multi_model import Brief, RoleClient, run_multi_model
from yok_ai.agent.planner import TaskPlanner
from yok_ai.config import YokConfig, resolve_role_model
from yok_ai.llm.exceptions import MalformedResponseError
from yok_ai.llm.providers.ollama import OllamaProvider
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatResponse


def response(content):
    return ChatResponse(
        provider="ollama",
        model="qwen2.5:3b",
        message=ChatMessage(role="assistant", content=json.dumps(content)),
    )


BAD_BRIEF = {"name": "Calculator", "components": ["GUI", "tests"]}
GOOD_BRIEF = {
    "requirements": ["Create the requested calculator"],
    "test_cases": ["Check arithmetic"],
    "documentation": "Explain usage",
}


def test_exact_live_brief_failure_and_bounded_correction():
    with pytest.raises(ValidationError) as error:
        Brief.model_validate(BAD_BRIEF)
    assert len(error.value.errors()) == 5
    router = Mock()
    router.chat.side_effect = [response(BAD_BRIEF), response(GOOD_BRIEF)]
    client = RoleClient(router, {"requirements": resolve_role_model("requirements", YokConfig())})
    result = client.structured("requirements", "Create a calculator", Brief)
    assert result.requirements == GOOD_BRIEF["requirements"]
    assert router.chat.call_count == 2
    for invocation in router.chat.call_args_list:
        request = invocation.args[0]
        assert request.model == "qwen2.5:3b" and request.provider == "ollama"
        assert request.to_ollama_payload()["format"] == Brief.model_json_schema()
        assert '"requirements"' in request.system_prompt
        assert invocation.kwargs["allow_fallback"] is False
    assert "missing" in router.chat.call_args.args[0].messages[-1].content


def test_brief_correction_exhaustion_and_permanent_failures():
    router = Mock()
    router.chat.return_value = response(BAD_BRIEF)
    client = RoleClient(router, {"requirements": resolve_role_model("requirements", YokConfig())})
    with pytest.raises(ValidationError):
        client.structured("requirements", "Create a calculator", Brief)
    assert router.chat.call_count == 3
    router.chat.reset_mock()
    router.chat.side_effect = PermissionError("Cloud not authorized")
    with pytest.raises(PermissionError):
        client.structured("requirements", "Create a calculator", Brief)
    assert router.chat.call_count == 1


def test_malformed_provider_response_corrected_without_raw_content():
    router = Mock()
    router.chat.side_effect = [MalformedResponseError("private raw response"), response(GOOD_BRIEF)]
    client = RoleClient(router, {"requirements": resolve_role_model("requirements", YokConfig())})
    assert client.structured("requirements", "Create calculator", Brief)
    assert "private raw response" not in str(router.chat.call_args.args[0].messages)


def test_planner_does_not_retry_resource_or_authorization_failure():
    client = Mock()
    client.chat.side_effect = PermissionError("Denied")
    with pytest.raises(PermissionError):
        TaskPlanner(client, "qwen3:4b").generate_plan("Create a file")
    assert client.chat.call_count == 1


def test_actual_ollama_payload_to_filesystem_and_invalid_argument_feedback(tmp_path):
    requests = []
    script = [
        call("create_directory", path="notes"),
        call("write_file", filename="notes/data.txt", content="hello"),
        call("write_file", path="notes/data.txt", content="hello"),
        call("read_file", path="notes/data.txt"),
        ChatMessage(role="assistant", content="Done."),
    ]

    def transport(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "done": True,
                "message": script.pop(0).model_dump(exclude_none=True),
            },
        )

    provider = OllamaProvider(transport=httpx.MockTransport(transport))
    providers = ProviderRegistry()
    providers.register(provider)
    config = YokConfig()
    approvals = Mock(return_value=False)
    outcome = run_multi_model(
        "Create notes/data.txt containing hello. Read it back. Do not execute shell commands.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        approvals,
        quick=True,
        max_steps=8,
    )
    assert outcome.filesystem_verified
    assert not outcome.execution.is_success  # No claim of application behavior verification.
    assert (tmp_path / "notes/data.txt").read_text() == "hello"
    approvals.assert_not_called()
    definitions = {t["function"]["name"]: t["function"] for t in requests[0]["tools"]}
    assert definitions["write_file"]["parameters"]["required"] == ["path", "content"]
    assert "run_shell_command" not in definitions
    assert "Required parameters" in str(requests[2]["messages"])
    assert any(t.tool_name == "write_file" and t.success for t in outcome.execution.tool_history)


@pytest.mark.parametrize("failed", [True, False])
def test_alternating_no_progress_loop_is_bounded(tmp_path, failed):
    config = YokConfig()
    providers = ProviderRegistry()
    script = []
    for _ in range(10):
        script.extend(
            [
                call("list_directory", path="."),
                call("read_file", path="missing.txt")
                if failed
                else call("path_exists", path="missing.txt"),
            ]
        )
    provider = ScriptProvider("ollama", script)
    providers.register(provider)
    outcome = run_multi_model(
        "Create missing.txt. Do not execute shell commands.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda *_: False,
        quick=True,
        max_steps=20,
    )
    assert not outcome.filesystem_verified
    assert len(provider.requests) < 20
    assert not (tmp_path / "missing.txt").exists()


def test_python_file_only_does_not_require_docker(tmp_path, monkeypatch):
    monkeypatch.setattr("yok_ai.tools.isolated.shutil.which", lambda _: None)
    config = YokConfig()
    providers = ProviderRegistry()
    provider = ScriptProvider(
        "ollama",
        [
            call("write_file", path="hello.py", content='print("Hello World")\n'),
            call("read_file", path="hello.py"),
        ],
    )
    providers.register(provider)
    result = run_multi_model(
        'Create hello.py containing print("Hello World"). '
        "Read it back. Do not execute shell commands.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda *_: False,
        quick=True,
        max_steps=5,
    )
    assert result.filesystem_verified
    assert result.execution.evidence.verification_status == "FILESYSTEM_VERIFIED"
    assert result.execution.evidence.test_commands_run == []
    assert (tmp_path / "hello.py").read_text() == 'print("Hello World")\n'


def test_repeated_failed_writes_stop_without_creating_files(tmp_path):
    config = YokConfig()
    providers = ProviderRegistry()
    provider = ScriptProvider("ollama", [call("write_file", filename="a.txt", content="x")] * 20)
    providers.register(provider)
    result = run_multi_model(
        "Create a.txt. Do not execute shell commands.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda *_: False,
        quick=True,
        max_steps=20,
    )
    assert not result.filesystem_verified
    assert len(provider.requests) < 20
    assert not (tmp_path / "a.txt").exists()


def test_cli_operation_diagnostics_hide_source_and_bad_paths(monkeypatch):
    from types import SimpleNamespace

    from click.testing import CliRunner

    from yok_ai.agent.state import AgentState
    from yok_ai.cli import cli

    def fake_run(*args, **kwargs):
        observe = kwargs["observer"]
        observe(
            AgentState.EXECUTING,
            {
                "step": 1,
                "tool": "write_file",
                "arguments": {"path": "hello.py", "content": "PRIVATE_SOURCE"},
            },
        )
        observe(
            AgentState.OBSERVING,
            {
                "step": 1,
                "tool": "write_file",
                "path": "hello.py",
                "success": False,
                "progress": False,
                "error": "Schema validation failed: 'PRIVATE_SOURCE'",
            },
        )
        return SimpleNamespace(
            routes=[],
            review=None,
            filesystem_verified=True,
            execution=SimpleNamespace(
                is_success=False,
                final_message="Filesystem verified",
                evidence=SimpleNamespace(verification_status="FILESYSTEM_VERIFIED"),
            ),
        )

    monkeypatch.setattr("yok_ai.mvp_cli.run_multi_model", fake_run)
    result = CliRunner().invoke(cli, ["run", "--multi-model", "task"])
    assert result.exit_code == 0, result.output
    assert "[Step 1] write_file: hello.py" in result.output
    assert "progress=no" in result.output and "[Tool Result] FAILED" in result.output
    assert "PRIVATE_SOURCE" not in result.output
