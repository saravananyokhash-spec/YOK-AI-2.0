"""Fail-closed MVP boundaries, using no live inference or Docker execution."""

import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from yok_ai.agent.controller import extract_task_requirements
from yok_ai.agent.multi_model import RoleClient, run_multi_model, static_coverage
from yok_ai.agent.results import VerificationEvidence
from yok_ai.cli import cli
from yok_ai.config import YokConfig, resolve_role_model
from yok_ai.llm.exceptions import MalformedResponseError
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, ToolCall, ToolCallFunction
from yok_ai.llm.thinking import actionable_content
from yok_ai.tools.base import ToolContext
from yok_ai.tools.isolated import IsolatedCommandTool
from yok_ai.tools.mvp import copy_workspace, create_mvp_registry, safe_path
from yok_ai.tools.sandbox import WorkspaceSecurityError


@pytest.fixture
def tools():
    approved = set()

    def approve(operation, paths):
        return (operation, *paths) in approved

    return create_mvp_registry(approve, IsolatedCommandTool(approve)), approved


@pytest.mark.parametrize(
    "path",
    [
        "../escape.txt",
        "a/../file.txt",
        ".git/config",
        ".env",
        ".env.local",
        ".aws/credentials",
        ".codex/settings",
        "keys/server.pem",
        ".git./config",
    ],
)
def test_protected_and_traversal_paths_rejected(tmp_path, tools, path):
    registry, _ = tools
    for name, arguments in [
        ("write_file", {"path": path, "content": "bad"}),
        ("read_file", {"path": path}),
        ("path_exists", {"path": path}),
        ("delete_file", {"path": path}),
        ("search_source", {"path": path, "text": "secret"}),
    ]:
        assert not registry.execute(name, arguments, ToolContext(tmp_path)).success


def test_exact_destructive_approvals_and_root_protection(tmp_path, tools):
    registry, approved = tools
    context = ToolContext(tmp_path)
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder/a.txt").write_text("keep")
    assert not registry.execute("delete_file", {"path": "folder/a.txt"}, context).success
    approved.add(("delete_file", "folder/a.txt"))
    assert registry.execute("delete_file", {"path": "folder/a.txt"}, context).success
    (tmp_path / "folder/b.txt").write_text("keep")
    approved.add(("delete_directory", "folder"))
    assert not registry.execute(
        "delete_directory", {"path": "folder", "recursive": True}, context
    ).success
    approved.add(("delete_tree", "folder"))
    assert registry.execute(
        "delete_directory", {"path": "folder", "recursive": True}, context
    ).success
    approved.add(("delete_tree", "."))
    assert not registry.execute(
        "delete_directory", {"path": ".", "recursive": True}, context
    ).success
    assert tmp_path.exists()


def test_move_and_overwrite_require_exact_grants(tmp_path, tools):
    registry, approved = tools
    context = ToolContext(tmp_path)
    (tmp_path / "a.txt").write_text("old")
    assert not registry.execute("write_file", {"path": "a.txt", "content": "new"}, context).success
    approved.add(("modify", "a.txt"))
    assert registry.execute("write_file", {"path": "a.txt", "content": "new"}, context).success
    assert not registry.execute(
        "move_path", {"path": "a.txt", "destination": "b.txt"}, context
    ).success
    approved.add(("move_path", "a.txt", "b.txt"))
    assert registry.execute("move_path", {"path": "a.txt", "destination": "b.txt"}, context).success
    assert (tmp_path / "b.txt").read_text() == "new"
    (tmp_path / "a.txt").write_text("preserve")
    approved.add(("move_path", "b.txt", "a.txt"))
    assert not registry.execute(
        "move_path", {"path": "b.txt", "destination": "a.txt"}, context
    ).success


def test_protected_descendants_and_atomic_sidecars(tmp_path, tools):
    registry, approved = tools
    (tmp_path / "folder/.git").mkdir(parents=True)
    (tmp_path / "folder/.git/config").write_text("protected")
    approved.add(("delete_tree", "folder"))
    assert not registry.execute(
        "delete_directory", {"path": "folder", "recursive": True}, ToolContext(tmp_path)
    ).success
    (tmp_path / "a.txt.tmp").write_text("unrelated user content")
    assert not registry.execute(
        "write_file", {"path": "a.txt", "content": "x"}, ToolContext(tmp_path)
    ).success
    assert (tmp_path / "a.txt.tmp").read_text() == "unrelated user content"


def test_search_and_snapshot_exclude_credentials(tmp_path, tools):
    registry, _ = tools
    (tmp_path / "a.py").write_text("value = 'needle'\n")
    (tmp_path / ".env").write_text("secret needle")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/config").write_text("secret needle")
    result = registry.execute(
        "search_source", {"path": ".", "text": "needle"}, ToolContext(tmp_path)
    )
    assert result.success and "a.py:1:" in result.output and "secret" not in result.output
    result = registry.execute("search_files", {"pattern": "*.py"}, ToolContext(tmp_path))
    assert result.output == "a.py"
    destination = tmp_path.parent / "snapshot"
    destination.mkdir()
    copy_workspace(tmp_path, destination)
    assert sorted(p.name for p in destination.iterdir()) == ["a.py"]


def test_hardlink_rejected(tmp_path, monkeypatch):
    source = tmp_path / "a.txt"
    source.write_text("private")
    link = tmp_path / "b.txt"
    try:
        link.hardlink_to(source)
    except PermissionError:
        # Windows AppContainer may prohibit creating a real hard link.
        link.write_text("private")
        original = Path.lstat

        def linked_stat(self):
            value = original(self)
            if self == link:
                fields = list(value)
                fields[3] = 2
                return os.stat_result(fields)
            return value

        monkeypatch.setattr(Path, "lstat", linked_stat)
    with pytest.raises(WorkspaceSecurityError):
        safe_path(tmp_path, "b.txt")


def test_junction_and_symlink_detection_without_platform_privileges(tmp_path, monkeypatch):
    candidate = tmp_path / "linked"
    candidate.mkdir()
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == candidate or original(self))
    with pytest.raises(WorkspaceSecurityError):
        safe_path(tmp_path, "linked/file.txt")
    monkeypatch.setattr(Path, "is_symlink", original)
    monkeypatch.setattr(Path, "is_junction", lambda self: self == candidate, raising=False)
    with pytest.raises(WorkspaceSecurityError):
        safe_path(tmp_path, "linked/file.txt")


@pytest.mark.parametrize(
    "command",
    [
        "cmd /c del a.txt",
        "powershell Remove-Item .git",
        "python -m pytest; rm -rf /",
        "python -m pytest && echo x",
        "bash -c whoami",
    ],
)
def test_shell_bypass_is_rejected(tmp_path, command):
    approve = Mock(return_value=True)
    result = IsolatedCommandTool(approve).execute({"command": command}, ToolContext(tmp_path))
    assert not result.success
    approve.assert_not_called()


def test_docker_absent_never_falls_back_to_host(tmp_path, monkeypatch):
    monkeypatch.setattr("yok_ai.tools.isolated.shutil.which", lambda _: None)
    run = Mock()
    monkeypatch.setattr("yok_ai.tools.isolated.subprocess.run", run)
    result = IsolatedCommandTool(lambda *_: True).execute(
        {"command": "python -m pytest -q"}, ToolContext(tmp_path)
    )
    assert not result.success and "host execution is disabled" in result.error
    run.assert_not_called()


def test_docker_uses_filtered_copy_and_restrictive_flags(tmp_path, monkeypatch):
    (tmp_path / "test_ok.py").write_text("def test_ok(): assert True")
    (tmp_path / ".env").write_text("secret")
    monkeypatch.setattr("yok_ai.tools.isolated.shutil.which", lambda _: "docker")
    cleanup = Mock()
    monkeypatch.setattr("yok_ai.tools.isolated.subprocess.run", cleanup)
    seen = []

    def fake_run(argv, stdin, timeout):
        seen.extend(argv)
        mount = argv[argv.index("--mount") + 1]
        snapshot = Path(mount.split("src=", 1)[1].split(",dst=")[0])
        assert snapshot != tmp_path and (snapshot / "test_ok.py").exists()
        assert not (snapshot / ".env").exists()
        assert "--network=none" in argv and "--read-only" in argv
        assert "--cap-drop=ALL" in argv and "--pull=never" in argv
        return 0, "1 passed"

    monkeypatch.setattr(IsolatedCommandTool, "_run", staticmethod(fake_run))
    result = IsolatedCommandTool(lambda *_: True).execute(
        {"command": "python -m pytest -q"}, ToolContext(tmp_path)
    )
    assert result.success and result.metadata["isolated"]
    assert seen[-4:] == ["yok-python-mvp:latest", "-m", "pytest", "-q"]
    cleanup.assert_called_once()


def test_reasoning_separation_and_options():
    assert actionable_content("<think>write_file(secret)</think>answer") == "answer"
    with pytest.raises(MalformedResponseError):
        actionable_content("<think>unfinished")
    message = ChatMessage(role="assistant", content="answer", thinking="private")
    assert "private" not in json.dumps(message.to_ollama_dict())
    assert "thinking" not in message.model_dump()
    request = ChatRequest(model="qwen3:4b", messages=[message], think=False, keep_alive="5m")
    assert request.to_ollama_payload()["think"] is False
    assert request.to_ollama_payload()["keep_alive"] == "5m"
    assert "think" not in ChatRequest(model="m", messages=[message]).to_ollama_payload()


def test_role_identity_fallback_and_reasoning_tool_rejection():
    config = YokConfig()
    router = Mock()
    assignments = {"developer": resolve_role_model("developer", config)}
    client = RoleClient(router, assignments)
    response = ChatResponse(
        provider="ollama",
        model="qwen2.5-coder:7b",
        message=ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    function=ToolCallFunction(
                        name="write_file",
                        arguments={"path": "x.txt", "content": "<think>secret</think>"},
                    )
                )
            ],
        ),
    )
    router.chat.return_value = response
    with pytest.raises(MalformedResponseError):
        client.for_role(
            "developer",
            ChatRequest(
                model="gpt-6-luna",
                provider="openai",
                messages=[ChatMessage(role="user", content="go")],
            ),
        )
    request = router.chat.call_args.args[0]
    assert (request.provider, request.model) == ("ollama", "qwen2.5-coder:7b")
    assert router.chat.call_args.kwargs == {"allow_fallback": False}
    response.model = "wrong-model"
    with pytest.raises(MalformedResponseError, match="pinned role"):
        client.for_role("developer", request)


@pytest.mark.parametrize(
    "options",
    [
        {"cloud_review": True},
        {"cloud_review": True, "local_only": False},
        {"cloud_review": True, "local_only": False, "share_files": ("a.py",)},
        {"share_files": ("a.py",)},
        {"four_model_acceptance": True},
        {"max_steps": 0},
    ],
)
def test_invalid_authorization_fails_before_inference(tmp_path, options):
    config = YokConfig()
    router = ModelRouter(ProviderRegistry(), config)
    with pytest.raises((ValueError, PermissionError)):
        run_multi_model("Do work", tmp_path, config, router, lambda *_: True, **options)
    assert router.cloud_requests_count == 0
    assert not list(tmp_path.iterdir())


def test_static_verification_never_imports_project_code(tmp_path):
    (tmp_path / "calculator.py").write_text(
        "raise RuntimeError('must not execute')\n"
        "def add(a,b): return a+b\ndef subtract(a,b): return a-b\n"
        "def multiply(a,b): return a*b\ndef divide(a,b): return a/b\n"
    )
    static_coverage("Inspect calculator.py", tmp_path, VerificationEvidence())
    assert (
        "an" not in extract_task_requirements("Create a module with an add function")["functions"]
    )


def test_cli_explicit_resume_and_cloud_conflict_rejected():
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "--multi-model", "--resume", "task"])
    assert result.exit_code != 0 and "resume is not supported" in result.output
    result = runner.invoke(cli, ["run", "--multi-model", "--local-only", "--cloud-review", "task"])
    assert result.exit_code != 0 and "conflicts" in result.output


def test_cli_generic_autoapproval_does_not_approve_deletion(monkeypatch):
    from types import SimpleNamespace

    checked = []

    def fake_run(task, root, config, router, approve, **kwargs):
        checked.append(approve("delete_tree", ("folder",)))
        assert kwargs["local_only"] is True
        return SimpleNamespace(
            routes=[],
            review=None,
            execution=SimpleNamespace(
                evidence=SimpleNamespace(verification_status="VERIFIED"),
                final_message="Done",
                is_success=True,
            ),
        )

    monkeypatch.setattr("yok_ai.mvp_cli.run_multi_model", fake_run)
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["run", "--multi-model", "--auto-approve", "--authorizer-policy", "allow-all", "task"],
        input="n\n",
    )
    assert result.exit_code == 0, result.output
    assert checked == [False]


def test_approval_cannot_introduce_protected_descendant(tmp_path):
    (tmp_path / "folder").mkdir()

    def approve(*_):
        (tmp_path / "folder/.env").write_text("secret")
        return True

    registry = create_mvp_registry(approve, IsolatedCommandTool(approve))
    result = registry.execute(
        "delete_directory", {"path": "folder", "recursive": True}, ToolContext(tmp_path)
    )
    assert not result.success
    assert (tmp_path / "folder/.env").read_text() == "secret"


@pytest.mark.parametrize("with_call", [False, True])
def test_truncated_repair_retries_without_partial_content(with_call):
    router = Mock()
    model = resolve_role_model("developer", YokConfig())
    client = RoleClient(router, {"developer": model})
    client.original_objective = "Repair app.js"
    call = ToolCall(function=ToolCallFunction(name="write_file", arguments={"path": "lost.js"}))

    def reply(content, reason, calls):
        return ChatResponse(
            model=model.model,
            provider=model.provider,
            done_reason=reason,
            message=ChatMessage(role="assistant", content=content, tool_calls=calls),
        )

    router.chat.side_effect = [
        reply("discarded partial payload", "length", [call] if with_call else []),
        reply("complete", "stop", []),
    ]
    result = client.chat(
        ChatRequest(
            model=model.model,
            messages=[
                ChatMessage(role="system", content="tools"),
                ChatMessage(role="user", content="Repair app.js"),
                ChatMessage(role="assistant", content="obsolete proposal"),
                ChatMessage(role="tool", content="observed source"),
            ],
        )
    )
    retry = router.chat.call_args.args[0].model_dump_json()
    assert result.content == "complete" and not result.tool_calls
    assert "observed source" in retry and "Repair app.js" in retry
    assert (
        "discarded partial" not in retry
        and "obsolete proposal" not in retry
        and "lost.js" not in retry
    )


def test_static_repair_rejections_leave_no_new_obligation(tmp_path, tools):
    registry, _ = tools
    registry.authorized_artifacts = {"script.js"}
    registry.enforce_existing_only = True
    registry.allow_test_creation = False
    registry.disallowed_tools = {"run_shell_command"}
    (tmp_path / "dependency.js").write_text("const a = 1;")
    ctx = ToolContext(tmp_path)
    for name, args in [
        ("write_file", {"path": "test_script.js", "content": "unrequested"}),
        ("edit_file", {"path": "dependency.js", "target": "1", "replacement": "2"}),
        ("run_shell_command", {"command": "pytest"}),
    ]:
        assert not registry.execute(name, args, ctx).success
    assert not registry.pending_mutations
    assert registry.authorized_artifacts == {"script.js"}
    assert not (tmp_path / "test_script.js").exists()
    assert (tmp_path / "dependency.js").read_text() == "const a = 1;"
    assert "run_shell_command" not in {d.function.name for d in registry.get_definitions()}


def test_static_controller_stall_is_not_provider_failure(tmp_path, tools):
    from yok_ai.agent.controller import ReActAgent

    registry, _ = tools
    registry.static_repair = True
    client = Mock(stop_reason="No authorized edits made progress")
    agent = ReActAgent(client, registry, tmp_path, checkpoint_enabled=False)
    directive = agent._generate_targeted_recovery_instruction(
        "identical candidate", None, "edit_file", VerificationEvidence()
    )
    assert "static verification" in directive and "pytest" not in directive
    result = agent.run("Repair app.js", resume=False)
    assert result.final_message.startswith("No-progress stall:")
    client.chat.assert_not_called()
