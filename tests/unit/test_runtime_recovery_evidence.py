"""Current recovery obligations, BOM source, and trusted-test preservation."""

import hashlib

import pytest

from tests.acceptance.test_working_mvp import ScriptProvider, TrustedTestCommand, call
from yok_ai.agent.multi_model import run_multi_model
from yok_ai.config import YokConfig
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import EditFileTool, ReadFileTool, WriteFileTool
from yok_ai.tools.isolated import IsolatedCommandTool
from yok_ai.tools.mvp import create_mvp_registry

BROKEN = "def combine(a, b):\n    return a - b\n\ndef difference(a, b):\n    return a - b\n"
FIXED = BROKEN.replace(
    "def combine(a, b):\n    return a - b", "def combine(a, b):\n    return a + b"
)
TEST = "from arithmetic import combine\n\ndef test_combine():\n    assert combine(2, 3) == 5\n"


def setup_project(root, bom=False):
    (root / "arithmetic.py").write_bytes((b"\xef\xbb\xbf" if bom else b"") + BROKEN.encode())
    (root / "test_arithmetic.py").write_bytes(TEST.encode())


def workflow(root, script, *, bom=False):
    setup_project(root, bom)
    config = YokConfig()
    providers = ProviderRegistry()
    local = ScriptProvider("ollama", script)
    providers.register(local)
    commands = TrustedTestCommand()
    result = run_multi_model(
        "Diagnose and repair arithmetic.py using the existing pytest tests. Preserve tests.",
        root,
        config,
        ModelRouter(providers, config),
        lambda operation, paths: operation == "modify" and paths == ("arithmetic.py",),
        quick=True,
        max_steps=15,
        command_tool=commands,
    )
    return result, local, commands


@pytest.mark.parametrize("repair", ["write_file", "edit_file"])
def test_rejected_edit_reconciles_only_after_fresh_verification(tmp_path, repair):
    correction = (
        call("write_file", path="arithmetic.py", content=FIXED)
        if repair == "write_file"
        else call(
            "edit_file",
            path="arithmetic.py",
            target="def combine(a, b):\n    return a - b",
            replacement="def combine(a, b):\n    return a + b",
        )
    )
    outcome, local, commands = workflow(
        tmp_path,
        [
            call("read_file", path="arithmetic.py"),
            call("read_file", path="test_arithmetic.py"),
            call("run_shell_command", command="python -m pytest -q"),
            call(
                "edit_file", path="arithmetic.py", target="return a - b", replacement="return a + b"
            ),
            correction,
            call("run_shell_command", command="python -m pytest -q"),
        ],
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert commands.exits == [1, 0, 0]
    assert (tmp_path / "arithmetic.py").read_text() == FIXED
    assert (tmp_path / "test_arithmetic.py").read_bytes() == TEST.encode()
    assert (
        outcome.original_test_hashes["test_arithmetic.py"]
        == hashlib.sha256(TEST.encode()).hexdigest()
    )
    assert any(not t.success for t in outcome.execution.tool_history if t.tool_name == "edit_file")
    assert any(a.get("status") == "recovered" for a in outcome.recovery_audit)
    assert any("assert -1 == 5" in str(request.messages) for request in local.requests)


def test_bom_read_and_edit_preserve_encoding(tmp_path):
    setup_project(tmp_path, bom=True)
    context = ToolContext(tmp_path)
    read = ReadFileTool().execute({"path": "arithmetic.py"}, context)
    assert read.success and "\ufeff" not in read.output
    result = EditFileTool().execute(
        {
            "path": "arithmetic.py",
            "target": "def combine(a, b):\n    return a - b",
            "replacement": "def combine(a, b):\n    return a + b",
        },
        context,
    )
    assert result.success, result.error
    assert (tmp_path / "arithmetic.py").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (tmp_path / "arithmetic.py").read_text(encoding="utf-8-sig") == FIXED


def test_bom_pipeline_and_invalid_unicode_remain_checked(tmp_path):
    outcome, _, commands = workflow(
        tmp_path,
        [
            call("read_file", path="arithmetic.py"),
            call(
                "edit_file",
                path="arithmetic.py",
                target="def combine(a, b):\n    return a - b",
                replacement="def combine(a, b):\n    return a + b",
            ),
            call("run_shell_command", command="python -m pytest -q"),
        ],
        bom=True,
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert commands.exits == [0, 0]
    bad = EditFileTool().execute(
        {"path": "arithmetic.py", "target": "return a + b", "replacement": "return a + \ufeffb"},
        ToolContext(tmp_path),
    )
    assert not bad.success and "U+FEFF" in bad.error
    assert (
        not WriteFileTool()
        .execute({"path": "bad.py", "content": "def broken(:\n"}, ToolContext(tmp_path))
        .success
    )
    assert (
        WriteFileTool()
        .execute({"path": "correct.py", "content": FIXED}, ToolContext(tmp_path))
        .success
    )


def test_registry_current_digest_multiple_failures_and_unrelated_denial(tmp_path):
    setup_project(tmp_path)
    (tmp_path / "keep.txt").write_text("keep")
    registry = create_mvp_registry(lambda op, _: op == "modify", None)
    context = ToolContext(tmp_path)
    for target, replacement in [("return a - b", "return a + b"), ("missing", "replacement")]:
        assert not registry.execute(
            "edit_file",
            {"path": "arithmetic.py", "target": target, "replacement": replacement},
            context,
        ).success
    assert not registry.execute("delete_file", {"path": "keep.txt"}, context).success
    assert not registry.execute(
        "edit_file", {"path": "other.py", "target": "a", "replacement": "b"}, context
    ).success
    assert registry.execute(
        "write_file", {"path": "arithmetic.py", "content": FIXED}, context
    ).success
    registry.reconcile(tmp_path, independently_verified=False)
    assert ("edit_file", "arithmetic.py", "") in registry.pending_mutations
    (tmp_path / "arithmetic.py").write_text(BROKEN)
    registry.reconcile(tmp_path, independently_verified=True)
    assert ("edit_file", "arithmetic.py", "") in registry.pending_mutations
    (tmp_path / "arithmetic.py").write_bytes(FIXED.encode())
    # Use another successful approved write so the stored digest matches platform newline encoding.
    registry.execute("write_file", {"path": "arithmetic.py", "content": FIXED}, context)
    registry.reconcile(tmp_path, independently_verified=True)
    assert ("edit_file", "arithmetic.py", "") not in registry.pending_mutations
    assert ("edit_file", "other.py", "") in registry.pending_mutations
    assert ("delete_file", "keep.txt", "") in registry.pending_mutations
    assert sum(not a.get("success", True) for a in registry.audit) == 4


def test_inspection_and_test_scope_enforced(tmp_path):
    setup_project(tmp_path)
    registry = create_mvp_registry(lambda *_: True, None)
    registry.require_inspection = True
    registry.protected_tests = {
        "test_arithmetic.py": registry.digest(tmp_path / "test_arithmetic.py")
    }
    context = ToolContext(tmp_path)
    blocked = registry.execute("write_file", {"path": "arithmetic.py", "content": FIXED}, context)
    assert not blocked.success and "read_file" in blocked.error
    registry.execute("read_file", {"path": "arithmetic.py"}, context)
    assert registry.execute(
        "write_file", {"path": "arithmetic.py", "content": FIXED}, context
    ).success
    assert not registry.execute(
        "write_file", {"path": "test_arithmetic.py", "content": "pass"}, context
    ).success
    assert (tmp_path / "test_arithmetic.py").read_bytes() == TEST.encode()


def test_identical_edit_failure_then_valid_write_is_historical(tmp_path):
    result, _, commands = workflow(
        tmp_path,
        [
            call("read_file", path="arithmetic.py"),
            call(
                "edit_file", path="arithmetic.py", target="return a - b", replacement="return a - b"
            ),
            call("write_file", path="arithmetic.py", content=FIXED),
            call("run_shell_command", command="python -m pytest -q"),
        ],
    )
    assert result.execution.is_success, result.execution.final_message
    assert commands.exits == [0, 0]
    assert any(a.get("status") == "recovered" for a in result.recovery_audit)


def test_test_hash_change_cannot_reach_verified(tmp_path):
    setup_project(tmp_path)
    config = YokConfig()
    providers = ProviderRegistry()
    provider = ScriptProvider(
        "ollama",
        [
            call("read_file", path="arithmetic.py"),
            call("write_file", path="arithmetic.py", content=FIXED),
            call("run_shell_command", command="python -m pytest -q"),
        ],
    )
    providers.register(provider)

    def observer(state, data):
        if data.get("tool") == "run_shell_command" and data.get("success"):
            (tmp_path / "test_arithmetic.py").write_text(TEST + "# external modification\n")

    result = run_multi_model(
        "Repair arithmetic.py; preserve existing tests.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda *_: True,
        quick=True,
        max_steps=8,
        command_tool=TrustedTestCommand(),
        observer=observer,
    )
    assert not result.execution.is_success
    assert "Protected test content changed" in result.execution.final_message


def test_failed_pytest_assertions_survive_context_truncation(tmp_path, monkeypatch):
    from yok_ai.agent.context import truncate_tool_output

    monkeypatch.setattr("yok_ai.tools.isolated.shutil.which", lambda _: "docker")
    monkeypatch.setattr("yok_ai.tools.isolated.subprocess.run", lambda *a, **k: None)
    raw = (
        "setup log\n" * 1000
        + "E       assert -1 == 5\ntest_arithmetic.py:4: AssertionError\n"
        + "tail\n" * 1000
    )
    monkeypatch.setattr(IsolatedCommandTool, "_run", staticmethod(lambda *_: (1, raw)))
    result = IsolatedCommandTool(lambda *_: True).execute(
        {"command": "python -m pytest -q"}, ToolContext(tmp_path)
    )
    bounded = truncate_tool_output(result.to_message_content())
    assert len(bounded) < 2600
    assert "assert -1 == 5" in bounded and "test_arithmetic.py:4" in bounded


def test_full_repair_advice_cannot_expand_authoritative_contract(tmp_path, monkeypatch):
    from yok_ai.agent.multi_model import Brief, RoleClient

    monkeypatch.setattr(
        RoleClient,
        "structured",
        lambda *args: Brief(
            requirements=["Create unrequested.py with a validate_number function"],
            test_cases=["Reject non-numeric inputs"],
            documentation="New input validation",
        ),
    )
    setup_project(tmp_path)
    config = YokConfig()
    providers = ProviderRegistry()
    provider = ScriptProvider(
        "ollama",
        [
            call("read_file", path="arithmetic.py"),
            call("write_file", path="arithmetic.py", content=FIXED),
            call("run_shell_command", command="python -m pytest -q"),
        ],
    )
    providers.register(provider)
    commands = TrustedTestCommand()
    outcome = run_multi_model(
        "Repair arithmetic.py. Preserve existing tests; do not add tests or files.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda op, paths: op == "modify" and paths == ("arithmetic.py",),
        quick=False,
        max_steps=10,
        command_tool=commands,
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert "unrequested.py" not in outcome.execution.task
    assert not (tmp_path / "unrequested.py").exists()
    assert commands.exits == [0, 0]
    assert any("unrequested.py" in str(r.messages) for r in provider.requests)
    assert (
        outcome.original_test_hashes["test_arithmetic.py"]
        == hashlib.sha256(TEST.encode()).hexdigest()
    )


def test_debugger_retains_ownership_and_ignores_protected_test_proposal(tmp_path):
    outcome, _, commands = workflow(
        tmp_path,
        [
            call("run_shell_command", command="python -m pytest -q"),
            call("read_file", path="arithmetic.py"),
            call("read_file", path="test_arithmetic.py"),
            call("edit_file", path="test_arithmetic.py", target="== 5", replacement="== -1"),
            call("write_file", path="arithmetic.py", content=FIXED),
            call("run_shell_command", command="python -m pytest -q"),
        ],
    )
    assert outcome.execution.is_success, outcome.execution.final_message
    assert commands.exits == [1, 0, 0]
    roles = [r["role"] for r in outcome.routes]
    assert roles[1:6] == ["debugger"] * 5
    assert any(a["approval_denied"] for a in outcome.recovery_audit if "approval_denied" in a)
    assert (tmp_path / "test_arithmetic.py").read_bytes() == TEST.encode()


def test_powershell_safe_exact_command_grants(monkeypatch):
    import json

    from click.testing import CliRunner

    from yok_ai.cli import cli

    captured = {}
    monkeypatch.setattr(
        "yok_ai.mvp_cli.run_command", lambda *args, **kwargs: captured.update(kwargs)
    )
    result = CliRunner().invoke(
        cli,
        [
            "run",
            "--multi-model",
            "--approve-command",
            "python -m pytest -q",
            "Inspect this project",
        ],
    )
    assert result.exit_code == 0, result.output
    assert [json.loads(g) for g in captured["grants"]] == [
        ["native_execution", "python -m pytest -q"],
        ["command", "python -m pytest -q"],
    ]


def test_equivalent_ambiguous_repair_is_not_reexecuted(tmp_path):
    setup_project(tmp_path)
    registry = create_mvp_registry(lambda *_: True, None)
    args = {"path": "arithmetic.py", "target": "return a - b", "replacement": "return a + b"}
    assert not registry.execute("edit_file", args, ToolContext(tmp_path)).success
    second = registry.execute("edit_file", args, ToolContext(tmp_path))
    assert not second.success and second.metadata["repeated_candidate"]
    assert registry.execute(
        "write_file", {"path": "arithmetic.py", "content": FIXED}, ToolContext(tmp_path)
    ).success


def test_verification_command_is_pinned_to_executed_command(tmp_path):
    from yok_ai.tools.base import ToolResult

    registry = create_mvp_registry(lambda *_: True, None)
    registry.record_result(
        "run_shell_command",
        {"command": "python -m pytest"},
        ToolResult(success=False, metadata={"exit_code": 1}),
        ToolContext(tmp_path),
    )
    assert registry.verification_command == "python -m pytest"
    result = registry.execute(
        "run_shell_command", {"command": "python -m pytest -q"}, ToolContext(tmp_path)
    )
    assert not result.success and "exact verification" in result.error


def test_generation_does_not_force_pytest(tmp_path):
    config = YokConfig()
    providers = ProviderRegistry()
    providers.register(
        ScriptProvider(
            "ollama",
            [
                call(
                    "write_file",
                    path="greeting.py",
                    content='def greet(name):\n    return "Hello " + name\n',
                ),
                call("read_file", path="greeting.py"),
            ],
        )
    )
    commands = TrustedTestCommand()
    result = run_multi_model(
        "Create greeting.py with a greet function returning a greeting.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda *_: False,
        quick=False,
        max_steps=8,
        command_tool=commands,
    )
    assert commands.exits == []
    assert result.execution.evidence.verification_status == "STATICALLY_VERIFIED", (
        result.execution.final_message
    )
    assert not list(tmp_path.glob("test_*.py"))


@pytest.mark.parametrize("review_complete", [True, False])
def test_natural_language_plan_drives_missing_artifact_assignment(
    tmp_path, monkeypatch, review_complete
):
    import json

    from yok_ai.agent.planner import TaskPlan
    from yok_ai.llm.schemas import ChatMessage

    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args: TaskPlan(
            objective="Build contact directory",
            required_files=["contacts.py", "display.py"],
            steps=["Implement directory", "Implement display"],
            verification_criteria=[],
        ),
    )
    config = YokConfig()
    providers = ProviderRegistry()
    local = ScriptProvider(
        "ollama",
        [
            ChatMessage(role="assistant", content="I will build the requested application."),
            ChatMessage(role="assistant", content="The implementation is complete."),
            call("write_file", path="contacts.py", content="def contacts():\n    return []\n"),
            ChatMessage(role="assistant", content="The work is complete."),
            call(
                "write_file",
                path="display.py",
                content=(
                    "from contacts import contacts\n\ndef display():\n    return str(contacts())\n"
                ),
            ),
            call("read_file", path="contacts.py"),
            call("read_file", path="display.py"),
        ],
    )
    original_chat = local.chat

    def reviewed_chat(request):
        response = original_chat(request)
        if (request.response_schema or {}).get("title") == "CompletenessReview":
            response.message.content = json.dumps(
                {
                    "complete": review_complete,
                    "missing_requirements": []
                    if review_complete
                    else ["Unconfirmed directory behavior"],
                    "integration_defects": [],
                    "summary": "Fixture review of current artifacts",
                }
            )
        return response

    monkeypatch.setattr(local, "chat", reviewed_chat)
    providers.register(local)
    result = run_multi_model(
        "Build a small contact directory application.",
        tmp_path,
        config,
        ModelRouter(providers, config),
        lambda *_: False,
        max_steps=10,
        strict_verification=True,
    )
    assert (tmp_path / "display.py").exists(), result.execution.final_message
    assert any(
        "create missing required deliverable" in str(r.messages) and "display.py" in str(r.messages)
        for r in local.requests
    )
    expected = "STATICALLY_VERIFIED" if review_complete else "VERIFICATION_INCOMPLETE"
    assert result.execution.evidence.verification_status == expected, result.execution.final_message
