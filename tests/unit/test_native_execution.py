from yok_ai.tools.base import ToolContext
from yok_ai.tools.native import NativeCommandTool


def test_native_environment_and_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-marker")
    result = NativeCommandTool(lambda *_: True).execute(
        {
            "command": "python -c \"print(__import__('os').getcwd(), "
            "__import__('os').environ.get('OPENAI_API_KEY'))\""
        },
        ToolContext(tmp_path),
    )
    assert result.success, result.error
    assert str(tmp_path) in result.output and "None" in result.output
    assert "private-marker" not in result.output
    assert not result.metadata["isolated"]


def test_native_timeout(tmp_path):
    result = NativeCommandTool(lambda *_: True).execute(
        {"command": "python -c \"__import__('time').sleep(10)\""},
        ToolContext(tmp_path, timeout=0.1),
    )
    assert not result.success and result.metadata["exit_code"] == 124


def test_native_requires_separate_authorization(tmp_path):
    result = NativeCommandTool(lambda op, _: op == "command").execute(
        {"command": 'python -c "print(1)"'}, ToolContext(tmp_path)
    )
    assert not result.success and "approvals" in result.error


def test_missing_tests_block_execution_until_artifact_exists(tmp_path):
    from yok_ai.tools.base import BaseTool, ToolResult
    from yok_ai.tools.mvp import create_mvp_registry

    class Command(BaseTool):
        name = "run_shell_command"
        description = "test command"
        parameters = {"type": "object", "properties": {"command": {"type": "string"}}}
        calls = 0

        def execute(self, arguments, context):
            self.calls += 1
            return ToolResult(success=True, output="1 passed")

    command = Command()
    registry = create_mvp_registry(lambda *_: True, command)
    registry.required_test_files = ("test_inventory.py",)
    context = ToolContext(tmp_path)
    result = registry.execute("run_shell_command", {"command": "python -m pytest -q"}, context)
    assert not result.success and result.metadata["execution_blocked"]
    assert command.calls == 0
    (tmp_path / "test_inventory.py").write_text("def test_inventory():\n    assert True\n")
    assert registry.execute(
        "run_shell_command", {"command": "python -m pytest -q"}, context
    ).success
    assert command.calls == 1
