"""Unit tests for ToolRegistry, JSON Schema argument validation, and dispatching."""

from pathlib import Path
from typing import Any

from yok_ai.tools.base import BaseTool, ToolContext, ToolResult
from yok_ai.tools.registry import ToolRegistry, create_default_registry


class DummyTool(BaseTool):
    """Dummy tool for testing registration."""

    @property
    def name(self) -> str:
        return "dummy_tool"

    @property
    def description(self) -> str:
        return "A dummy testing tool."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"arg": {"type": "string"}},
            "required": ["arg"],
            "additionalProperties": False,
        }

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        val = arguments.get("arg", "")
        return ToolResult(success=True, output=f"Received: {val}")


class TestToolRegistry:
    """Test ToolRegistry lifecycle, schema validation, and dispatching."""

    def test_register_and_get_tool(self) -> None:
        """Verify registering and looking up tools by name."""
        registry = ToolRegistry()
        dummy = DummyTool()
        registry.register(dummy)

        assert registry.get_tool("dummy_tool") is dummy
        assert registry.get_tool("unknown_tool") is None
        assert len(registry.list_tools()) == 1

    def test_get_definitions(self) -> None:
        """Verify conversion of registered tools to LLM ToolDefinitions."""
        registry = ToolRegistry()
        registry.register(DummyTool())

        definitions = registry.get_definitions()
        assert len(definitions) == 1
        d = definitions[0]
        assert d.type == "function"
        assert d.function.name == "dummy_tool"
        assert d.function.description == "A dummy testing tool."
        assert "arg" in d.function.parameters["properties"]

    def test_execute_registered_tool(self, tmp_path: Path) -> None:
        """Verify successful dispatch and execution of registered tool."""
        registry = ToolRegistry()
        registry.register(DummyTool())
        ctx = ToolContext(workspace=tmp_path)

        result = registry.execute("dummy_tool", {"arg": "test_value"}, ctx)
        assert result.success is True
        assert result.output == "Received: test_value"
        assert "duration_seconds" in result.metadata

    def test_execute_unregistered_tool(self, tmp_path: Path) -> None:
        """Verify executing an unregistered tool returns an actionable error."""
        registry = ToolRegistry()
        registry.register(DummyTool())
        ctx = ToolContext(workspace=tmp_path)

        result = registry.execute("missing_tool", {}, ctx)
        assert result.success is False
        assert "is not registered" in result.error
        assert "dummy_tool" in result.error

    def test_execute_missing_required_argument_fails(self, tmp_path: Path) -> None:
        """Verify missing required parameter is rejected by schema validator."""
        registry = ToolRegistry()
        registry.register(DummyTool())
        ctx = ToolContext(workspace=tmp_path)

        result = registry.execute("dummy_tool", {}, ctx)
        assert result.success is False
        assert "Invalid arguments for tool 'dummy_tool'" in result.error
        assert "'arg' is a required property" in result.error

    def test_execute_incorrect_argument_type_fails(self, tmp_path: Path) -> None:
        """Verify incorrect argument type is rejected by schema validator."""
        registry = ToolRegistry()
        registry.register(DummyTool())
        ctx = ToolContext(workspace=tmp_path)

        result = registry.execute("dummy_tool", {"arg": 12345}, ctx)
        assert result.success is False
        assert "Invalid arguments for tool 'dummy_tool'" in result.error
        assert "12345 is not of type 'string'" in result.error

    def test_execute_unknown_argument_fails(self, tmp_path: Path) -> None:
        """Verify unexpected extra arguments are rejected when additionalProperties is False."""
        registry = ToolRegistry()
        registry.register(DummyTool())
        ctx = ToolContext(workspace=tmp_path)

        result = registry.execute("dummy_tool", {"arg": "ok", "unexpected_key": "bad"}, ctx)
        assert result.success is False
        assert "Invalid arguments for tool 'dummy_tool'" in result.error
        assert "Additional properties are not allowed" in result.error

    def test_execute_non_dict_arguments_fails(self, tmp_path: Path) -> None:
        """Verify non-dictionary arguments are rejected with clear error."""
        registry = ToolRegistry()
        registry.register(DummyTool())
        ctx = ToolContext(workspace=tmp_path)

        result = registry.execute("dummy_tool", "not_a_dict", ctx)  # type: ignore[arg-type]
        assert result.success is False
        assert "Arguments must be a dictionary/object" in result.error

    def test_default_registry_prepopulated(self) -> None:
        """Verify create_default_registry contains all expected developer tools."""
        registry = create_default_registry()
        tool_names = {t.name for t in registry.list_tools()}
        expected_names = {
            "read_file",
            "write_file",
            "edit_file",
            "list_directory",
            "create_directory",
            "search_files",
            "run_shell_command",
        }
        assert expected_names.issubset(tool_names)
        assert len(registry.get_definitions()) >= 7
