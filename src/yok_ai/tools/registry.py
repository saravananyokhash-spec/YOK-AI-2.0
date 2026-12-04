"""Tool registry and execution engine for YOK AI 2.0 with JSON Schema validation."""

import logging
import time
from collections.abc import Callable
from typing import Any

import jsonschema
from jsonschema.exceptions import (
    SchemaError,
)
from jsonschema.exceptions import (
    ValidationError as JSONSchemaValidationError,
)

from yok_ai.execution_control import active_execution
from yok_ai.llm.schemas import ToolDefinition
from yok_ai.tools.base import BaseTool, CommandAuthorizer, ToolContext, ToolResult
from yok_ai.tools.filesystem import (
    CreateDirectoryTool,
    EditFileTool,
    ListDirectoryTool,
    ReadFileTool,
    SearchFilesTool,
    WriteFileTool,
)
from yok_ai.tools.shell import RunShellCommandTool

logger = logging.getLogger("yok_ai.tools.registry")


def validate_tool_arguments(schema: dict[str, Any], arguments: Any) -> str | None:
    """Validate tool arguments against the declared JSON Schema.

    Args:
        schema: The JSON Schema dictionary defined by the tool.
        arguments: The arguments dictionary provided by the model or caller.

    Returns:
        Actionable error message string if validation fails, or None if valid.
    """
    if not isinstance(arguments, dict):
        return f"Arguments must be a dictionary/object, got {type(arguments).__name__}."

    try:
        jsonschema.validate(instance=arguments, schema=schema)
        return None
    except JSONSchemaValidationError as exc:
        field = " -> ".join(str(p) for p in exc.path) if exc.path else (exc.json_path or "root")
        return f"{exc.message} (at {field})"
    except SchemaError as exc:
        return f"Invalid tool schema: {exc.message}"


def format_schema_guidance(tool: BaseTool, validation_error: str) -> str:
    """Format rich, actionable schema guidance for a specific tool.

    Includes the exact schema error, required parameters, optional parameters,
    and a single compact example of valid call structure.
    """
    schema = tool.parameters or {}
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    optional = [p for p in properties if p not in required]

    examples = {
        "read_file": 'read_file(path="example.py", start_line=1, end_line=50)',
        "write_file": 'write_file(path="example.py", content="# code here\\n")',
        "edit_file": 'edit_file(path="example.py", target="old text", replacement="new text")',
        "run_shell_command": 'run_shell_command(command="python -m pytest test_example.py")',
        "list_directory": 'list_directory(path=".")',
        "create_directory": 'create_directory(path="src", parents=True, exist_ok=True)',
        "search_files": 'search_files(pattern="*.py", path=".")',
    }

    example_call = examples.get(tool.name)
    if not example_call:
        arg_snippets = [f'{p}="..."' for p in required]
        example_call = f"{tool.name}({', '.join(arg_snippets)})"

    return (
        f"Invalid arguments for tool '{tool.name}': "
        f"Schema validation error for tool '{tool.name}': {validation_error}\n"
        f"Required parameters: {required if required else 'None'}\n"
        f"Optional parameters: {optional if optional else 'None'}\n"
        f"Example valid call: {example_call}\n"
        "Notice: Do not pass unexpected arguments."
    )


class ToolRegistry:
    """Registry managing available tools, enforcing schema validation and dispatching."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance."""
        if tool.name in self._tools:
            logger.warning("Overwriting existing tool registration for '%s'", tool.name)
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> BaseTool | None:
        """Lookup tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        """Get all registered tools."""
        return list(self._tools.values())

    def get_definitions(self) -> list[ToolDefinition]:
        """Convert all registered tools to LLM ToolDefinitions."""
        return [tool.to_definition() for tool in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        """Execute a tool by name with arguments and context.

        Validates arguments against the tool's declared JSON Schema before execution.

        Args:
            name: Tool name requested by model.
            arguments: Dictionary of arguments.
            context: Workspace context.

        Returns:
            ToolResult containing execution output or structured error.
        """
        tool = self.get_tool(name)
        if not tool:
            available = ", ".join(sorted(self._tools.keys()))
            error_msg = f"Tool '{name}' is not registered. Available tools: [{available}]"
            logger.error(error_msg)
            return ToolResult(success=False, error=error_msg)

        # Validate arguments against the tool's JSON Schema before execution
        if tool.parameters:
            validation_error = validate_tool_arguments(tool.parameters, arguments)
            if validation_error:
                error_msg = format_schema_guidance(tool, validation_error)
                logger.warning(
                    "Schema validation failed for tool '%s': %s",
                    name,
                    validation_error,
                    extra={"tool": name, "arguments": arguments},
                )
                return ToolResult(
                    success=False,
                    error=error_msg,
                    metadata={
                        "schema_error": True,
                        "tool": name,
                        "validation_error": validation_error,
                        "invalid_arguments": arguments,
                    },
                )

        control = active_execution.get()
        if control is not None:
            context = control.prepare_tool(tool, context)

        start_time = time.perf_counter()
        logger.info("Executing tool '%s'", name, extra={"tool": name, "arguments": arguments})

        try:
            result = tool.execute(arguments, context)
        except Exception as exc:
            logger.exception("Unhandled exception executing tool '%s': %s", name, exc)
            duration = time.perf_counter() - start_time
            return ToolResult(
                success=False,
                error=f"Internal error executing tool '{name}': {exc}",
                metadata={"duration_seconds": round(duration, 4)},
            )

        if control is not None:
            control.check()

        duration = time.perf_counter() - start_time
        result.metadata["duration_seconds"] = round(duration, 4)

        if result.success:
            logger.info("Tool '%s' succeeded in %.4fs", name, duration)
        else:
            logger.warning("Tool '%s' failed in %.4fs: %s", name, duration, result.error)

        return result


def create_default_registry(
    authorizer: CommandAuthorizer | Callable[[str, ToolContext], bool] | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry pre-populated with all standard development tools."""
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    registry.register(WriteFileTool())
    registry.register(EditFileTool())
    registry.register(ListDirectoryTool())
    registry.register(CreateDirectoryTool())
    registry.register(SearchFilesTool())
    registry.register(RunShellCommandTool(authorizer=authorizer))
    return registry
