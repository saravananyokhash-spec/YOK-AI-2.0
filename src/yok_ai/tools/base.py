"""Base contracts and abstractions for development tools."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from yok_ai.llm.schemas import ToolDefinition, ToolFunctionDefinition


@runtime_checkable
class CommandAuthorizer(Protocol):
    """Protocol for authorizing shell command execution.

    Implementations define the security authorization policy (e.g. human prompt,
    allowlist, or rejection).
    """

    def is_authorized(self, command: str, context: "ToolContext") -> bool:
        """Determine whether the specified command is authorized to execute.

        Args:
            command: The raw command string requested to run.
            context: The tool execution context.

        Returns:
            True if explicitly authorized, False otherwise.
        """
        ...


@dataclass(frozen=True)
class ToolContext:
    """Execution context provided to tools."""

    workspace: Path
    timeout: float = 30.0
    authorizer: CommandAuthorizer | Callable[[str, "ToolContext"], bool] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ToolResult(BaseModel):
    """Result returned from a tool execution."""

    success: bool
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_message_content(self) -> str:
        """Format the result into a message string for the LLM."""
        if self.success:
            return self.output
        if self.error and self.output:
            return f"Error: {self.error}\n\nDetails:\n{self.output}"
        return f"Error: {self.error or 'Tool execution failed.'}"


class BaseTool(ABC):
    """Abstract base class for all tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier name of the tool."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Description of what the tool does and when to use it."""

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema dictionary describing the parameters required by the tool."""

    @abstractmethod
    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        """Execute the tool with given arguments inside the specified context.

        Args:
            arguments: Validated dictionary of argument key-values.
            context: ToolContext containing workspace and settings.

        Returns:
            ToolResult containing execution success status, output, and error.
        """

    def to_definition(self) -> ToolDefinition:
        """Convert tool specification to standard ToolDefinition schema."""
        return ToolDefinition(
            function=ToolFunctionDefinition(
                name=self.name,
                description=self.description,
                parameters=self.parameters,
            )
        )
