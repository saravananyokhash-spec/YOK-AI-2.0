"""Agent execution context, message management, and conversation history pairing."""

from typing import Any

from yok_ai.llm.schemas import ChatMessage, Role, ToolCall

MAX_TOOL_OUTPUT_CHARS = 2500
TRUNCATION_HEAD_CHARS = 1200
TRUNCATION_TAIL_CHARS = 1200


def truncate_tool_output(output: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Truncate tool output if it exceeds max_chars, keeping head and tail."""
    if len(output) <= max_chars:
        return output

    truncated_count = len(output) - (TRUNCATION_HEAD_CHARS + TRUNCATION_TAIL_CHARS)
    return (
        output[:TRUNCATION_HEAD_CHARS]
        + f"\n\n[... Truncated {truncated_count} characters for context management ...]\n\n"
        + output[-TRUNCATION_TAIL_CHARS:]
    )


class AgentContext:
    """Manages multi-turn conversation history and tool pairing integrity."""

    def __init__(self) -> None:
        self._messages: list[ChatMessage] = []

    @property
    def messages(self) -> list[ChatMessage]:
        """Return the current list of conversation messages."""
        return list(self._messages)

    def add_system_message(self, content: str) -> None:
        """Add system directive message."""
        self._messages.append(ChatMessage(role=Role.SYSTEM, content=content))

    def add_user_message(self, content: str) -> None:
        """Add user task message."""
        self._messages.append(ChatMessage(role=Role.USER, content=content))

    def add_assistant_message(
        self,
        content: str = "",
        tool_calls: list[ToolCall] | None = None,
    ) -> None:
        """Add assistant response turn with optional tool calls."""
        self._messages.append(
            ChatMessage(
                role=Role.ASSISTANT,
                content=content or "",
                tool_calls=tool_calls if tool_calls else None,
            )
        )

    def add_tool_result(
        self,
        content: str,
        tool_call_id: str | None = None,
        name: str | None = None,
    ) -> None:
        """Add tool execution observation, enforcing output length limits."""
        bounded_content = truncate_tool_output(content)
        self._messages.append(
            ChatMessage(
                role=Role.TOOL,
                content=bounded_content,
                tool_call_id=tool_call_id,
                name=name,
            )
        )

    def is_pairing_valid(self) -> bool:
        """Verify that all assistant tool calls have matching subsequent tool results."""
        expected_tool_calls: list[str] = []

        for msg in self._messages:
            if msg.role == Role.ASSISTANT and msg.tool_calls:
                # If there are pending unobserved tool calls from a previous turn, invalid
                if expected_tool_calls:
                    return False
                expected_tool_calls = [tc.id or tc.function.name for tc in msg.tool_calls]
            elif msg.role == Role.TOOL:
                identifier = msg.tool_call_id or msg.name
                if not expected_tool_calls:
                    return False
                if identifier in expected_tool_calls:
                    expected_tool_calls.remove(identifier)
                else:
                    # Pop from front if no exact match (positional fallback)
                    expected_tool_calls.pop(0)

        return len(expected_tool_calls) == 0

    def to_summary_dict(self) -> dict[str, Any]:
        """Provide a compact overview of conversation turns."""
        return {
            "message_count": len(self._messages),
            "roles": [str(m.role) for m in self._messages],
            "pairing_valid": self.is_pairing_valid(),
        }
