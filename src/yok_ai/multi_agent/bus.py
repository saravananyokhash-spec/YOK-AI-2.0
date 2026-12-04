"""Lightweight, in-process typed message bus for agent-to-agent communication."""

import logging
import uuid
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from yok_ai.llm.exceptions import sanitize_secret

logger = logging.getLogger("yok_ai.multi_agent.bus")


class AgentMessageType(StrEnum):
    """Categorized message types for structured agent communication."""

    TASK_ASSIGNMENT = "TASK_ASSIGNMENT"
    TASK_RESULT = "TASK_RESULT"
    INFORMATION_SHARING = "INFORMATION_SHARING"
    CLARIFICATION_REQUEST = "CLARIFICATION_REQUEST"
    ERROR_REPORTING = "ERROR_REPORTING"
    COMPLETION_NOTIFICATION = "COMPLETION_NOTIFICATION"


class AgentMessage(BaseModel):
    """Typed message exchanged across the multi-agent message bus."""

    model_config = ConfigDict(extra="forbid")

    message_id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:8]}")
    sender: str
    recipient: str
    run_id: str
    correlation_id: str | None = None
    message_type: AgentMessageType
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @field_validator("sender", "recipient", "run_id")
    @classmethod
    def validate_non_empty(cls, v: str, info: Any) -> str:
        """Validate critical routing fields are non-empty strings."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{info.field_name} cannot be empty.")
        return v.strip()

    def sanitize(self) -> None:
        """Sanitize secrets within payload values in-place."""

        def clean(value):
            if isinstance(value, str):
                return sanitize_secret(value)
            if isinstance(value, dict):
                return {sanitize_secret(str(k)): clean(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [clean(v) for v in value]
            return value

        self.payload = clean(self.payload)


class MessageBus:
    """In-process, bounded, observable message broker for multi-agent workflows."""

    def __init__(self, max_history: int = 1000, auditor: Any | None = None) -> None:
        """Initialize the message bus.

        Args:
            max_history: Maximum number of messages kept in memory.
            auditor: Optional workflow message auditor for ownership and routing validation.
        """
        if type(max_history) is not int or max_history < 1:
            raise ValueError("max_history must be positive")
        self._subscribers: dict[str, list[Callable[[AgentMessage], None]]] = {}
        self._history: list[AgentMessage] = []
        self._max_history = max_history
        self._auditor = auditor

    @property
    def auditor(self) -> Any | None:
        """The currently configured workflow message auditor."""
        return self._auditor

    @auditor.setter
    def auditor(self, value: Any | None) -> None:
        self._auditor = value

    @property
    def message_count(self) -> int:
        """Total number of messages currently held in history."""
        return len(self._history)

    def subscribe(self, recipient: str, handler: Callable[[AgentMessage], None]) -> None:
        """Subscribe a handler callback to messages directed to recipient or '*' (all).

        Args:
            recipient: Target recipient ID or '*' for wildcard broadcast.
            handler: Callable accepting an AgentMessage.
        """
        target = recipient.strip().lower()
        if target not in self._subscribers:
            self._subscribers[target] = []
        if handler not in self._subscribers[target]:
            self._subscribers[target].append(handler)

    def unsubscribe(self, recipient: str, handler: Callable[[AgentMessage], None]) -> None:
        """Unsubscribe a handler callback."""
        target = recipient.strip().lower()
        if target in self._subscribers and handler in self._subscribers[target]:
            self._subscribers[target].remove(handler)

    def publish(self, message: AgentMessage) -> None:
        """Publish a message to target subscribers and log to history.

        Args:
            message: Validated AgentMessage instance.
        """
        message.sanitize()

        if self._auditor is not None:
            self._auditor.audit_message(message)

        # Enforce bounded history
        if len(self._history) >= self._max_history:
            self._history.pop(0)
        self._history.append(message.model_copy(deep=True))

        logger.debug(
            "MessageBus: [%s] from '%s' to '%s' (id=%s)",
            message.message_type.value,
            message.sender,
            message.recipient,
            message.message_id,
        )

        recipient_key = message.recipient.strip().lower()
        # Dispatch to direct recipient subscribers
        for handler in self._subscribers.get(recipient_key, []):
            try:
                handler(message)
            except Exception as exc:
                logger.error(
                    "Error executing subscriber handler for '%s': %s",
                    recipient_key,
                    exc,
                )

        # Dispatch to wildcard subscribers
        if recipient_key != "*":
            for handler in self._subscribers.get("*", []):
                try:
                    handler(message)
                except Exception as exc:
                    logger.error("Error executing wildcard subscriber handler: %s", exc)

    def get_messages(
        self,
        recipient: str | None = None,
        sender: str | None = None,
        run_id: str | None = None,
        message_type: AgentMessageType | None = None,
    ) -> list[AgentMessage]:
        """Query messages from history matching specified criteria."""
        results: list[AgentMessage] = []
        for msg in self._history:
            if recipient and msg.recipient.strip().lower() != recipient.strip().lower():
                continue
            if sender and msg.sender.strip().lower() != sender.strip().lower():
                continue
            if run_id and msg.run_id != run_id:
                continue
            if message_type and msg.message_type != message_type:
                continue
            results.append(msg)
        return deepcopy(results)

    def clear(self) -> None:
        """Clear all messages and subscriptions."""
        self._history.clear()
        self._subscribers.clear()
