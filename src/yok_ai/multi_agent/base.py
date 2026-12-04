"""Abstract base agent class for specialized multi-agent workers."""

import logging
from abc import ABC, abstractmethod
from typing import Any

from yok_ai.llm.registry import ModelRouter
from yok_ai.multi_agent.bus import MessageBus
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.lifecycle import (
    AgentLifecycleState,
    validate_transition,
)
from yok_ai.multi_agent.protocol import AgentResult, AgentTask

logger = logging.getLogger("yok_ai.multi_agent.base")


class BaseAgent(ABC):
    """Abstract base class defining the contract for all specialized agents.

    Provides unique identity, explicit tool permissions, lifecycle tracking,
    and dependency-injected model routing without hardcoding any specific model.
    """

    # Trusted implementation attestation: all external operations use controlled boundaries.
    # Unknown implementations cannot be replayed based on task.retry_safe alone.
    supports_controlled_replay: bool = False
    verification_authorizers: frozenset[str] = frozenset()

    def __init__(
        self,
        agent_id: str,
        name: str,
        role: str,
        description: str = "",
        capabilities: list[str] | None = None,
        provider_id: str | None = None,
        model_name: str | None = None,
        system_prompt: str = "",
        allowed_tools: list[str] | None = None,
        timeout_seconds: float = 60.0,
        router: ModelRouter | None = None,
        message_bus: MessageBus | None = None,
    ) -> None:
        """Initialize the BaseAgent.

        Args:
            agent_id: Unique identifier for this agent instance.
            name: Human-readable display name.
            role: Agent role (e.g. 'requirements', 'architect', 'diagnostic').
            description: Description of agent responsibilities.
            capabilities: List of capability tags supported by this agent.
            provider_id: Optional preferred provider identifier.
            model_name: Optional preferred model identifier.
            system_prompt: System directive for model prompts.
            allowed_tools: Explicit whitelist of permitted tool names.
            timeout_seconds: Execution timeout in seconds.
            router: Dependency-injected ModelRouter.
            message_bus: Optional in-process MessageBus reference.
        """
        self.agent_id = agent_id.strip().lower()
        if not self.agent_id:
            raise ValueError("agent_id cannot be empty.")

        self.name = name.strip()
        self.role = role.strip().lower()
        self.description = description
        self.capabilities = list(capabilities or [])
        self.provider_id = provider_id
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.allowed_tools = set(allowed_tools or [])
        self.timeout_seconds = timeout_seconds
        self.router = router
        self.message_bus = message_bus
        self.state = AgentLifecycleState.IDLE
        self.enabled = True

    def transition_to(self, target_state: AgentLifecycleState) -> None:
        """Validate and transition to a new lifecycle state.

        Args:
            target_state: Destination lifecycle state.

        Raises:
            InvalidStateTransitionError: If the transition is prohibited.
        """
        validate_transition(self.agent_id, self.state, target_state)
        old_state = self.state
        self.state = target_state
        logger.debug(
            "Agent '%s' transitioned: %s -> %s",
            self.agent_id,
            old_state.value,
            target_state.value,
        )

    def is_tool_allowed(self, tool_name: str) -> bool:
        """Check whether a tool is permitted under this agent's permission whitelist."""
        return tool_name.strip() in self.allowed_tools

    def assert_tool_allowed(self, tool_name: str) -> None:
        """Raise PermissionError if the tool is not whitelisted for this agent."""
        if not self.is_tool_allowed(tool_name):
            raise PermissionError(
                f"Agent '{self.agent_id}' does not have permission to execute tool '{tool_name}'."
            )

    @abstractmethod
    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        """Execute assigned task within the shared context and return validated result.

        Args:
            task: Validated AgentTask specification.
            context: Shared AgentContext memory.

        Returns:
            Validated AgentResult outcome.
        """

    def check_execution(self) -> None:
        """Cooperative checkpoint for trusted agent code; no policy mutation interface."""
        from yok_ai.execution_control import active_execution

        control = active_execution.get()
        if control is not None:
            control.check()

    def remaining_execution_time(self) -> float | None:
        from yok_ai.execution_control import active_execution

        control = active_execution.get()
        return (
            control.remaining_task_time(control.task, control.task_start_time)
            if control is not None
            else None
        )

    def cancel_current_task(self, reason: str = "Task cancelled") -> None:
        from yok_ai.execution_control import active_execution

        control = active_execution.get()
        if control is None or control.agent is not self:
            raise RuntimeError("No active task for this agent")
        control.cancel_task(control.task.task_id, reason)

    def inspect_info(self) -> dict[str, Any]:
        """Return structured inspection details about this agent."""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "role": self.role,
            "description": self.description,
            "capabilities": sorted(self.capabilities),
            "provider_id": self.provider_id or "auto",
            "model_name": self.model_name or "auto",
            "allowed_tools": sorted(self.allowed_tools),
            "state": self.state.value,
            "enabled": self.enabled,
            "timeout_seconds": self.timeout_seconds,
        }
