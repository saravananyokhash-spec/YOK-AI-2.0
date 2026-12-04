"""Agent execution lifecycle states and state transition validation."""

import logging
from enum import StrEnum

logger = logging.getLogger("yok_ai.multi_agent.lifecycle")


class AgentLifecycleState(StrEnum):
    """Explicit execution lifecycle states for an agent."""

    IDLE = "IDLE"
    READY = "READY"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class InvalidStateTransitionError(Exception):
    """Raised when an illegal lifecycle state transition is attempted."""

    def __init__(
        self,
        agent_id: str,
        current_state: AgentLifecycleState,
        target_state: AgentLifecycleState,
    ) -> None:
        self.agent_id = agent_id
        self.current_state = current_state
        self.target_state = target_state
        super().__init__(
            f"Agent '{agent_id}' cannot transition from {current_state.value} "
            f"to {target_state.value}."
        )


ALLOWED_TRANSITIONS: dict[AgentLifecycleState, set[AgentLifecycleState]] = {
    AgentLifecycleState.IDLE: {
        AgentLifecycleState.READY,
        AgentLifecycleState.CANCELLED,
    },
    AgentLifecycleState.READY: {
        AgentLifecycleState.RUNNING,
        AgentLifecycleState.CANCELLED,
    },
    AgentLifecycleState.RUNNING: {
        AgentLifecycleState.WAITING,
        AgentLifecycleState.COMPLETED,
        AgentLifecycleState.FAILED,
        AgentLifecycleState.CANCELLED,
    },
    AgentLifecycleState.WAITING: {
        AgentLifecycleState.RUNNING,
        AgentLifecycleState.FAILED,
        AgentLifecycleState.CANCELLED,
    },
    AgentLifecycleState.COMPLETED: {
        AgentLifecycleState.READY,
    },
    AgentLifecycleState.FAILED: {
        AgentLifecycleState.READY,
    },
    AgentLifecycleState.CANCELLED: {
        AgentLifecycleState.READY,
    },
}


def validate_transition(
    agent_id: str,
    current_state: AgentLifecycleState,
    target_state: AgentLifecycleState,
) -> None:
    """Validate whether transitioning from current_state to target_state is legal.

    Raises:
        InvalidStateTransitionError: If the transition is prohibited.
    """
    if current_state == target_state:
        return

    allowed = ALLOWED_TRANSITIONS.get(current_state, set())
    if target_state not in allowed:
        raise InvalidStateTransitionError(agent_id, current_state, target_state)
