"""Agent execution states for the autonomous ReAct controller."""

from enum import StrEnum


class AgentState(StrEnum):
    """Lifecycle states of the autonomous ReAct agent."""

    READY = "READY"
    THINKING = "THINKING"
    EXECUTING = "EXECUTING"
    OBSERVING = "OBSERVING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    STOPPED = "STOPPED"
    STALLED = "STALLED"
    INCOMPLETE = "INCOMPLETE"
