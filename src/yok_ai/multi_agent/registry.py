"""Central registry for discovering, inspecting, and managing specialized agents."""

import logging
from typing import Any

from yok_ai.multi_agent.base import BaseAgent

logger = logging.getLogger("yok_ai.multi_agent.registry")

# The 6 planned production roles for the Agentic Software Factory
PRODUCTION_ROLES = (
    "requirements",
    "architect",
    "developer",
    "qa",
    "debugger",
    "documentation",
)


class AgentRegistry:
    """Registry maintaining active, implemented agent instances."""

    def __init__(self) -> None:
        """Initialize an empty agent registry."""
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        """Register an implemented agent instance.

        Args:
            agent: BaseAgent instance to register.

        Raises:
            ValueError: If an agent with the same identifier is already registered.
        """
        aid = agent.agent_id.strip().lower()
        if not aid:
            raise ValueError("Agent identifier cannot be empty.")

        if aid in self._agents:
            raise ValueError(f"Agent with identifier '{aid}' is already registered.")

        self._agents[aid] = agent
        logger.debug("Registered agent '%s' (role='%s')", aid, agent.role)

    def unregister(self, agent_id: str) -> None:
        """Unregister an agent instance."""
        aid = agent_id.strip().lower()
        if aid in self._agents:
            del self._agents[aid]
            logger.debug("Unregistered agent '%s'", aid)

    def get(self, agent_id: str) -> BaseAgent:
        """Retrieve a registered agent by identifier.

        Raises:
            KeyError: If agent is not found.
        """
        aid = agent_id.strip().lower()
        if aid not in self._agents:
            registered = ", ".join(sorted(self._agents.keys())) or "none"
            raise KeyError(f"Agent '{aid}' is not registered. Available: {registered}")
        return self._agents[aid]

    def has_agent(self, agent_id: str) -> bool:
        """Check if an agent identifier is registered."""
        return agent_id.strip().lower() in self._agents

    def get_by_role(self, role: str) -> list[BaseAgent]:
        """Find registered agents matching the specified role."""
        target_role = role.strip().lower()
        return [a for a in self._agents.values() if a.role == target_role]

    def list_agents(self) -> list[str]:
        """Return list of all registered agent identifiers."""
        return sorted(self._agents.keys())

    def list_available_agents(self) -> list[BaseAgent]:
        """Return list of all registered agents that are currently enabled."""
        return [a for a in self._agents.values() if a.enabled]

    def find_by_capability(self, capability: str) -> list[BaseAgent]:
        """Discover agents providing a specific capability."""
        cap = capability.strip().lower()
        return [
            a
            for a in self._agents.values()
            if any(c.lower() == cap for c in a.capabilities)
        ]

    def enable_agent(self, agent_id: str) -> None:
        """Enable a registered agent."""
        agent = self.get(agent_id)
        agent.enabled = True

    def disable_agent(self, agent_id: str) -> None:
        """Disable a registered agent."""
        agent = self.get(agent_id)
        agent.enabled = False

    def is_enabled(self, agent_id: str) -> bool:
        """Check if a registered agent is enabled."""
        return self.get(agent_id).enabled

    def get_status_overview(self, config_agents: Any = None) -> dict[str, Any]:
        """Compile comprehensive operational status of implemented and planned agents.

        Ensures configuration flags do not cause unimplemented agents to appear operational.
        """
        overview: dict[str, Any] = {
            "registered_count": len(self._agents),
            "implemented_agents": {},
            "production_roles_status": {},
        }

        # 1. Status of currently registered, implemented agents
        for aid, agent in sorted(self._agents.items()):
            overview["implemented_agents"][aid] = {
                "name": agent.name,
                "role": agent.role,
                "state": agent.state.value,
                "enabled": agent.enabled,
                "capabilities": agent.capabilities,
                "allowed_tools_count": len(agent.allowed_tools),
            }

        # 2. Status of planned production roles
        for role in PRODUCTION_ROLES:
            is_implemented = any(a.role == role for a in self._agents.values())
            is_enabled_in_config = False
            if config_agents is not None and hasattr(config_agents, role):
                is_enabled_in_config = getattr(config_agents, role)

            overview["production_roles_status"][role] = {
                "implemented": is_implemented,
                "operational": is_implemented and is_enabled_in_config,
                "config_flag_enabled": is_enabled_in_config,
            }

        return overview
