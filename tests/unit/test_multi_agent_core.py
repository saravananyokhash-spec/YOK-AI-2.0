"""Unit and integration tests for multi-agent core framework (Phase 2)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from yok_ai.cli import cli
from yok_ai.config import YokConfig
from yok_ai.llm.registry import ModelRouter
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent.base import BaseAgent
from yok_ai.multi_agent.bus import AgentMessage, AgentMessageType, MessageBus
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.diagnostic import DiagnosticTestAgent
from yok_ai.multi_agent.lifecycle import (
    AgentLifecycleState,
    InvalidStateTransitionError,
)
from yok_ai.multi_agent.protocol import (
    AgentResult,
    AgentRole,
    AgentTask,
    TaskExecutionStatus,
)
from yok_ai.multi_agent.registry import AgentRegistry

# =====================================================================
# Helper Test Subclass
# =====================================================================


class MinimalTestAgent(BaseAgent):
    """Concrete implementation of BaseAgent for unit testing."""

    def __init__(
        self,
        agent_id: str = "test-agent",
        allowed_tools: list[str] | None = None,
        router: ModelRouter | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name="Minimal Test Agent",
            role="tester",
            description="Agent for unit testing contracts.",
            capabilities=["testing", "mocking"],
            allowed_tools=allowed_tools or ["read_file"],
            router=router,
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        self.transition_to(AgentLifecycleState.RUNNING)
        res = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"echo": task.objective},
            execution_duration=0.05,
        )
        context.record_task_result(res)
        self.transition_to(AgentLifecycleState.COMPLETED)
        return res


# =====================================================================
# 1. BaseAgent Abstraction Tests
# =====================================================================


class TestBaseAgentAbstraction:
    """Test BaseAgent initialization, contracts, and tool permissions."""

    def test_abstract_class_cannot_be_instantiated(self) -> None:
        """Verify BaseAgent cannot be instantiated without implementing execute."""
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            BaseAgent(agent_id="abc", name="ABC", role="dev")  # type: ignore[abstract]

    def test_agent_attributes(self) -> None:
        """Verify agent identity, capabilities, and initial lifecycle state."""
        agent = MinimalTestAgent(agent_id="my-agent", allowed_tools=["read_file", "write_file"])
        assert agent.agent_id == "my-agent"
        assert agent.name == "Minimal Test Agent"
        assert agent.role == "tester"
        assert agent.state == AgentLifecycleState.IDLE
        assert agent.is_tool_allowed("read_file") is True
        assert agent.is_tool_allowed("write_file") is True
        assert agent.is_tool_allowed("run_shell_command") is False

    def test_empty_agent_id_raises(self) -> None:
        """Verify empty agent_id is rejected."""
        with pytest.raises(ValueError, match="agent_id cannot be empty"):
            MinimalTestAgent(agent_id="")

    def test_tool_permission_enforcement(self) -> None:
        """Verify assert_tool_allowed raises PermissionError for unlisted tools."""
        agent = MinimalTestAgent(allowed_tools=["read_file"])
        agent.assert_tool_allowed("read_file")
        with pytest.raises(PermissionError, match="does not have permission to execute tool"):
            agent.assert_tool_allowed("run_shell_command")


# =====================================================================
# 2. AgentRegistry Tests
# =====================================================================


class TestAgentRegistry:
    """Test AgentRegistry registration, discovery, and capability lookup."""

    def test_register_and_get(self) -> None:
        """Verify registering and looking up an agent."""
        reg = AgentRegistry()
        agent = MinimalTestAgent(agent_id="agent-1")
        reg.register(agent)
        assert reg.has_agent("agent-1")
        assert reg.get("agent-1") is agent

    def test_duplicate_registration_rejected(self) -> None:
        """Verify duplicate agent registration raises ValueError."""
        reg = AgentRegistry()
        agent1 = MinimalTestAgent(agent_id="agent-dup")
        agent2 = MinimalTestAgent(agent_id="agent-dup")
        reg.register(agent1)
        with pytest.raises(ValueError, match="already registered"):
            reg.register(agent2)

    def test_lookup_unregistered_raises_key_error(self) -> None:
        """Verify retrieving nonexistent agent raises KeyError."""
        reg = AgentRegistry()
        with pytest.raises(KeyError, match="is not registered"):
            reg.get("nonexistent")

    def test_lookup_by_role(self) -> None:
        """Verify searching agents by role."""
        reg = AgentRegistry()
        agent1 = MinimalTestAgent(agent_id="a1")
        agent2 = DiagnosticTestAgent(agent_id="a2")
        reg.register(agent1)
        reg.register(agent2)

        testers = reg.get_by_role("tester")
        assert len(testers) == 1
        assert testers[0].agent_id == "a1"

        diagnostics = reg.get_by_role("diagnostic")
        assert len(diagnostics) == 1
        assert diagnostics[0].agent_id == "a2"

    def test_discovery_and_enable_toggle(self) -> None:
        """Verify agent discovery and enable/disable states."""
        reg = AgentRegistry()
        agent = MinimalTestAgent(agent_id="toggle-agent")
        reg.register(agent)

        assert reg.is_enabled("toggle-agent") is True
        assert len(reg.list_available_agents()) == 1

        reg.disable_agent("toggle-agent")
        assert reg.is_enabled("toggle-agent") is False
        assert len(reg.list_available_agents()) == 0

        reg.enable_agent("toggle-agent")
        assert reg.is_enabled("toggle-agent") is True

    def test_find_by_capability(self) -> None:
        """Verify capability-based agent discovery."""
        reg = AgentRegistry()
        agent = MinimalTestAgent(agent_id="cap-agent")
        reg.register(agent)

        found = reg.find_by_capability("testing")
        assert len(found) == 1
        assert found[0].agent_id == "cap-agent"
        assert len(reg.find_by_capability("nonexistent_cap")) == 0

    def test_status_overview_unimplemented_roles(self) -> None:
        """Verify config flags do not make unimplemented production agents appear operational."""
        reg = AgentRegistry()
        cfg = YokConfig()
        cfg.agents.requirements = True
        cfg.agents.developer = True

        status = reg.get_status_overview(cfg.agents)
        assert status["registered_count"] == 0

        req_status = status["production_roles_status"]["requirements"]
        assert req_status["implemented"] is False
        assert req_status["operational"] is False
        assert req_status["config_flag_enabled"] is True


# =====================================================================
# 3. Agent Task and Result Protocol Tests
# =====================================================================


class TestAgentTaskAndResult:
    """Test AgentTask and AgentResult schema validation."""

    def test_task_schema_validation(self) -> None:
        """Verify AgentTask field defaults and validation."""
        task = AgentTask(
            assigned_role="developer",
            objective="Implement feature X",
            constraints=["Must follow PEP 8"],
        )
        assert task.assigned_role == "developer"
        assert task.objective == "Implement feature X"
        assert task.constraints == ["Must follow PEP 8"]
        assert task.task_id.startswith("task_")

    def test_task_empty_objective_rejected(self) -> None:
        """Verify empty task objective raises ValueError."""
        with pytest.raises(ValueError, match="objective cannot be empty"):
            AgentTask(assigned_role="developer", objective="")

    def test_result_schema_validation(self) -> None:
        """Verify AgentResult structured outputs and success check."""
        res = AgentResult(
            task_id="task_123",
            agent_id="dev-agent",
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"code_path": "main.py"},
            execution_duration=1.23,
            token_usage=TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )
        assert res.is_success is True
        assert res.execution_duration == 1.23
        assert res.token_usage is not None
        assert res.token_usage.total_tokens == 30


# =====================================================================
# 4. Shared Agent Context Tests
# =====================================================================


class TestSharedAgentContext:
    """Test AgentContext memory management, controlled updates, and serialization."""

    def test_context_controlled_updates(self, tmp_path: Path) -> None:
        """Verify safe context updates and requirement accumulation."""
        ctx = AgentContext(workspace=tmp_path, user_request="Build a calculator")
        ctx.add_requirement("Support addition")
        ctx.add_requirement("Support subtraction")
        # Duplicate requirement should be ignored
        ctx.add_requirement("Support addition")
        assert len(ctx.requirements) == 2

        ctx.add_acceptance_criteria("Exit code 0 on 2 + 2 = 4")
        assert len(ctx.acceptance_criteria) == 1

        ctx.set_architecture({"pattern": "modular"})
        assert ctx.architecture["pattern"] == "modular"

    def test_verification_evidence_requires_authorization(self) -> None:
        """Verify adding verification evidence requires caller authorization."""
        ctx = AgentContext()
        evidence = {"check": "ast_parse", "passed": True}

        # Unauthorized addition must fail
        with pytest.raises(PermissionError, match="requires an authorizing role"):
            ctx.add_verification_evidence(evidence, authorized_by="")

        # Authorized addition succeeds
        ctx.add_verification_evidence(evidence, authorized_by="qa_agent")
        assert len(ctx.verification_evidence) == 1
        assert ctx.verification_evidence[0]["authorized_by"] == "qa_agent"

    def test_context_serialization_roundtrip(self, tmp_path: Path) -> None:
        """Verify context serialization to dict/JSON and deserialization roundtrip."""
        ctx = AgentContext(workspace=tmp_path, user_request="Test app")
        ctx.add_requirement("Req 1")
        res = AgentResult(
            task_id="t1",
            agent_id="a1",
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"data": 42},
        )
        ctx.record_task_result(res)

        data = ctx.to_dict()
        assert isinstance(data["workspace"], str)
        assert "t1" in data["task_results"]

        restored = AgentContext.from_dict(data)
        assert restored.user_request == "Test app"
        assert len(restored.requirements) == 1
        assert "t1" in restored.task_results
        assert restored.task_results["t1"].is_success is True

    def test_context_sanitizes_credentials_on_serialize(self) -> None:
        """Verify secrets are redacted when serializing AgentContext."""
        ctx = AgentContext()
        ctx.update_metadata("token", "sk-abcdef1234567890abcdef1234567890")
        serialized = ctx.to_dict()
        assert "sk-abcdef1234567890abcdef1234567890" not in str(serialized)
        assert "[REDACTED_API_KEY]" in str(serialized)


# =====================================================================
# 5. Message Bus Tests
# =====================================================================


class TestMessageBus:
    """Test in-process MessageBus delivery, filtering, and sanitization."""

    def test_direct_message_delivery(self) -> None:
        """Verify direct message delivery to subscriber."""
        bus = MessageBus()
        received: list[AgentMessage] = []

        bus.subscribe("developer", lambda msg: received.append(msg))

        msg = AgentMessage(
            sender="architect",
            recipient="developer",
            run_id="run_1",
            message_type=AgentMessageType.TASK_ASSIGNMENT,
            payload={"spec": "arch.md"},
        )
        bus.publish(msg)

        assert len(received) == 1
        assert received[0].message_id == msg.message_id
        assert received[0].payload["spec"] == "arch.md"

    def test_wildcard_broadcast_subscription(self) -> None:
        """Verify wildcard '*' subscriber receives all messages."""
        bus = MessageBus()
        received: list[AgentMessage] = []

        bus.subscribe("*", lambda msg: received.append(msg))

        msg1 = AgentMessage(
            sender="a",
            recipient="b",
            run_id="r1",
            message_type=AgentMessageType.INFORMATION_SHARING,
        )
        msg2 = AgentMessage(
            sender="b",
            recipient="c",
            run_id="r1",
            message_type=AgentMessageType.COMPLETION_NOTIFICATION,
        )
        bus.publish(msg1)
        bus.publish(msg2)

        assert len(received) == 2

    def test_message_filtering_and_history(self) -> None:
        """Verify querying message history with filters."""
        bus = MessageBus()
        bus.publish(
            AgentMessage(
                sender="agent_a",
                recipient="agent_b",
                run_id="r1",
                message_type=AgentMessageType.TASK_ASSIGNMENT,
            )
        )
        bus.publish(
            AgentMessage(
                sender="agent_b",
                recipient="agent_a",
                run_id="r1",
                message_type=AgentMessageType.TASK_RESULT,
            )
        )

        b_msgs = bus.get_messages(recipient="agent_b")
        assert len(b_msgs) == 1
        assert b_msgs[0].message_type == AgentMessageType.TASK_ASSIGNMENT

        result_msgs = bus.get_messages(message_type=AgentMessageType.TASK_RESULT)
        assert len(result_msgs) == 1
        assert result_msgs[0].sender == "agent_b"

    def test_message_sanitizes_secrets(self) -> None:
        """Verify published message payloads sanitize secrets."""
        bus = MessageBus()
        msg = AgentMessage(
            sender="qa",
            recipient="dev",
            run_id="r1",
            message_type=AgentMessageType.ERROR_REPORTING,
            payload={"error": "Failed with AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q key"},
        )
        bus.publish(msg)
        saved = bus.get_messages()[0]
        assert "AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q" not in saved.payload["error"]
        assert "[REDACTED_API_KEY]" in saved.payload["error"]


# =====================================================================
# 6. Agent Lifecycle Tests
# =====================================================================


class TestAgentLifecycle:
    """Test AgentLifecycleState transitions and validation."""

    def test_valid_transitions(self) -> None:
        """Verify legal lifecycle transitions."""
        agent = MinimalTestAgent()
        assert agent.state == AgentLifecycleState.IDLE

        agent.transition_to(AgentLifecycleState.READY)
        assert agent.state == AgentLifecycleState.READY

        agent.transition_to(AgentLifecycleState.RUNNING)
        assert agent.state == AgentLifecycleState.RUNNING

        agent.transition_to(AgentLifecycleState.COMPLETED)
        assert agent.state == AgentLifecycleState.COMPLETED

        # Reset to READY for subsequent assignment
        agent.transition_to(AgentLifecycleState.READY)
        assert agent.state == AgentLifecycleState.READY

    def test_invalid_transition_raises(self) -> None:
        """Verify illegal lifecycle transition raises InvalidStateTransitionError."""
        agent = MinimalTestAgent()
        assert agent.state == AgentLifecycleState.IDLE

        # IDLE directly to COMPLETED is prohibited
        with pytest.raises(
            InvalidStateTransitionError,
            match="cannot transition from IDLE to COMPLETED",
        ):
            agent.transition_to(AgentLifecycleState.COMPLETED)


# =====================================================================
# 7. Diagnostic Test Agent Execution Tests
# =====================================================================


class TestDiagnosticTestAgentExecution:
    """Test DiagnosticTestAgent integration with mock ModelRouter and MessageBus."""

    def test_diagnostic_agent_execution_success(self) -> None:
        """Verify DiagnosticTestAgent executes task, routes chat, and posts messages."""
        mock_router = MagicMock(spec=ModelRouter)
        mock_resp = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content='{"status": "ok", "summary": "Diagnostic agent ready"}',
            ),
            provider="ollama",
            model="qwen2.5:3b",
            latency_seconds=0.12,
            finish_reason="stop",
            token_usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        )
        mock_router.chat.return_value = mock_resp
        mock_local = MagicMock()
        mock_local.is_cloud = False
        mock_local.provider_id = "ollama"
        mock_router.route.return_value = (mock_local, "qwen2.5:3b")

        bus = MessageBus()
        agent = DiagnosticTestAgent(router=mock_router, message_bus=bus)
        task = AgentTask(
            assigned_role=AgentRole.DIAGNOSTIC.value,
            objective="Run framework check",
        )
        context = AgentContext()

        # Orchestrator dispatches TASK_ASSIGNMENT
        bus.publish(
            AgentMessage(
                sender="orchestrator",
                recipient=agent.agent_id,
                run_id=context.run_id,
                correlation_id=task.task_id,
                message_type=AgentMessageType.TASK_ASSIGNMENT,
                payload={"task_id": task.task_id, "objective": task.objective},
            )
        )

        agent.transition_to(AgentLifecycleState.READY)
        result = agent.execute(task, context)

        assert result.is_success is True
        assert result.provider == "ollama"
        assert result.model == "qwen2.5:3b"
        assert result.structured_output["summary"] == "Diagnostic agent ready"
        assert agent.state == AgentLifecycleState.COMPLETED

        # Verify messages on bus
        msgs = bus.get_messages(run_id=context.run_id)
        assert len(msgs) == 3
        assert msgs[0].sender == "orchestrator"
        assert msgs[0].recipient == agent.agent_id
        assert msgs[0].message_type == AgentMessageType.TASK_ASSIGNMENT
        assert msgs[1].sender == agent.agent_id
        assert msgs[1].recipient == "orchestrator"
        assert msgs[1].message_type == AgentMessageType.TASK_RESULT
        assert msgs[2].sender == agent.agent_id
        assert msgs[2].recipient == "orchestrator"
        assert msgs[2].message_type == AgentMessageType.COMPLETION_NOTIFICATION

    def test_diagnostic_agent_handles_router_error(self) -> None:
        """Verify DiagnosticTestAgent transitions to FAILED and posts error when router fails."""
        mock_router = MagicMock(spec=ModelRouter)
        mock_local = MagicMock()
        mock_local.is_cloud = False
        mock_local.provider_id = "ollama"
        mock_router.route.return_value = (mock_local, "qwen2.5:3b")
        mock_router.chat.side_effect = RuntimeError("Inference connection failed")

        bus = MessageBus()
        agent = DiagnosticTestAgent(router=mock_router, message_bus=bus)
        task = AgentTask(
            assigned_role=AgentRole.DIAGNOSTIC.value,
            objective="Run failing check",
        )
        context = AgentContext()

        agent.transition_to(AgentLifecycleState.READY)
        result = agent.execute(task, context)

        assert result.is_success is False
        assert result.status == TaskExecutionStatus.FAILED
        assert "Inference connection failed" in (result.error or "")
        assert agent.state == AgentLifecycleState.FAILED

        # Verify error message on bus
        error_msgs = bus.get_messages(message_type=AgentMessageType.ERROR_REPORTING)
        assert len(error_msgs) == 1
        assert "Inference connection failed" in error_msgs[0].payload["error"]


# =====================================================================
# 8. Multi-Agent CLI Commands Tests
# =====================================================================


class TestMultiAgentCliCommands:
    """Test CLI commands: yok agents list, status, inspect, and test."""

    def test_agents_list_command(self) -> None:
        """Verify 'yok agents list' outputs registered agents and reconciled roles."""
        runner = CliRunner()
        result = runner.invoke(cli, ["agents", "list"])
        assert result.exit_code == 0
        assert "YOK AI 2.0 Registered Specialized Agents" in result.output
        assert "diagnostic-tester" in result.output
        assert "Operational Multi-Model & Configured Production Roles" in result.output
        assert "requirements" in result.output
        assert "NOT IMPLEMENTED (configured only)" in result.output

    def test_agents_status_command(self) -> None:
        """Verify 'yok agents status' shows reconciled framework and role readiness."""
        runner = CliRunner()
        result = runner.invoke(cli, ["agents", "status"])
        assert result.exit_code == 0
        assert "Agentic Software Factory Framework & Multi-Model Status" in result.output
        assert "Implemented Agents Registered: 1" in result.output
        assert "NOT IMPLEMENTED (configured only)" in result.output
        assert "cloud authorized" not in result.output.lower()

    def test_agents_inspect_command(self) -> None:
        """Verify 'yok agents inspect diagnostic-tester' displays details."""
        runner = CliRunner()
        result = runner.invoke(cli, ["agents", "inspect", "diagnostic-tester"])
        assert result.exit_code == 0
        assert "Agent Inspection: Diagnostic Test Agent (Non-Production)" in result.output
        assert "Agent ID:       diagnostic-tester" in result.output
        assert "Allowed Tools:  read_file" in result.output

    def test_agents_inspect_unknown_fails(self) -> None:
        """Verify 'yok agents inspect nonexistent' exits with code 1."""
        runner = CliRunner()
        result = runner.invoke(cli, ["agents", "inspect", "nonexistent"])
        assert result.exit_code == 1
        assert "Agent 'nonexistent' not found" in result.output
