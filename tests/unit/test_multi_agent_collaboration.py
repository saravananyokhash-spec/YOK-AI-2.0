"""Integration tests for genuine multi-agent collaboration (Phase 3.3 Milestone 5).

Verifies diamond graph workflow handoffs across 4 distinct agents:
- Producer (A) -> Validator (B) and Processor (C) -> Aggregator (D)
- Deterministic data propagation and output variance
- Direct dependency isolation (D receives B & C, not A)
- Upstream data immutability
- Transitive blocking on upstream failure
- Cumulative cloud/token accounting across all participating agents
- Clear distinction between workflow completion and software verification
"""

from yok_ai.llm.client import ModelProvider
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ModelInfo,
    Role,
    TokenUsage,
)
from yok_ai.multi_agent.base import BaseAgent
from yok_ai.multi_agent.bus import MessageBus
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.orchestrator import CentralOrchestrator
from yok_ai.multi_agent.protocol import (
    AgentResult,
    AgentRole,
    AgentTask,
    TaskExecutionStatus,
)
from yok_ai.multi_agent.registry import AgentRegistry
from yok_ai.multi_agent.workflow import (
    WorkflowDefinition,
    WorkflowState,
    WorkflowTask,
)


class FakeMockProvider(ModelProvider):
    """Mock LLM provider tracking invocations and returning predictable responses with tokens."""

    def __init__(self, name: str = "ollama") -> None:
        self._name = name
        self.call_count = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    @property
    def provider_id(self) -> str:
        return self._name

    @property
    def is_cloud(self) -> bool:
        return self._name != "ollama"

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                name="qwen2.5:3b",
                model="qwen2.5:3b",
                provider=self._name,
                is_cloud=self.is_cloud,
            )
        ]

    def is_model_available(self, model_name: str) -> bool:
        return True

    def is_available(self, model_name: str | None = None) -> bool:
        return True

    def close(self) -> None:
        pass

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.call_count += 1
        prompt_tokens = 25
        completion_tokens = 50
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        return ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content='{"status": "ok"}'),
            model="qwen2.5:3b",
            provider=self._name,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


class ProducerAgent(BaseAgent):
    """Produces the initial data specification."""

    def __init__(self, raw_numbers: list[int] | None = None) -> None:
        super().__init__(
            agent_id="producer_agent",
            name="Producer Agent",
            role=AgentRole.REQUIREMENTS,
            model_name="qwen2.5:3b",
            provider_id="ollama",
        )
        self.raw_numbers = raw_numbers if raw_numbers is not None else [10, 20, 30]

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        context.add_requirement("Data specification v1")
        # Trigger an LLM route to consume tokens
        if self.router:
            self.router.route(model=self.model_name, provider=self.provider_id)
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"version": "1.0", "numbers": list(self.raw_numbers)},
            artifacts=["spec.json"],
            token_usage=TokenUsage(prompt_tokens=25, completion_tokens=50, total_tokens=75),
        )


class ValidatorAgent(BaseAgent):
    """Validates the numbers produced by the producer."""

    def __init__(self, fail_if_negative: bool = True) -> None:
        super().__init__(
            agent_id="validator_agent",
            name="Validator Agent",
            role=AgentRole.QA,
            model_name="qwen2.5:3b",
            provider_id="ollama",
        )
        self.fail_if_negative = fail_if_negative

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        h_a = context.get_dependency_handoff("task_a")
        nums = h_a.structured_output["numbers"]

        has_negatives = any(x < 0 for x in nums)
        if self.fail_if_negative and has_negatives:
            return AgentResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                status=TaskExecutionStatus.FAILED,
                error="Negative numbers detected in specification",
            )

        context.add_acceptance_criteria("All numbers must be non-negative integers")
        if self.router:
            self.router.route(model=self.model_name, provider=self.provider_id)
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"is_valid": True, "count": len(nums)},
            token_usage=TokenUsage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
        )


class ProcessorAgent(BaseAgent):
    """Processes and transforms the numbers produced by the producer."""

    def __init__(self, multiplier: int = 2) -> None:
        super().__init__(
            agent_id="processor_agent",
            name="Processor Agent",
            role=AgentRole.DEVELOPER,
            model_name="qwen2.5:3b",
            provider_id="ollama",
        )
        self.multiplier = multiplier

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        h_a = context.get_dependency_handoff("task_a")
        nums = h_a.structured_output["numbers"]

        # Attempting to mutate upstream handoff dictionary must not alter context.task_results
        h_a.structured_output["numbers"].append(9999)

        transformed = [x * self.multiplier for x in nums if x != 9999]
        context.set_architecture({"multiplier": self.multiplier, "pipeline": "transform"})
        if self.router:
            self.router.route(model=self.model_name, provider=self.provider_id)
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"transformed": transformed, "sum": sum(transformed)},
            token_usage=TokenUsage(prompt_tokens=40, completion_tokens=60, total_tokens=100),
        )


class AggregatorAgent(BaseAgent):
    """Aggregates results from Validator (B) and Processor (C)."""

    def __init__(self) -> None:
        super().__init__(
            agent_id="aggregator_agent",
            name="Aggregator Agent",
            role=AgentRole.ARCHITECT,
            model_name="qwen2.5:3b",
            provider_id="ollama",
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        # Verify direct dependency exclusion: task_a was not declared, so it MUST NOT be present
        assert "task_a" not in context.dependency_handoffs
        assert "task_b" in context.dependency_handoffs
        assert "task_c" in context.dependency_handoffs

        h_b = context.get_dependency_handoff("task_b")
        h_c = context.get_dependency_handoff("task_c")

        if not h_b.structured_output["is_valid"]:
            return AgentResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                status=TaskExecutionStatus.FAILED,
                error="Validator indicated data was invalid",
            )

        total_sum = h_c.structured_output["sum"]
        context.update_metadata("grand_total", total_sum)
        if self.router:
            self.router.route(model=self.model_name, provider=self.provider_id)
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"grand_total": total_sum, "approved": True},
            token_usage=TokenUsage(prompt_tokens=50, completion_tokens=50, total_tokens=100),
        )


def _setup_diamond_orchestrator(
    producer_nums: list[int] | None = None,
) -> tuple[CentralOrchestrator, WorkflowDefinition, AgentContext]:
    provider = FakeMockProvider()
    prov_registry = ProviderRegistry()
    prov_registry.register(provider)
    router = ModelRouter(prov_registry)
    bus = MessageBus()

    registry = AgentRegistry()
    producer = ProducerAgent(raw_numbers=producer_nums)
    validator = ValidatorAgent()
    processor = ProcessorAgent()
    aggregator = AggregatorAgent()

    registry.register(producer)
    registry.register(validator)
    registry.register(processor)
    registry.register(aggregator)

    orchestrator = CentralOrchestrator(registry, router, bus)

    tasks = [
        WorkflowTask(
            task_id="task_a",
            objective="Produce spec",
            assigned_agent_id="producer_agent",
            dependencies=[],
        ),
        WorkflowTask(
            task_id="task_b",
            objective="Validate spec",
            assigned_agent_id="validator_agent",
            dependencies=["task_a"],
        ),
        WorkflowTask(
            task_id="task_c",
            objective="Process data",
            assigned_agent_id="processor_agent",
            dependencies=["task_a"],
        ),
        WorkflowTask(
            task_id="task_d",
            objective="Aggregate results",
            assigned_agent_id="aggregator_agent",
            dependencies=["task_b", "task_c"],
        ),
    ]

    workflow = WorkflowDefinition(
        workflow_id="wf_diamond",
        run_id="run_diamond_1",
        tasks=tasks,
    )
    context = AgentContext(run_id="run_diamond_1")
    return orchestrator, workflow, context


def test_diamond_collaboration_deterministic_data_propagation() -> None:
    """Diamond graph propagates data deterministically through A -> (B, C) -> D."""
    # Run 1: Input numbers [10, 20, 30] -> transformed [20, 40, 60] -> sum = 120
    orchestrator, workflow, context = _setup_diamond_orchestrator([10, 20, 30])
    exec_result = orchestrator.execute(workflow, context)

    assert exec_result.state == WorkflowState.COMPLETED
    assert len(exec_result.execution_order) == 4
    assert exec_result.execution_order == ("task_a", "task_b", "task_c", "task_d")

    task_d_res = context.task_results["task_d"]
    assert task_d_res.structured_output["grand_total"] == 120
    assert task_d_res.structured_output["approved"] is True
    assert context.shared_metadata["grand_total"] == 120

    # Verify upstream immutability: Producer's numbers in context.task_results["task_a"]
    # were not mutated by processor's attempt to append 9999
    task_a_res = context.task_results["task_a"]
    assert task_a_res.structured_output["numbers"] == [10, 20, 30]


def test_diamond_collaboration_output_variance_on_input_change() -> None:
    """Changing initial producer input changes downstream aggregator output deterministically."""
    # Run 2: Input numbers [1, 2, 3, 4] -> transformed [2, 4, 6, 8] -> sum = 20
    orchestrator, workflow, context = _setup_diamond_orchestrator([1, 2, 3, 4])
    exec_result = orchestrator.execute(workflow, context)

    assert exec_result.state == WorkflowState.COMPLETED
    task_d_res = context.task_results["task_d"]
    assert task_d_res.structured_output["grand_total"] == 20
    assert context.shared_metadata["grand_total"] == 20


def test_diamond_collaboration_failure_blocks_downstream_and_rolls_back() -> None:
    """If Validator (B) fails on negative input, Aggregator (D) is BLOCKED."""
    orchestrator, workflow, context = _setup_diamond_orchestrator([10, -5, 20])
    exec_result = orchestrator.execute(workflow, context)

    assert exec_result.state == WorkflowState.FAILED
    by_id = {t.task_id: t for t in exec_result.tasks}

    assert by_id["task_a"].status == TaskExecutionStatus.SUCCESS
    assert by_id["task_b"].status == TaskExecutionStatus.FAILED
    assert by_id["task_c"].status == TaskExecutionStatus.SUCCESS
    assert by_id["task_d"].status == TaskExecutionStatus.BLOCKED
    assert "task_b" in by_id["task_d"].blocked_by

    # Task A and C results are committed; task B failed and its provisional changes rolled back
    assert "task_a" in context.task_results
    assert "task_c" in context.task_results
    assert "task_d" not in context.task_results
    assert "grand_total" not in context.shared_metadata


def test_diamond_collaboration_does_not_assert_project_verified() -> None:
    """Successful multi-agent workflow completion does NOT assert project VERIFIED."""
    orchestrator, workflow, context = _setup_diamond_orchestrator([5, 15])
    exec_result = orchestrator.execute(workflow, context)

    assert exec_result.state == WorkflowState.COMPLETED
    # Verification evidence must only be present if explicitly authorized
    assert context.verification_evidence == []


def test_diamond_collaboration_token_accounting() -> None:
    """Token usage accumulates across all collaborating agents in the workflow run."""
    orchestrator, workflow, context = _setup_diamond_orchestrator([10, 20, 30])
    exec_result = orchestrator.execute(workflow, context)

    assert exec_result.state == WorkflowState.COMPLETED

    # Calculate cumulative tokens across all completed tasks
    total_prompt = 0
    total_completion = 0
    total_tokens = 0
    for outcome in exec_result.tasks:
        assert outcome.result is not None
        assert outcome.result.token_usage is not None
        total_prompt += outcome.result.token_usage.prompt_tokens
        total_completion += outcome.result.token_usage.completion_tokens
        total_tokens += outcome.result.token_usage.total_tokens

    # Expected: 25+30+40+50 = 145 prompt, 50+40+60+50 = 200 completion, 345 total
    assert total_prompt == 145
    assert total_completion == 200
    assert total_tokens == 345

