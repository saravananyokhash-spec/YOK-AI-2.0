"""Regression tests for planner token budget reliability and thinking propagation."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest

from yok_ai.agent.multi_model import RoleClient
from yok_ai.agent.planner import (
    MIN_PLANNER_RETRY_TOKENS,
    PLANNER_MAX_OUTPUT_TOKENS,
    PLANNER_SYSTEM_PROMPT,
    TaskPlanner,
)
from yok_ai.config import YokConfig, resolve_role_model
from yok_ai.execution_control import active_execution
from yok_ai.llm.client import LLMClient
from yok_ai.llm.exceptions import TokenExhaustionError
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Role,
    TokenUsage,
)
from yok_ai.multi_agent.budget import ExecutionBudget
from yok_ai.multi_agent.workflow import WorkflowLimits, WorkflowTask

VALID_PLAN_JSON = json.dumps(
    {
        "objective": "Create calculator.py and test_calculator.py",
        "required_files": ["calculator.py", "test_calculator.py"],
        "required_directories": [],
        "steps": ["Implement calculator.py", "Write pytest tests", "Run pytest"],
        "verification_criteria": ["pytest passes with exit code 0"],
    }
)


class _StubClient(LLMClient):
    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[ChatRequest] = []

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        return self._responses.pop(0)

    def list_models(self):
        return []

    def is_model_available(self, model_name: str) -> bool:
        return True

    def close(self) -> None:
        pass


def test_planner_disables_thinking_by_default_and_sets_bounded_max_tokens() -> None:
    client = _StubClient(
        [
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=VALID_PLAN_JSON),
                model="qwen3:4b",
                done_reason="stop",
                token_usage=TokenUsage(
                    prompt_tokens=400, completion_tokens=95, total_tokens=495
                ),
            )
        ]
    )
    events: list[dict] = []
    planner = TaskPlanner(client=client, model="qwen3:4b", observer=events.append)
    plan = planner.generate_plan("Create calculator.py and test_calculator.py.")

    assert plan.objective.startswith("Create calculator.py")
    assert client.requests[0].think is False
    assert client.requests[0].max_tokens == PLANNER_MAX_OUTPUT_TOKENS
    payload = client.requests[0].to_ollama_payload()
    assert payload["think"] is False
    assert payload["options"]["num_predict"] == PLANNER_MAX_OUTPUT_TOKENS
    assert len(events) == 1
    assert events[0]["model"] == "qwen3:4b"
    assert events[0]["thinking_enabled"] is False
    assert events[0]["actual_completion_tokens"] == 95
    assert events[0]["finish_reason"] == "stop"
    assert events[0]["attempt"] == 1


@pytest.mark.parametrize(
    ("client_think", "request_think", "expected"),
    [
        (None, False, False),
        (False, None, False),
        (True, False, True),
        (False, True, False),
    ],
)
def test_role_client_thinking_propagation_and_override(
    client_think: bool | None,
    request_think: bool | None,
    expected: bool,
) -> None:
    config = YokConfig()
    router = Mock()
    router.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content=VALID_PLAN_JSON),
        provider="ollama",
        model="qwen3:4b",
        done_reason="stop",
    )
    assignments = {"architect": resolve_role_model("architect", config)}
    role_client = RoleClient(router, assignments, think=client_think)
    req = ChatRequest(
        model="qwen3:4b",
        messages=[
            ChatMessage(role=Role.SYSTEM, content=PLANNER_SYSTEM_PROMPT),
            ChatMessage(role=Role.USER, content="Create calculator.py"),
        ],
        think=request_think,
        max_tokens=PLANNER_MAX_OUTPUT_TOKENS,
    )
    role_client.chat(req)
    sent_req = router.chat.call_args.args[0]
    assert sent_req.think is expected
    assert sent_req.to_ollama_payload()["think"] is expected


def test_execution_budget_separates_reasoning_and_completion_tokens(tmp_path: Path) -> None:
    config = YokConfig()
    router = ModelRouter(ProviderRegistry(), config)
    limits = WorkflowLimits(
        max_tasks=1,
        max_attempts=1,
        max_steps=10,
        timeout_seconds=60.0,
        max_output_tokens=5000,
        max_request_output_tokens=1024,
    )
    budget = ExecutionBudget(limits, router)
    budget.bind_run(uuid.uuid4().hex, limits, 1)
    task = WorkflowTask(objective="Plan", assigned_role="architect")
    owner = Mock(supports_controlled_replay=False, is_tool_allowed=lambda _: True)
    budget.begin_attempt(task, owner, tmp_path, budget.clock())
    budget.record_dispatch_attempt(task.task_id)

    req = ChatRequest(
        model="qwen3:4b",
        messages=[ChatMessage(role=Role.USER, content="Plan")],
        max_tokens=1024,
        options={"num_predict": 2048},
    )
    reserved_req, event = budget.reserve_provider(router, req)
    assert reserved_req.max_tokens == 1024
    assert reserved_req.options["num_predict"] == 1024

    usage = TokenUsage(
        prompt_tokens=200,
        completion_tokens=120,
        reasoning_tokens=300,
        total_tokens=320,
    )
    budget.finish_provider(event, usage)
    tel = budget.get_telemetry()
    assert tel.reported_completion_tokens == 120
    assert tel.reported_reasoning_tokens == 300
    assert tel.reported_total_tokens == 320
    assert tel.remaining_output_tokens == 5000 - 120


def test_planner_bounded_correction_and_sanitized_telemetry() -> None:
    client = _StubClient(
        [
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="not json",
                    thinking="SECRET_PRIVATE_REASONING",
                ),
                model="qwen3:4b",
                done_reason="length",
                token_usage=TokenUsage(
                    prompt_tokens=400,
                    completion_tokens=1024,
                    reasoning_tokens=900,
                    total_tokens=1424,
                ),
            ),
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=VALID_PLAN_JSON),
                model="qwen3:4b",
                done_reason="stop",
                token_usage=TokenUsage(
                    prompt_tokens=480,
                    completion_tokens=110,
                    reasoning_tokens=0,
                    total_tokens=590,
                ),
            ),
        ]
    )
    events: list[dict] = []
    planner = TaskPlanner(
        client=client,
        model="qwen3:4b",
        max_retries=3,
        backoff_base_delay=0.0,
        observer=events.append,
    )
    plan = planner.generate_plan("Create calculator.py and test_calculator.py.")

    assert plan.required_files == ["calculator.py", "test_calculator.py"]
    assert planner.attempts == 2
    assert len(planner.telemetry_history) == 2
    assert events[0]["attempt"] == 1
    assert events[0]["finish_reason"] == "length"
    assert events[0]["reasoning_tokens"] == 900
    assert events[1]["attempt"] == 2
    assert events[1]["finish_reason"] == "stop"
    assert "SECRET_PRIVATE_REASONING" not in json.dumps(events)


def test_planner_does_not_retry_budget_exhaustion(tmp_path: Path) -> None:
    config = YokConfig()
    router = ModelRouter(ProviderRegistry(), config)
    limits = WorkflowLimits(
        max_tasks=1,
        max_attempts=1,
        max_steps=10,
        timeout_seconds=60.0,
        max_output_tokens=MIN_PLANNER_RETRY_TOKENS - 10,
        max_request_output_tokens=1024,
    )
    budget = ExecutionBudget(limits, router)
    budget.bind_run(uuid.uuid4().hex, limits, 1)
    task = WorkflowTask(objective="Plan", assigned_role="architect")
    owner = Mock(supports_controlled_replay=False, is_tool_allowed=lambda _: True)
    budget.begin_attempt(task, owner, tmp_path, budget.clock())
    budget.record_dispatch_attempt(task.task_id)

    client = _StubClient(
        [
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="invalid"),
                model="qwen3:4b",
                done_reason="stop",
                token_usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            )
        ]
    )
    token = active_execution.set(budget)
    try:
        planner = TaskPlanner(
            client=client, model="qwen3:4b", max_retries=3, backoff_base_delay=0.0
        )
        with pytest.raises(TokenExhaustionError):
            planner.generate_plan("Create calculator.py")
        # Attempt 1 ran, attempt 2 aborted before invoking provider due to low remaining budget
        assert len(client.requests) == 1
    finally:
        active_execution.reset(token)
