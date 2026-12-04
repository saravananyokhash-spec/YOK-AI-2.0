"""Multi-agent diagnostic workflows and isolated diagnostic agents (Phase 3.6).

Implements two genuine collaborative scenarios using CentralOrchestrator,
AgentRegistry, ModelRouter, ContextTransaction, DependencyHandoff, ExecutionBudget,
ToolRegistry, and AtomicCheckpointStore:
1. Structured collaboration diamond workflow (Producer -> Processor & Validator -> Aggregator).
2. Real calculator application generation (Planner -> Coder -> Tester + Independent Checks).

Diagnostic agents use non-production roles ('diagnostic_*') and never register
as production specialist agents.
"""

import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import QuotaExceededError, sanitize_secret
from yok_ai.llm.registry import ModelRouter
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent.base import BaseAgent
from yok_ai.multi_agent.bus import AgentMessage, AgentMessageType, MessageBus
from yok_ai.multi_agent.checkpoint_store import AtomicCheckpointStore
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.diagnostic_safety import (
    DiagnosticSafetyError,
    IndependentAcceptanceResult,
    SourceExtractionError,
    UnsafeGeneratedCodeError,
    _sanitized_subprocess_env,
    extract_python_source,
    validate_calculator_source,
    validate_calculator_tests,
    verify_calculator_independently,
)
from yok_ai.multi_agent.lifecycle import AgentLifecycleState
from yok_ai.multi_agent.orchestrator import CentralOrchestrator, WorkflowExecutionResult
from yok_ai.multi_agent.protocol import AgentResult, AgentTask, TaskExecutionStatus
from yok_ai.multi_agent.registry import AgentRegistry
from yok_ai.multi_agent.workflow import (
    WorkflowDefinition,
    WorkflowLimits,
    WorkflowState,
    WorkflowTask,
)
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import ReadFileTool, WriteFileTool
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.sandbox import validate_workspace_path
from yok_ai.tools.shell import RunShellCommandTool

DiagnosticMode = Literal["local", "hybrid"]
DiagnosticScenario = Literal["collaboration", "calculator"]

LOCAL_PROVIDER = "ollama"
LOCAL_MODEL = "qwen2.5:3b"
HYBRID_CLOUD_PROVIDER = "openai"
HYBRID_CLOUD_MODEL = "gpt-6-luna"
DIAGNOSTIC_MAX_CLOUD_REQUESTS = 2
MAX_SOURCE_CORRECTIONS = 2


class CollaborationInput(BaseModel):
    """Configurable synthetic input for the structured diamond collaboration scenario."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    product: str = "Notebook"
    quantity: int = Field(default=4, ge=1, le=10000)
    unit_price: float = Field(default=25.0, gt=0.0, allow_inf_nan=False)
    discount_percent: float = Field(default=10.0, ge=0.0, le=100.0, allow_inf_nan=False)


class PytestRunSummary(BaseModel):
    """Observed pytest execution metrics (never fabricated)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    command: str
    exit_code: int
    discovered_tests: int | None = None
    passed_count: int | None = None
    failed_count: int | None = None
    output_excerpt: str = ""
    stage: str | None = None
    detected_format: str | None = None
    finish_reason: str | None = None
    correction_attempts: int = 0


class DiagnosticWorkflowReport(BaseModel):
    """Complete structured outcome of a Phase 3.6 diagnostic orchestration run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: DiagnosticScenario
    mode: DiagnosticMode
    workspace: str
    agent_assignments: dict[str, dict[str, Any]]
    workflow_result: WorkflowExecutionResult
    diagnostic_passed: bool
    collaboration_verified: bool | None = None
    collaboration_details: dict[str, Any] = Field(default_factory=dict)
    generated_files: tuple[str, ...] = ()
    pytest_summary: PytestRunSummary | None = None
    independent_acceptance: IndependentAcceptanceResult | None = None
    validated_execution_order: tuple[str, ...] = ()
    configured_cloud_limit: int = 0
    effective_cloud_limit: int = 0
    error: str | None = None


def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return cleaned


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = _strip_code_fence(raw_text)
    if not cleaned:
        raise ValueError("Model returned empty response")
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Model output must be a JSON object")
    return data


def _extract_pytest_counts(output: str) -> tuple[int | None, int | None]:
    passed_match = re.search(r"(\d+)\s+passed", output)
    failed_match = re.search(r"(\d+)\s+failed", output)
    error_match = re.search(r"(\d+)\s+error", output)
    passed = int(passed_match.group(1)) if passed_match else None
    failed = int(failed_match.group(1)) if failed_match else 0
    if error_match:
        failed += int(error_match.group(1))
    if passed is None and failed == 0 and not failed_match and not error_match:
        return None, None
    return passed, failed


def _build_diagnostic_tool_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ReadFileTool())
    reg.register(WriteFileTool())
    reg.register(RunShellCommandTool())
    return reg


def _publish_msg(
    agent: BaseAgent,
    context: AgentContext,
    task: AgentTask,
    msg_type: AgentMessageType,
    payload: dict[str, Any],
) -> None:
    if agent.message_bus is not None:
        agent.message_bus.publish(
            AgentMessage(
                sender=agent.agent_id,
                recipient="orchestrator",
                run_id=context.run_id,
                correlation_id=task.task_id,
                message_type=msg_type,
                payload=payload,
            )
        )


class _DiagnosticLLMBaseAgent(BaseAgent):
    """Base helper for Phase 3.6 diagnostic agents using shared ModelRouter."""

    def _invoke_chat(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> ChatResponse:
        if self.router is None:
            raise RuntimeError(f"Agent '{self.agent_id}' has no injected ModelRouter")
        req = ChatRequest(
            messages=[
                ChatMessage(role=Role.SYSTEM, content=self.system_prompt),
                ChatMessage(role=Role.USER, content=prompt),
            ],
            model=self.model_name,
            provider=self.provider_id,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_seconds=self.timeout_seconds,
        )
        # Never allow silent cloud fallback in diagnostic mode.
        return self.router.chat(req, allow_fallback=False)

    def _invoke_model(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> tuple[str, TokenUsage | None]:
        resp = self._invoke_chat(prompt, max_tokens=max_tokens, temperature=temperature)
        return resp.message.content, resp.token_usage

    def _generate_validated_source(
        self,
        *,
        initial_prompt: str,
        requirement_summary: str,
        validator_fn: Any,
        max_tokens: int = 1536,
        max_corrections: int = MAX_SOURCE_CORRECTIONS,
    ) -> tuple[str | None, Any, dict[str, Any], TokenUsage | None]:
        """Generate, extract, syntax-check, and AST-validate source with bounded corrections.

        Provider transport errors, budget exhaustion, and AST safety violations are NEVER
        retried as source-format corrections.
        """
        prompt = initial_prompt
        last_diag: dict[str, Any] = {
            "stage": "provider_response",
            "detected_format": "unknown",
            "finish_reason": None,
            "correction_attempts": 0,
            "syntax_error_line": None,
            "syntax_error_column": None,
            "rejection_reason": None,
        }
        last_usage: TokenUsage | None = None

        for idx in range(max_corrections + 1):
            resp = self._invoke_chat(prompt, max_tokens=max_tokens, temperature=0.0)
            last_usage = resp.token_usage
            last_diag["finish_reason"] = resp.finish_reason
            last_diag["correction_attempts"] = idx

            try:
                extracted = extract_python_source(
                    resp.message.content, finish_reason=resp.finish_reason
                )
                last_diag["detected_format"] = extracted.detected_format
                last_diag["stage"] = "source_extraction"
                val_result = validator_fn(extracted.source)
                last_diag["stage"] = "ast_safety"
                last_diag["rejection_reason"] = None
                return extracted.source, val_result, last_diag, last_usage
            except SourceExtractionError as exc:
                last_diag["stage"] = "source_extraction"
                last_diag["detected_format"] = exc.detected_format or "unknown"
                last_diag["syntax_error_line"] = None
                last_diag["syntax_error_column"] = None
                last_diag["rejection_reason"] = sanitize_secret(str(exc))
            except DiagnosticSafetyError as exc:
                last_diag["stage"] = exc.stage
                last_diag["syntax_error_line"] = exc.lineno
                last_diag["syntax_error_column"] = exc.offset
                last_diag["rejection_reason"] = sanitize_secret(str(exc))
                # Never retry unsafe generated operations (typed AST security violation).
                if isinstance(exc, UnsafeGeneratedCodeError):
                    return None, None, last_diag, last_usage

            if idx < max_corrections:
                candidate_excerpt = sanitize_secret((resp.message.content or "").strip())[:500]
                prompt = (
                    f"{requirement_summary}\n\n"
                    f"Previous output failed at stage '{last_diag['stage']}': "
                    f"{last_diag['rejection_reason']}\n"
                    f"Invalid excerpt:\n{candidate_excerpt}\n\n"
                    "Fix the output and respond ONLY with valid raw Python source code. "
                    "Do NOT include explanations, prose, or multiple Markdown code blocks."
                )

        return None, None, last_diag, last_usage


class DiagnosticProducerAgent(_DiagnosticLLMBaseAgent):
    """Diagnostic Producer (A): normalizes synthetic input into structured JSON."""

    def __init__(self, provider_id: str, model_name: str) -> None:
        super().__init__(
            agent_id="diag-producer",
            name="Diagnostic Producer (Non-Production)",
            role="diagnostic_producer",
            description="Normalizes synthetic order input into structured JSON.",
            capabilities=["diagnostic", "normalization"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are a diagnostic data normalizer. Respond ONLY with a valid JSON object "
                "containing keys: product (str), quantity (int), unit_price (float), "
                "discount_percent (float)."
            ),
            allowed_tools=[],
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)
        raw_input = task.input_data
        prompt = (
            "Normalize this synthetic order into strict JSON with keys "
            "product, quantity, unit_price, discount_percent:\n"
            f"{json.dumps(raw_input)}"
        )
        content, usage = self._invoke_model(prompt, max_tokens=512)
        parsed = _parse_json_object(content)
        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=parsed,
            provider=self.provider_id,
            model=self.model_name,
            token_usage=usage,
        )
        _publish_msg(
            self,
            context,
            task,
            AgentMessageType.COMPLETION_NOTIFICATION,
            {"attempt": task.attempt_number, "keys": sorted(parsed.keys())},
        )
        return result


class DiagnosticProcessorAgent(_DiagnosticLLMBaseAgent):
    """Diagnostic Processor (B): computes subtotal, discount_amount, and final_amount."""

    def __init__(self, provider_id: str, model_name: str) -> None:
        super().__init__(
            agent_id="diag-processor",
            name="Diagnostic Processor (Non-Production)",
            role="diagnostic_processor",
            description="Computes order totals from Producer dependency handoff.",
            capabilities=["diagnostic", "arithmetic"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are a diagnostic arithmetic processor. Respond ONLY with a valid JSON object "
                "containing numeric keys: subtotal, discount_amount, final_amount."
            ),
            allowed_tools=[],
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)
        handoff = context.get_dependency_handoff("producer")
        prompt = (
            "Using this normalized order JSON, compute subtotal = quantity * unit_price, "
            "discount_amount = subtotal * (discount_percent / 100), and "
            "final_amount = subtotal - discount_amount. Respond ONLY with JSON containing "
            "subtotal, discount_amount, final_amount:\n"
            f"{json.dumps(handoff.structured_output)}"
        )
        content, usage = self._invoke_model(prompt, max_tokens=512)
        parsed = _parse_json_object(content)
        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=parsed,
            provider=self.provider_id,
            model=self.model_name,
            token_usage=usage,
        )
        _publish_msg(
            self,
            context,
            task,
            AgentMessageType.COMPLETION_NOTIFICATION,
            {"attempt": task.attempt_number},
        )
        return result


class DiagnosticValidatorAgent(_DiagnosticLLMBaseAgent):
    """Diagnostic Validator (C): validates normalized order constraints independently."""

    def __init__(self, provider_id: str, model_name: str) -> None:
        super().__init__(
            agent_id="diag-validator",
            name="Diagnostic Validator (Non-Production)",
            role="diagnostic_validator",
            description="Validates normalized order constraints from Producer handoff.",
            capabilities=["diagnostic", "constraint_validation"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are a diagnostic constraint validator. Respond ONLY with a valid JSON object "
                "containing keys: valid (bool), checks (list of str)."
            ),
            allowed_tools=[],
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)
        handoff = context.get_dependency_handoff("producer")
        prompt = (
            "Validate that product is non-empty, quantity >= 1, unit_price > 0, and "
            "0 <= discount_percent <= 100. Respond ONLY with JSON containing "
            "valid (boolean) and checks (list of strings):\n"
            f"{json.dumps(handoff.structured_output)}"
        )
        content, usage = self._invoke_model(prompt, max_tokens=512)
        parsed = _parse_json_object(content)
        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=parsed,
            provider=self.provider_id,
            model=self.model_name,
            token_usage=usage,
        )
        _publish_msg(
            self,
            context,
            task,
            AgentMessageType.COMPLETION_NOTIFICATION,
            {"attempt": task.attempt_number},
        )
        return result


class DiagnosticAggregatorAgent(_DiagnosticLLMBaseAgent):
    """Diagnostic Aggregator (D): combines Processor (B) and Validator (C) handoffs."""

    def __init__(self, provider_id: str, model_name: str) -> None:
        super().__init__(
            agent_id="diag-aggregator",
            name="Diagnostic Aggregator (Non-Production)",
            role="diagnostic_aggregator",
            description="Aggregates processor and validator branch outputs.",
            capabilities=["diagnostic", "aggregation"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are a diagnostic aggregator. Combine the processor and validator outputs "
                "into ONE JSON object with keys: subtotal, discount_amount, final_amount, "
                "validation_passed (bool)."
            ),
            allowed_tools=[],
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)
        proc_handoff = context.get_dependency_handoff("processor")
        val_handoff = context.get_dependency_handoff("validator")
        prompt = (
            "Combine these two branch results into strict JSON with keys "
            "subtotal, discount_amount, final_amount, validation_passed:\n"
            f"processor={json.dumps(proc_handoff.structured_output)}\n"
            f"validator={json.dumps(val_handoff.structured_output)}"
        )
        content, usage = self._invoke_model(prompt, max_tokens=512)
        parsed = _parse_json_object(content)
        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=parsed,
            provider=self.provider_id,
            model=self.model_name,
            token_usage=usage,
        )
        _publish_msg(
            self,
            context,
            task,
            AgentMessageType.COMPLETION_NOTIFICATION,
            {"attempt": task.attempt_number},
        )
        return result


class DiagnosticPlannerAgent(_DiagnosticLLMBaseAgent):
    """Diagnostic Planner: generates structured calculator spec & acceptance criteria."""

    def __init__(self, provider_id: str, model_name: str) -> None:
        super().__init__(
            agent_id="diag-planner",
            name="Diagnostic Planner (Non-Production)",
            role="diagnostic_planner",
            description="Generates structured calculator specification and acceptance criteria.",
            capabilities=["diagnostic", "planning"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are a diagnostic software planner. Respond ONLY with a valid JSON object "
                "with keys: module_name (str), functions (list of function specs), "
                "acceptance_criteria (list of str)."
            ),
            allowed_tools=[],
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)
        prompt = (
            "Design a Python module 'calculator.py' with functions add(a, b), subtract(a, b), "
            "multiply(a, b), divide(a, b) where divide raises ZeroDivisionError on b == 0. "
            "Respond ONLY with JSON containing keys: module_name, functions, acceptance_criteria."
        )
        content, usage = self._invoke_model(prompt, max_tokens=1024)
        parsed = _parse_json_object(content)
        context.add_acceptance_criteria(
            [str(c) for c in parsed.get("acceptance_criteria", []) if str(c).strip()]
        )
        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=parsed,
            provider=self.provider_id,
            model=self.model_name,
            token_usage=usage,
        )
        _publish_msg(
            self,
            context,
            task,
            AgentMessageType.COMPLETION_NOTIFICATION,
            {"attempt": task.attempt_number},
        )
        return result


class DiagnosticCoderAgent(_DiagnosticLLMBaseAgent):
    """Diagnostic Coder: generates calculator.py using Planner handoff & writes via ToolRegistry."""

    def __init__(
        self,
        provider_id: str,
        model_name: str,
        tool_registry: ToolRegistry,
    ) -> None:
        super().__init__(
            agent_id="diag-coder",
            name="Diagnostic Coder (Non-Production)",
            role="diagnostic_coder",
            description="Generates and writes calculator.py through authorized write_file tool.",
            capabilities=["diagnostic", "code_generation"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are a Python developer. Output ONLY raw Python source code for calculator.py. "
                "Do NOT include prose, explanations, or Markdown code fences."
            ),
            allowed_tools=["write_file"],
        )
        self.tool_registry = tool_registry

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)

        planner_handoff = context.get_dependency_handoff("planner")
        req_summary = (
            "Implement calculator.py with add(a, b), subtract(a, b), multiply(a, b), "
            "divide(a, b) where divide raises ZeroDivisionError when b == 0. "
            "No external imports, no I/O, no eval/exec. Output ONLY raw Python code."
        )
        prompt = (
            f"Specification: {json.dumps(planner_handoff.structured_output)}\n\n"
            f"{req_summary}"
        )
        code, _, diag, usage = self._generate_validated_source(
            initial_prompt=prompt,
            requirement_summary=req_summary,
            validator_fn=validate_calculator_source,
            max_tokens=1536,
        )
        if code is None:
            _publish_msg(
                self,
                context,
                task,
                AgentMessageType.ERROR_REPORTING,
                {"attempt": task.attempt_number, **diag},
            )
            return AgentResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                status=TaskExecutionStatus.FAILED,
                structured_output=diag,
                error=diag["rejection_reason"] or "Calculator source generation failed",
                provider=self.provider_id,
                model=self.model_name,
                token_usage=usage,
            )

        tctx = ToolContext(workspace=context.workspace, timeout=30.0)
        write_res = self.tool_registry.execute(
            "write_file",
            {"path": "calculator.py", "content": code + "\n"},
            tctx,
        )
        if not write_res.success:
            diag["stage"] = "file_write"
            diag["rejection_reason"] = sanitize_secret(str(write_res.error))
            raise RuntimeError(f"Authorized write_file failed: {write_res.error}")

        diag["stage"] = "file_write_success"
        context.add_artifact("calculator.py", "calculator.py")
        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output={"artifact": "calculator.py", "bytes": len(code), **diag},
            artifacts=["calculator.py"],
            provider=self.provider_id,
            model=self.model_name,
            token_usage=usage,
        )
        _publish_msg(
            self,
            context,
            task,
            AgentMessageType.COMPLETION_NOTIFICATION,
            {"attempt": task.attempt_number, "artifact": "calculator.py"},
        )
        return result


class DiagnosticTesterAgent(_DiagnosticLLMBaseAgent):
    """Diagnostic Tester: generates test_calculator.py, writes it, and runs pytest."""

    def __init__(
        self,
        provider_id: str,
        model_name: str,
        tool_registry: ToolRegistry,
    ) -> None:
        super().__init__(
            agent_id="diag-tester",
            name="Diagnostic Tester (Non-Production)",
            role="diagnostic_tester",
            description="Generates test_calculator.py and executes pytest via captured shell.",
            capabilities=["diagnostic", "testing"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are a Python QA engineer. Output ONLY raw pytest Python code for "
                "test_calculator.py. Do NOT include prose, explanations, or Markdown fences."
            ),
            allowed_tools=["read_file", "write_file", "run_shell_command"],
        )
        self.tool_registry = tool_registry

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)

        planner_handoff = context.get_dependency_handoff("planner")
        coder_handoff = context.get_dependency_handoff("coder")

        tctx = ToolContext(workspace=context.workspace, timeout=30.0)
        read_res = self.tool_registry.execute("read_file", {"path": "calculator.py"}, tctx)
        if not read_res.success:
            raise RuntimeError(f"Failed to read calculator.py: {read_res.error}")

        req_summary = (
            "Write a comprehensive pytest file test_calculator.py: import pytest and "
            "from calculator import add, subtract, multiply, divide. "
            "Write at least 8 def test_* functions covering positive, negative, "
            "zero, floats, all 4 operations, and divide-by-zero with "
            "pytest.raises(ZeroDivisionError). "
            "Output ONLY raw Python test code."
        )
        prompt = (
            f"Planner spec: {json.dumps(planner_handoff.structured_output)}\n"
            f"Coder info: {json.dumps(coder_handoff.structured_output)}\n"
            f"calculator.py source:\n{read_res.output}\n\n"
            f"{req_summary}"
        )
        test_code, discovered_count, diag, usage = self._generate_validated_source(
            initial_prompt=prompt,
            requirement_summary=req_summary,
            validator_fn=validate_calculator_tests,
            max_tokens=2048,
        )
        if test_code is None:
            _publish_msg(
                self,
                context,
                task,
                AgentMessageType.ERROR_REPORTING,
                {"attempt": task.attempt_number, **diag},
            )
            return AgentResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                status=TaskExecutionStatus.FAILED,
                structured_output=diag,
                error=diag["rejection_reason"] or "Test suite generation failed",
                provider=self.provider_id,
                model=self.model_name,
                token_usage=usage,
            )

        write_res = self.tool_registry.execute(
            "write_file",
            {"path": "test_calculator.py", "content": test_code + "\n"},
            tctx,
        )
        if not write_res.success:
            raise RuntimeError(f"Authorized write_file failed: {write_res.error}")

        expected_cmd = (
            f'"{sys.executable}" -m pytest -q --noconftest -o addopts= test_calculator.py'
        )

        def _scoped_pytest_authorizer(cmd: str, _ctx: ToolContext) -> bool:
            return cmd.strip() == expected_cmd

        shell_ctx = ToolContext(
            workspace=context.workspace,
            timeout=30.0,
            authorizer=_scoped_pytest_authorizer,
            extra={"subprocess_env": _sanitized_subprocess_env()},
        )
        shell_res = self.tool_registry.execute(
            "run_shell_command",
            {"command": expected_cmd, "execution_mode": "captured"},
            shell_ctx,
        )

        meta = shell_res.metadata or {}
        exit_code = int(meta.get("returncode", 0 if shell_res.success else 1))
        output_text = sanitize_secret(str(shell_res.output or shell_res.error or ""))
        passed_cnt, failed_cnt = _extract_pytest_counts(output_text)

        context.add_artifact("test_calculator.py", "test_calculator.py")
        summary_data = {
            "command": expected_cmd,
            "exit_code": exit_code,
            "discovered_tests": discovered_count,
            "passed_count": passed_cnt,
            "failed_count": failed_cnt,
            "output_excerpt": output_text[:1000],
            "stage": "shell_execution",
            "detected_format": diag.get("detected_format"),
            "finish_reason": diag.get("finish_reason"),
            "correction_attempts": diag.get("correction_attempts", 0),
        }

        if not shell_res.success or exit_code != 0:
            _publish_msg(
                self,
                context,
                task,
                AgentMessageType.ERROR_REPORTING,
                {"attempt": task.attempt_number, "exit_code": exit_code},
            )
            return AgentResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                status=TaskExecutionStatus.FAILED,
                structured_output=summary_data,
                artifacts=["test_calculator.py"],
                error=f"pytest failed with exit code {exit_code}: {output_text[:300]}",
                provider=self.provider_id,
                model=self.model_name,
                token_usage=usage,
            )

        _publish_msg(
            self,
            context,
            task,
            AgentMessageType.COMPLETION_NOTIFICATION,
            {"attempt": task.attempt_number, "exit_code": exit_code},
        )
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=summary_data,
            artifacts=["test_calculator.py"],
            provider=self.provider_id,
            model=self.model_name,
            token_usage=usage,
        )


def _validate_mode_and_providers(
    mode: DiagnosticMode, router: ModelRouter, config: YokConfig
) -> tuple[int, int]:
    """Validate provider availability, cloud auth, and diagnostic cloud ceiling.

    Returns:
        (configured_cloud_limit, effective_cloud_limit)
    """
    configured_limit = int(config.models.cloud.max_requests_per_run)
    effective_limit = min(DIAGNOSTIC_MAX_CLOUD_REQUESTS, configured_limit)
    # Tighten run-scoped router config copy without mutating caller's persistent config.
    if router._config is not None and hasattr(router._config, "models"):
        scoped_cfg = router._config.model_copy(deep=True)
        scoped_cfg.models.cloud.max_requests_per_run = effective_limit
        router._config = scoped_cfg

    # Always validate local ollama availability
    router.route(model=LOCAL_MODEL, provider=LOCAL_PROVIDER)
    if mode == "hybrid":
        if not config.models.cloud.enabled:
            raise PermissionError(
                "Hybrid mode requires models.cloud.enabled = true. "
                "Use 'yok config set models.cloud.enabled true' or run '--mode local'."
            )
        if router.cloud_requests_count >= effective_limit:
            raise QuotaExceededError(
                f"Diagnostic cloud request limit exceeded ({effective_limit} requests allowed).",
                provider=HYBRID_CLOUD_PROVIDER,
                model=HYBRID_CLOUD_MODEL,
                status_code=429,
            )
        router.route(model=HYBRID_CLOUD_MODEL, provider=HYBRID_CLOUD_PROVIDER)
    return configured_limit, effective_limit


def run_collaboration_diagnostic(
    *,
    mode: DiagnosticMode = "local",
    router: ModelRouter,
    config: YokConfig,
    workspace: Path,
    order_input: CollaborationInput | None = None,
) -> DiagnosticWorkflowReport:
    """Execute the 4-agent structured collaboration diamond diagnostic workflow."""
    configured_limit, effective_limit = _validate_mode_and_providers(mode, router, config)
    resolved_ws = workspace.resolve()
    resolved_ws.mkdir(parents=True, exist_ok=True)
    order = order_input or CollaborationInput()

    producer_provider = HYBRID_CLOUD_PROVIDER if mode == "hybrid" else LOCAL_PROVIDER
    producer_model = HYBRID_CLOUD_MODEL if mode == "hybrid" else LOCAL_MODEL

    producer = DiagnosticProducerAgent(producer_provider, producer_model)
    processor = DiagnosticProcessorAgent(LOCAL_PROVIDER, LOCAL_MODEL)
    validator = DiagnosticValidatorAgent(LOCAL_PROVIDER, LOCAL_MODEL)
    aggregator = DiagnosticAggregatorAgent(LOCAL_PROVIDER, LOCAL_MODEL)

    registry = AgentRegistry()
    for ag in (producer, processor, validator, aggregator):
        registry.register(ag)

    assignments_meta = {
        ag.agent_id: {
            "role": ag.role,
            "provider": ag.provider_id,
            "model": ag.model_name,
        }
        for ag in (producer, processor, validator, aggregator)
    }

    limits = WorkflowLimits(
        max_tasks=4,
        max_attempts=8,
        max_steps=60,
        timeout_seconds=300.0,
        max_output_tokens=8192,
        max_request_output_tokens=2048,
    )
    wf = WorkflowDefinition(
        limits=limits,
        tasks=[
            WorkflowTask(
                task_id="producer",
                objective="Normalize synthetic input",
                assigned_role="diagnostic_producer",
                assigned_agent_id=producer.agent_id,
                input_data=order.model_dump(),
                expected_output_schema={
                    "type": "object",
                    "required": ["product", "quantity", "unit_price", "discount_percent"],
                    "properties": {
                        "product": {"type": "string", "minLength": 1},
                        "quantity": {"type": "number"},
                        "unit_price": {"type": "number"},
                        "discount_percent": {"type": "number"},
                    },
                },
            ),
            WorkflowTask(
                task_id="processor",
                objective="Compute subtotal, discount_amount, final_amount",
                assigned_role="diagnostic_processor",
                assigned_agent_id=processor.agent_id,
                dependencies=["producer"],
                expected_output_schema={
                    "type": "object",
                    "required": ["subtotal", "discount_amount", "final_amount"],
                    "properties": {
                        "subtotal": {"type": "number"},
                        "discount_amount": {"type": "number"},
                        "final_amount": {"type": "number"},
                    },
                },
            ),
            WorkflowTask(
                task_id="validator",
                objective="Validate normalized input constraints",
                assigned_role="diagnostic_validator",
                assigned_agent_id=validator.agent_id,
                dependencies=["producer"],
                expected_output_schema={
                    "type": "object",
                    "required": ["valid", "checks"],
                    "properties": {
                        "valid": {"type": "boolean"},
                        "checks": {"type": "array"},
                    },
                },
            ),
            WorkflowTask(
                task_id="aggregator",
                objective="Aggregate processor and validator branch results",
                assigned_role="diagnostic_aggregator",
                assigned_agent_id=aggregator.agent_id,
                dependencies=["processor", "validator"],
                expected_output_schema={
                    "type": "object",
                    "required": [
                        "subtotal",
                        "discount_amount",
                        "final_amount",
                        "validation_passed",
                    ],
                    "properties": {
                        "subtotal": {"type": "number"},
                        "discount_amount": {"type": "number"},
                        "final_amount": {"type": "number"},
                        "validation_passed": {"type": "boolean"},
                    },
                },
            ),
        ],
    )

    bus = MessageBus()
    orch = CentralOrchestrator(
        registry=registry,
        router=router,
        message_bus=bus,
        enable_recovery=True,
    )
    ctx = AgentContext(
        run_id=wf.run_id,
        workspace=resolved_ws,
        user_request="Diagnostic collaboration",
    )
    wf_res = orch.execute(wf, ctx)

    # Independent deterministic arithmetic check
    expected_subtotal = round(order.quantity * order.unit_price, 4)
    expected_discount = round(expected_subtotal * (order.discount_percent / 100.0), 4)
    expected_final = round(expected_subtotal - expected_discount, 4)

    collab_ok = False
    collab_details: dict[str, Any] = {
        "expected_subtotal": expected_subtotal,
        "expected_discount_amount": expected_discount,
        "expected_final_amount": expected_final,
    }
    err_msg: str | None = None
    if wf_res.state == WorkflowState.COMPLETED and "aggregator" in ctx.task_results:
        agg_out = ctx.task_results["aggregator"].structured_output
        got_sub = float(agg_out["subtotal"])
        got_disc = float(agg_out["discount_amount"])
        got_fin = float(agg_out["final_amount"])
        got_valid = agg_out["validation_passed"] is True
        collab_details.update(
            {
                "actual_subtotal": got_sub,
                "actual_discount_amount": got_disc,
                "actual_final_amount": got_fin,
                "validation_passed": got_valid,
            }
        )
        collab_ok = (
            got_valid
            and abs(got_sub - expected_subtotal) < 1e-3
            and abs(got_disc - expected_discount) < 1e-3
            and abs(got_fin - expected_final) < 1e-3
        )
        if not collab_ok:
            err_msg = "Independent arithmetic verification failed for aggregator output"
    else:
        err_msg = "; ".join(wf_res.failures) or f"Workflow terminated with {wf_res.state.value}"

    return DiagnosticWorkflowReport(
        scenario="collaboration",
        mode=mode,
        workspace=str(resolved_ws),
        agent_assignments=assignments_meta,
        workflow_result=wf_res,
        diagnostic_passed=(wf_res.state == WorkflowState.COMPLETED and collab_ok),
        collaboration_verified=collab_ok,
        collaboration_details=collab_details,
        validated_execution_order=("producer", "processor", "validator", "aggregator"),
        configured_cloud_limit=configured_limit,
        effective_cloud_limit=effective_limit if mode == "hybrid" else 0,
        error=err_msg,
    )


def prepare_calculator_workspace(
    base_repo: Path,
    explicit_workspace: Path | None = None,
) -> Path:
    """Create or validate an isolated diagnostic workspace without overwriting user files."""
    if explicit_workspace is None:
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        ws = (base_repo.resolve() / "workspaces" / f"orchestration_calculator_{ts}").resolve()
        ws.mkdir(parents=True, exist_ok=False)
        return ws

    ws = explicit_workspace.resolve()
    ws.mkdir(parents=True, exist_ok=True)
    for protected in ("calculator.py", "test_calculator.py"):
        target = validate_workspace_path(ws, protected)
        if target.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing '{protected}' in workspace '{ws}'"
            )
    return ws


def run_calculator_diagnostic(
    *,
    mode: DiagnosticMode = "local",
    router: ModelRouter,
    config: YokConfig,
    workspace: Path,
    checkpoint_store: AtomicCheckpointStore | None = None,
) -> DiagnosticWorkflowReport:
    """Execute the 3-agent calculator generation workflow with checkpoints & verification."""
    configured_limit, effective_limit = _validate_mode_and_providers(mode, router, config)
    resolved_ws = workspace.resolve()
    resolved_ws.mkdir(parents=True, exist_ok=True)

    planner_provider = HYBRID_CLOUD_PROVIDER if mode == "hybrid" else LOCAL_PROVIDER
    planner_model = HYBRID_CLOUD_MODEL if mode == "hybrid" else LOCAL_MODEL

    tool_reg = _build_diagnostic_tool_registry()
    planner = DiagnosticPlannerAgent(planner_provider, planner_model)
    coder = DiagnosticCoderAgent(LOCAL_PROVIDER, LOCAL_MODEL, tool_reg)
    tester = DiagnosticTesterAgent(LOCAL_PROVIDER, LOCAL_MODEL, tool_reg)

    registry = AgentRegistry()
    for ag in (planner, coder, tester):
        registry.register(ag)

    assignments_meta = {
        ag.agent_id: {
            "role": ag.role,
            "provider": ag.provider_id,
            "model": ag.model_name,
        }
        for ag in (planner, coder, tester)
    }

    limits = WorkflowLimits(
        max_tasks=3,
        max_attempts=6,
        max_steps=60,
        timeout_seconds=300.0,
        max_output_tokens=8192,
        max_request_output_tokens=2048,
    )
    wf = WorkflowDefinition(
        limits=limits,
        tasks=[
            WorkflowTask(
                task_id="planner",
                objective="Plan calculator.py specification and acceptance criteria",
                assigned_role="diagnostic_planner",
                assigned_agent_id=planner.agent_id,
                expected_output_schema={
                    "type": "object",
                    "required": ["module_name", "functions", "acceptance_criteria"],
                },
            ),
            WorkflowTask(
                task_id="coder",
                objective="Generate and write calculator.py",
                assigned_role="diagnostic_coder",
                assigned_agent_id=coder.agent_id,
                dependencies=["planner"],
                required_tools=["write_file"],
                expected_artifacts=["calculator.py"],
            ),
            WorkflowTask(
                task_id="tester",
                objective="Generate test_calculator.py and run pytest",
                assigned_role="diagnostic_tester",
                assigned_agent_id=tester.agent_id,
                dependencies=["planner", "coder"],
                required_tools=["read_file", "write_file", "run_shell_command"],
                expected_artifacts=["test_calculator.py"],
            ),
        ],
    )

    store = checkpoint_store or AtomicCheckpointStore(resolved_ws)
    bus = MessageBus()
    orch = CentralOrchestrator(
        registry=registry,
        router=router,
        message_bus=bus,
        enable_recovery=True,
        checkpoint_store=store,
        enable_checkpoints=True,
    )
    ctx = AgentContext(
        run_id=wf.run_id,
        workspace=resolved_ws,
        user_request="Generate and test calculator.py",
    )
    wf_res = orch.execute(wf, ctx)

    generated: list[str] = []
    for fname in ("calculator.py", "test_calculator.py"):
        if (resolved_ws / fname).is_file():
            generated.append(fname)

    pytest_summary: PytestRunSummary | None = None
    if "tester" in ctx.task_results:
        out = ctx.task_results["tester"].structured_output
        pytest_summary = PytestRunSummary.model_validate(out)
    else:
        for t_out in wf_res.tasks:
            if t_out.task_id == "tester" and t_out.result and t_out.result.structured_output:
                with_out = t_out.result.structured_output
                if "exit_code" in with_out and "command" in with_out:
                    pytest_summary = PytestRunSummary.model_validate(with_out)

    ind_acc: IndependentAcceptanceResult | None = None
    if (resolved_ws / "calculator.py").is_file():
        ind_acc = verify_calculator_independently(resolved_ws)
    else:
        ind_acc = IndependentAcceptanceResult(
            passed=False,
            failed_checks=("calculator.py exists",),
            error="calculator.py was not created",
        )

    passed = (
        wf_res.state == WorkflowState.COMPLETED
        and pytest_summary is not None
        and pytest_summary.exit_code == 0
        and ind_acc is not None
        and ind_acc.passed
    )

    err_parts = list(wf_res.failures)
    if ind_acc and not ind_acc.passed and ind_acc.error:
        err_parts.append(f"Independent acceptance: {ind_acc.error}")

    return DiagnosticWorkflowReport(
        scenario="calculator",
        mode=mode,
        workspace=str(resolved_ws),
        agent_assignments=assignments_meta,
        workflow_result=wf_res,
        diagnostic_passed=passed,
        generated_files=tuple(generated),
        pytest_summary=pytest_summary,
        independent_acceptance=ind_acc,
        validated_execution_order=("planner", "coder", "tester"),
        configured_cloud_limit=configured_limit,
        effective_cloud_limit=effective_limit if mode == "hybrid" else 0,
        error="; ".join(err_parts) if not passed and err_parts else None,
    )


__all__ = [
    "CollaborationInput",
    "DiagnosticAggregatorAgent",
    "DiagnosticCoderAgent",
    "DiagnosticMode",
    "DiagnosticPlannerAgent",
    "DiagnosticProcessorAgent",
    "DiagnosticSafetyError",
    "DiagnosticScenario",
    "DiagnosticTesterAgent",
    "DiagnosticValidatorAgent",
    "DiagnosticWorkflowReport",
    "IndependentAcceptanceResult",
    "PytestRunSummary",
    "prepare_calculator_workspace",
    "run_calculator_diagnostic",
    "run_collaboration_diagnostic",
    "validate_calculator_source",
    "validate_calculator_tests",
    "verify_calculator_independently",
]
