"""Production RequirementsAgent implementation (Phase 4.2).

Transforms validated software-development requests into validated, traceable
RequirementsSpecification outputs using the shared ModelRouter and Phase 4.1
domain contracts. Tool-free and non-mutating.
"""

import time
from copy import deepcopy
from typing import Any

from pydantic import ValidationError

from yok_ai.execution_control import active_execution
from yok_ai.llm.exceptions import (
    StructuredOutputError,
    TokenExhaustionError,
    sanitize_secret,
)
from yok_ai.llm.registry import ModelRouter
from yok_ai.llm.schemas import ChatRequest, ChatResponse
from yok_ai.multi_agent.base import BaseAgent
from yok_ai.multi_agent.bus import MessageBus
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.lifecycle import AgentLifecycleState
from yok_ai.multi_agent.protocol import AgentResult, AgentTask, TaskExecutionStatus
from yok_ai.multi_agent.specialists.requirements.contracts import (
    REQUIREMENTS_AGENT_CAPABILITY,
    REQUIREMENTS_AGENT_ID,
    REQUIREMENTS_AGENT_ROLE,
)
from yok_ai.multi_agent.specialists.requirements.policy import (
    RequirementsPolicyError,
    evaluate_requirements_policy,
    pre_analyze_requirements_input,
)
from yok_ai.multi_agent.specialists.requirements.prompts import (
    build_requirements_messages,
    build_requirements_system_prompt,
)
from yok_ai.multi_agent.specialists.requirements.schemas import (
    RequirementsInput,
    RequirementsSpecification,
)
from yok_ai.multi_agent.specialists.requirements.validation import (
    RequirementsValidationError,
    parse_requirements_specification_json,
)

_ALLOWED_FINISH_REASONS: frozenset[str] = frozenset({"stop", "STOP", "end_turn"})
_REFUSAL_FINISH_REASONS: frozenset[str] = frozenset({"content_filter", "refusal", "safety"})


class RequirementsOutputValidationError(StructuredOutputError):
    """Typed failure for invalid, malformed, or untraceable model requirements output."""


class RequirementsAgent(BaseAgent):
    """Production specialist agent that generates validated RequirementsSpecification."""

    def __init__(
        self,
        agent_id: str = REQUIREMENTS_AGENT_ID,
        name: str = "Requirements Agent",
        role: str = REQUIREMENTS_AGENT_ROLE,
        description: str = (
            "Analyzes software-development requests into validated, traceable "
            "requirements specifications."
        ),
        capabilities: list[str] | None = None,
        provider_id: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = 60.0,
        max_output_tokens: int = 2048,
        router: ModelRouter | None = None,
        message_bus: MessageBus | None = None,
    ) -> None:
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=role,
            description=description,
            capabilities=list(capabilities or [REQUIREMENTS_AGENT_CAPABILITY]),
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=build_requirements_system_prompt(),
            allowed_tools=[],
            timeout_seconds=timeout_seconds,
            router=router,
            message_bus=message_bus,
        )
        self.max_output_tokens = max_output_tokens
        self.last_execution_telemetry: dict[str, Any] = {}

    def _extract_trusted_input(
        self,
        task: AgentTask,
        context: AgentContext,
    ) -> RequirementsInput:
        """Validate task input strictly before any provider invocation."""
        if task.assigned_role != REQUIREMENTS_AGENT_ROLE:
            raise RequirementsValidationError(
                f"Task '{task.task_id}' assigned_role '{task.assigned_role}' "
                f"is incompatible with '{REQUIREMENTS_AGENT_ROLE}'"
            )

        raw_input: dict[str, Any]
        if task.input_data:
            raw_input = deepcopy(task.input_data)
        elif isinstance(context.user_request, str) and context.user_request.strip():
            raw_input = {
                "user_request": context.user_request,
                "user_constraints": list(task.constraints),
            }
        else:
            raise RequirementsValidationError(
                "Missing required requirements input in task.input_data or context.user_request"
            )

        try:
            validated = RequirementsInput.model_validate(raw_input)
        except ValidationError as exc:
            raise RequirementsValidationError(
                f"Invalid RequirementsInput: {sanitize_secret(str(exc))}"
            ) from exc

        return validated.model_copy(deep=True)

    def _inspect_and_validate_response(
        self,
        response: ChatResponse,
        trusted_input: RequirementsInput,
    ) -> RequirementsSpecification:
        """Strictly validate ChatResponse completion state, JSON, schema, and traceability."""
        finish = response.finish_reason
        if finish == "length":
            raise TokenExhaustionError(
                "Requirements response truncated due to token limit (finish_reason='length')",
                finish_reason="length",
                token_usage=response.token_usage,
                provider=response.provider,
                model=response.model,
            )
        if finish in _REFUSAL_FINISH_REASONS:
            raise RequirementsOutputValidationError(
                f"Model response blocked by safety/refusal policy (finish_reason='{finish}')",
                provider=response.provider,
                model=response.model,
            )
        if finish is not None and finish not in _ALLOWED_FINISH_REASONS:
            raise RequirementsOutputValidationError(
                f"Unsupported completion finish_reason='{finish}'",
                provider=response.provider,
                model=response.model,
            )

        content = response.message.content if response.message else ""
        if not isinstance(content, str) or not content.strip():
            raise RequirementsOutputValidationError(
                "Model returned empty requirements response",
                provider=response.provider,
                model=response.model,
            )

        stripped = content.strip()
        if stripped.startswith("```"):
            raise RequirementsOutputValidationError(
                "Markdown-fenced output is not permitted under Phase 4.2 strict JSON policy",
                provider=response.provider,
                model=response.model,
            )

        try:
            return parse_requirements_specification_json(
                stripped,
                source_input=trusted_input,
            )
        except RequirementsValidationError as exc:
            raise RequirementsOutputValidationError(
                sanitize_secret(str(exc)),
                provider=response.provider,
                model=response.model,
            ) from exc

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        """Execute requirements analysis for a single validated task."""
        started_at = time.monotonic()
        self.last_execution_telemetry = {}

        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        if self.state != AgentLifecycleState.RUNNING:
            self.transition_to(AgentLifecycleState.RUNNING)

        # 1. Validate input and snapshot trusted source before any provider call
        trusted_input = self._extract_trusted_input(task, context)

        # 2. Check execution control before deterministic pre-analysis & provider call
        self.check_execution()
        pre_analysis = pre_analyze_requirements_input(trusted_input)

        if self.router is None:
            raise RuntimeError(f"Agent '{self.agent_id}' has no injected ModelRouter")

        # Resolve provider/model through trusted ModelRouter (enforces cloud policy)
        prov, resolved_model = self.router.route(
            model=self.model_name,
            provider=self.provider_id,
        )

        effective_max_tokens = self.max_output_tokens
        control = active_execution.get()
        if control is not None:
            effective_max_tokens = min(
                effective_max_tokens,
                control.limits.max_request_output_tokens,
            )

        effective_timeout = self.timeout_seconds
        rem_time = self.remaining_execution_time()
        if rem_time is not None:
            effective_timeout = min(effective_timeout, max(0.001, rem_time))

        request = ChatRequest(
            model=resolved_model,
            provider=prov.provider_id,
            messages=build_requirements_messages(trusted_input, pre_analysis=pre_analysis),
            temperature=0.0,
            max_tokens=effective_max_tokens,
            timeout_seconds=effective_timeout,
        )

        # 3. Single logical invocation via shared ModelRouter; no unauthorized fallback
        response = self.router.chat(request, allow_fallback=False)

        # 4. Re-check execution state after provider completion (reject late responses)
        self.check_execution()

        # 5. Parse, validate schema, and verify source references against trusted snapshot
        spec = self._inspect_and_validate_response(response, trusted_input)

        # 6. Deterministic policy & readiness evaluation
        self.check_execution()
        try:
            policy_result = evaluate_requirements_policy(
                spec,
                trusted_input,
                pre_analysis=pre_analysis,
            )
        except (RequirementsPolicyError, RequirementsValidationError) as exc:
            raise RequirementsOutputValidationError(
                sanitize_secret(str(exc)),
                provider=response.provider,
                model=response.model,
            ) from exc
        spec = policy_result.specification

        # 7. Final execution check before returning result
        self.check_execution()

        duration = max(0.0, time.monotonic() - started_at)
        blocking_q_count = sum(
            1 for q in spec.clarification_questions if q.importance.value == "BLOCKING"
        )
        self.last_execution_telemetry = {
            "agent_id": self.agent_id,
            "task_id": task.task_id,
            "provider": response.provider or prov.provider_id,
            "model": response.model or resolved_model,
            "duration_seconds": duration,
            "finish_reason": response.finish_reason,
            "validation_passed": True,
            "functional_requirement_count": len(spec.functional_requirements),
            "non_functional_requirement_count": len(spec.non_functional_requirements),
            "acceptance_criterion_count": len(spec.acceptance_criteria),
            "blocking_question_count": blocking_q_count,
            **policy_result.telemetry,
        }

        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=spec.model_dump(mode="json"),
            artifacts=[],
            execution_duration=duration,
            provider=response.provider or prov.provider_id,
            model=response.model or resolved_model,
            token_usage=response.token_usage,
        )
