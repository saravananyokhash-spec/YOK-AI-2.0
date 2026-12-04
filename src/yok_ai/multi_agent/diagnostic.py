"""Diagnostic test agent demonstrating framework contracts and model routing."""

import json
import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from yok_ai.llm.exceptions import (
    MalformedResponseError,
    TokenExhaustionError,
)
from yok_ai.llm.registry import ModelRouter
from yok_ai.llm.schemas import ChatMessage, ChatRequest, Role, TokenUsage
from yok_ai.multi_agent.base import BaseAgent
from yok_ai.multi_agent.bus import AgentMessage, AgentMessageType, MessageBus
from yok_ai.multi_agent.context import AgentContext
from yok_ai.multi_agent.lifecycle import AgentLifecycleState
from yok_ai.multi_agent.protocol import (
    AgentResult,
    AgentRole,
    AgentTask,
    TaskExecutionStatus,
)

logger = logging.getLogger("yok_ai.multi_agent.diagnostic")


class DiagnosticResponseSchema(BaseModel):
    """Deterministic typed schema for diagnostic model verification."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["ok"]
    summary: str = Field(..., description="Diagnostic status summary")

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, v: str) -> str:
        cleaned = v
        if not cleaned:
            raise ValueError("Diagnostic summary cannot be empty")
        if cleaned != "Diagnostic agent ready":
            raise ValueError(
                f"Expected diagnostic summary 'Diagnostic agent ready', got: {cleaned!r}"
            )
        return cleaned


def _extract_and_validate_json(raw_text: str) -> DiagnosticResponseSchema:
    """Parse and validate diagnostic JSON object from model output."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Model response is empty")

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[0] not in ("```", "```json") or lines[-1] != "```":
            raise ValueError("Diagnostic response must contain one complete JSON fence")
        text = "\n".join(lines[1:-1]).strip()

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate diagnostic field: {key}")
            result[key] = value
        return result

    data = json.loads(text, object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ValueError("Diagnostic response must be a JSON object")

    return DiagnosticResponseSchema.model_validate(data)


class DiagnosticTestAgent(BaseAgent):
    """Diagnostic agent used to verify multi-agent contracts, routing, and messaging.

    Clearly distinguished from future production agents (role='diagnostic').
    Demonstrates lifecycle transitions, message bus publishing, ModelRouter
    invocation, structured task result generation, and token recovery.
    """

    def __init__(
        self,
        agent_id: str = "diagnostic-tester",
        router: ModelRouter | None = None,
        message_bus: MessageBus | None = None,
        provider_id: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        """Initialize the diagnostic test agent."""
        super().__init__(
            agent_id=agent_id,
            name="Diagnostic Test Agent (Non-Production)",
            role=AgentRole.DIAGNOSTIC.value,
            description=(
                "Diagnostic agent verifying multi-agent framework integration, "
                "in-process messaging, model routing, and result validation."
            ),
            capabilities=["diagnostic", "smoke_test", "contract_validation"],
            provider_id=provider_id,
            model_name=model_name,
            system_prompt=(
                "You are the YOK AI Diagnostic Test Agent. "
                "Respond only with the requested JSON object and no additional commentary."
            ),
            allowed_tools=["read_file"],
            timeout_seconds=timeout_seconds,
            router=router,
            message_bus=message_bus,
        )

    def execute(self, task: AgentTask, context: AgentContext) -> AgentResult:
        """Execute diagnostic verification task with bounded recovery."""
        start_time = time.perf_counter()
        if self.state == AgentLifecycleState.IDLE:
            self.transition_to(AgentLifecycleState.READY)
        self.transition_to(AgentLifecycleState.RUNNING)

        provider_used = self.provider_id or "ollama"
        model_used = self.model_name or "qwen2.5:3b"
        token_usage: TokenUsage | None = None
        finish_reason: str | None = None
        retry_count = 0
        max_retries = 1

        if self.router is None:
            # Simulated path when no router is injected
            latency = round(time.perf_counter() - start_time, 4)
            sim_output = {
                "status": "ok",
                "summary": "Diagnostic agent ready",
                "verification_status": "PASSED",
                "effective_token_budget": 256,
                "retry_count": 0,
                "finish_reason": "simulated",
                "validation_result": "VALID",
            }
            res = AgentResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                status=TaskExecutionStatus.SUCCESS,
                structured_output=sim_output,
                artifacts=[],
                execution_duration=latency,
                provider=provider_used,
                model=model_used,
            )
            context.record_task_result(res)
            self.transition_to(AgentLifecycleState.COMPLETED)
            if self.message_bus is not None:
                self._publish_success_messages(task, context, sim_output)
            return res

        # 1. Resolve provider and calculate effective token budgets
        prov = None
        resolved_model = self.model_name or "qwen2.5:3b"
        if hasattr(self.router, "route"):
            try:
                route_res = self.router.route(
                    model=self.model_name,
                    provider=self.provider_id,
                )
                if isinstance(route_res, tuple) and len(route_res) == 2:
                    prov, resolved_model = route_res
                else:
                    prov = route_res
            except Exception as exc:
                if type(exc).__name__ in (
                    "CloudInferenceNotPermittedError",
                    "QuotaExceededError",
                    "InvalidModelError",
                ):
                    return self._handle_failure(
                        task, context, exc, start_time, 0, 0, None, None
                    )

        provider_used = getattr(prov, "provider_id", None) or self.provider_id or "ollama"
        model_used = resolved_model

        is_cloud = False
        if prov is not None:
            is_cloud = bool(getattr(prov, "is_cloud", False))
        elif self.provider_id:
            is_cloud = self.provider_id.lower() in ("openai", "gemini")

        if is_cloud:
            cloud_cfg = getattr(getattr(self.router, "_config", None), "models", None)
            cloud_obj = getattr(cloud_cfg, "cloud", None) if cloud_cfg else None
            max_ceiling = getattr(cloud_obj, "max_output_tokens", 4096) if cloud_obj else 4096
            initial_budget = min(1024, max_ceiling)
            recovery_budget = min(2048, max_ceiling)
        else:
            initial_budget = 256
            recovery_budget = 512

        current_budget = initial_budget
        last_error: Exception | None = None
        validated_schema: DiagnosticResponseSchema | None = None

        # 2. Execution loop with bounded token-exhaustion recovery
        prompt_text = (
            'Return a JSON object containing status="ok" '
            'and summary="Diagnostic agent ready". '
            'Return no additional commentary.'
        )

        while True:
            req = ChatRequest(
                model=model_used,
                messages=[ChatMessage(role=Role.USER, content=prompt_text)],
                system_prompt=self.system_prompt,
                provider=provider_used,
                max_tokens=current_budget,
            )
            try:
                chat_resp = self.router.chat(req)
                token_usage = chat_resp.token_usage
                finish_reason = chat_resp.finish_reason
                if provider_used == "gemini":
                    finish_reason = {
                        "STOP": "stop", "FinishReason.STOP": "stop",
                        "MAX_TOKENS": "length", "FinishReason.MAX_TOKENS": "length",
                    }.get(finish_reason, finish_reason)

                if finish_reason == "length":
                    raise TokenExhaustionError(
                        "Diagnostic response truncated due to token limit (finish_reason='length')",
                        provider=provider_used,
                        model=model_used,
                        finish_reason="length",
                        token_usage=token_usage,
                    )

                if finish_reason != "stop":
                    raise MalformedResponseError(
                        f"Unexpected diagnostic finish reason: {finish_reason!r}",
                        provider=provider_used,
                        model=model_used,
                        finish_reason=finish_reason,
                        token_usage=token_usage,
                    )
                validated_schema = _extract_and_validate_json(chat_resp.content)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                is_token_exhaustion = (
                    isinstance(exc, TokenExhaustionError)
                    or getattr(exc, "finish_reason", None) == "length"
                )
                if hasattr(exc, "token_usage") and exc.token_usage:
                    token_usage = exc.token_usage

                can_increase = recovery_budget > current_budget
                cloud_budget_ok = True
                if is_cloud and self.router is not None:
                    c_obj = getattr(
                        getattr(getattr(self.router, "_config", None), "models", None),
                        "cloud",
                        None,
                    )
                    max_reqs = getattr(c_obj, "max_requests_per_run", 10) if c_obj else 10
                    if self.router.cloud_requests_count >= max_reqs:
                        cloud_budget_ok = False

                if (
                    is_token_exhaustion
                    and retry_count < max_retries
                    and can_increase
                    and cloud_budget_ok
                ):
                    retry_count += 1
                    current_budget = recovery_budget
                    logger.info(
                        "Diagnostic token exhaustion detected. Retrying with %d tokens",
                        current_budget,
                    )
                    continue

                break

        # 3. Handle failure if loop exited with error
        if last_error is not None or validated_schema is None:
            exc_to_report = last_error or MalformedResponseError(
                "Diagnostic validation failed without explicit exception"
            )
            return self._handle_failure(
                task,
                context,
                exc_to_report,
                start_time,
                current_budget,
                retry_count,
                finish_reason,
                token_usage,
                provider=provider_used,
                model=model_used,
            )

        # 4. Success path
        duration = round(time.perf_counter() - start_time, 4)
        structured_output = {
            "status": validated_schema.status,
            "summary": validated_schema.summary,
            "verification_status": "PASSED",
            "effective_token_budget": current_budget,
            "retry_count": retry_count,
            "finish_reason": finish_reason or "stop",
            "validation_result": "VALID",
        }

        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.SUCCESS,
            structured_output=structured_output,
            artifacts=[],
            execution_duration=duration,
            provider=provider_used,
            model=model_used,
            token_usage=token_usage,
        )

        context.record_task_result(result)
        self.transition_to(AgentLifecycleState.COMPLETED)

        if self.message_bus is not None:
            self._publish_success_messages(task, context, structured_output)

        return result

    def _publish_success_messages(
        self,
        task: AgentTask,
        context: AgentContext,
        structured_output: dict[str, Any],
    ) -> None:
        """Publish TASK_RESULT and COMPLETION_NOTIFICATION to orchestrator."""
        if self.message_bus is None:
            return
        self.message_bus.publish(
            AgentMessage(
                sender=self.agent_id,
                recipient="orchestrator",
                run_id=context.run_id,
                correlation_id=task.task_id,
                message_type=AgentMessageType.TASK_RESULT,
                payload={
                    "task_id": task.task_id,
                    "structured_output": structured_output,
                },
            )
        )
        self.message_bus.publish(
            AgentMessage(
                sender=self.agent_id,
                recipient="orchestrator",
                run_id=context.run_id,
                correlation_id=task.task_id,
                message_type=AgentMessageType.COMPLETION_NOTIFICATION,
                payload={"task_id": task.task_id, "status": "SUCCESS"},
            )
        )

    def _handle_failure(
        self,
        task: AgentTask,
        context: AgentContext,
        exc: Exception,
        start_time: float,
        effective_budget: int,
        retry_count: int,
        finish_reason: str | None,
        token_usage: TokenUsage | None,
        provider: str | None = None,
        model: str | None = None,
    ) -> AgentResult:
        """Record and publish diagnostic failure result."""
        self.transition_to(AgentLifecycleState.FAILED)
        duration = round(time.perf_counter() - start_time, 4)
        err_msg = str(exc)
        eff_finish = getattr(exc, "finish_reason", None) or finish_reason or "error"

        structured_output = {
            "status": "failed",
            "error": err_msg,
            "verification_status": "FAILED",
            "effective_token_budget": effective_budget,
            "retry_count": retry_count,
            "finish_reason": eff_finish,
            "validation_result": "INVALID",
        }

        fail_res = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=TaskExecutionStatus.FAILED,
            error=err_msg,
            structured_output=structured_output,
            artifacts=[],
            execution_duration=duration,
            provider=provider or self.provider_id or "unknown",
            model=model or self.model_name or "unknown",
            token_usage=token_usage,
        )
        context.record_task_result(fail_res)

        if self.message_bus is not None:
            self.message_bus.publish(
                AgentMessage(
                    sender=self.agent_id,
                    recipient="orchestrator",
                    run_id=context.run_id,
                    correlation_id=task.task_id,
                    message_type=AgentMessageType.ERROR_REPORTING,
                    payload={
                        "task_id": task.task_id,
                        "error": err_msg,
                        "retry_count": retry_count,
                        "finish_reason": eff_finish,
                    },
                )
            )

        return fail_res
