"""Provider registry and model routing engine for hybrid local/cloud inference."""

import logging
from threading import RLock
from typing import Any

from yok_ai.execution_control import active_execution
from yok_ai.llm.client import ModelProvider
from yok_ai.llm.exceptions import (
    AuthenticationError,
    CloudInferenceNotPermittedError,
    InvalidModelError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    QuotaExceededError,
    TokenExhaustionError,
    sanitize_secret,
)
from yok_ai.llm.providers.gemini import GeminiProvider
from yok_ai.llm.providers.ollama import OllamaProvider
from yok_ai.llm.providers.openai import OpenAIProvider
from yok_ai.llm.schemas import ChatRequest, ChatResponse, ModelInfo

logger = logging.getLogger("yok_ai.llm.registry")


class ProviderRegistry:
    """Registry maintaining active LLM model providers."""

    def __init__(self) -> None:
        """Initialize an empty provider registry."""
        self._providers: dict[str, ModelProvider] = {}

    def register(self, provider: ModelProvider, provider_id: str | None = None) -> None:
        """Register a provider instance.

        Args:
            provider: ModelProvider instance.
            provider_id: Optional custom provider identifier. Defaults to provider.provider_id.
        """
        pid = (provider_id or provider.provider_id).strip().lower()
        if not pid:
            raise ValueError("Provider ID cannot be empty.")
        self._providers[pid] = provider
        logger.debug("Registered provider '%s' (cloud=%s)", pid, provider.is_cloud)

    def unregister(self, provider_id: str) -> None:
        """Unregister a provider instance."""
        pid = provider_id.strip().lower()
        if pid in self._providers:
            del self._providers[pid]

    def get(self, provider_id: str) -> ModelProvider:
        """Lookup a registered provider by identifier.

        Args:
            provider_id: Identifier of the provider (e.g. 'ollama', 'gemini', 'openai').

        Returns:
            ModelProvider instance.

        Raises:
            InvalidModelError: If provider is not registered.
        """
        pid = provider_id.strip().lower()
        if pid not in self._providers:
            registered = ", ".join(sorted(self._providers.keys())) or "none"
            raise InvalidModelError(
                model_name="",
                provider=pid,
                message=f"Provider '{pid}' is not registered. Available providers: {registered}",
            )
        return self._providers[pid]

    def has_provider(self, provider_id: str) -> bool:
        """Check if a provider identifier is registered."""
        return provider_id.strip().lower() in self._providers

    def list_providers(self) -> list[str]:
        """Return list of registered provider identifiers."""
        return sorted(self._providers.keys())

    def list_all_models(self) -> dict[str, list[ModelInfo]]:
        """Query models across all registered providers."""
        results: dict[str, list[ModelInfo]] = {}
        for pid, provider in self._providers.items():
            try:
                results[pid] = provider.list_models()
            except Exception as exc:
                logger.debug("Failed to list models for provider '%s': %s", pid, exc)
                results[pid] = []
        return results

    def check_status(self) -> dict[str, dict[str, Any]]:
        """Check availability status across all providers with zero billable inference."""
        status: dict[str, dict[str, Any]] = {}
        for pid, provider in self._providers.items():
            avail = False
            err_msg: str | None = None
            try:
                avail = provider.is_available()
            except Exception as exc:
                err_msg = str(exc)
            status[pid] = {
                "available": avail,
                "is_cloud": provider.is_cloud,
                "error": err_msg,
            }
        return status

    def close_all(self) -> None:
        """Close resources for all registered providers."""
        for provider in self._providers.values():
            try:
                provider.close()
            except Exception as exc:
                logger.debug("Error closing provider '%s': %s", provider.provider_id, exc)


def create_default_registry(
    config: Any = None,
    ollama_provider: ModelProvider | None = None,
    gemini_provider: ModelProvider | None = None,
    openai_provider: ModelProvider | None = None,
) -> ProviderRegistry:
    """Create and populate a standard ProviderRegistry.

    Args:
        config: Optional AppConfig for configuring providers.
        ollama_provider: Optional injected Ollama provider.
        gemini_provider: Optional injected Gemini provider.
        openai_provider: Optional injected OpenAI provider.

    Returns:
        Configured ProviderRegistry.
    """
    registry = ProviderRegistry()

    # 1. Ollama (local)
    if ollama_provider is not None:
        registry.register(ollama_provider, "ollama")
    else:
        url = "http://127.0.0.1:11434"
        if config and hasattr(config, "models") and hasattr(config.models, "ollama_url"):
            url = str(config.models.ollama_url)
        registry.register(OllamaProvider(base_url=url), "ollama")

    # 2. Gemini (cloud)
    if gemini_provider is not None:
        registry.register(gemini_provider, "gemini")
    else:
        registry.register(GeminiProvider(), "gemini")

    # 3. OpenAI (cloud)
    if openai_provider is not None:
        registry.register(openai_provider, "openai")
    else:
        registry.register(OpenAIProvider(), "openai")

    return registry


class ModelRouter:
    """Routes requests between local and cloud providers with policy enforcement."""

    def __init__(self, registry: ProviderRegistry, config: Any = None) -> None:
        """Initialize the model router.

        Args:
            registry: ProviderRegistry instance.
            config: Optional configuration instance.
        """
        self._registry = registry
        self._config = config
        self._cloud_requests_count = 0
        self._restored_cloud_runs: dict[str, int] = {}
        self._run_cloud_usage: dict[str, int] = {}
        self._budget_lock = RLock()
        self._execution_control = None

    @property
    def registry(self) -> ProviderRegistry:
        """Return the underlying provider registry."""
        return self._registry

    @property
    def cloud_requests_count(self) -> int:
        """Return the count of cloud inference requests made in this session."""
        return self._cloud_requests_count

    def reset_cloud_count(self) -> None:
        """Reset the session cloud inference counter."""
        if self._execution_control is not None or active_execution.get() is not None:
            raise PermissionError("Cloud counters cannot reset during a workflow")
        with self._budget_lock:
            self._cloud_requests_count = 0
            self._restored_cloud_runs.clear()
            self._run_cloud_usage.clear()

    def restore_cloud_requests(self, run_id: str, consumed_count: int) -> None:
        """Idempotently restore previously consumed cloud requests for a resumed run."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id cannot be empty")
        if type(consumed_count) is not int or consumed_count < 0:
            raise ValueError("consumed_count must be a non-negative integer")
        clean_run_id = run_id.strip()
        with self._budget_lock:
            already_accounted = max(
                self._restored_cloud_runs.get(clean_run_id, 0),
                self._run_cloud_usage.get(clean_run_id, 0),
            )
            if consumed_count > already_accounted:
                self._cloud_requests_count += consumed_count - already_accounted
                self._restored_cloud_runs[clean_run_id] = consumed_count
                self._run_cloud_usage[clean_run_id] = consumed_count
            elif clean_run_id not in self._restored_cloud_runs:
                self._restored_cloud_runs[clean_run_id] = already_accounted

    def route(
        self,
        model: str | None = None,
        provider: str | None = None,
        is_cloud: bool | None = None,
    ) -> tuple[ModelProvider, str]:
        """Resolve the target provider and model, enforcing cloud consent and limits.

        Args:
            model: Optional model name.
            provider: Optional provider identifier.
            is_cloud: Optional flag indicating cloud preference.

        Returns:
            Tuple of (resolved ModelProvider, resolved model string).

        Raises:
            CloudInferenceNotPermittedError: If cloud inference is requested but disabled.
            QuotaExceededError: If the per-run cloud request limit has been exceeded.
            InvalidModelError: If the target provider is not registered.
        """
        target_provider_id = (provider or "").strip().lower()

        # 1. Infer provider from explicit provider name or model name prefix
        if not target_provider_id and model:
            m_lower = model.lower()
            if m_lower.startswith("gemini"):
                target_provider_id = "gemini"
            elif m_lower.startswith(("gpt-", "o1", "o3", "text-embedding")):
                target_provider_id = "openai"
            elif m_lower.startswith(("qwen", "llama", "deepseek", "mistral", "phi")):
                target_provider_id = "ollama"

        # 2. Infer provider from is_cloud preference or configuration
        if not target_provider_id:
            if is_cloud is True:
                if self._config and hasattr(self._config.models, "cloud"):
                    target_provider_id = self._config.models.cloud.provider
                else:
                    target_provider_id = "gemini"
            else:
                if self._config and hasattr(self._config.models, "local"):
                    target_provider_id = self._config.models.local.provider
                elif self._config and hasattr(self._config.models, "provider"):
                    target_provider_id = self._config.models.provider
                else:
                    target_provider_id = "ollama"

        prov = self._registry.get(target_provider_id)

        # 3. Resolve target model name
        target_model = (model or "").strip()
        if not target_model:
            if prov.is_cloud:
                if self._config and hasattr(self._config.models, "cloud"):
                    target_model = self._config.models.cloud.model
                else:
                    target_model = "gemini-2.5-flash"
            else:
                if self._config and hasattr(self._config.models, "local"):
                    target_model = self._config.models.local.model
                elif self._config and hasattr(self._config.models, "coder"):
                    target_model = self._config.models.coder
                else:
                    target_model = "qwen2.5:3b"

        # 4. Strict security gate for cloud inference
        if prov.is_cloud:
            cloud_enabled = False
            max_requests = 10

            if self._config and hasattr(self._config.models, "cloud"):
                cloud_enabled = getattr(self._config.models.cloud, "enabled", False)
                max_requests = getattr(self._config.models.cloud, "max_requests_per_run", 10)

            if not cloud_enabled:
                raise CloudInferenceNotPermittedError(
                    f"Cloud inference via '{target_provider_id}' is disabled by policy. "
                    "To permit cloud requests, set models.cloud.enabled = true.",
                    provider=target_provider_id,
                    model=target_model,
                )

            if self._cloud_requests_count >= max_requests:
                raise QuotaExceededError(
                    f"Per-run cloud request limit exceeded ({max_requests} requests allowed).",
                    provider=target_provider_id,
                    model=target_model,
                    status_code=429,
                )

        return prov, target_model

    def chat(self, request: ChatRequest, allow_fallback: bool = True) -> ChatResponse:
        """Route and execute a chat completion request with optional bounded fallback.

        Args:
            request: Validated ChatRequest.
            allow_fallback: Whether to attempt fallback if the local provider fails.

        Returns:
            Validated ChatResponse from selected provider.
        """
        prov, target_model = self.route(
            model=request.model,
            provider=request.provider,
        )

        req = request.model_copy(
            update={"model": target_model, "provider": prov.provider_id}
        )

        if prov.is_cloud:
            return self._chat_cloud(req)

        # Local execution path
        try:
            return self._invoke_provider(prov, req)
        except (LLMConnectionError, LLMTimeoutError) as exc:
            if not allow_fallback:
                raise

            # Check if fallback is permitted and configured
            fallback_enabled = False
            cloud_enabled = False
            cloud_provider_id = "gemini"
            cloud_model = "gemini-2.5-flash"

            if self._config and hasattr(self._config.models, "cloud"):
                fallback_enabled = getattr(self._config.models.cloud, "fallback_enabled", False)
                cloud_enabled = getattr(self._config.models.cloud, "enabled", False)
                cloud_provider_id = getattr(self._config.models.cloud, "provider", "gemini")
                cloud_model = getattr(self._config.models.cloud, "model", "gemini-2.5-flash")

            if not (fallback_enabled and cloud_enabled):
                raise

            logger.warning(
                "Local provider '%s' failed (%s). Attempting authorized fallback to "
                "cloud provider '%s' with model '%s'.",
                prov.provider_id,
                type(exc).__name__,
                cloud_provider_id,
                cloud_model,
            )

            cloud_prov, cloud_m = self.route(
                model=cloud_model,
                provider=cloud_provider_id,
                is_cloud=True,
            )
            cloud_req = request.model_copy(
                update={"model": cloud_m, "provider": cloud_prov.provider_id}
            )
            return self._chat_cloud(cloud_req)

    def _chat_cloud(self, request: ChatRequest) -> ChatResponse:
        """Reserve every attempt before dispatch; providers never retry internally."""
        cloud = self._config.models.cloud
        request = request.model_copy(update={
            "max_tokens": min(request.max_tokens or cloud.max_output_tokens,
                              cloud.max_output_tokens),
            "timeout_seconds": min(request.timeout_seconds or cloud.timeout_seconds,
                                   cloud.timeout_seconds),
        })
        for attempt in range(cloud.max_retries + 1):
            with self._budget_lock:
                provider, _ = self.route(model=request.model, provider=request.provider)
            try:
                return self._invoke_provider(provider, request, retry=attempt > 0)
            except LLMError as exc:
                # Token recovery belongs to the agent, which must increase its budget.
                if (isinstance(exc, (TokenExhaustionError, AuthenticationError,
                                     CloudInferenceNotPermittedError, QuotaExceededError))
                        or exc.status_code in {401, 403} or not exc.retryable):
                    raise
                if attempt >= cloud.max_retries:
                    raise
                with self._budget_lock:
                    if self._cloud_requests_count >= cloud.max_requests_per_run:
                        raise
        raise AssertionError("Unreachable cloud retry state")


    def _invoke_provider(self, provider, request, *, retry=False):
        """One actual attempt: reserve workflow and cloud capacity before invocation."""
        control = active_execution.get() or self._execution_control
        event = None
        with self._budget_lock:
            # Recheck current policy immediately before every actual attempt.
            self.route(model=request.model, provider=request.provider)
            if control is not None:
                request, event = control.reserve_provider(self, request, retry=retry)
            if provider.is_cloud:
                self._cloud_requests_count += 1
                run_id = getattr(control, "run_id", None)
                if isinstance(run_id, str) and run_id.strip():
                    clean_rid = run_id.strip()
                    self._run_cloud_usage[clean_rid] = (
                        self._run_cloud_usage.get(clean_rid, 0) + 1
                    )
        try:
            response = provider.chat(request)
        except BaseException as exc:
            if control is not None:
                control.finish_provider(event, getattr(exc, "token_usage", None))
            raise
        if control is not None:
            if isinstance(response.raw_response, dict):
                provider_id = response.raw_response.get("id")
                if isinstance(provider_id, str):
                    event["provider_request_id"] = sanitize_secret(provider_id)[:200]
            control.finish_provider(event, response.token_usage)
            control.check()
        return response
