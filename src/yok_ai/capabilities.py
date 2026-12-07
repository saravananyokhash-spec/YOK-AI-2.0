"""Unified agent registry, multi-model role capability, and runtime status resolver.

Inspects authoritative code handlers, persistent configuration, local Ollama model
availability (read-only, zero inference), effective cloud authorization policy, and
optional genuine live runtime telemetry without fabricating operational readiness.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from yok_ai.config import YokConfig, load_or_create_config, resolve_role_model
from yok_ai.llm.exceptions import LLMConnectionError, LLMTimeoutError
from yok_ai.llm.ollama import OllamaClient
from yok_ai.multi_agent.diagnostic import DiagnosticTestAgent
from yok_ai.multi_agent.registry import AgentRegistry

ReadinessStatus = Literal[
    "IMPLEMENTED",
    "CONFIGURED_ONLY",
    "DISABLED",
    "UNAVAILABLE",
    "NOT_IMPLEMENTED",
    "NOT_VERIFIED",
]

LiveExecutionState = Literal["idle", "executing"]

ImplementationLevel = Literal[
    "implemented",
    "partial_cloud_only",
    "not_implemented",
]

REPORTED_ROLE_ORDER: tuple[str, ...] = (
    "requirements",
    "architect",
    "developer",
    "debugger",
    "semantic_reviewer",
    "qa",
    "documentation",
)


class RegisteredAgentStatus(BaseModel):
    """Status of an explicitly implemented BaseAgent class / registry entry."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str
    name: str
    role: str
    kind: Literal["diagnostic", "production_specialist", "pipeline_worker"]
    implemented: bool
    registered_in_default_registry: bool
    state: str
    enabled: bool
    capabilities: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    execution_mechanism: str


class RoleCapabilityStatus(BaseModel):
    """Unified runtime and capability status for one operational or planned role."""

    model_config = ConfigDict(extra="forbid")

    role: str
    provider: str
    model: str
    role_source: str
    model_source: str
    is_cloud: bool
    implemented: bool
    implementation_level: ImplementationLevel
    config_enabled: bool
    model_available: bool | None = None
    global_cloud_enabled: bool
    effective_cloud_allowed: bool
    cloud_policy: str
    execution_mechanism: str
    live_state: LiveExecutionState = "idle"
    live_run_id: str | None = None
    readiness_status: ReadinessStatus


class LocalModelRoleGroup(BaseModel):
    """Mapping from one distinct local Ollama model to the specialized roles it serves."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "ollama"
    model: str
    installed: bool | None = None
    roles: list[str] = Field(default_factory=list)
    implemented_roles: list[str] = Field(default_factory=list)
    configured_only_roles: list[str] = Field(default_factory=list)


class SystemCapabilityReport(BaseModel):
    """Comprehensive zero-fabrication capability report shared across CLI and Studio."""

    model_config = ConfigDict(extra="forbid")

    cli_source_path: str
    local_only_enforced: bool
    global_cloud_enabled: bool
    ollama_url: str
    ollama_checked: bool
    ollama_connected: bool
    ollama_error: str | None = None
    installed_local_models: list[str] = Field(default_factory=list)
    registered_agents: list[RegisteredAgentStatus] = Field(default_factory=list)
    roles: list[RoleCapabilityStatus] = Field(default_factory=list)
    local_model_groups: list[LocalModelRoleGroup] = Field(default_factory=list)
    distinct_local_models_count: int = 0
    implemented_roles_count: int = 0
    operational_local_roles_count: int = 0
    active_run_id: str | None = None
    active_run_mode: str | None = None
    active_role: str | None = None


def _has_attr(module_path: str, symbol: str) -> bool:
    """Return True if a module imports cleanly and defines the given attribute."""
    try:
        mod = importlib.import_module(module_path)
        return hasattr(mod, symbol)
    except Exception:
        return False


def _match_ollama_model(model_name: str, installed_names: Iterable[str]) -> bool:
    """Match model name against installed Ollama tags using OllamaClient rules."""
    target = (model_name or "").strip().lower()
    if not target:
        return False
    target_base = target.split(":")[0]
    for raw in installed_names:
        cand = (raw or "").strip().lower()
        if not cand:
            continue
        if cand == target:
            return True
        if ":" not in target and cand == f"{target}:latest":
            return True
        if ":" not in target and cand.split(":")[0] == target_base:
            return True
    return False


def _probe_ollama_installed(
    ollama_url: str,
    *,
    timeout: float = 3.0,
) -> tuple[bool, list[str], str | None]:
    """Read-only probe of Ollama `/api/tags`; never executes inference."""
    client = OllamaClient(base_url=ollama_url, timeout=timeout, max_retries=0)
    try:
        infos = client.list_models()
        names = sorted(
            {
                (m.name or m.model or "").strip()
                for m in (infos or [])
                if (m.name or m.model or "").strip()
            }
        )
        return True, names, None
    except (LLMConnectionError, LLMTimeoutError, Exception) as exc:
        return False, [], str(exc)
    finally:
        client.close()


def inspect_registered_agents(
    *,
    default_registry: AgentRegistry | None = None,
) -> list[RegisteredAgentStatus]:
    """Inspect real BaseAgent classes rather than only hardcoded diagnostic stubs."""
    reg = default_registry or AgentRegistry()
    if not reg.list_agents():
        reg.register(DiagnosticTestAgent())

    items: list[RegisteredAgentStatus] = []
    for aid in reg.list_agents():
        agent = reg.get(aid)
        kind: Literal["diagnostic", "production_specialist", "pipeline_worker"] = (
            "diagnostic"
            if agent.role == "diagnostic"
            else "pipeline_worker"
            if aid == "controller-worker"
            else "production_specialist"
        )
        mech = (
            "AgentRegistry + ModelRouter diagnostic verification harness"
            if kind == "diagnostic"
            else "CentralOrchestrator BaseAgent implementation"
        )
        items.append(
            RegisteredAgentStatus(
                agent_id=agent.agent_id,
                name=agent.name,
                role=agent.role,
                kind=kind,
                implemented=True,
                registered_in_default_registry=True,
                state=agent.state.value,
                enabled=bool(agent.enabled),
                capabilities=list(agent.capabilities),
                allowed_tools=list(agent.allowed_tools),
                execution_mechanism=mech,
            )
        )

    # Check standalone specialist classes implemented on disk even if not auto-registered
    if not reg.has_agent("requirements-agent") and _has_attr(
        "yok_ai.multi_agent.specialists.requirements.agent", "RequirementsAgent"
    ):
        from yok_ai.multi_agent.specialists.requirements.contracts import (
            REQUIREMENTS_AGENT_CAPABILITY,
            REQUIREMENTS_AGENT_ID,
            REQUIREMENTS_AGENT_ROLE,
        )

        items.append(
            RegisteredAgentStatus(
                agent_id=REQUIREMENTS_AGENT_ID,
                name="Requirements Agent (Standalone Specialist Class)",
                role=REQUIREMENTS_AGENT_ROLE,
                kind="production_specialist",
                implemented=True,
                registered_in_default_registry=False,
                state="UNREGISTERED",
                enabled=True,
                capabilities=[REQUIREMENTS_AGENT_CAPABILITY],
                allowed_tools=[],
                execution_mechanism=(
                    "Standalone BaseAgent class (multi_agent.specialists.requirements); "
                    "pipeline routes requirements via RoleClient.structured(Brief)"
                ),
            )
        )
    return items


def _detect_role_implementation(role: str) -> tuple[bool, ImplementationLevel, str]:
    """Detect real handler implementation availability per role from engine modules."""
    has_run_multi = _has_attr("yok_ai.agent.multi_model", "run_multi_model")
    has_role_client = _has_attr("yok_ai.agent.multi_model", "RoleClient")

    if role == "requirements":
        has_brief = _has_attr("yok_ai.agent.multi_model", "Brief")
        has_specialist = _has_attr(
            "yok_ai.multi_agent.specialists.requirements.agent", "RequirementsAgent"
        )
        implemented = bool(has_run_multi and has_role_client and has_brief)
        mech = (
            "Multi-model pipeline (RoleClient.structured -> Brief)"
            + (" + standalone RequirementsAgent class" if has_specialist else "")
        )
        return implemented, ("implemented" if implemented else "not_implemented"), mech

    if role == "architect":
        has_planner = _has_attr("yok_ai.agent.planner", "TaskPlanner")
        implemented = bool(has_planner and has_role_client)
        mech = "Multi-model & Studio Plan pipeline (TaskPlanner -> RoleClient.chat)"
        return implemented, ("implemented" if implemented else "not_implemented"), mech

    if role == "developer":
        has_react = _has_attr("yok_ai.agent.controller", "ReActAgent")
        has_worker = _has_attr("yok_ai.agent.multi_model", "_ControllerWorkerAgent")
        implemented = bool(has_run_multi and has_role_client and has_react and has_worker)
        mech = (
            "Multi-model & Studio Build pipeline "
            "(_ControllerWorkerAgent / ReActAgent / candidate-first)"
        )
        return implemented, ("implemented" if implemented else "not_implemented"), mech

    if role == "debugger":
        has_react = _has_attr("yok_ai.agent.controller", "ReActAgent")
        has_role_cls = _has_attr("yok_ai.agent.multi_model", "RoleClient")
        implemented = bool(has_run_multi and has_role_cls and has_react)
        mech = (
            "Multi-model & Studio Build pipeline "
            "(debugger-routed repair, recovery & candidate-first)"
        )
        return implemented, ("implemented" if implemented else "not_implemented"), mech

    if role == "semantic_reviewer":
        has_review = _has_attr("yok_ai.agent.multi_model", "CompletenessReview")
        implemented = bool(has_run_multi and has_role_client and has_review)
        mech = (
            "Multi-model bounded completeness review "
            "(CompletenessReview via RoleClient.structured)"
        )
        return implemented, ("implemented" if implemented else "not_implemented"), mech

    if role == "qa":
        has_review_schema = _has_attr("yok_ai.agent.multi_model", "Review")
        has_qa_agent = _has_attr("yok_ai.multi_agent.specialists.qa.agent", "QAAgent")
        if has_qa_agent:
            return True, "implemented", "Standalone QAAgent specialist"
        if has_run_multi and has_review_schema:
            return (
                True,
                "partial_cloud_only",
                "Optional CLI --cloud-review --share-file advisory gate only (no local QA agent)",
            )
        return False, "not_implemented", "Not implemented"

    if role == "documentation":
        has_doc_agent = _has_attr(
            "yok_ai.multi_agent.specialists.documentation.agent", "DocumentationAgent"
        )
        if has_doc_agent:
            return True, "implemented", "Standalone DocumentationAgent specialist"
        return (
            False,
            "not_implemented",
            "None implemented (config slot & requirements Brief.documentation field only)",
        )

    return False, "not_implemented", "No role handler found"


def build_system_capability_report(
    config: YokConfig | None = None,
    *,
    local_only: bool = True,
    check_ollama: bool = True,
    ollama_connected: bool | None = None,
    installed_models: Iterable[str] | None = None,
    ollama_error: str | None = None,
    ollama_url_override: str | None = None,
    live_telemetry: dict[str, Any] | None = None,
    default_registry: AgentRegistry | None = None,
) -> SystemCapabilityReport:
    """Resolve authoritative agent/role/model capabilities without inventing state."""
    cfg = config or load_or_create_config()
    ollama_url = (
        ollama_url_override or getattr(cfg.models, "ollama_url", None) or "http://127.0.0.1:11434"
    ).strip()
    global_cloud_enabled = bool(getattr(cfg.models.cloud, "enabled", False))

    probed_checked = bool(check_ollama)
    probed_connected = False
    probed_models: list[str] = []
    probed_error: str | None = ollama_error

    if ollama_connected is not None or installed_models is not None:
        probed_checked = True
        probed_connected = bool(ollama_connected)
        probed_models = sorted(
            {(m or "").strip() for m in (installed_models or []) if (m or "").strip()}
        )
    elif check_ollama:
        probed_connected, probed_models, probed_error = _probe_ollama_installed(ollama_url)

    live = live_telemetry or {}
    raw_active_role = str(live.get("active_role") or "").strip().lower() or None
    active_run_id = str(live.get("run_id") or "").strip() or None
    active_run_mode = str(live.get("mode") or "").strip() or None

    registered = inspect_registered_agents(default_registry=default_registry)

    roles_status: list[RoleCapabilityStatus] = []
    for role_name in REPORTED_ROLE_ORDER:
        if role_name == "semantic_reviewer":
            base_res = resolve_role_model("developer", cfg)
            provider = base_res.provider
            model = base_res.model
            role_source = "derived_from:developer"
            model_source = base_res.source
            config_enabled = bool(getattr(cfg.agents, "developer", True))
        else:
            res = resolve_role_model(role_name, cfg)
            provider = res.provider
            model = res.model
            role_source = "config"
            model_source = res.source
            config_enabled = bool(getattr(cfg.agents, role_name, False))

        is_cloud = provider in ("openai", "gemini")
        implemented, impl_level, mechanism = _detect_role_implementation(role_name)

        effective_cloud_allowed = bool(
            is_cloud and global_cloud_enabled and not local_only
        )
        if not is_cloud:
            cloud_policy = "local-only (cloud prohibited)"
        elif not global_cloud_enabled:
            cloud_policy = "cloud prohibited (models.cloud.enabled=false)"
        elif local_only:
            cloud_policy = (
                "cloud prohibited in local-only mode "
                "(global models.cloud.enabled=true; requires --cloud-review)"
            )
        else:
            cloud_policy = "cloud review authorized (--cloud-review)"

        model_available: bool | None = None
        if not is_cloud and probed_checked and probed_connected:
            model_available = _match_ollama_model(model, probed_models)

        if not implemented:
            readiness: ReadinessStatus = "NOT_IMPLEMENTED"
        elif not config_enabled:
            readiness = "DISABLED"
        elif is_cloud and not effective_cloud_allowed:
            readiness = "UNAVAILABLE"
        elif is_cloud or not probed_checked:
            readiness = "NOT_VERIFIED"
        elif not probed_connected or model_available is False:
            readiness = "UNAVAILABLE"
        else:
            readiness = "IMPLEMENTED"

        is_live = bool(
            active_run_id and raw_active_role == role_name and implemented and config_enabled
        )
        roles_status.append(
            RoleCapabilityStatus(
                role=role_name,
                provider=provider,
                model=model,
                role_source=role_source,
                model_source=model_source,
                is_cloud=is_cloud,
                implemented=implemented,
                implementation_level=impl_level,
                config_enabled=config_enabled,
                model_available=model_available,
                global_cloud_enabled=global_cloud_enabled,
                effective_cloud_allowed=effective_cloud_allowed,
                cloud_policy=cloud_policy,
                execution_mechanism=mechanism,
                live_state="executing" if is_live else "idle",
                live_run_id=active_run_id if is_live else None,
                readiness_status=readiness,
            )
        )

    local_groups_map: dict[str, LocalModelRoleGroup] = {}
    for item in roles_status:
        if item.is_cloud:
            continue
        grp = local_groups_map.get(item.model)
        if grp is None:
            grp = LocalModelRoleGroup(
                provider=item.provider,
                model=item.model,
                installed=item.model_available,
            )
            local_groups_map[item.model] = grp
        grp.roles.append(item.role)
        if item.implemented:
            grp.implemented_roles.append(item.role)
        else:
            grp.configured_only_roles.append(item.role)

    local_groups = list(local_groups_map.values())
    implemented_roles_count = sum(1 for r in roles_status if r.implemented)
    operational_local_count = sum(
        1 for r in roles_status if not r.is_cloud and r.readiness_status == "IMPLEMENTED"
    )

    return SystemCapabilityReport(
        cli_source_path=str((Path(__file__).resolve().parent / "cli.py").resolve()),
        local_only_enforced=local_only,
        global_cloud_enabled=global_cloud_enabled,
        ollama_url=ollama_url,
        ollama_checked=probed_checked,
        ollama_connected=probed_connected,
        ollama_error=probed_error,
        installed_local_models=probed_models,
        registered_agents=registered,
        roles=roles_status,
        local_model_groups=local_groups,
        distinct_local_models_count=len(local_groups),
        implemented_roles_count=implemented_roles_count,
        operational_local_roles_count=operational_local_count,
        active_run_id=active_run_id,
        active_run_mode=active_run_mode,
        active_role=raw_active_role,
    )


def format_readiness_label(role_status: RoleCapabilityStatus) -> str:
    """Return human-readable readiness status string following capability rules."""
    if role_status.live_state == "executing":
        return "EXECUTING"
    if not role_status.implemented:
        return "NOT IMPLEMENTED (configured only)"
    if not role_status.config_enabled:
        return "DISABLED"
    if role_status.implementation_level == "partial_cloud_only":
        if role_status.effective_cloud_allowed:
            return "CLOUD GATE ONLY (NOT VERIFIED)"
        return "UNAVAILABLE (cloud review only; prohibited in local-only mode)"
    if role_status.readiness_status == "IMPLEMENTED":
        return "IMPLEMENTED"
    if role_status.readiness_status == "NOT_VERIFIED":
        return "NOT VERIFIED"
    if role_status.model_available is False:
        return "UNAVAILABLE (model missing locally)"
    return "UNAVAILABLE (Ollama unreachable)"
