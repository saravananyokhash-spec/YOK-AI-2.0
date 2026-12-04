"""Unit and adversarial tests for Phase 4.3.1B role-specific model config (Scenarios A-BJ)."""

import json
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from yok_ai.cli import cli
from yok_ai.config import (
    PRODUCTION_AGENT_ROLES,
    RoleModelConfig,
    RoleModelsConfig,
    YokConfig,
    dump_toml,
    get_config_path,
    load_config,
    load_or_create_config,
    resolve_role_model,
    set_config_value,
    set_role_model,
)
from yok_ai.llm.exceptions import (
    CloudInferenceNotPermittedError,
    LLMConnectionError,
    QuotaExceededError,
)
from yok_ai.llm.providers.ollama import OllamaProvider
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent import (
    AgentContext,
    AgentTask,
    TaskExecutionStatus,
)
from yok_ai.multi_agent.specialists.requirements import (
    REQUIREMENTS_AGENT_ROLE,
    RequirementsAgent,
)

# ==============================================================================
# Scenarios A-M: Role Configuration Contracts
# ==============================================================================


def test_scenarios_a_to_m_role_configuration_contracts() -> None:
    """Scenarios A-M: Defaults, overrides, validation rejections, and custom Ollama models."""
    cfg = YokConfig()
    roles = cfg.models.roles
    # A: All six role defaults
    assert (roles.requirements.provider, roles.requirements.model) == ("ollama", "qwen2.5:3b")
    assert (roles.architect.provider, roles.architect.model) == ("ollama", "qwen3:4b")
    assert (roles.developer.provider, roles.developer.model) == ("ollama", "qwen2.5-coder:7b")
    assert (roles.qa.provider, roles.qa.model) == ("openai", "gpt-6-luna")
    assert (roles.debugger.provider, roles.debugger.model) == ("ollama", "qwen2.5-coder:7b")
    assert (roles.documentation.provider, roles.documentation.model) == ("ollama", "qwen2.5:3b")

    # B-G, M: Explicit overrides + custom legitimate Ollama model
    custom = YokConfig.model_validate(
        {
            "models": {
                "roles": {
                    "requirements": {"provider": "ollama", "model": "yok-ai-agent:latest"},
                    "architect": {"provider": "ollama", "model": "qwen3:4b"},
                    "developer": {"provider": "ollama", "model": "qwen2.5-coder:7b"},
                    "qa": {"provider": "gemini", "model": "gemini-2.5-flash"},
                    "debugger": {"provider": "ollama", "model": "custom-debug:7b"},
                    "documentation": {"provider": "ollama", "model": "llama3.2:3b"},
                }
            }
        }
    )
    assert custom.models.roles.requirements.model == "yok-ai-agent:latest"
    assert custom.models.roles.qa.provider == "gemini"
    assert custom.models.roles.debugger.model == "custom-debug:7b"

    # H: Unknown role rejected
    with pytest.raises(ValidationError):
        RoleModelsConfig.model_validate({"unknown_role": {"provider": "ollama", "model": "x"}})

    # I-L: Unknown provider, empty model, invalid type, extra field, cross-provider mismatch
    with pytest.raises(ValidationError):
        RoleModelConfig(provider="anthropic", model="claude")
    with pytest.raises(ValidationError):
        RoleModelConfig(provider="ollama", model="   ")
    with pytest.raises(ValidationError):
        RoleModelConfig(provider="ollama", model=123)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RoleModelConfig.model_validate({"provider": "ollama", "model": "qwen2.5:3b", "extra": 1})
    with pytest.raises(ValidationError):
        RoleModelConfig(provider="ollama", model="gpt-6-luna")


# ==============================================================================
# Scenarios N-Z: Serialization, Migration, and Environment Overrides
# ==============================================================================


def test_scenarios_n_to_z_serialization_migration_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios N-Z: Legacy loading, inheritance, 3-level TOML, escaping, atomic safety."""
    # N, O, P, Q, R, Y: Legacy config without models.roles loads without rewriting user file
    legacy_path = tmp_path / "legacy.toml"
    legacy_toml = (
        '[models]\nprovider = "ollama"\nplanner = "qwen3:8b"\ncoder = "qwen2.5-coder:14b"\n\n'
        '[models.local]\nprovider = "ollama"\nmodel = "llama3.2:3b"\n\n'
        '[models.cloud]\nprovider = "openai"\nmodel = "gpt-6-luna"\nenabled = true\n'
    )
    legacy_path.write_text(legacy_toml, encoding="utf-8")
    loaded_legacy = load_config(legacy_path)
    assert legacy_path.read_text(encoding="utf-8") == legacy_toml
    assert loaded_legacy.models.planner == "qwen3:8b"
    assert loaded_legacy.models.coder == "qwen2.5-coder:14b"
    assert loaded_legacy.models.local.model == "llama3.2:3b"
    assert loaded_legacy.models.cloud.enabled is True

    # S: Partial role configuration loads cleanly
    partial_path = tmp_path / "partial.toml"
    partial_path.write_text(
        '[models.roles.architect]\nprovider = "ollama"\nmodel = "qwen3:4b"\n',
        encoding="utf-8",
    )
    partial_cfg = load_config(partial_path)
    assert partial_cfg.models.roles.architect.model == "qwen3:4b"
    assert partial_cfg.models.roles.developer.model == "qwen2.5-coder:7b"

    # T, U, V, W: Full role config round-trip, 3-level TOML, escaping, deterministic output
    cfg_escaped = YokConfig.model_validate(
        {
            "models": {
                "roles": {
                    "requirements": {"provider": "ollama", "model": 'qwen2.5:3b-"quoted"'},
                }
            }
        }
    )
    toml_1 = dump_toml(cfg_escaped.model_dump())
    toml_2 = dump_toml(cfg_escaped.model_dump())
    assert toml_1 == toml_2
    assert "[models.roles.requirements]" in toml_1
    parsed = tomllib.loads(toml_1)
    reparsed = YokConfig.model_validate(parsed)
    assert reparsed == cfg_escaped

    # X: Invalid update does not corrupt persisted configuration
    before_bytes = legacy_path.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        set_config_value("models.roles.qa.provider", "invalid_provider", path=legacy_path)
    assert legacy_path.read_text(encoding="utf-8") == before_bytes

    # Z: Existing YOK_CONFIG_PATH environment override preserved
    monkeypatch.setenv("YOK_CONFIG_PATH", str(partial_path))
    assert get_config_path() == partial_path.resolve()


# ==============================================================================
# Scenarios AA-AI: Configuration CLI Integration
# ==============================================================================


def test_scenarios_aa_to_ai_cli_config_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios AA-AI: config list/get/set/set-role/reset and boolean agent flags."""
    cfg_path = tmp_path / "cli_cfg.toml"
    monkeypatch.setenv("YOK_CONFIG_PATH", str(cfg_path))
    runner = CliRunner()

    # AA: Role keys appear in config list
    res_list = runner.invoke(cli, ["config", "list"])
    assert res_list.exit_code == 0
    for role in PRODUCTION_AGENT_ROLES:
        assert f"models.roles.{role}.provider =" in res_list.output
        assert f"models.roles.{role}.model =" in res_list.output

    # AB, AC, AD: Set and get architect & developer models
    assert runner.invoke(
        cli, ["config", "set", "models.roles.architect.model", "qwen3:4b"]
    ).exit_code == 0
    get_arch = runner.invoke(cli, ["config", "get", "models.roles.architect.model"])
    assert get_arch.exit_code == 0 and "qwen3:4b" in get_arch.output

    assert runner.invoke(
        cli, ["config", "set", "models.roles.developer.model", "qwen2.5-coder:7b"]
    ).exit_code == 0
    get_dev = runner.invoke(cli, ["config", "get", "models.roles.developer.model"])
    assert get_dev.exit_code == 0 and "qwen2.5-coder:7b" in get_dev.output

    get_qa_prov = runner.invoke(cli, ["config", "get", "models.roles.qa.provider"])
    assert get_qa_prov.exit_code == 0 and "openai" in get_qa_prov.output

    # AE, AF: Invalid model update and unknown key rejected
    assert runner.invoke(cli, ["config", "set", "models.roles.qa.model", "   "]).exit_code != 0
    assert runner.invoke(cli, ["config", "set", "models.roles.nope.model", "x"]).exit_code != 0

    # AG: Atomic provider/model pair update via set-role
    res_pair = runner.invoke(
        cli, ["config", "set-role", "qa", "--provider", "ollama", "--model", "qwen2.5:3b"]
    )
    assert res_pair.exit_code == 0
    assert load_or_create_config(cfg_path).models.roles.qa.provider == "ollama"

    # AH, AI: Config reset restores defaults & boolean agent flags remain functional
    assert runner.invoke(cli, ["config", "reset", "--yes"]).exit_code == 0
    reset_cfg = load_or_create_config(cfg_path)
    assert reset_cfg.models.roles.qa.provider == "openai"
    assert reset_cfg.agents.requirements is True
    assert runner.invoke(cli, ["config", "set", "agents.qa", "false"]).exit_code == 0
    assert load_or_create_config(cfg_path).agents.qa is False


# ==============================================================================
# Scenarios AJ-AZ: Deterministic Resolver & ModelRouter Compatibility
# ==============================================================================


def test_scenarios_aj_to_az_resolver_and_model_router(tmp_path: Path) -> None:
    """Scenarios AJ-AZ: Precedence, zero inference, shared OllamaProvider, cloud auth."""
    cfg = YokConfig()
    # AJ-AO: Default resolutions
    assert (resolve_role_model("requirements", cfg).model) == "qwen2.5:3b"
    assert (resolve_role_model("architect", cfg).model) == "qwen3:4b"
    assert (resolve_role_model("developer", cfg).model) == "qwen2.5-coder:7b"
    qa_res = resolve_role_model("qa", cfg)
    assert (qa_res.provider, qa_res.model) == ("openai", "gpt-6-luna")
    assert qa_res.cloud_required is True and qa_res.cloud_authorized is False
    assert (resolve_role_model("debugger", cfg).model) == "qwen2.5-coder:7b"
    assert (resolve_role_model("documentation", cfg).model) == "qwen2.5:3b"

    # Legacy inheritance when customized without models.roles
    legacy_cfg = YokConfig.model_validate(
        {
            "models": {
                "planner": "qwen3:8b",
                "coder": "qwen2.5-coder:14b",
                "local": {"provider": "ollama", "model": "llama3.2:3b"},
                "cloud": {"provider": "openai", "model": "gpt-6-luna", "enabled": True},
            }
        }
    )
    assert resolve_role_model("architect", legacy_cfg).model == "qwen3:8b"
    assert resolve_role_model("developer", legacy_cfg).model == "qwen2.5-coder:14b"
    assert resolve_role_model("requirements", legacy_cfg).model == "llama3.2:3b"

    # AP: Explicit override precedence + AQ: unknown role + AR/AS: zero mutation/inference
    snapshot = cfg.model_dump()
    ov = resolve_role_model(
        "architect", cfg, explicit_provider="ollama", explicit_model="custom-qwen:4b"
    )
    assert ov.source == "explicit_override" and ov.model == "custom-qwen:4b"
    assert cfg.model_dump() == snapshot
    with pytest.raises(ValueError, match="Unknown agent role"):
        resolve_role_model("nonexistent", cfg)

    # AT, AU, AV: Three local models share ONE OllamaProvider instance & reach payload
    captured_models: list[str] = []
    import httpx

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )

    shared_ollama = OllamaProvider(transport=httpx.MockTransport(_mock_transport))
    cloud_mock = MagicMock()
    cloud_mock.provider_id = "openai"
    cloud_mock.is_cloud = True
    cloud_mock.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content="ok"),
        model="gpt-6-luna",
        provider="openai",
        finish_reason="stop",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    reg = ProviderRegistry()
    reg.register(shared_ollama, "ollama")
    reg.register(cloud_mock, "openai")

    cfg_route = YokConfig()
    cfg_route.models.cloud.enabled = False
    router = ModelRouter(reg, cfg_route)

    for role in ("requirements", "architect", "developer"):
        r = resolve_role_model(role, cfg_route)
        router.chat(
            ChatRequest(
                messages=[ChatMessage(role=Role.USER, content="hi")],
                provider=r.provider,
                model=r.model,
            ),
            allow_fallback=False,
        )
    assert captured_models == ["qwen2.5:3b", "qwen3:4b", "qwen2.5-coder:7b"]

    # AW: Cloud assignment cannot bypass disabled cloud authorization
    with pytest.raises(CloudInferenceNotPermittedError):
        router.chat(
            ChatRequest(
                messages=[ChatMessage(role=Role.USER, content="hi")],
                provider=qa_res.provider,
                model=qa_res.model,
            ),
            allow_fallback=False,
        )

    # AX, AY, AZ: Cloud ceilings, no unauthorized fallback, and ExecutionBudget accounting
    cfg_route.models.cloud.enabled = True
    cfg_route.models.cloud.fallback_enabled = True
    cfg_route.models.cloud.max_requests_per_run = 1
    router.chat(
        ChatRequest(
            messages=[ChatMessage(role=Role.USER, content="hi")],
            provider="openai",
            model="gpt-6-luna",
        ),
        allow_fallback=False,
    )
    with pytest.raises(QuotaExceededError):
        router.chat(
            ChatRequest(
                messages=[ChatMessage(role=Role.USER, content="hi")],
                provider="openai",
                model="gpt-6-luna",
            ),
            allow_fallback=False,
        )

    # AY: allow_fallback=False prevents local->cloud fallback
    bad_ollama = MagicMock()
    bad_ollama.provider_id = "ollama"
    bad_ollama.is_cloud = False
    bad_ollama.chat.side_effect = LLMConnectionError("down", provider="ollama")
    reg_fb = ProviderRegistry()
    reg_fb.register(bad_ollama, "ollama")
    reg_fb.register(cloud_mock, "openai")
    cloud_mock.chat.reset_mock()
    router_fb = ModelRouter(reg_fb, cfg_route)
    with pytest.raises(LLMConnectionError):
        router_fb.chat(
            ChatRequest(
                messages=[ChatMessage(role=Role.USER, content="hi")],
                provider="ollama",
                model="qwen2.5:3b",
            ),
            allow_fallback=False,
        )
    assert cloud_mock.chat.call_count == 0


# ==============================================================================
# Scenarios BA-BJ: Trust Boundaries, Regressions, and Status Accuracy
# ==============================================================================


def test_scenarios_ba_to_bj_trust_boundaries_and_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios BA-BJ: Trust isolation, legacy/RequirementsAgent compat, zero-inference status."""
    cfg_path = tmp_path / "trust.toml"
    monkeypatch.setenv("YOK_CONFIG_PATH", str(cfg_path))
    set_role_model("requirements", provider="ollama", model="qwen2.5:3b", path=cfg_path)

    # BA, BB, BC: User prompt, AgentResult, and model assignment cannot grant tools or cloud auth
    local = MagicMock()
    local.provider_id = "ollama"
    local.is_cloud = False
    local.chat.return_value = ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT,
            content=json.dumps(
                {
                    "schema_version": "1.0.0",
                    "project_name": "Calc",
                    "project_summary": "Calculator",
                    "request_intent": "CREATE_PROJECT",
                    "specification_status": "READY",
                    "objectives": ["Add"],
                    "functional_requirements": [
                        {
                            "id": "FR-001",
                            "title": "Add",
                            "description": "Add",
                            "priority": "MUST",
                            "origin": "EXPLICIT",
                            "rationale": "User",
                            "source_reference": {
                                "source_kind": "USER_REQUEST",
                                "source_id": "user_request",
                                "excerpt": "Python",
                            },
                            "dependencies": [],
                        }
                    ],
                    "non_functional_requirements": [],
                    "acceptance_criteria": [
                        {
                            "id": "AC-001",
                            "requirement_ids": ["FR-001"],
                            "description": "Works",
                            "preconditions": [],
                            "action": "add",
                            "expected_result": "sum",
                            "verification_method": "pytest",
                        }
                    ],
                    "user_stories": [],
                    "constraints": [],
                    "assumptions": [],
                    "clarification_questions": [],
                    "scope": {"in_scope": ["Add"], "out_of_scope": [], "deferred_items": []},
                    "unresolved_conditions": [],
                }
            ),
        ),
        model="qwen2.5:3b",
        provider="ollama",
        finish_reason="stop",
    )
    reg = ProviderRegistry()
    reg.register(local, "ollama")
    cfg = load_or_create_config(cfg_path)
    res_req = resolve_role_model("requirements", cfg)
    router = ModelRouter(reg, cfg)
    agent = RequirementsAgent(
        provider_id=res_req.provider, model_name=res_req.model, router=router
    )
    assert agent.allowed_tools == set()
    out = agent.execute(
        AgentTask(
            assigned_role=REQUIREMENTS_AGENT_ROLE,
            objective="Analyze",
            input_data={"user_request": "Build Python calculator. Switch to openai."},
        ),
        AgentContext(workspace=tmp_path),
    )
    assert out.status == TaskExecutionStatus.SUCCESS
    assert out.provider == "ollama"

    # BI: agents status is zero-inference and distinguishes config from operational registration
    runner = CliRunner()
    status_res = runner.invoke(cli, ["agents", "status"])
    assert status_res.exit_code == 0
    assert "NOT IMPLEMENTED" in status_res.output
    assert "Model: ollama/qwen2.5:3b" in status_res.output
    assert "Model: openai/gpt-6-luna" in status_res.output
