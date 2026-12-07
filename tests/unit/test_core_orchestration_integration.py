"""Focused regression tests for CentralOrchestrator CLI integration and recovery."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

from click.testing import CliRunner

from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.multi_model import run_multi_model
from yok_ai.agent.planner import TaskPlan
from yok_ai.agent.state import AgentState
from yok_ai.cli import cli
from yok_ai.config import YokConfig
from yok_ai.llm.client import LLMClient
from yok_ai.llm.registry import ModelProvider, ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    TokenUsage,
    ToolCall,
    ToolCallFunction,
)
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer


def _call(name: str, **args) -> ChatMessage:
    return ChatMessage(
        role=Role.ASSISTANT,
        content="",
        tool_calls=[ToolCall(id=f"c_{name}", function=ToolCallFunction(name=name, arguments=args))],
    )


class _ScriptedProvider(ModelProvider):
    def __init__(self, responses: list[str | ChatMessage]) -> None:
        self.responses = list(responses)
        self.requests = []

    @property
    def provider_id(self) -> str:
        return "ollama"

    @property
    def is_cloud(self) -> bool:
        return False

    def is_available(self) -> bool:
        return True

    def is_model_available(self, model_name: str) -> bool:
        return True

    def list_models(self):
        return []

    def close(self) -> None:
        pass

    def chat(self, request):
        self.requests.append(request)
        item = (
            self.responses.pop(0)
            if self.responses
            else ChatMessage(role=Role.ASSISTANT, content="Done.")
        )
        msg = (
            item
            if isinstance(item, ChatMessage)
            else ChatMessage(role=Role.ASSISTANT, content=item)
        )
        return ChatResponse(
            message=msg,
            provider="ollama",
            model=request.model,
            token_usage=TokenUsage(prompt_tokens=15, completion_tokens=15, total_tokens=30),
        )


class _StubClient(LLMClient):
    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)

    def chat(self, request):
        return self._responses.pop(0)

    def list_models(self):
        return []

    def is_model_available(self, model_name: str) -> bool:
        return True

    def close(self) -> None:
        pass


def test_cli_invokes_central_orchestrator_and_dependent_units(tmp_path: Path, monkeypatch) -> None:
    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _ScriptedProvider(
        [
            _call("write_file", path="models.py", content="class Student:\n    pass\n"),
            _call(
                "write_file",
                path="main.py",
                content="from models import Student\n\ndef run():\n    return Student()\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg.register(provider, "ollama")
    monkeypatch.setattr("yok_ai.mvp_cli.create_default_registry", lambda _cfg: reg)
    monkeypatch.setattr("yok_ai.mvp_cli.load_config", lambda: cfg)

    res = CliRunner().invoke(
        cli,
        [
            "run",
            "--multi-model",
            "--local-only",
            "--quick",
            "--workspace",
            str(tmp_path),
            "Create models.py and main.py.",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "[Orchestrator]" in res.output
    assert (tmp_path / "models.py").is_file()
    assert (tmp_path / "main.py").is_file()


def test_stalled_assignment_and_missing_dependency_recovery_preserve_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: TaskPlan(
            objective="Build student app",
            required_files=["models.py", "main.py"],
            steps=["Create models.py", "Create main.py"],
            verification_criteria=[],
        ),
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _ScriptedProvider(
        [
            # Brief
            '{"requirements":["models","main"],"test_cases":["none"],"documentation":"README"}',
            # Unit 1 (models.py) stalls without writing
            ChatMessage(role=Role.ASSISTANT, content="Working on it."),
            ChatMessage(role=Role.ASSISTANT, content="Working on it."),
            # Unit 2 (main.py) creates main.py importing missing storage module
            _call(
                "write_file",
                path="main.py",
                content="from storage import load\n\ndef run():\n    return load()\n",
            ),
            # Recovery unit 1 creates missing planned models.py
            _call("write_file", path="models.py", content="class Student:\n    pass\n"),
            # Dependency recovery unit creates missing local storage.py
            _call("write_file", path="storage.py", content="def load():\n    return []\n"),
            ChatMessage(role=Role.ASSISTANT, content="Completed."),
        ]
    )
    reg.register(provider, "ollama")
    outcome = run_multi_model(
        "Build a student system.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=12,
    )
    assert outcome.orchestration is not None
    assert outcome.orchestration["dispatch_count"] >= 2
    assert (tmp_path / "models.py").is_file()
    assert (tmp_path / "main.py").is_file()
    assert (tmp_path / "storage.py").is_file()
    assert outcome.budget["provider_attempts"] == len(provider.requests)


def test_incomplete_dependency_project_cannot_be_verified(tmp_path: Path) -> None:
    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _ScriptedProvider(
        [
            _call(
                "write_file",
                path="main.py",
                content="from missing_local_mod import helper\n\ndef run():\n    return helper()\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg.register(provider, "ollama")
    outcome = run_multi_model(
        "Create main.py.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=6,
    )
    assert outcome.execution.evidence.verification_status not in ("VERIFIED", "STATICALLY_VERIFIED")


def test_repeated_identical_edit_triggers_different_repair_strategy(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    client = _StubClient(
        [
            ChatResponse(
                message=_call("read_file", path="app.py"),
                done=True,
            ),
            ChatResponse(
                message=_call(
                    "edit_file",
                    path="app.py",
                    target="return a - b",
                    replacement="return a - b",
                ),
                done=True,
            ),
            ChatResponse(
                message=_call(
                    "edit_file",
                    path="app.py",
                    target="return a - b",
                    replacement="return a - b",
                ),
                done=True,
            ),
            ChatResponse(
                message=_call(
                    "edit_file",
                    path="app.py",
                    target="return a - b",
                    replacement="return a + b",
                ),
                done=True,
            ),
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="Repaired."),
                done=True,
            ),
        ]
    )
    agent = ReActAgent(
        client=client,
        registry=create_default_registry(authorizer=AllowAllAuthorizer()),
        workspace=tmp_path,
        max_steps=8,
    )
    res = agent.run("Fix add in app.py.")
    assert res.final_state == AgentState.COMPLETED
    assert "return a + b" in target.read_text(encoding="utf-8")
    tool_msgs = [m.content for m in agent.context.messages if m.role == Role.TOOL]
    assert any("Repeated identical_edit rejected" in msg for msg in tool_msgs)


def test_token_repeat_error_classified_and_recovered_with_fresh_context(tmp_path: Path) -> None:
    import httpx

    from yok_ai.llm.exceptions import TokenRepeatError
    from yok_ai.llm.ollama import OllamaClient
    from yok_ai.multi_agent.failure import FailureCategory, classify_failure

    resp = httpx.Response(500, json={"error": "prediction aborted, token repeat limit reached"})
    client = OllamaClient()
    try:
        try:
            client._handle_http_status(resp)
            raise AssertionError("Expected TokenRepeatError")
        except TokenRepeatError as exc:
            cls = classify_failure(exc)
            assert cls.category == FailureCategory.TOKEN_REPEAT
            assert cls.is_retry_eligible is True
    finally:
        client.close()

    class _RepeatThenRecoverProvider(_ScriptedProvider):
        def chat(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                raise TokenRepeatError(
                    "Server error HTTP 500: prediction aborted, token repeat limit reached",
                    status_code=500,
                )
            return super().chat(request)

    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _RepeatThenRecoverProvider(
        [
            _call("write_file", path="student.py", content="class Student:\n    pass\n"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg.register(provider, "ollama")
    diagnostics: list[dict] = []

    def obs(_state, data):
        if "generation_diagnostic" in data:
            diagnostics.append(data["generation_diagnostic"])

    outcome = run_multi_model(
        "Create student.py.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
        observer=obs,
    )
    assert outcome.execution.final_state == AgentState.COMPLETED
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert outcome.orchestration["token_repeat_recoveries"] == 1
    assert (tmp_path / "student.py").is_file()
    assert provider.requests[1].options.get("repeat_penalty") == 1.15
    # Destructive tools filtered out when not requested
    tool_names = {t.function.name for t in (provider.requests[1].tools or [])}
    assert "delete_file" not in tool_names
    assert any(d.get("provider_error") and "repeat" in d["provider_error"] for d in diagnostics)
    assert any(
        d.get("prompt_tokens") == 15 and d.get("completion_tokens") == 15 for d in diagnostics
    )



def test_fresh_creation_with_repair_language_and_approved_plan(tmp_path):
    cfg = YokConfig()
    providers = ProviderRegistry()
    client = _ScriptedProvider([
        _call("write_file", path="guide.txt", content="Instructions for diagnosing errors."),
        ChatMessage(role=Role.ASSISTANT, content="Created guide.txt."),
    ])
    providers.register(client, "ollama")
    objective = "Please create a guide to debug failures."
    result = run_multi_model(
        objective + "\nApproved plan notes: Repair only obsolete.py after the traceback.",
        tmp_path, cfg, ModelRouter(providers, cfg), Mock(return_value=True),
        original_objective=objective, approved_files=("guide.txt",), quick=True, max_steps=5,
    )
    assert (tmp_path / "guide.txt").read_text() == "Instructions for diagnosing errors."
    assert result.routes[0]["role"] == "developer"
    assert not (tmp_path / "obsolete.py").exists()


def test_rejected_creation_stops_before_reading_absent_artifact(tmp_path):
    from yok_ai.tools.mvp import create_mvp_registry

    registry = create_mvp_registry(Mock(return_value=False), None)
    registry.enforce_existing_only = True
    registry.authorized_artifacts = {"existing.txt"}
    client = _StubClient([
        ChatResponse(message=_call("write_file", path="outside.txt", content="bad")),
        ChatResponse(message=_call("read_file", path="outside.txt")),
    ])
    result = ReActAgent(
        client, registry, tmp_path, max_steps=4, enable_planning=False, checkpoint_enabled=False,
    ).run("Repair only existing.txt")
    assert result.final_state == AgentState.BLOCKED
    assert result.evidence.authorization_blocked
    assert not (tmp_path / "outside.txt").exists()
    assert not any(r.tool_name == "read_file" for r in result.tool_history)



def test_invalid_dom_cannot_be_promoted_to_generated_with_warnings(tmp_path):
    cfg = YokConfig()
    providers = ProviderRegistry()
    providers.register(_ScriptedProvider([
        _call("write_file", path="ui.js",
              content="document.document.getElementById('notice').textContent = 'Ready';"),
        ChatMessage(role=Role.ASSISTANT, content="The script is complete."),
    ]), "ollama")
    (tmp_path / "index.html").write_text('<p id="notice"></p><script src="ui.js"></script>')
    outcome = run_multi_model(
        "Create ui.js to display Ready in the notice element.", tmp_path, cfg,
        ModelRouter(providers, cfg), Mock(return_value=True), quick=True, max_steps=4,
    )
    assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert "invalid native Document access" in outcome.execution.final_message
