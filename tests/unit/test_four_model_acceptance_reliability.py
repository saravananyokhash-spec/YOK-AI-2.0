"""Regression tests for cloud review severity, read-only tasks, and test coverage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from yok_ai.agent.controller import extract_task_requirements, verify_requirement_coverage
from yok_ai.agent.multi_model import run_multi_model
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import MalformedResponseError
from yok_ai.llm.registry import ModelProvider, ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    TokenUsage,
    ToolCall,
    ToolCallFunction,
)
from yok_ai.tools.base import BaseTool, ToolResult

CALC_CODE = (
    "def add(a, b):\n    return a + b\n\n"
    "def divide(a, b):\n    if b == 0:\n        raise ZeroDivisionError('zero')\n    return a / b\n"
)
CALC_TESTS = (
    "import pytest\nfrom calculator import add, divide\n\n"
    "def test_add():\n    assert add(2, 3) == 5\n\n"
    "def test_divide():\n    assert divide(6, 2) == 3\n\n"
    "def test_divide_by_zero():\n    with pytest.raises(ZeroDivisionError):\n        divide(1, 0)\n"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _call(name: str, **args) -> ChatMessage:
    return ChatMessage(
        role=Role.ASSISTANT,
        content="",
        tool_calls=[ToolCall(id=f"c_{name}", function=ToolCallFunction(name=name, arguments=args))],
    )


class _StubProvider(ModelProvider):
    def __init__(self, pid: str, *, is_cloud: bool, responses: list[str | ChatMessage]) -> None:
        self._pid = pid
        self._is_cloud = is_cloud
        self.responses = list(responses)
        self.calls: int = 0

    @property
    def provider_id(self) -> str:
        return self._pid

    @property
    def is_cloud(self) -> bool:
        return self._is_cloud

    def is_available(self) -> bool:
        return True

    def is_model_available(self, model_name: str) -> bool:
        return True

    def close(self) -> None:
        pass

    def list_models(self):
        return []

    def chat(self, request):
        self.calls += 1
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
            provider=self._pid,
            model=request.model,
            token_usage=TokenUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
        )


class _StubPytestTool(BaseTool):
    def __init__(self, outputs: list[tuple[bool, int, str]]) -> None:
        self._outputs = list(outputs)
        self.commands: list[str] = []

    @property
    def name(self) -> str:
        return "run_shell_command"

    @property
    def description(self) -> str:
        return "Isolated pytest stub"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        }

    def execute(self, arguments, context):
        self.commands.append(arguments["command"])
        ok, code, out = self._outputs.pop(0)
        return ToolResult(success=ok, output=out, metadata={"exit_code": code})


def _cloud_config() -> YokConfig:
    cfg = YokConfig()
    cfg.models.cloud.enabled = True
    cfg.models.cloud.provider = "openai"
    cfg.models.cloud.model = "gpt-6-luna"
    return cfg


def _run_with_cloud_review(tmp_path: Path, qa_payload: str | list[str], *, pytest_ok: bool = True):
    (tmp_path / "calculator.py").write_text(CALC_CODE, encoding="utf-8")
    (tmp_path / "test_calculator.py").write_text(CALC_TESTS, encoding="utf-8")
    cfg = _cloud_config()
    reg = ProviderRegistry()
    local = _StubProvider(
        "ollama",
        is_cloud=False,
        responses=[
            _call("read_file", path="calculator.py"),
            _call("read_file", path="test_calculator.py"),
            _call("run_shell_command", command="python -m pytest -q"),
            ChatMessage(role=Role.ASSISTANT, content="Inspected and tested."),
        ],
    )
    qa_list = qa_payload if isinstance(qa_payload, list) else [qa_payload]
    cloud = _StubProvider("openai", is_cloud=True, responses=qa_list)
    reg.register(local, "ollama")
    reg.register(cloud, "openai")
    pt_out = (True, 0, "3 passed in 0.05s") if pytest_ok else (False, 1, "1 failed, 2 passed")
    cmd_tool = _StubPytestTool([pt_out, pt_out])
    outcome = run_multi_model(
        "Inspect calculator.py and test_calculator.py and run pytest. "
        "Do not modify working files or existing tests.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        lambda *_: True,
        quick=True,
        local_only=False,
        cloud_review=True,
        share_files=("calculator.py",),
        command_tool=cmd_tool,
        max_steps=10,
    )
    return outcome, cloud


class TestCloudReviewSeverity:
    """Verify structured severity gating for cloud QA reviews."""

    def test_approved_advisory_review_retains_verified_status(self, tmp_path: Path) -> None:
        qa_json = json.dumps(
            {
                "summary": "Calculator implementation and tests are correct.",
                "issues": [],
                "findings": [
                    {
                        "severity": "advisory",
                        "message": "test_divide_by_zero repeats divide(1, 0) coverage.",
                    }
                ],
                "approved": True,
            }
        )
        outcome, cloud = _run_with_cloud_review(tmp_path, qa_json)
        assert cloud.calls == 1
        assert outcome.execution.is_success
        assert outcome.execution.evidence.verification_status == "VERIFIED"
        assert outcome.review_warnings == ["test_divide_by_zero repeats divide(1, 0) coverage."]

    def test_blocking_functional_finding_prevents_acceptance(self, tmp_path: Path) -> None:
        qa_json = json.dumps(
            {
                "summary": "Division bug found.",
                "issues": ["divide does not handle negative zero"],
                "findings": [
                    {"severity": "blocking_functional", "message": "Incorrect division rounding"}
                ],
                "approved": False,
            }
        )
        outcome, _ = _run_with_cloud_review(tmp_path, qa_json)
        assert not outcome.execution.is_success
        assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"

    def test_blocking_security_finding_prevents_acceptance(self, tmp_path: Path) -> None:
        qa_json = json.dumps(
            {
                "summary": "Security issue found.",
                "issues": [],
                "findings": [
                    {"severity": "blocking_security", "message": "Uses unsafe eval()"}
                ],
                "approved": False,
            }
        )
        outcome, _ = _run_with_cloud_review(tmp_path, qa_json)
        assert not outcome.execution.is_success
        assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"

    def test_contradictory_approved_true_with_blocking_finding_fails(self, tmp_path: Path) -> None:
        qa_json = json.dumps(
            {
                "summary": "Contradictory response.",
                "issues": [],
                "findings": [
                    {"severity": "unmet_requirement", "message": "Missing floating-point support"}
                ],
                "approved": True,
            }
        )
        outcome, _ = _run_with_cloud_review(tmp_path, qa_json)
        assert not outcome.execution.is_success
        assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"

    def test_invalid_or_incomplete_review_response_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "calculator.py").write_text(CALC_CODE, encoding="utf-8")
        (tmp_path / "test_calculator.py").write_text(CALC_TESTS, encoding="utf-8")
        cfg = _cloud_config()
        reg = ProviderRegistry()
        local = _StubProvider(
            "ollama",
            is_cloud=False,
            responses=[
                _call("run_shell_command", command="python -m pytest -q"),
                ChatMessage(role=Role.ASSISTANT, content="Done."),
            ],
        )
        cloud = _StubProvider("openai", is_cloud=True, responses=["not json"] * 3)
        reg.register(local, "ollama")
        reg.register(cloud, "openai")
        cmd_tool = _StubPytestTool([(True, 0, "3 passed"), (True, 0, "3 passed")])
        with pytest.raises((MalformedResponseError, ValidationError)):
            run_multi_model(
                "Inspect calculator.py and run pytest. Do not modify working files.",
                tmp_path,
                cfg,
                ModelRouter(reg, cfg),
                lambda *_: True,
                quick=True,
                local_only=False,
                cloud_review=True,
                share_files=("calculator.py",),
                command_tool=cmd_tool,
                max_steps=8,
            )

    def test_passing_cloud_review_never_invoked_when_local_runtime_fails(
        self, tmp_path: Path
    ) -> None:
        qa_json = json.dumps(
            {"summary": "Looks fine", "issues": [], "findings": [], "approved": True}
        )
        outcome, cloud = _run_with_cloud_review(tmp_path, qa_json, pytest_ok=False)
        assert cloud.calls == 0
        assert not outcome.execution.is_success


class TestReadOnlyAndCoverageObligations:
    """Verify read-only task enforcement, missing deliverables, and test coverage."""

    def test_read_only_rejects_mutations_even_when_approver_returns_true(
        self, tmp_path: Path
    ) -> None:
        calc = tmp_path / "calculator.py"
        tests = tmp_path / "test_calculator.py"
        calc.write_text(CALC_CODE, encoding="utf-8")
        tests.write_text(CALC_TESTS, encoding="utf-8")
        orig_calc, orig_tests = _sha256(calc), _sha256(tests)

        cfg = YokConfig()
        reg = ProviderRegistry()
        local = _StubProvider(
            "ollama",
            is_cloud=False,
            responses=[
                _call("read_file", path="calculator.py"),
                _call("write_file", path="calculator.py", content="def add(a, b): return 0\n"),
                _call("run_shell_command", command="python -m pytest -q"),
                ChatMessage(role=Role.ASSISTANT, content="Done."),
            ],
        )
        reg.register(local, "ollama")
        cmd_tool = _StubPytestTool([(True, 0, "3 passed"), (True, 0, "3 passed")])
        approver = Mock(return_value=True)
        outcome = run_multi_model(
            "Inspect calculator.py and run pytest. Do not modify working files or existing tests.",
            tmp_path,
            cfg,
            ModelRouter(reg, cfg),
            approver,
            quick=True,
            command_tool=cmd_tool,
            max_steps=8,
        )
        assert _sha256(calc) == orig_calc
        assert _sha256(tests) == orig_tests
        assert any(
            not r.success and "Read-only task" in (r.error or "")
            for r in outcome.execution.tool_history
        )
        assert not outcome.execution.is_success

    def test_read_only_inspection_and_testing_succeeds_with_preserved_hashes(
        self, tmp_path: Path
    ) -> None:
        calc = tmp_path / "calculator.py"
        tests = tmp_path / "test_calculator.py"
        calc.write_text(CALC_CODE, encoding="utf-8")
        tests.write_text(CALC_TESTS, encoding="utf-8")
        orig_calc, orig_tests = _sha256(calc), _sha256(tests)

        cfg = YokConfig()
        reg = ProviderRegistry()
        local = _StubProvider(
            "ollama",
            is_cloud=False,
            responses=[
                _call("read_file", path="calculator.py"),
                _call("read_file", path="test_calculator.py"),
                _call("run_shell_command", command="python -m pytest -q"),
                ChatMessage(role=Role.ASSISTANT, content="Inspected and verified."),
            ],
        )
        reg.register(local, "ollama")
        cmd_tool = _StubPytestTool([(True, 0, "3 passed"), (True, 0, "3 passed")])
        outcome = run_multi_model(
            "Inspect calculator.py and test_calculator.py and run pytest. "
            "Do not modify working files or existing tests.",
            tmp_path,
            cfg,
            ModelRouter(reg, cfg),
            lambda *_: True,
            quick=True,
            command_tool=cmd_tool,
            max_steps=8,
        )
        assert outcome.execution.is_success
        assert outcome.execution.evidence.verification_status == "VERIFIED"
        assert _sha256(calc) == orig_calc
        assert _sha256(tests) == orig_tests

    def test_missing_test_deliverable_triggers_bounded_recovery_before_cloud(
        self, tmp_path: Path
    ) -> None:
        cfg = _cloud_config()
        reg = ProviderRegistry()
        local = _StubProvider(
            "ollama",
            is_cloud=False,
            responses=[
                _call("write_file", path="calculator.py", content=CALC_CODE),
                # Tries to finish without creating test_calculator.py
                ChatMessage(role=Role.ASSISTANT, content="Created calculator.py."),
                # Recovers after bounded feedback
                _call("write_file", path="test_calculator.py", content=CALC_TESTS),
                _call("run_shell_command", command="python -m pytest -q"),
                ChatMessage(role=Role.ASSISTANT, content="All tests pass."),
            ],
        )
        qa_json = json.dumps(
            {"summary": "Approved.", "issues": [], "findings": [], "approved": True}
        )
        cloud = _StubProvider("openai", is_cloud=True, responses=[qa_json])
        reg.register(local, "ollama")
        reg.register(cloud, "openai")
        cmd_tool = _StubPytestTool([(True, 0, "3 passed"), (True, 0, "3 passed")])
        outcome = run_multi_model(
            "Create calculator.py and test_calculator.py with pytest tests. Run pytest.",
            tmp_path,
            cfg,
            ModelRouter(reg, cfg),
            lambda *_: True,
            quick=True,
            local_only=False,
            cloud_review=True,
            share_files=("calculator.py",),
            command_tool=cmd_tool,
            max_steps=12,
        )
        assert outcome.execution.final_state == AgentState.COMPLETED
        assert outcome.execution.evidence.verification_status == "VERIFIED"
        assert cloud.calls == 1

    def test_explicit_floating_point_test_coverage_obligation(self, tmp_path: Path) -> None:
        task = (
            "Create calculator.py and test_calculator.py with pytest tests covering "
            "integers and floating-point operands."
        )
        reqs = extract_task_requirements(task)
        assert "Floating-point handling" in reqs["behaviors"]

        (tmp_path / "calculator.py").write_text(CALC_CODE, encoding="utf-8")
        (tmp_path / "test_calculator.py").write_text(CALC_TESTS, encoding="utf-8")
        ev = VerificationEvidence(tests_passed=True, test_exit_code=0)
        status, unverified = verify_requirement_coverage(
            task, tmp_path, ev, execute_behavioral_checks=False
        )
        assert status == "PARTIAL"
        assert any("Floating-point handling" in u for u in unverified)

        (tmp_path / "test_calculator.py").write_text(
            CALC_TESTS + "\ndef test_float_add():\n    assert add(1.5, 2.5) == 4.0\n",
            encoding="utf-8",
        )
        status2, unverified2 = verify_requirement_coverage(
            task, tmp_path, ev, execute_behavioral_checks=False
        )
        assert status2 == "FULL"
        assert unverified2 == []
