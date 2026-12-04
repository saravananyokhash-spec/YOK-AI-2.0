"""Regression tests for Phase 3.6.1: Source extraction, bounded correction, and readiness (A-W)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from yok_ai.cli import cli
from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import LLMConnectionError, LLMTimeoutError, QuotaExceededError
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent import AtomicCheckpointStore, WorkflowState
from yok_ai.multi_agent.diagnostic_cli import _check_ollama_readiness
from yok_ai.multi_agent.diagnostic_safety import (
    DiagnosticSafetyError,
    SourceExtractionError,
    extract_python_source,
    validate_calculator_source,
    validate_calculator_tests,
)
from yok_ai.multi_agent.diagnostic_workflows import (
    run_calculator_diagnostic,
    run_collaboration_diagnostic,
)
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status

_CALC_PY = (
    "def add(a, b):\n    return a + b\n\n"
    "def subtract(a, b):\n    return a - b\n\n"
    "def multiply(a, b):\n    return a * b\n\n"
    "def divide(a, b):\n    if b == 0:\n        raise ZeroDivisionError('zero')\n    return a / b\n"
)

_TEST_PY = (
    "import pytest\n"
    "from calculator import add, subtract, multiply, divide\n\n"
    "def test_1(): assert add(1, 2) == 3\n"
    "def test_2(): assert add(-1, 1) == 0\n"
    "def test_3(): assert subtract(5, 2) == 3\n"
    "def test_4(): assert subtract(2, 5) == -3\n"
    "def test_5(): assert multiply(3, 4) == 12\n"
    "def test_6(): assert multiply(0, 4) == 0\n"
    "def test_7(): assert divide(5, 2) == 2.5\n"
    "def test_8():\n    with pytest.raises(ZeroDivisionError):\n        divide(1, 0)\n"
)


# ==============================================================================
# Scenarios A–G, J, K — Source Extraction & Syntax/Test Validation
# ==============================================================================


def test_scenarios_a_to_g_source_extraction_contract() -> None:
    """Scenarios A-G: Raw, fenced python, unlabelled, JSON, multiple blocks, truncated, syntax."""
    # A: Raw Python
    r_raw = extract_python_source(_CALC_PY)
    assert r_raw.detected_format == "raw_python"
    validate_calculator_source(r_raw.source)

    # B: Single fenced Python with surrounding prose
    r_py = extract_python_source(f"Here is the code:\n```python\n{_CALC_PY}```\nDone!")
    assert r_py.detected_format == "fenced_python"
    validate_calculator_source(r_py.source)

    # C: Single unlabelled fence
    r_unlab = extract_python_source(f"```\n{_CALC_PY}```")
    assert r_unlab.detected_format == "fenced_unlabelled"
    validate_calculator_source(r_unlab.source)

    # D: Strict JSON source envelope
    r_json = extract_python_source(json.dumps({"source": _CALC_PY, "language": "python"}))
    assert r_json.detected_format == "json_envelope"
    validate_calculator_source(r_json.source)

    # E: Multiple ambiguous blocks rejected
    with pytest.raises(SourceExtractionError, match="Multiple ambiguous code blocks"):
        extract_python_source("```python\nx=1\n```\n```python\ny=2\n```")

    # F: Truncated & empty responses rejected
    with pytest.raises(SourceExtractionError, match="finish_reason='length'"):
        extract_python_source("def add(a, b):", finish_reason="length")
    with pytest.raises(SourceExtractionError, match="Truncated Markdown code fence"):
        extract_python_source("```python\ndef add(a, b):\n    return a + b")
    with pytest.raises(SourceExtractionError, match="empty"):
        extract_python_source("   \n  ")

    # Unsupported language & malformed JSON rejected
    with pytest.raises(SourceExtractionError, match="Unsupported Markdown"):
        extract_python_source("```javascript\nfunction add(a,b){}\n```")
    with pytest.raises(SourceExtractionError, match="Malformed JSON"):
        extract_python_source('{"source": "x"')
    with pytest.raises(SourceExtractionError, match="missing non-empty 'source'"):
        extract_python_source('{"source": 123}')

    # G: Invalid Python syntax captures line/column
    with pytest.raises(DiagnosticSafetyError) as exc_info:
        validate_calculator_source("def add(a, b)\n    return a + b\n")
    assert exc_info.value.stage == "syntax_validation"
    assert exc_info.value.lineno == 1


def test_scenarios_j_k_pytest_normalization_and_validation() -> None:
    """Scenarios J & K: Fenced pytest extraction, missing pytest import, < 8 tests."""
    ext = extract_python_source(f"Tests:\n```python\n{_TEST_PY}\n```")
    assert ext.detected_format == "fenced_python"
    assert validate_calculator_tests(ext.source) == 8

    # Missing pytest import when pytest is referenced
    bad_no_import = _TEST_PY.replace("import pytest\n", "")
    with pytest.raises(DiagnosticSafetyError, match="without importing it"):
        validate_calculator_tests(bad_no_import)

    # Insufficient test count
    with pytest.raises(DiagnosticSafetyError, match="at least 8"):
        validate_calculator_tests("import pytest\ndef test_only_one(): assert True\n")


# ==============================================================================
# Scenarios H, I, L, M, N, O, P, Q, T, U, V — Bounded Correction & Observability
# ==============================================================================


def _make_calculator_providers(coder_responses: list[ChatResponse], tester_responses=None):
    ollama = MagicMock()
    ollama.provider_id = "ollama"
    ollama.is_cloud = False
    ollama.list_models.return_value = [SimpleNamespace(name="qwen2.5:3b")]

    coder_iter = iter(coder_responses)
    tester_iter = iter(
        tester_responses
        or [
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=_TEST_PY),
                model="qwen2.5:3b",
                provider="ollama",
                finish_reason="stop",
                token_usage=TokenUsage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
            )
        ]
    )

    def _chat(req: ChatRequest) -> ChatResponse:
        msg = req.messages[-1].content
        if "Design a Python module 'calculator.py'" in msg:
            return ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps(
                        {
                            "module_name": "calculator.py",
                            "functions": ["add", "subtract", "multiply", "divide"],
                            "acceptance_criteria": ["divide by zero raises ZeroDivisionError"],
                        }
                    ),
                ),
                model=req.model,
                provider=req.provider,
                finish_reason="stop",
                token_usage=TokenUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
            )
        if "calculator.py" in msg and "test_calculator.py" not in msg:
            return next(coder_iter)
        return next(tester_iter)

    ollama.chat.side_effect = _chat

    openai = MagicMock()
    openai.provider_id = "openai"
    openai.is_cloud = True

    reg = ProviderRegistry()
    reg.register(ollama, "ollama")
    reg.register(openai, "openai")
    return reg, ollama, openai


def test_scenarios_h_m_o_u_v_bounded_correction_and_realistic_qwen(tmp_path: Path) -> None:
    """Scenarios H, M, O, T, U, V: Correction succeeds on retry 1, tokens/checkpoints accurate."""
    reg, _, _ = _make_calculator_providers(
        coder_responses=[
            # Attempt 0: realistic Qwen invalid output (unclosed fence)
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="```python\ndef add(a,b):"),
                model="qwen2.5:3b",
                provider="ollama",
                finish_reason="stop",
                token_usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
            ),
            # Attempt 1: corrected fenced Python with prose
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT, content=f"Fixed code:\n```python\n{_CALC_PY}\n```"
                ),
                model="qwen2.5:3b",
                provider="ollama",
                finish_reason="stop",
                token_usage=TokenUsage(prompt_tokens=60, completion_tokens=45, total_tokens=105),
            ),
        ]
    )
    cfg = YokConfig()
    ws = tmp_path / "calc_corr"
    store = AtomicCheckpointStore(ws)

    report = run_calculator_diagnostic(
        mode="local",
        router=ModelRouter(reg, cfg),
        config=cfg,
        workspace=ws,
        checkpoint_store=store,
    )
    assert report.diagnostic_passed is True
    assert report.workflow_result.cloud_requests_count == 0
    # 1 planner + 2 coder + 1 tester = 4 provider attempts
    assert report.workflow_result.resources["provider_attempts"] == 4
    # Tokens summed across all 4 provider calls: 40 + 60 + 105 + 70 = 275
    assert report.workflow_result.reported_total_tokens == 275

    coder_out = next(t for t in report.workflow_result.tasks if t.task_id == "coder")
    assert coder_out.result is not None
    assert coder_out.result.structured_output["correction_attempts"] == 1
    assert coder_out.result.structured_output["detected_format"] == "fenced_python"
    assert coder_out.attempts == 1  # Orchestrator task attempts=1 (corrections are internal)

    # Checkpoint matches committed state
    ckpt = store.load(report.workflow_result.run_id)
    assert ckpt.workflow_state == WorkflowState.COMPLETED
    assert ckpt.resources.provider_attempts == 4


def test_scenarios_i_l_p_q_correction_exhaustion_unsafe_no_retry_and_blocking(
    tmp_path: Path,
) -> None:
    """Scenarios I, L, P, Q: Exhaustion blocks tester; unsafe AST fails without retry."""
    # I, P, Q: Exhaust 2 corrections (3 total coder calls), tester BLOCKED, validated != dispatched
    bad_resp = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content="Here is prose without code."),
        model="qwen2.5:3b",
        provider="ollama",
        finish_reason="stop",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    reg, _, _ = _make_calculator_providers(coder_responses=[bad_resp, bad_resp, bad_resp])
    cfg = YokConfig()
    report = run_calculator_diagnostic(
        mode="local", router=ModelRouter(reg, cfg), config=cfg, workspace=tmp_path / "exhaust"
    )
    assert report.diagnostic_passed is False
    assert report.workflow_result.state == WorkflowState.FAILED
    assert not (tmp_path / "exhaust" / "calculator.py").exists()
    assert report.validated_execution_order == ("planner", "coder", "tester")
    assert report.workflow_result.execution_order == ("planner", "coder")

    outcomes = {t.task_id: t for t in report.workflow_result.tasks}
    assert outcomes["coder"].status == Status.FAILED
    assert outcomes["coder"].result is not None
    assert outcomes["coder"].result.structured_output["correction_attempts"] == 2
    assert outcomes["tester"].status == Status.BLOCKED
    assert outcomes["tester"].blocked_by == ("coder",)
    assert outcomes["tester"].dispatch_count == 0

    # L: Unsafe generated code (import os) MUST NOT retry as syntax correction!
    unsafe_resp = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content=f"import os\n{_CALC_PY}"),
        model="qwen2.5:3b",
        provider="ollama",
        finish_reason="stop",
    )
    reg_unsafe, ollama_unsafe, _ = _make_calculator_providers(
        coder_responses=[unsafe_resp, unsafe_resp]
    )
    rep_unsafe = run_calculator_diagnostic(
        mode="local",
        router=ModelRouter(reg_unsafe, cfg),
        config=cfg,
        workspace=tmp_path / "unsafe",
    )
    assert rep_unsafe.diagnostic_passed is False
    assert not (tmp_path / "unsafe" / "calculator.py").exists()
    # 1 planner + 1 coder (NO correction retry on AST security violation!)
    assert ollama_unsafe.chat.call_count == 2


# ==============================================================================
# Scenarios R, S, N, W — Ollama Readiness, Cloud Limit 2, Legacy CLI
# ==============================================================================


def test_scenario_r_ollama_readiness_states() -> None:
    """Scenario R: Ollama readiness distinguishes available, missing model, timeout, unreachable."""
    reg = MagicMock()
    prov = MagicMock()
    reg.get.return_value = prov

    prov.list_models.return_value = [SimpleNamespace(name="qwen2.5:3b")]
    assert "AVAILABLE" in _check_ollama_readiness(reg)

    prov.list_models.return_value = [SimpleNamespace(name="qwen3:4b")]
    assert "MODEL MISSING" in _check_ollama_readiness(reg)

    prov.list_models.side_effect = LLMTimeoutError("timed out")
    assert "TIMED OUT" in _check_ollama_readiness(reg)

    prov.list_models.side_effect = LLMConnectionError("refused")
    assert "UNREACHABLE" in _check_ollama_readiness(reg)


def test_scenarios_n_s_w_cloud_ceiling_budget_and_legacy_cli(tmp_path: Path) -> None:
    """Scenarios N, S, W: Diagnostic cloud ceiling <= 2 enforced; legacy CLI intact."""
    reg, _, _ = _make_calculator_providers(coder_responses=[])
    cfg = YokConfig()
    cfg.models.cloud.enabled = True
    cfg.models.cloud.max_requests_per_run = 10  # Global limit is 10

    router = ModelRouter(reg, cfg)
    # Simulate 2 cloud calls already used -> diagnostic effective limit (2) must block!
    router._cloud_requests_count = 2
    with pytest.raises(QuotaExceededError, match="2 requests allowed"):
        run_collaboration_diagnostic(
            mode="hybrid",
            router=router,
            config=cfg,
            workspace=tmp_path / "cloud_cap",
        )

    # Legacy CLI commands remain compatible
    runner = CliRunner()
    for cmd in (
        ["info", "--help"],
        ["models", "--help"],
        ["agents", "--help"],
        ["config", "--help"],
    ):
        assert runner.invoke(cli, cmd).exit_code == 0
