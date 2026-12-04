"""Phase 3.7 adversarial audit & boundary verification tests."""

import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import (
    CloudInferenceNotPermittedError,
    LLMConnectionError,
    LLMTimeoutError,
    QuotaExceededError,
)
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent.diagnostic_safety import (
    UnsafeGeneratedCodeError,
    _sanitized_subprocess_env,
    validate_calculator_source,
)
from yok_ai.multi_agent.diagnostic_workflows import (
    DIAGNOSTIC_MAX_CLOUD_REQUESTS,
    run_collaboration_diagnostic,
)

# ==============================================================================
# Milestone 3 — Mandatory Cloud Ceiling Verification (All 8 Boundary Cases)
# ==============================================================================


def _make_mock_cloud_and_local_providers():
    local = MagicMock()
    local.provider_id = "ollama"
    local.is_cloud = False
    local.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content="{}"),
        model="qwen2.5:3b",
        provider="ollama",
        finish_reason="stop",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
    )

    cloud = MagicMock()
    cloud.provider_id = "openai"
    cloud.is_cloud = True
    cloud.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content='{"ok": true}'),
        model="gpt-6-luna",
        provider="openai",
        finish_reason="stop",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
    )

    reg = ProviderRegistry()
    reg.register(local, "ollama")
    reg.register(cloud, "openai")
    return reg, local, cloud


def test_milestone3_cloud_ceiling_all_eight_boundaries(tmp_path: Path) -> None:
    """Verify all 8 mandatory cloud request ceiling boundaries with mocked providers."""
    reg, local, cloud = _make_mock_cloud_and_local_providers()

    # Cases 1, 2, 3: 1st admitted, 2nd admitted, 3rd rejected BEFORE provider invocation
    cfg = YokConfig()
    cfg.models.cloud.enabled = True
    cfg.models.cloud.max_requests_per_run = DIAGNOSTIC_MAX_CLOUD_REQUESTS  # effective = 2
    router = ModelRouter(reg, cfg)
    req = ChatRequest(
        messages=[ChatMessage(role=Role.USER, content="hi")],
        model="gpt-6-luna",
        provider="openai",
    )
    router.chat(req, allow_fallback=False)
    router.chat(req, allow_fallback=False)
    assert cloud.chat.call_count == 2
    with pytest.raises(QuotaExceededError):
        router.chat(req, allow_fallback=False)
    assert cloud.chat.call_count == 2

    # Case 4: Stricter configured global limit (1 < 2) takes precedence
    cloud.chat.reset_mock()
    cfg_strict = YokConfig()
    cfg_strict.models.cloud.enabled = True
    cfg_strict.models.cloud.max_requests_per_run = 1
    router_strict = ModelRouter(reg, cfg_strict)
    router_strict.chat(req, allow_fallback=False)
    with pytest.raises(QuotaExceededError):
        router_strict.chat(req, allow_fallback=False)
    assert cloud.chat.call_count == 1

    # Case 5: Local mode rejects every cloud request
    cfg_local = YokConfig()
    cfg_local.models.cloud.enabled = False
    router_local = ModelRouter(reg, cfg_local)
    with pytest.raises(CloudInferenceNotPermittedError):
        router_local.chat(req, allow_fallback=False)

    # Case 6: Provider retries cannot bypass the effective ceiling (2)
    cloud.chat.reset_mock()
    cloud.chat.side_effect = LLMTimeoutError("transient", provider="openai", model="gpt-6-luna")
    cfg_retry = YokConfig()
    cfg_retry.models.cloud.enabled = True
    cfg_retry.models.cloud.max_retries = 5
    cfg_retry.models.cloud.max_requests_per_run = DIAGNOSTIC_MAX_CLOUD_REQUESTS
    router_retry = ModelRouter(reg, cfg_retry)
    with pytest.raises(LLMTimeoutError):
        router_retry.chat(req, allow_fallback=False)
    assert cloud.chat.call_count == 2
    assert router_retry.cloud_requests_count == 2

    # Case 7: Fallback cannot bypass the effective ceiling (2)
    cloud.chat.reset_mock()
    cloud.chat.side_effect = None
    local.chat.side_effect = LLMConnectionError("down", provider="ollama", model="qwen2.5:3b")
    cfg_fb = YokConfig()
    cfg_fb.models.cloud.enabled = True
    cfg_fb.models.cloud.fallback_enabled = True
    cfg_fb.models.cloud.provider = "openai"
    cfg_fb.models.cloud.model = "gpt-6-luna"
    cfg_fb.models.cloud.max_requests_per_run = DIAGNOSTIC_MAX_CLOUD_REQUESTS
    router_fb = ModelRouter(reg, cfg_fb)
    local_req = ChatRequest(
        messages=[ChatMessage(role=Role.USER, content="hi")],
        model="qwen2.5:3b",
        provider="ollama",
    )
    router_fb.chat(local_req, allow_fallback=True)
    router_fb.chat(local_req, allow_fallback=True)
    with pytest.raises(QuotaExceededError):
        router_fb.chat(local_req, allow_fallback=True)
    assert cloud.chat.call_count == 2

    # Case 8: Checkpoint restoration cannot reset consumed cloud capacity
    router_resumed = ModelRouter(reg, cfg)
    router_resumed.restore_cloud_requests("run_abc", 2)
    with pytest.raises(QuotaExceededError):
        run_collaboration_diagnostic(
            mode="hybrid",
            router=router_resumed,
            config=cfg,
            workspace=tmp_path / "resumed_cap",
        )


# ==============================================================================
# Milestone 5 — Concurrent Subprocess Run Lease Exclusion
# ==============================================================================


def test_milestone5_concurrent_subprocess_run_lease_exclusion(tmp_path: Path) -> None:
    """Actual concurrent subprocess holding run lease blocks a second process from resuming."""
    ws = tmp_path / "lease_ws"
    ws.mkdir()
    ready_file = tmp_path / "lease_acquired.flag"
    release_file = tmp_path / "lease_release.flag"

    holder_code = f"""
import time
from pathlib import Path
from yok_ai.multi_agent import AtomicCheckpointStore

store = AtomicCheckpointStore(Path({str(ws)!r}))
with store.acquire_run_lease("run_concurrent_test"):
    Path({str(ready_file)!r}).write_text("ready", encoding="utf-8")
    deadline = time.monotonic() + 15.0
    while not Path({str(release_file)!r}).exists() and time.monotonic() < deadline:
        time.sleep(0.05)
"""
    contender_code = f"""
from pathlib import Path
from yok_ai.multi_agent import AtomicCheckpointStore, CheckpointConcurrencyError

store = AtomicCheckpointStore(Path({str(ws)!r}))
try:
    with store.acquire_run_lease("run_concurrent_test"):
        raise SystemExit(2)
except CheckpointConcurrencyError:
    raise SystemExit(0)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready_file.exists(), "Holder process did not acquire run lease in time"

        contender = subprocess.run(
            [sys.executable, "-c", contender_code],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert contender.returncode == 0, (
            f"Contender should fail with CheckpointConcurrencyError (rc={contender.returncode}, "
            f"stderr={contender.stderr})"
        )
    finally:
        release_file.write_text("release", encoding="utf-8")
        proc.wait(timeout=10.0)


# ==============================================================================
# Milestone 6 & 7 — Adversarial AST Safety & Subprocess Env Sanitization
# ==============================================================================


_TAIL = (
    "\ndef subtract(a, b): return a - b\n"
    "def multiply(a, b): return a * b\n"
    "def divide(a, b): return a / b\n"
)


@pytest.mark.parametrize(
    "bad_source",
    [
        # Indirect callable access (alias & parenthesized call)
        "fn = eval\ndef add(a, b): return fn('a+b')" + _TAIL,
        "def add(a, b): return (getattr)(a, 'real')" + _TAIL,
        "imp = __import__\ndef add(a, b): return a+b" + _TAIL,
        # Top-level side effect
        "while False:\n    pass\ndef add(a, b): return a+b" + _TAIL,
        # Function decorator
        "def dec(f): return f\n@dec\ndef add(a, b): return a+b" + _TAIL,
    ],
)
def test_milestone6_adversarial_ast_rejections(bad_source: str) -> None:
    """Indirect callable access, top-level loops, and decorators raise UnsafeGeneratedCodeError."""
    with pytest.raises(UnsafeGeneratedCodeError):
        validate_calculator_source(bad_source)


def test_milestone6_sanitized_subprocess_env_strips_api_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Generated code and pytest subprocess environments exclude API keys and PYTEST_ADDOPTS."""
    from yok_ai.tools.base import ToolContext
    from yok_ai.tools.shell import RunShellCommandTool

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google-secret")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--bad-flag-should-not-leak")
    monkeypatch.setenv("PYTEST_PLUGINS", "evil_plugin")

    env = _sanitized_subprocess_env()
    assert "OPENAI_API_KEY" not in env
    assert "GEMINI_API_KEY" not in env
    assert "GOOGLE_API_KEY" not in env
    assert "PYTEST_ADDOPTS" not in env
    assert "PYTEST_PLUGINS" not in env
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert "OPENAI_API_KEY" in os.environ

    # Verify RunShellCommandTool honors extra['subprocess_env']
    ws = tmp_path / "shell_env_ws"
    ws.mkdir()
    tool = RunShellCommandTool()
    cmd = (
        f'"{sys.executable}" -c "import os; '
        "print(os.environ.get('OPENAI_API_KEY','NONE'), "
        "os.environ.get('PYTEST_ADDOPTS','NONE'), "
        "os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD','NONE'))\""
    )
    res = tool.execute(
        {"command": cmd, "execution_mode": "captured"},
        ToolContext(
            workspace=ws,
            timeout=10.0,
            authorizer=lambda _c, _ctx: True,
            extra={"subprocess_env": env},
        ),
    )
    assert res.success is True
    assert "NONE NONE 1" in res.output
