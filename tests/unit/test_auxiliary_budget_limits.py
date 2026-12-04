from types import SimpleNamespace

import pytest

from yok_ai.agent.multi_model import _remaining_stage_limits
from yok_ai.multi_agent.workflow import WorkflowLimits


def budget(cap, remaining, steps, attempts):
    return SimpleNamespace(
        limits=SimpleNamespace(max_output_tokens=cap),
        get_telemetry=lambda: SimpleNamespace(
            remaining_output_tokens=remaining, execution_steps=steps, dispatch_attempts=attempts
        ),
    )


def test_auxiliary_allocations_charge_prior_stages(monkeypatch):
    monkeypatch.setattr("yok_ai.agent.multi_model.time.monotonic", lambda: 10)
    limits = WorkflowLimits(max_output_tokens=1000, max_steps=10, max_attempts=5)
    remaining = _remaining_stage_limits(
        limits, [budget(1000, 700, 8, 2), budget(700, 600, 1, 1)], 50
    )
    assert remaining.max_output_tokens == 600
    assert remaining.max_steps == 1
    assert remaining.max_attempts == 2
    assert remaining.timeout_seconds == 40


@pytest.mark.parametrize(
    "tokens,steps,attempts,deadline",
    [(0, 1, 1, 50), (900, 10, 1, 50), (900, 1, 5, 50), (900, 1, 1, 10)],
)
def test_exhausted_shared_capacity_cannot_start_stage(
    monkeypatch, tokens, steps, attempts, deadline
):
    monkeypatch.setattr("yok_ai.agent.multi_model.time.monotonic", lambda: 10)
    limits = WorkflowLimits(max_output_tokens=1000, max_steps=10, max_attempts=5)
    assert (
        _remaining_stage_limits(limits, [budget(1000, tokens, steps, attempts)], deadline) is None
    )


def test_contradictory_review_cannot_claim_completion():
    from pydantic import ValidationError

    from yok_ai.agent.multi_model import CompletenessReview

    with pytest.raises(ValidationError):
        CompletenessReview(
            complete=True, missing_requirements=["missing persistence"], summary="done"
        )
