"""Offline tests for the Wellness Coach agent.

These run against the coach's `TestModel` path — deterministic, schema-valid, and with
**no network and no vLLM tier** — so CI proves the agent's code and gating logic without
depending on the shared model server being up. Whether the *served model* honours that
contract is a serving-layer question, and an `e2e` one (Workshop 10.2 A3).
"""

from dashboard.coach import ActionPlan, get_coach_advice


def test_get_coach_advice_low_mood_returns_action_plan():
    """A low mood score triggers a structured, schema-valid ActionPlan (offline TestModel)."""
    plan = get_coach_advice(0.4)

    assert isinstance(plan, ActionPlan)
    assert len(plan.actions) == 3  # the schema promises exactly three actions
    assert isinstance(plan.recommended_break_duration, int)
    assert plan.mood_summary  # non-empty summary


def test_get_coach_advice_healthy_mood_skips_intervention():
    """A healthy mood score returns None — no plan, and no model call at all."""
    assert get_coach_advice(0.9) is None
