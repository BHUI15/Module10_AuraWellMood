"""AuraWell Wellness Coach Agent — M10.

Same `ActionPlan` schema and gating as the M07 coach; the only M10 change is *where the model
runs*. By default the agent uses Pydantic AI's `TestModel` (offline and deterministic, so tests
and CI need no network). When `VLLM_BASE_URL` is set, it calls the shared, self-hosted vLLM tier
over its OpenAI-compatible endpoint and turns on `mlflow.openai.autolog()`, so every call shows up
in MLflow Tracing with its latency, tokens and output — the telemetry Workshop 10.2 works with.
(It uses MLflow's openai flavor, not its pydantic_ai flavor, because the pydantic_ai flavor
fails with the installed pydantic-ai version; the openai flavor still records each call the
agent makes to the model.)
"""

import os

from pydantic import BaseModel, Field
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.models.test import TestModel


class ActionPlan(BaseModel):
    """Structured response schema for the Wellness Coach."""

    mood_summary: str = Field(
        description="A brief summary of the user's current mood state"
    )
    actions: list[str] = Field(
        description="Exactly 3 actionable steps to improve or maintain wellness",
        min_length=3,
        max_length=3,
    )
    recommended_break_duration: int = Field(description="Recommended break in minutes")


# TestModel never hits the network — the canned payload gives the offline demo and tests a
# deterministic, schema-valid ActionPlan every run.
demo_model = TestModel(
    custom_output_args={
        "mood_summary": (
            "Your mood is running below your usual baseline — a good moment to "
            "pause and reset with a few small, restorative actions."
        ),
        "actions": [
            "Step away for a 5-minute walk to reset your focus",
            "Drink a glass of water and stretch your shoulders",
            "Try a 2-minute box-breathing exercise (4s in, 4s hold, 4s out)",
        ],
        "recommended_break_duration": 15,
    }
)


def build_model():
    """Offline TestModel by default; the shared vLLM tier (traced) when VLLM_BASE_URL is set."""
    base_url = os.getenv("VLLM_BASE_URL")
    if not base_url:
        return demo_model

    # Real path: talk to the shared vLLM tier over the OpenAI protocol, and trace every call.
    import mlflow
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.openai.autolog()  # each call now appears in MLflow Tracing (latency / tokens / output)
    return OpenAIChatModel(
        os.getenv("VLLM_MODEL", "Qwen/Qwen3.5-0.8B"),
        provider=OpenAIProvider(
            base_url=base_url, api_key=os.getenv("VLLM_API_KEY", "not-needed")
        ),
    )


def build_output_type():
    """How we *ask* for the ActionPlan, which depends on what is serving it.

    Pydantic AI's default is to demand a tool call. The shared vLLM tier rejects that outright
    unless it was launched with tool parsing — which nobody consuming a shared tier controls — so
    against the real tier we ask for **native** structured output instead, and vLLM constrains the
    decoding to our schema. Offline, `TestModel` has no native mode, so the default is the right
    one there. (Both behaviours were checked against the real vLLM tier.)
    """
    if os.getenv("VLLM_BASE_URL"):
        return NativeOutput(ActionPlan)
    return ActionPlan


coach_agent = Agent[None, ActionPlan](
    build_model(),
    output_type=build_output_type(),
    system_prompt=(
        "You are the AuraWell Wellness Coach. You provide supportive, data-driven "
        "advice based on a user's mood score (0.0 to 1.0). "
        "Keep advice practical and empathetic."
    ),
)


def get_coach_advice(mood_score: float) -> ActionPlan | None:
    """Return a wellness plan when the mood score is low enough to warrant one, else None."""
    if mood_score < 0.6:
        prompt = f"The user has a predicted mood score of {mood_score:.2f}. Generate a wellness plan."
        return coach_agent.run_sync(prompt).output
    return None


if __name__ == "__main__":
    plan = get_coach_advice(0.4)
    if plan:
        print(f"Summary:\n{plan.mood_summary}")
        print(f"Suggestions:\n{plan.actions[0]}\n{plan.actions[1]}\n{plan.actions[2]}")
        print(f"Break: {plan.recommended_break_duration} mins")
