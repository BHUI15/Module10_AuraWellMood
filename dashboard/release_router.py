"""Rung 1 of A2's ladder — STARTER. The release decision, made by AuraWell's own app.

Two versions are live — incumbent on 5001, candidate on 5101, nothing in front of them — so
*something* has to decide which one answers a request. At rung 1 that something is this file.

  * blue-green   -> `stable_or_candidate()`  (worked example)
  * feature flag -> `endpoint_for_user()`    (your turn)
  * dark launch  -> `dark_launch()`          (your turn)

Run this file directly for a readout against your two live endpoints:
    python dashboard/release_router.py
"""

import hashlib
import os

import requests

# From the environment, so this file never needs editing to point elsewhere.
STABLE_ENDPOINT = os.getenv("MOOD_ENDPOINT_STABLE", "http://127.0.0.1:5001/invocations")
CANDIDATE_ENDPOINT = os.getenv(
    "MOOD_ENDPOINT_CANDIDATE", "http://127.0.0.1:5101/invocations"
)

# A single telemetry reading, used below to fingerprint which version answered.
PROBE = {
    "dataframe_split": {
        "columns": [
            "user_id",
            "date",
            "steps",
            "activity_level",
            "sleep_hours",
            "sleep_score",
            "heart_rate_avg",
        ],
        "data": [["user_048", "2024-01-30", 6960.0, "Active", 4.7, 39.0, 75.03]],
    }
}


def predict(endpoint, payload) -> float:
    """Ask one specific version for a mood score. Given to you — no strategy in here."""
    response = requests.post(
        endpoint, json=payload, headers={"Content-Type": "application/json"}, timeout=10
    )
    response.raise_for_status()
    return float(response.json()["predictions"][0])


# --- Strategy 1: BLUE-GREEN (worked example) --------------------------------------------


def stable_or_candidate():
    """Whichever version this deployment points at. That's blue-green.

    No branching, on purpose: blue-green moves *everyone* at once, so the only decision is a
    deployment-wide setting — and `MOOD_ENDPOINT` already is one. Cutting over and rolling
    back are the same move in opposite directions, with no code change either way.
    """
    return os.getenv("MOOD_ENDPOINT", STABLE_ENDPOINT)


# --- Strategy 2: FEATURE FLAG (your turn) ----------------------------------------------


def _bucket(user_id):
    """Put a user in a stable bucket 0-99. Given to you, because the *stability* is the point.

    Hash the id, don't roll a die: a die moves a user between versions on every request, a
    hash keeps them put for as long as the flag exists. That stickiness is the whole
    difference between a feature flag and a coin flip.
    """
    digest = hashlib.sha256(user_id.encode()).hexdigest()
    return int(digest, 16) % 100


def endpoint_for_user(user_id, rollout_percent: int):
    """Decide which version THIS user gets, at the rollout share you've chosen.

    CANDIDATE_ENDPOINT for users inside the rollout, STABLE_ENDPOINT for everyone else.
    `0` must mean nobody and `100` everybody — check both ends; an off-by-one here is a
    release bug that only shows up under load.
    """
    # TODO: use _bucket(user_id) and rollout_percent to return one of the two endpoints.
    raise NotImplementedError


# --- Strategy 3: DARK LAUNCH (your turn) -----------------------------------------------


def dark_launch(payload) -> tuple[float, float | None]:
    """Run the candidate for real, but let nobody see its answer yet.

    Return `(served, shadow)` — `served` is what the user is shown, always the incumbent's
    answer. The rule that makes this safe: the candidate's failure must never become the
    user's failure, so if it errors or times out, `shadow` is None and nobody notices.
    """
    # TODO: call the incumbent, then the candidate defensively, and return both.
    raise NotImplementedError


# --- Readout ---------------------------------------------------------------------------


def main():
    """Print what each strategy would do right now, against your two live endpoints."""
    stable = predict(STABLE_ENDPOINT, PROBE)
    candidate = predict(CANDIDATE_ENDPOINT, PROBE)
    print(f"user_048 -- incumbent says {stable:.4f}, candidate says {candidate:.4f}")
    if abs(stable - candidate) < 0.005:
        print(
            "!! They agree to 2dp -- are both ports really serving different versions?"
        )

    print(f"\nblue-green  -> this deployment is pointed at {stable_or_candidate()}")

    # All 50 users, because one user tells you nothing about a percentage.
    users = [f"user_{n:03d}" for n in range(1, 51)]
    try:
        rows = [
            (p, [u for u in users if endpoint_for_user(u, p) == CANDIDATE_ENDPOINT])
            for p in (0, 20, 100)
        ]
    except NotImplementedError:
        print("\nfeature flag -> not implemented yet")
    else:
        print("\nfeature flag, across all 50 AuraWell users:")
        for percent, got in rows:
            print(f"   rollout {percent:3d}% -> {len(got):2d} users {got[:6]}")
        print(
            "   Run it twice. If the same users appear both times, your flag is sticky."
        )

    try:
        served, shadow = dark_launch(PROBE)
        print(f"\ndark launch  -> user sees {served:.4f}; candidate logged {shadow}")
    except NotImplementedError:
        print("\ndark launch  -> not implemented yet")


if __name__ == "__main__":
    main()
