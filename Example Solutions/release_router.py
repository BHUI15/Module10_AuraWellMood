"""Rung 1 of A2's ladder — WORKED SOLUTION. The release decision, made by AuraWell's own app.

Two versions are live — incumbent on 5001, candidate on 5101, nothing in front of them — so
*something* has to decide which one answers a request. At rung 1 that something is this file.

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
    """Ask one specific version for a mood score. No strategy in here — that's the point."""
    response = requests.post(
        endpoint, json=payload, headers={"Content-Type": "application/json"}, timeout=10
    )
    response.raise_for_status()
    return float(response.json()["predictions"][0])


# --- Strategy 1: BLUE-GREEN -------------------------------------------------------------


def stable_or_candidate():
    """Whichever version this deployment points at. That's blue-green.

    No branching, on purpose: blue-green moves *everyone* at once, so the only decision is a
    deployment-wide setting — and `MOOD_ENDPOINT` already is one. Cutting over and rolling
    back are the same move in opposite directions, with no code change either way.
    """
    return os.getenv("MOOD_ENDPOINT", STABLE_ENDPOINT)


# --- Strategy 2: FEATURE FLAG -----------------------------------------------------------


def _bucket(user_id):
    """Put a user in a stable bucket 0-99.

    Hash the id, don't roll a die: a die moves a user between versions on every request, a
    hash keeps them put for as long as the flag exists. That stickiness is the whole
    difference between a feature flag and a coin flip.
    """
    digest = hashlib.sha256(user_id.encode()).hexdigest()
    return int(digest, 16) % 100


def endpoint_for_user(user_id, rollout_percent: int):
    """Decide which version THIS user gets, at the rollout share you've chosen."""
    # THE FLAG: strictly `<`, so 0 really means nobody and 100 really means everybody.
    # Buckets run 0-99, so `<= rollout_percent` would leak one bucket at every setting.
    if _bucket(user_id) < rollout_percent:
        return CANDIDATE_ENDPOINT
    return STABLE_ENDPOINT


# --- Strategy 3: DARK LAUNCH ------------------------------------------------------------


def dark_launch(payload) -> tuple[float, float | None]:
    """Run the candidate for real, but let nobody see its answer yet.

    Returns `(served, shadow)` — what the user is shown, and what the candidate said.
    """
    served = predict(STABLE_ENDPOINT, payload)

    # THE DARK BIT: the candidate's failure must never become the user's failure — the
    # user's answer was already decided above, so this call gets its own try/except.
    try:
        shadow = predict(CANDIDATE_ENDPOINT, payload)
    except requests.RequestException as exc:
        print(f"[dark-launch] candidate unavailable, user unaffected: {exc}")
        shadow = None

    if shadow is not None:
        print(f"[dark-launch] served={served:.4f} candidate={shadow:.4f}")
    return served, shadow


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

    # AuraWell's whole population is the 50 users in the telemetry file.
    users = [f"user_{n:03d}" for n in range(1, 51)]

    def flagged(percent: int) -> list[str]:
        return [u for u in users if endpoint_for_user(u, percent) == CANDIDATE_ENDPOINT]

    print("\nfeature flag, across all 50 AuraWell users:")
    for percent in (0, 10, 20, 100):
        got = flagged(percent)
        shown = got if len(got) <= 8 else got[:8] + ["..."]
        print(f"   rollout {percent:3d}% -> {len(got):2d} users {shown}")
    print(
        "   0% is nobody and 100% is everybody — the two ends a release must get right."
    )
    print(
        "   Re-run this: the same users, every time. That stickiness is the whole point."
    )

    # THE SMALL-N TRAP, and it is AuraWell's trap specifically. The hash is fair — over
    # 10,000 ids a 10% rollout lands within a whisker of 10%. Over 50 it lands on 1 user.
    # A low-traffic app cannot dial exposure in percent; it names the cohort it wants.
    many = [f"user_{n:05d}" for n in range(1, 10001)]
    at_ten = sum(1 for u in many if _bucket(u) < 10)
    print(
        f"   sanity check on 10,000 ids: {at_ten} at a 10% rollout — the hash is fair."
    )
    print(
        "   But 10% of AuraWell's 50 users is one person. At this size, name the cohort."
    )

    print("\ndark launch:")
    served, shadow = dark_launch(PROBE)
    print(f"   the user was shown {served:.4f} — the incumbent's answer, as promised")
    print(
        f"   the candidate's answer, {shadow}, went to the log and nowhere near a user"
    )


if __name__ == "__main__":
    main()
