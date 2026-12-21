"""Decide whether the just-retrained model is good enough to ship.

This is the whole point of Continuous Training: we retrain automatically, but we only *promote*
a model that is better than the one already serving AuraWell's users. Retrain automatically;
ship deliberately.

The gate does not remember what the serving model once scored. It loads that model and scores
it *now*, on the same frozen holdout as the candidate, seconds apart. That matters more than it
sounds. A stored score is a number from a particular holdout on a particular day, and once the
world moves it starts defending a month that has gone: a gate holding January's score refuses
a model worth 0.17 more on February. Scoring both models on the same rows today cannot go
stale. (The industry name for the arrangement is champion/challenger.)

Two thresholds, both judgements we have to be able to defend, and both set from measurement
rather than picked: a minimum margin just under the noise this holdout shows between two models
that learned nothing different, and an absolute floor so that beating a poor incumbent is never
enough on its own. The numbers, and the measurement behind each, sit where they are set below.

Builds on M07: there the gate only *reported* its decision. Here it acts on it — a pass assigns
the promotion alias, and a refusal exits non-zero so the pipeline stops before anything is
packaged. That is what makes it a gate rather than a comment.

The gate also writes down what it decided: a line in the promotions ledger, and — on a pass —
a receipt the workflow stamps onto the image as labels. Both are written and never read. That
rule is not fussiness. The gate this one replaced compared against a number it had written
itself on an earlier run, and a file that is both input and output is exactly how it came to
defend a score nobody could reproduce.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import r2_score

from src.holdout import load_holdout

# No external MLflow server runs in the lab, so tracking lives in a local SQLite file.
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

MODEL_NAME = "AuraWell_Mood_Regressor"
DATA_FILE = Path("Data") / "smart_watch_telemetry.csv"

# The model the last promotion packaged and shipped. CT commits this directory back to the
# repo, which is what lets the gate find the serving model on a runner at all — see
# `incumbent_source` below.
ARTEFACT_DIR = Path("mlflow-dockerfile")

MODEL_DIR = ARTEFACT_DIR / "model_dir"

# One line per decision, refusals included, committed next to the model it talks about.
LEDGER_FILE = ARTEFACT_DIR / "promotions.log"

# What the workflow stamps onto the image it is about to build. Not committed — see .gitignore.
RECEIPT_FILE = Path("promotion_receipt.env")

# Beating the incumbent by less than this is beating the holdout's own noise: two models that
# learned nothing different from each other land within about 0.013 on these 590 rows.
MIN_MARGIN = 0.01

# Better than the incumbent is not the same as good enough to serve. Without a floor, a gate
# happily promotes a poor model whenever the model it replaces is poorer.
MIN_R2 = 0.05


def score_on_holdout(model_uri, X_holdout, y_holdout) -> float:
    """Load a model — from the registry or from a directory on disk — and score it here, now."""
    return r2_score(y_holdout, mlflow.sklearn.load_model(model_uri).predict(X_holdout))


def incumbent_source(client, alias) -> tuple[str, str] | None:
    """Find the model serving users right now: where to load it from, and what to call it.

    Two places can answer, and the order they are asked in is the interesting part.

    **The alias first.** It is the registry's own record of what is serving, and on a machine
    where the registry survives — your VM — it is the true answer.

    **The committed model directory second.** On a CT runner the alias answer does not exist:
    the tracking store is built fresh for the job and thrown away with it, so no run has ever
    assigned `@production` there. What *does* cross from one run to the next is the repo, and
    CT commits the packaged model back on every promotion. So the directory CD builds the
    serving image from is also the artefact the next candidate has to beat: one model doing
    both jobs, which is why it can be trusted as the incumbent. (Strictly, it is the last
    model CT *promoted* — on a `staging` dispatch that is not yet what production serves. On a
    runner it is the closest thing to the serving model that exists at all.)

    None is the third answer: neither exists, nothing is serving, this is a cold start.

    One thing is deliberately not forgiven. Only the *lookup* is: a model that is there but
    will not load raises, and the run goes red. Reading a broken incumbent as "no incumbent"
    would wave every candidate through at the moment we most need it not to.
    """
    try:
        client.get_model_version_by_alias(MODEL_NAME, alias)
        return f"models:/{MODEL_NAME}@{alias}", f"@{alias}"
    except MlflowException:
        pass
    if MODEL_DIR.is_dir():
        return str(MODEL_DIR), f"{MODEL_DIR}, committed by the last promotion"
    return None


def newest_version(client) -> str:
    """The version CT just registered — the newest in the registry, not the best-scoring run.

    Those are different things once the experiment has history, and aliasing the wrong one
    would ship a model nobody just trained.
    """
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise ValueError(
            f"No versions of '{MODEL_NAME}' in the registry. Did run_experiment.py run?"
        )
    return max(versions, key=lambda v: int(v.version)).version


def decide(candidate_r2: float, incumbent_r2: float | None) -> tuple[bool, str]:
    """Apply the two thresholds and say, in a sentence a person can act on, what happens next."""
    if candidate_r2 < MIN_R2:
        return False, (
            f"=> BELOW THE FLOOR: {candidate_r2:.4f} < {MIN_R2} — this model is not good "
            "enough to serve, whatever it beats. Nothing will be packaged or shipped."
        )
    if incumbent_r2 is None:
        return True, (
            f"=> FIRST MODEL: {candidate_r2:.4f} clears the floor and nothing is serving yet."
        )
    margin = candidate_r2 - incumbent_r2
    # Both of these refuse, for different reasons, so each says which one it is: a candidate
    # that scores below the serving model has lost outright; one a hair above it has not
    # shown it is better. Calling a loss "inside the noise" would hide which happened.
    if margin < 0:
        return False, (
            f"=> NO IMPROVEMENT: {candidate_r2:.4f} vs {incumbent_r2:.4f} is a margin of "
            f"{margin:+.4f} — the candidate scores below the model already serving, so "
            "keeping the current model. Nothing will be packaged or shipped."
        )
    if margin < MIN_MARGIN:
        return False, (
            f"=> NO IMPROVEMENT: {candidate_r2:.4f} vs {incumbent_r2:.4f} is a margin of "
            f"{margin:+.4f}, inside the noise on this holdout — keeping the current model. "
            "Nothing will be packaged or shipped."
        )
    return True, (
        f"=> IMPROVEMENT: {candidate_r2:.4f} vs {incumbent_r2:.4f}, a margin of {margin:+.4f} "
        "on the same rows, measured just now."
    )


def utc_now() -> str:
    """The moment of the decision, as one sortable string — the same text in both records."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_to_ledger(
    verdict, version, candidate_r2, incumbent_r2: float | None, alias, decided_at
):
    """Add one line about this decision to the promotions ledger — refusals included.

    A ledger of promotions only answers "what shipped?" and loses the question a team actually
    argues about: what did we decide *not* to ship, and by how little did it miss? So a refusal
    gets a line too, with the same numbers on it. No reason field is needed: MIN_MARGIN and
    MIN_R2 are at the top of this script, so a margin under 0.01 is visibly the noise refusal
    and a candidate_r2 under 0.05 is visibly the floor refusal.

    The file is committed, so `git log mlflow-dockerfile/promotions.log` is AuraWell's decision
    history — and, next to it, `git log mlflow-dockerfile/model_dir` is what actually shipped.

    Written, never read. The moment the gate consulted this file it would be comparing against
    a stored score again, which is the fault this gate exists to remove.
    """
    margin = "n/a" if incumbent_r2 is None else f"{candidate_r2 - incumbent_r2:+.4f}"
    incumbent = "none" if incumbent_r2 is None else f"{incumbent_r2:.4f}"

    # GITHUB_RUN_NUMBER only exists on the runner; a decision made on your own VM says so.
    run = os.getenv("GITHUB_RUN_NUMBER", "local")

    # The repo ships this directory, so you will never see this line do anything. It is here
    # because the alternative is a crash *after* the verdict is printed and before the alias
    # moves — a promotion that announced itself and then silently did not happen.
    ARTEFACT_DIR.mkdir(parents=True, exist_ok=True)

    with LEDGER_FILE.open("a") as ledger:
        ledger.write(
            f"{decided_at}  {verdict:<8}  v{version}  candidate_r2={candidate_r2:.4f}  "
            f"incumbent_r2={incumbent}  margin={margin}  alias={alias}  run={run}\n"
        )


def write_receipt(version, test_r2, promoted_at):
    """Leave a note of what was just promoted, for CT to stamp onto the image as labels.

    This is what lets you answer "what is serving, and what did it score?" with
    `podman inspect` on the image you pulled — no MLflow, no registry, no asking anyone.

    `key=value` lines because that is the shape the runner's $GITHUB_OUTPUT wants; ct.yaml
    appends this file to it verbatim.
    """
    RECEIPT_FILE.write_text(
        f"model_version={version}\ntest_r2={test_r2:.4f}\npromoted_at={promoted_at}\n"
    )


def gate(promotion_alias, incumbent_alias):
    """Score the incumbent and the candidate on the frozen holdout, then promote or stop."""
    # Delete any receipt left over from a previous run before deciding anything. A runner
    # reuses its workspace, and a stale receipt is how a write-only note turns into stored
    # state that a later step reads by mistake. A run that promotes writes its own.
    RECEIPT_FILE.unlink(missing_ok=True)

    client = MlflowClient()
    X_holdout, y_holdout = load_holdout(DATA_FILE)

    version = newest_version(client)
    candidate_r2 = score_on_holdout(
        f"models:/{MODEL_NAME}/{version}", X_holdout, y_holdout
    )

    found = incumbent_source(client, incumbent_alias)
    if found is None:
        serving_from, incumbent_r2 = "nothing serving yet", None
    else:
        uri, serving_from = found
        incumbent_r2 = score_on_holdout(uri, X_holdout, y_holdout)

    label = "none yet" if incumbent_r2 is None else f"{incumbent_r2:.4f}"
    print(f"Holdout: {len(X_holdout)} rows no model in this comparison has trained on.")
    print(f"Serving now ({serving_from}) test_r2: {label}")
    print(f"Retrained candidate (v{version}) test_r2: {candidate_r2:.4f}")

    promote, message = decide(candidate_r2, incumbent_r2)
    print(message)

    decided_at = utc_now()
    append_to_ledger(
        "PROMOTED" if promote else "REFUSED",
        version,
        candidate_r2,
        incumbent_r2,
        promotion_alias,
        decided_at,
    )
    print(f"Decision recorded in {LEDGER_FILE}.")

    if not promote:
        # A failed step: nothing below it in the workflow runs, so nothing is packaged. The
        # ledger line is already on disk, and ct.yaml commits it from a step that runs even
        # when this one fails — a refusal is a decision, and the record would be a poor one
        # if the only runs in it were the runs that shipped.
        raise SystemExit(1)

    # Moving the alias IS the promotion: the export and the image read the alias, never "v7".
    client.set_registered_model_alias(MODEL_NAME, promotion_alias, version)
    write_receipt(version, candidate_r2, decided_at)
    print(f"=> PROMOTED v{version} to '@{promotion_alias}'.")


if __name__ == "__main__":
    # Two aliases, two jobs. CT's workflow sets the first from its "Run workflow" input, so the
    # same pipeline can publish to staging or straight to production. The second names what the
    # candidate has to beat, which is whatever is serving users — not wherever we are shipping to.
    gate(
        os.getenv("PROMOTION_ALIAS", "staging"),
        os.getenv("INCUMBENT_ALIAS", "production"),
    )
