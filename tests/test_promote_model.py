import ast
import shutil
from pathlib import Path

import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from promote_model import (
    MIN_MARGIN,
    MIN_R2,
    append_to_ledger,
    decide,
    incumbent_source,
    score_on_holdout,
    write_receipt,
)
from src.holdout import frozen_split, load_holdout

# The two things the gate writes down. Neither may ever become something it reads.
RECORDS = {"LEDGER_FILE", "RECEIPT_FILE"}


class FakeRegistry:
    """A stand-in MlflowClient. The gate asks it exactly one thing: does this alias resolve?"""

    def __init__(self, resolves):
        self.resolves = resolves

    def get_model_version_by_alias(self, name, alias):
        if not self.resolves:
            raise MlflowException(f"Alias '{alias}' not found for model '{name}'.")
        return object()


@pytest.fixture
def telemetry() -> pd.DataFrame:
    """The real training file, because the holdout's job is to be the same rows every time."""
    return pd.read_csv("Data/smart_watch_telemetry.csv")


def test_decide_refuses_an_identical_retrain():
    """A candidate that scores exactly what the incumbent scores is not an improvement."""
    promote, message = decide(0.2785, 0.2785)
    assert promote is False
    assert "NO IMPROVEMENT" in message


def test_decide_refuses_a_gain_inside_the_noise():
    """A margin smaller than the holdout's noise is the holdout's luck, not a better model."""
    promote, _ = decide(0.2813, 0.2785)  # +0.0028, the measured widening-batch case
    assert promote is False


def test_decide_promotes_a_margin_above_the_threshold():
    """A stale incumbent is beaten by a clear margin, so the candidate ships."""
    promote, message = decide(0.2813, 0.1924)  # +0.0889, the measured 300-row incumbent
    assert promote is True
    assert "IMPROVEMENT" in message


def test_decide_refuses_below_the_floor_even_when_it_wins():
    """Beating a bad incumbent does not make a bad model servable."""
    promote, message = decide(MIN_R2 - 0.01, -0.5)
    assert promote is False
    assert "FLOOR" in message


def test_decide_promotes_the_first_model_if_it_clears_the_floor():
    """Cold start: nothing is serving, so the floor is the only bar there is."""
    promote, message = decide(MIN_R2 + 0.01, None)
    assert promote is True
    assert "FIRST MODEL" in message


def test_decide_refuses_the_first_model_below_the_floor():
    """Cold start does not suspend the floor — an empty alias is not a reason to ship anything."""
    promote, _ = decide(MIN_R2 - 0.01, None)
    assert promote is False


def test_margin_threshold_sits_under_the_measured_noise_floor():
    """MIN_MARGIN is a judgement about measured noise (±0.013), not a round number."""
    assert 0 < MIN_MARGIN <= 0.013


def test_holdout_rows_never_appear_in_training(telemetry):
    """The gate's scoreboard is out of reach of every model it grades."""
    X_train, X_holdout, _, _ = frozen_split(
        telemetry.drop(columns=["mood_score"]), telemetry["mood_score"]
    )
    assert set(X_train.index).isdisjoint(set(X_holdout.index))


def test_holdout_is_the_same_rows_every_call(telemetry):
    """Training and the gate must cut the same holdout, or every margin reported is fiction."""
    _, X_holdout, _, _ = frozen_split(
        telemetry.drop(columns=["mood_score"]), telemetry["mood_score"]
    )
    X_again, _ = load_holdout("Data/smart_watch_telemetry.csv")
    assert list(X_holdout.index) == list(X_again.index)


def test_incumbent_source_prefers_the_alias_to_the_committed_model():
    """Where the registry has an answer — your own VM — the alias is the incumbent."""
    uri, _ = incumbent_source(FakeRegistry(resolves=True), "production")
    assert uri == "models:/AuraWell_Mood_Regressor@production"


def test_incumbent_source_falls_back_to_the_committed_model(monkeypatch, tmp_path):
    """On a runner no alias exists, so the model CT last committed is what must be beaten."""
    committed = tmp_path / "model_dir"
    committed.mkdir()
    monkeypatch.setattr("promote_model.MODEL_DIR", committed)
    uri, _ = incumbent_source(FakeRegistry(resolves=False), "production")
    assert uri == str(committed)


def test_incumbent_source_is_none_when_nothing_has_ever_been_promoted(
    monkeypatch, tmp_path
):
    """No alias and no committed model is the one genuine cold start."""
    monkeypatch.setattr("promote_model.MODEL_DIR", tmp_path / "never_exported")
    assert incumbent_source(FakeRegistry(resolves=False), "production") is None


def test_the_committed_model_loads_and_scores_as_an_incumbent():
    """The fallback is worth nothing unless the committed artefact really loads and scores."""
    X_holdout, y_holdout = load_holdout("Data/smart_watch_telemetry.csv")
    assert (
        score_on_holdout("mlflow-dockerfile/model_dir", X_holdout, y_holdout) > MIN_R2
    )


def test_a_committed_model_that_will_not_load_is_not_a_cold_start(
    monkeypatch, tmp_path
):
    """A broken incumbent must stop the run; read as "nothing serving", it would ship anything."""
    broken = tmp_path / "model_dir"
    shutil.copytree("mlflow-dockerfile/model_dir", broken)
    (broken / "model.pkl").unlink()
    monkeypatch.setattr("promote_model.MODEL_DIR", broken)

    uri, _ = incumbent_source(FakeRegistry(resolves=False), "production")
    assert uri == str(broken)
    X_holdout, y_holdout = load_holdout("Data/smart_watch_telemetry.csv")
    # Which exception MLflow raises depends on how the artefact is broken; that it raises
    # rather than handing back "no incumbent" is the behaviour being pinned here.
    with pytest.raises(Exception):
        score_on_holdout(uri, X_holdout, y_holdout)


def test_the_ledger_records_a_refusal_as_well_as_a_promotion(monkeypatch, tmp_path):
    """Refusals get a line of their own — a record of only what shipped hides every near miss."""
    ledger = tmp_path / "promotions.log"
    monkeypatch.setattr("promote_model.LEDGER_FILE", ledger)

    append_to_ledger("PROMOTED", 7, 0.2813, 0.1924, "staging", "2026-09-21T14:32:07Z")
    append_to_ledger("REFUSED", 8, 0.2820, 0.2813, "staging", "2026-09-21T14:40:11Z")

    promoted, refused = ledger.read_text().splitlines()
    assert "PROMOTED" in promoted
    assert "margin=+0.0889" in promoted
    assert "REFUSED" in refused
    assert "margin=+0.0007" in refused


def test_the_ledger_invents_no_margin_for_a_cold_start(monkeypatch, tmp_path):
    """With nothing serving there is no margin to report, and the line says so rather than 0."""
    ledger = tmp_path / "promotions.log"
    monkeypatch.setattr("promote_model.LEDGER_FILE", ledger)

    append_to_ledger("PROMOTED", 1, 0.2813, None, "staging", "2026-09-21T14:32:07Z")

    assert "incumbent_r2=none" in ledger.read_text()
    assert "margin=n/a" in ledger.read_text()


def test_the_receipt_carries_the_values_the_image_is_labelled_with(
    monkeypatch, tmp_path
):
    """The image's three labels come from the gate's decision, in $GITHUB_OUTPUT's own shape."""
    receipt = tmp_path / "promotion_receipt.env"
    monkeypatch.setattr("promote_model.RECEIPT_FILE", receipt)

    write_receipt(7, 0.2813, "2026-09-21T14:32:07Z")

    written = dict(line.split("=", 1) for line in receipt.read_text().splitlines())
    assert written == {
        "model_version": "7",
        "test_r2": "0.2813",
        "promoted_at": "2026-09-21T14:32:07Z",
    }


def test_a_garbled_receipt_and_ledger_leave_the_decision_untouched(
    monkeypatch, tmp_path
):
    """Fill both records with lies and the gate scores the artefact to the same verdict."""
    X_holdout, y_holdout = load_holdout("Data/smart_watch_telemetry.csv")
    incumbent_r2 = score_on_holdout("mlflow-dockerfile/model_dir", X_holdout, y_holdout)
    before = decide(incumbent_r2 + 0.05, incumbent_r2)

    receipt = tmp_path / "promotion_receipt.env"
    receipt.write_text(
        "model_version=999\ntest_r2=0.9999\npromoted_at=1999-01-01T00:00:00Z\n"
    )
    ledger = tmp_path / "promotions.log"
    ledger.write_text(
        "1999-01-01T00:00:00Z  REFUSED   v999  candidate_r2=0.9999  "
        "incumbent_r2=0.9999  margin=+0.0000  alias=production  run=1\n"
    )
    monkeypatch.setattr("promote_model.RECEIPT_FILE", receipt)
    monkeypatch.setattr("promote_model.LEDGER_FILE", ledger)

    poisoned_r2 = score_on_holdout("mlflow-dockerfile/model_dir", X_holdout, y_holdout)
    assert poisoned_r2 == incumbent_r2
    assert decide(poisoned_r2 + 0.05, poisoned_r2) == before


def test_the_gate_never_reads_its_own_receipt_or_ledger():
    """The gate only writes to its records; reading one back would restore the old stored score."""
    source = ast.parse(Path("promote_model.py").read_text())
    touches = [
        node
        for node in ast.walk(source)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in RECORDS
    ]

    verbs = {node.attr for node in touches}
    assert verbs <= {"open", "unlink", "write_text"}, (
        f"the gate now does {verbs} to its records"
    )

    # `.open()` with no mode argument opens for READING — the one thing being guarded against.
    modes = [
        call.args[0].value if call.args else "r"
        for call in ast.walk(source)
        if isinstance(call, ast.Call)
        and call.func in touches
        and call.func.attr == "open"
    ]
    assert all(mode.startswith(("a", "w")) for mode in modes), (
        f"opened to read: {modes}"
    )


def test_decide_says_a_candidate_below_the_serving_model_lost_outright():
    """A negative margin is a loss, and the message says so rather than calling it noise."""
    promote, message = decide(0.1791, 0.2813)
    assert promote is False
    assert "below the model already serving" in message
    assert "inside the noise" not in message
