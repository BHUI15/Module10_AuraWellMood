"""The data-quality gate for AuraWell's retraining pipeline (Activity A3 — STARTER).

Priya's CT pipeline retrains on whatever batch arrives. A1 stopped a bad *model* reaching users;
this is the guard one step upstream. Retrain automatically — but only on data we trust.

Your job: finish `TELEMETRY_SCHEMA` so it PASSES the clean batch and BLOCKS the seeded faults.
Follow the worked `steps` column, then complete the `# TODO` lines. Test as you go — from the
repo root, like everything else you run in this project:

    python src/data_validation.py Data/smart_watch_telemetry.csv                 # should PASS
    python src/data_validation.py Data/smart_watch_telemetry_nullspike.csv       # should FAIL
    python src/data_validation.py Data/smart_watch_telemetry_schemadrift.csv     # should FAIL

A gate is NOT a second cleaner. TelemetryCleaner already absorbs expected messiness (negative
steps, sleep_hours > 24), so keep your ranges wide enough to allow it and aim the gate at what
the cleaner would silently swallow: a missing column, a null *spike*, or a corrupted target.
"""

import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema
from pydantic import BaseModel, Field

# Clean batches carry ~5% missingness. This budget leaves headroom for normal noise while still
# catching a genuine spike (a new device dropping a third of its readings).
MAX_NULL_RATE = 0.15


def _null_rate_ok(series) -> bool:
    """Return True if the column's missing-value *rate* is within budget.

    A per-cell check can only ask "is THIS value null?". A null *spike* is a property of the
    whole column, so this check looks at the whole series at once.
    """
    # TODO: return whether the fraction of nulls in `series` is <= MAX_NULL_RATE.
    #       (Hint: pandas Series have .isna() and .mean().)
    raise NotImplementedError


def _null_rate_check() -> Check:
    # NOTE: `ignore_na=False` is essential. By default Pandera drops nulls BEFORE a check runs —
    # which would make a null-rate check see zero nulls and always pass. Leave it as-is.
    return Check(
        _null_rate_ok,
        element_wise=False,
        ignore_na=False,
        name=f"null_rate<={int(MAX_NULL_RATE * 100)}%",
    )


TELEMETRY_SCHEMA = DataFrameSchema(
    columns={
        "user_id": Column(str, nullable=False),
        "date": Column(str, nullable=False),
        # --- WORKED EXAMPLE ---------------------------------------------------------------
        # Wide range (negatives are fine — the cleaner .abs()-es them) + the null-rate guard.
        "steps": Column(
            float,
            checks=[Check.in_range(-20000, 60000), _null_rate_check()],
            nullable=True,
        ),
        # --- YOUR TURN --------------------------------------------------------------------
        "activity_level": Column(str, nullable=False),
        # TODO sleep_hours: float, nullable, wide range that ALLOWS the >24 messiness the
        #      cleaner handles (max seen ~48), plus the null-rate guard.
        # TODO sleep_score: float, nullable, wide range that allows >100 (max seen ~195),
        #      plus the null-rate guard.
        # TODO heart_rate_avg: float, nullable, a sane physiological range, plus the null-rate
        #      guard. (This is the column the seeded null-spike attacks.)
        # TODO mood_score: this is the TARGET — make it TIGHT. int, NOT nullable, range 1..10.
        #      A wrong-scale label is exactly the units bug that broke production in A1.
    },
    # strict=False: a MISSING required column raises (that's how renamed columns / schema drift
    # get caught) while harmless extra ones are tolerated — but only once you've listed them all.
    strict=False,
    coerce=False,
)


def validate_telemetry(df):
    """Raise if the batch breaks the contract. `lazy=True` collects ALL failures, not just the first."""
    TELEMETRY_SCHEMA.validate(df, lazy=True)


class TelemetryRecord(BaseModel):
    """The RECORD-boundary guard: one incoming reading, validated as it arrives.

    Same tool and shape as M07's `ActionPlan` — here we really are validating a single object.
    Use this at the API edge; use Pandera for the batch.
    """

    user_id: str
    date: str
    steps: float | None = Field(default=None, ge=-20000, le=60000)
    activity_level: str
    sleep_hours: float | None = Field(default=None, ge=0, le=48)
    sleep_score: float | None = Field(default=None, ge=0, le=200)
    heart_rate_avg: float | None = Field(default=None, ge=20, le=250)
    mood_score: int = Field(ge=1, le=10)


def main():
    """CLI gate: `python src/data_validation.py <csv>`. Exit 0 = trustworthy, exit 1 = block."""
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("Data/smart_watch_telemetry.csv")
    )
    df = pd.read_csv(path)
    try:
        validate_telemetry(df)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases[["column", "check", "failure_case"]].drop_duplicates(
            "column"
        )
        print(f"=> DATA QUALITY GATE FAILED for {path.name} — pipeline BLOCKED:")
        for row in cases.to_dict("records"):
            where = row["column"] or "(schema)"
            print(f"   - {where}: failed '{row['check']}' (e.g. {row['failure_case']})")
        sys.exit(1)
    print(f"=> DATA QUALITY GATE PASSED for {path.name} — safe to retrain.")


if __name__ == "__main__":
    main()
