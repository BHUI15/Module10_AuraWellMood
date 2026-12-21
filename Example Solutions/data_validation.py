"""The data-quality gate for AuraWell's retraining pipeline (Activity A3 — worked solution).

Priya's CT pipeline retrains on whatever batch arrives. A1 stopped a bad *model* reaching users;
this is the guard one step upstream. Retrain automatically — but only on data we trust.

Two boundaries, two tools:

  * BATCH (`TELEMETRY_SCHEMA`) -> **Pandera**. The checks that matter are properties of a
    *column*, not a row — is it present? what fraction is null? — invisible one record at a time.
  * RECORD (`TelemetryRecord`, at the bottom) -> **pydantic**, the same tool as M07's `ActionPlan`.

A gate is NOT a second cleaner. `TelemetryCleaner` already absorbs expected messiness (`.abs()`-es
negative steps, masks impossible sleep values), so this schema stays permissive on that and
catches what the cleaner would silently swallow: a missing column, a null *spike*, a bad target.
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
    """True if the column's missing-value *rate* is within budget.

    `ignore_na=False` on the Check is load-bearing: by default Pandera drops nulls before a
    check runs, which would make a null-rate check see zero nulls and always pass.
    """
    return series.isna().mean() <= MAX_NULL_RATE


def _null_rate_check() -> Check:
    return Check(
        _null_rate_ok,
        element_wise=False,
        ignore_na=False,
        name=f"null_rate<={int(MAX_NULL_RATE * 100)}%",
    )


# Ranges are deliberately WIDE — they allow the messiness the cleaner handles and only trip on
# corruption. `mood_score` (the target) is the exception: it is tight, because a wrong label is
# fatal to training (this is exactly the units bug that broke production in A1).
TELEMETRY_SCHEMA = DataFrameSchema(
    columns={
        "user_id": Column(str, nullable=False),
        "date": Column(str, nullable=False),
        "steps": Column(
            float,
            checks=[Check.in_range(-20000, 60000), _null_rate_check()],
            nullable=True,
        ),
        "activity_level": Column(str, nullable=False),
        "sleep_hours": Column(
            float, checks=[Check.in_range(0, 48), _null_rate_check()], nullable=True
        ),
        "sleep_score": Column(
            float, checks=[Check.in_range(0, 200), _null_rate_check()], nullable=True
        ),
        "heart_rate_avg": Column(
            float, checks=[Check.in_range(20, 250), _null_rate_check()], nullable=True
        ),
        "mood_score": Column(int, checks=[Check.in_range(1, 10)], nullable=False),
    },
    # strict=False: extra columns are tolerated, but a MISSING required column is an error —
    # which is how a renamed column (schema drift) gets caught.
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
    """CLI gate: `python src/data_validation.py <csv>`. Exit 0 = trustworthy, exit 1 = block the pipeline."""
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("Data/smart_watch_telemetry.csv")
    )
    df = pd.read_csv(path)
    try:
        validate_telemetry(df)
    except pa.errors.SchemaErrors as exc:
        # A human-readable incident summary, one line per failed check — this is what a tired
        # on-call engineer reads at 09:00, not a stack trace.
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
