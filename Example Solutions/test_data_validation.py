"""Behaviour tests for the A3 data-quality gate: it passes trustworthy batches and blocks the
three seeded faults (null spike, schema drift, corrupted target)."""

import pandas as pd
import pandera.pandas as pa
import pytest
from pydantic import ValidationError
from src.data_validation import TelemetryRecord, validate_telemetry


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """A known-good telemetry batch — the same data the pipeline trains on happily."""
    return pd.read_csv("Data/smart_watch_telemetry.csv")


def test_validate_passes_on_clean_batch(clean_df):
    """A clean batch — messy but within contract — sails through the gate."""
    validate_telemetry(clean_df)  # must not raise


def test_validate_flags_null_spike(clean_df):
    """A 30% missing-rate in heart_rate_avg trips the null-rate check (not a per-cell check)."""
    spike = clean_df.copy()
    spike.loc[spike.sample(frac=0.30, random_state=42).index, "heart_rate_avg"] = None
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        validate_telemetry(spike)
    failed = exc.value.failure_cases
    assert (failed["column"] == "heart_rate_avg").any()
    assert failed["check"].str.contains("null_rate").any()


def test_validate_flags_schema_drift(clean_df):
    """A renamed column (the new watch sends hr_bpm) is caught as a missing required column."""
    drift = clean_df.rename(columns={"heart_rate_avg": "hr_bpm"})
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        validate_telemetry(drift)
    assert (exc.value.failure_cases["failure_case"] == "heart_rate_avg").any()


def test_validate_flags_corrupted_target(clean_df):
    """A target on the wrong scale (the A1 units bug) breaks the tight mood_score contract."""
    units_bug = clean_df.copy()
    units_bug["mood_score"] = units_bug["mood_score"] * 100
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        validate_telemetry(units_bug)
    assert (exc.value.failure_cases["column"] == "mood_score").any()


def test_telemetry_record_accepts_a_valid_reading():
    """The record-boundary guard admits one well-formed reading."""
    rec = TelemetryRecord(
        user_id="user_001",
        date="2024-01-01",
        steps=7420.0,
        activity_level="Active",
        sleep_hours=8.2,
        sleep_score=98.0,
        heart_rate_avg=55.49,
        mood_score=8,
    )
    assert rec.mood_score == 8


def test_telemetry_record_rejects_an_out_of_range_target():
    """A single record with a mood score of 800 is refused at the edge."""
    with pytest.raises(ValidationError):
        TelemetryRecord(
            user_id="user_001",
            date="2024-01-01",
            steps=7420.0,
            activity_level="Active",
            sleep_hours=8.2,
            sleep_score=98.0,
            heart_rate_avg=55.49,
            mood_score=800,
        )
