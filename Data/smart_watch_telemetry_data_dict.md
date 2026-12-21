# AuraWell: Smart Watch Telemetry Data Dictionary

This document describes the schema and data quality characteristics of the `smart_watch_telemetry.csv` dataset, first used in Module 7 for data cleaning and feature engineering exercises.

## Dataset Overview

The dataset contains synthetic telemetry data for **50 users** over a **59-day period** (starting 2024-01-01). It is designed to simulate realistic wearable data with intentional quality issues, non-linear relationships, and multicollinearity.

## Column Definitions

| Column Name | Data Type | Description | Expected Range / Values | Data Quality Notes |
| :--- | :--- | :--- | :--- | :--- |
| `user_id` | String | Unique identifier for the user. | `user_001` to `user_050` | No known issues. |
| `date` | Date | The record date (YYYY-MM-DD). | 2024-01-01 to 2024-02-28 | No known issues. |
| `steps` | Float | Total steps recorded for the day. | 0 to ~15,000 | **Messy**: Includes negative values (2% chance) and missing values (3% chance). |
| `activity_level` | String | Categorical classification of step count. | `Sedentary`, `Active`, `Highly Active` | **Messy**: Inconsistent casing (e.g., `active`, `ACTIVE`) and leading/trailing whitespace. |
| `sleep_hours` | Float | Total hours of sleep recorded. | 2.0 to 12.0 | **Messy**: Includes impossible values (25-48 hours, 1% chance) and missing values (2% chance). |
| `sleep_score` | Float | A proprietary score (0-100) based on duration, bedtime, and quality. | 0 to 100 | **Messy**: Includes impossible values (110-200, 1% chance) and missing values (2% chance). Highly correlated with `sleep_hours`. |
| `heart_rate_avg` | Float | Average heart rate (BPM) during the day. | 40.0 to 120.0 | **Messy**: Includes missing values (4% chance). |
| `mood_score` | Integer | User's self-reported mood score (Target Variable). | 1 to 10 | The primary target for prediction. Higher is better. |

## Known Data Quality Issues (for Exercise)

As part of the AuraWell "messy prototype" simulation, the following issues are present:

1. **Outliers/Impossible Values**: Negative step counts, sleep duration exceeding 24 hours, and sleep scores exceeding 100.
2. **Missing Data**: Distributed across most telemetry columns (Steps, Sleep, Heart Rate).
3. **Categorical Inconsistency**: `activity_level` requires normalization (stripping spaces and standardizing case).
4. **Multicollinearity**: `sleep_hours` and `sleep_score` are mathematically linked, which may affect linear model performance if both are used without treatment.
5. **Non-linearity**: The relationship between steps and mood is capped (benefit plateaus after 12,000 steps).
