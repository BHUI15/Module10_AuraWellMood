"""Package whichever model version the promotion alias points at, ready for CD to build.

CT has just retrained and the gate has just decided. This script is the hand-off between
the two halves of the pipeline: it copies the *aliased* model out of the registry and into
`mlflow-dockerfile/model_dir` — the one directory the serving Dockerfile knows how to copy.

Notice what the download is pointed at: an alias, not a version number. That is the alias
doing real work — it is the *input* to the release, not a label added after one. On the
runner, the only thing that assigns this alias is the gate that ran a step earlier, so what
gets packaged is exactly what the gate passed, with no version number typed anywhere.

Builds on M07: there, `model_dir` was a starter artefact committed to the repo, so CD always
built the same model. Here CT regenerates it on the runner from whatever passed the gate, and
commits it back so the next run's gate has the serving model to compare against.
"""

import os
import shutil
import tempfile
from pathlib import Path

import mlflow

MODEL_NAME = "AuraWell_Mood_Regressor"

# The directory the Dockerfile does a bare `COPY model_dir /opt/ml/model` from, so the
# export has to land exactly here — the name is a contract, not a preference.
MODEL_DIR = Path("mlflow-dockerfile") / "model_dir"


def export(alias: str):
    """Replace the servable model directory with the version `alias` currently points at."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    uri = f"models:/{MODEL_NAME}@{alias}"
    print(f"Packaging {uri} for delivery...")

    # Download to a scratch directory first and only swap it into place once it looks like a
    # real model. A half-written model_dir would still build an image — and that image would
    # fail at serve time, on the VM, in front of users.
    with tempfile.TemporaryDirectory() as scratch:
        mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=scratch)

        # MLmodel is the manifest `mlflow models serve` reads; no MLmodel, no servable model.
        if not (Path(scratch) / "MLmodel").exists():
            raise RuntimeError(
                f"{uri} downloaded without an MLmodel manifest — refusing to package it."
            )

        shutil.rmtree(MODEL_DIR, ignore_errors=True)
        shutil.copytree(scratch, MODEL_DIR)

    print(f"=> PACKAGED: {uri} is now {MODEL_DIR}/ — CD can build the serving image.")


if __name__ == "__main__":
    # The same alias the gate just assigned. One string decides what gets packaged.
    export(os.getenv("PROMOTION_ALIAS", "staging"))
