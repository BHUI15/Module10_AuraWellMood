"""The frozen holdout — the one set of rows nobody trains on, shared by training and the gate.

The promotion gate decides by comparing two models, and that comparison only means something
if both were scored on the same rows. Keeping the split here, rather than repeating it in each
script, is what stops the two drifting apart: the moment training and the gate disagree about
which rows are the holdout, every margin the gate prints is fiction.

Builds on M07, where the split lived inside the training script because nothing else needed it.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "mood_score"
HOLDOUT_FRACTION = 0.2  # 590 of the 2,950 rows
SPLIT_SEED = 42  # the house seed: the same holdout on every machine, every run


def frozen_split(X, y):
    """Cut the data into a training pool and the frozen holdout, the same way every time.

    Returns train_test_split's own order: X_train, X_holdout, y_train, y_holdout.
    """
    return train_test_split(X, y, test_size=HOLDOUT_FRACTION, random_state=SPLIT_SEED)


def load_holdout(csv_path):
    """Read the telemetry and hand back only the holdout half, for scoring a trained model."""
    df = pd.read_csv(csv_path)
    _, X_holdout, _, y_holdout = frozen_split(df.drop(columns=[TARGET]), df[TARGET])
    return X_holdout, y_holdout
