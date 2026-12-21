import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, drop_user_id=True, drop_sleep_hours=True):
        self.drop_user_id = drop_user_id
        self.drop_sleep_hours = drop_sleep_hours

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def transform(self, X):
        X_engineered = X.copy()

        if "date" in X_engineered.columns:
            date_series = pd.to_datetime(X_engineered["date"], errors="coerce")
            X_engineered["is_weekend"] = (
                (date_series.dt.dayofweek >= 5).fillna(False).astype(int)
            )
            X_engineered = X_engineered.drop(columns=["date"])

        if self.drop_user_id and "user_id" in X_engineered.columns:
            X_engineered = X_engineered.drop(columns=["user_id"])

        if self.drop_sleep_hours and "sleep_hours" in X_engineered.columns:
            X_engineered = X_engineered.drop(columns=["sleep_hours"])

        return X_engineered

    def get_feature_names_out(self, input_features=None):
        # We must explicitly tell Scikit-Learn which columns we dropped and added
        features = (
            list(input_features)
            if input_features is not None
            else list(self.feature_names_in_)
        )

        if "date" in features:
            features.remove("date")
            features.append("is_weekend")

        if self.drop_user_id and "user_id" in features:
            features.remove("user_id")

        if self.drop_sleep_hours and "sleep_hours" in features:
            features.remove("sleep_hours")

        return np.array(features, dtype=object)
