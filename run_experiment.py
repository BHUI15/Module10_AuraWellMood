import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from src.feature_engineer import FeatureEngineer
from src.holdout import frozen_split
from src.telemetry_cleaner import TelemetryCleaner


# What the saved model needs in order to be served — and nothing else. Without this list MLflow
# infers one from whatever happens to be installed where the model is logged, so a model logged
# on a lab VM picks up extras from its conda environment (lz4 and psutil, for example)
# that the slim serving image cannot build. Read from requirements.txt so the pins live in one place.
MODEL_PACKAGES = (
    "mlflow",
    "cloudpickle",
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "scipy",
)


def model_requirements(requirements_file="requirements.txt"):
    """The serving image's install list: the repo's own pins for the packages the model imports."""
    with open(requirements_file) as fh:
        pins = {
            line.split("==")[0].strip(): line.strip()
            for line in fh
            if "==" in line and not line.lstrip().startswith("#")
        }
    missing = [name for name in MODEL_PACKAGES if name not in pins]
    if missing:
        raise SystemExit(f"{requirements_file} does not pin {', '.join(missing)}")
    return [pins[name] for name in MODEL_PACKAGES]


def load_data(file_path: str):
    """Loads and splits the dataset into features and target."""
    try:
        df = pd.read_csv(file_path)
        X = df.drop(columns=["mood_score"])
        y = df["mood_score"]
        return X, y
    except FileNotFoundError:
        print(
            f"Error: CSV not found at {file_path}. Ensure data generation script has run."
        )
        raise


def build_pipeline():
    """Constructs the complete machine learning pipeline."""
    # Dynamic Preprocessor for numeric and categorical columns
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric_columns",
                SimpleImputer(strategy="median"),
                make_column_selector(dtype_include=np.number),
            ),
            (
                "categorical_columns",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                make_column_selector(dtype_include=object),
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    # The full pipeline including custom steps
    pipeline = Pipeline(
        steps=[
            ("cleaner", TelemetryCleaner()),
            ("engineer", FeatureEngineer()),
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(random_state=42)),
        ]
    )

    # Force all sklearn transformers to output Pandas DataFrames
    pipeline.set_output(transform="pandas")
    return pipeline


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"Pipeline R2 Score: {r2:.4f}")
    print(f"Pipeline MAE: {mae:.4f}")

    # Explicitly log "final proof" metrics for pedagogical clarity
    mlflow.log_metrics({"test_r2": r2, "test_mae": mae})


def log_feature_importance(model):
    """Calculates, prints, and returns the top 3 feature importances."""
    feature_names = model[:-1].get_feature_names_out()
    importances = model.named_steps["regressor"].feature_importances_

    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values(by="importance", ascending=False)

    print("\nTop 3 Feature Importances:")
    print(importance_df.head(3).to_string(index=False))

    # Logs a JSON file that renders as a rich table in the MLflow UI
    mlflow.log_table(data=importance_df, artifact_file="feature_importance_table.json")


def main():
    # --- MLFlow Setup ---
    # Point tracking at a SQLite file in the repo folder (no external MLflow server
    # in the lab). The model registry needs a database-backed store, and sqlite gives
    # us one in a single file. It is gitignored, so it stays on your VM; the CT
    # pipeline sets the same MLFLOW_TRACKING_URI and starts a fresh one on the runner,
    # so local runs and pipeline runs use the same code path.
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    # Group all related runs under a single experiment
    mlflow.set_experiment("AuraWell_Mood_Prediction")

    # Enable autologging for scikit-learn (captures GridSearch params + CV results)
    mlflow.sklearn.autolog(
        log_models=False, log_input_examples=True, log_model_signatures=True
    )

    # 1. Load Data
    data_path = "Data/smart_watch_telemetry.csv"
    X, y = load_data(data_path)

    # 2. Split Data. The split now lives in src/holdout.py because the promotion gate needs
    #    the identical rows: it scores the incumbent and the candidate on them to decide.
    X_train, X_test, y_train, y_test = frozen_split(X, y)

    # 3. Build and Tune Pipeline
    pipeline = build_pipeline()

    param_grid = {
        # Test if dropping sleep hours actually helps the model
        "engineer__drop_sleep_hours": [True, False],
        "regressor__n_estimators": [50, 100, 200, 250, 300],  
        "regressor__max_depth": [2, 4, 5, 6, 7, None],
        "regressor__min_samples_leaf": [1, 3, 4, 5, 6],
    }

    # Wrap the entire training and evaluation in a single MLFlow run
    with mlflow.start_run(run_name="RandomForest_Optimization"):
        print("Training robust OO pipeline with MLFlow Tracking...")
        grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring="r2", n_jobs=-1)
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        print(f"\nBest Parameters Found: {grid_search.best_params_}")

        # 5. Evaluate on Holdout Data
        evaluate_model(best_model, X_test, y_test)

        # 6. Log Custom Artifacts
        log_feature_importance(best_model)

        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
            registered_model_name="AuraWell_Mood_Regressor",
            code_paths=["src/"],
            serialization_format="cloudpickle",
            pip_requirements=model_requirements(),
        )


if __name__ == "__main__":
    main()
