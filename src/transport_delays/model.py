"""Time-aware training and evaluation helpers."""

import math

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from transport_delays.data import (
    CATEGORICAL_FEATURES,
    DATE_COLUMN,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


def split_by_date(
    data: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use earlier dates for training and the latest dates for testing."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    dates = pd.to_datetime(data[DATE_COLUMN], errors="coerce")
    if dates.isna().any():
        raise ValueError("The transformed data contains invalid trip dates.")

    unique_dates = dates.drop_duplicates().sort_values().reset_index(drop=True)
    split_index = math.floor(len(unique_dates) * (1 - test_fraction))
    if split_index < 1 or split_index >= len(unique_dates):
        raise ValueError("At least two distinct trip dates are required to split data.")

    cutoff = unique_dates.iloc[split_index]
    train = data.loc[dates < cutoff].copy()
    test = data.loc[dates >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("The chronological split produced an empty partition.")
    return train, test


def build_estimator() -> Pipeline:
    """Build a reproducible classifier with preprocessing inside the pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            # Keep missing categories distinct instead of folding them into
            # the most common real category.
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="missing"),
            ),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_predictions(
    y_true: pd.Series, y_pred: pd.Series, y_probability: pd.Series
) -> dict[str, float | None]:
    """Return classification metrics, omitting ROC AUC when only one class exists."""
    roc_auc = (
        float(roc_auc_score(y_true, y_probability))
        if y_true.nunique() == 2
        else None
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
    }


def model_features(data: pd.DataFrame) -> pd.DataFrame:
    """Select only features available before a trip's realized delay is known."""
    return data.loc[:, list(FEATURE_COLUMNS)]


def confusion_matrix_frame(
    y_true: pd.Series, y_pred: pd.Series
) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )


def prediction_frame(
    test: pd.DataFrame, y_pred: pd.Series, y_probability: pd.Series
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            ID_COLUMN: test[ID_COLUMN].to_numpy(),
            DATE_COLUMN: test[DATE_COLUMN].to_numpy(),
            "actual_delayed": test[TARGET_COLUMN].to_numpy(),
            "predicted_delayed": y_pred,
            "delay_probability": y_probability,
        }
    )
