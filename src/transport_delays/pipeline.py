"""Command-line entry point for the complete ETL and modeling workflow."""

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from transport_delays.data import TARGET_COLUMN, transform_data
from transport_delays.model import (
    build_estimator,
    confusion_matrix_frame,
    evaluate_predictions,
    model_features,
    prediction_frame,
    split_by_date,
)

LOGGER = logging.getLogger("transport_delays")


def run_pipeline(input_path: Path, output_dir: Path) -> dict[str, object]:
    """Validate, transform, train, evaluate, and persist the pipeline outputs."""
    LOGGER.info("Reading source data from %s", input_path)
    # Only empty cells are missing: the dataset uses the literal "None" as an
    # event_type category, which pandas would otherwise read as NaN.
    raw_data = pd.read_csv(input_path, keep_default_na=False, na_values=[""])
    transformed = transform_data(raw_data)

    processed_dir = output_dir / "data" / "processed"
    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    for directory in (processed_dir, models_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    processed_path = processed_dir / "engineered_trips.csv"
    transformed.to_csv(processed_path, index=False)
    LOGGER.info("Wrote engineered data to %s", processed_path)

    train, test = split_by_date(transformed)
    train_target = train[TARGET_COLUMN]
    if train_target.nunique() < 2:
        raise ValueError("The training period contains only one target class.")

    LOGGER.info(
        "Training on %d trips; evaluating on %d later trips", len(train), len(test)
    )
    estimator = build_estimator()
    estimator.fit(model_features(train), train_target)

    predictions = pd.Series(
        estimator.predict(model_features(test)), index=test.index, name="prediction"
    )
    probabilities = pd.Series(
        estimator.predict_proba(model_features(test))[:, 1],
        index=test.index,
        name="delay_probability",
    )
    metrics = evaluate_predictions(test[TARGET_COLUMN], predictions, probabilities)

    metrics_report: dict[str, object] = {
        "dataset_rows": int(len(transformed)),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "training_class_counts": {
            str(label): int(count)
            for label, count in train_target.value_counts().sort_index().items()
        },
        "test_class_counts": {
            str(label): int(count)
            for label, count in test[TARGET_COLUMN].value_counts().sort_index().items()
        },
        "metrics": metrics,
        "note": "The test set contains the latest dates and is not shuffled.",
    }

    model_path = models_dir / "delay_classifier.joblib"
    metrics_path = reports_dir / "metrics.json"
    confusion_path = reports_dir / "confusion_matrix.csv"
    predictions_path = reports_dir / "test_predictions.csv"

    joblib.dump(estimator, model_path)
    metrics_path.write_text(
        json.dumps(metrics_report, indent=2) + "\n", encoding="utf-8"
    )
    confusion_matrix_frame(test[TARGET_COLUMN], predictions).to_csv(confusion_path)
    prediction_frame(test, predictions, probabilities).to_csv(
        predictions_path, index=False
    )
    LOGGER.info("Saved model and reports under %s", output_dir)
    return metrics_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the public transport delay ETL and classification pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/public_transport_delays.csv"),
        help="Path to the Kaggle CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Root directory for processed data, model, and reports.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    report = run_pipeline(args.input, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
