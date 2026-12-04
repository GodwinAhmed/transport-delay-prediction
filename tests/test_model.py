import pandas as pd
import pytest

from transport_delays.model import evaluate_predictions, split_by_date


def test_split_by_date_keeps_latest_date_out_of_training():
    data = pd.DataFrame(
        {
            "trip_date": ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-03"],
            "delayed": [0, 1, 0, 1],
        }
    )

    train, test = split_by_date(data, test_fraction=0.34)

    assert set(train["trip_date"]) == {"2023-01-01"}
    assert set(test["trip_date"]) == {"2023-01-02", "2023-01-03"}


def test_split_by_date_rejects_a_single_unique_date():
    data = pd.DataFrame({"trip_date": ["2023-01-01"], "delayed": [0]})

    with pytest.raises(ValueError, match="two distinct trip dates"):
        split_by_date(data)


def test_evaluate_predictions_omits_roc_auc_for_single_class():
    y_true = pd.Series([1, 1, 1])
    metrics = evaluate_predictions(y_true, pd.Series([1, 0, 1]), pd.Series([0.9, 0.2, 0.7]))

    assert metrics["roc_auc"] is None
    assert metrics["recall"] == 2 / 3


def test_evaluate_predictions_reports_roc_auc_for_two_classes():
    y_true = pd.Series([0, 1, 0, 1])
    metrics = evaluate_predictions(
        y_true, pd.Series([0, 1, 1, 1]), pd.Series([0.1, 0.8, 0.6, 0.9])
    )

    assert metrics["roc_auc"] == 1.0
    assert metrics["accuracy"] == 0.75
