import json

import joblib
import pandas as pd

from transport_delays.data import CATEGORICAL_FEATURES
from transport_delays.pipeline import run_pipeline


def write_trips_csv(path):
    rows = []
    for i in range(20):
        rows.append(
            {
                "trip_id": f"T{i:05d}",
                "date": f"2023-01-{i // 2 + 1:02d}",
                "time": "08:00:00",
                "transport_type": "Bus" if i % 3 else "Train",
                "route_id": f"Route_{i % 4}",
                "origin_station": f"Station_{i % 5}",
                "destination_station": f"Station_{(i + 1) % 5}",
                "scheduled_departure": "08:00:00",
                "scheduled_arrival": "08:40:00",
                "actual_departure_delay_min": i,
                "actual_arrival_delay_min": i,
                "weather_condition": "Rain" if i % 2 else "Clear",
                "temperature_C": 10 + i,
                "humidity_percent": 50,
                "wind_speed_kmh": 10,
                "precipitation_mm": "" if i == 3 else 1.0,
                "event_type": "None" if i % 4 else "Concert",
                "event_attendance_est": 0 if i % 4 else 1000,
                "traffic_congestion_index": 40 + i,
                "holiday": 0,
                "peak_hour": i % 2,
                "weekday": 0,
                "season": "Winter",
                "delayed": i % 2,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_run_pipeline_writes_outputs_and_keeps_none_category(tmp_path):
    input_path = tmp_path / "trips.csv"
    write_trips_csv(input_path)

    report = run_pipeline(input_path, tmp_path)

    for relative in (
        "data/processed/engineered_trips.csv",
        "models/delay_classifier.joblib",
        "reports/metrics.json",
        "reports/confusion_matrix.csv",
        "reports/test_predictions.csv",
    ):
        assert (tmp_path / relative).is_file(), relative
    assert report["dataset_rows"] == 20
    assert report["training_rows"] + report["test_rows"] == 20
    saved = json.loads((tmp_path / "reports/metrics.json").read_text())
    assert saved["metrics"] == report["metrics"]

    # "None" must reach the model as its own event category, not as NaN.
    model = joblib.load(tmp_path / "models/delay_classifier.joblib")
    encoder = (
        model.named_steps["preprocessing"]
        .named_transformers_["categorical"]
        .named_steps["one_hot"]
    )
    event_categories = encoder.categories_[CATEGORICAL_FEATURES.index("event_type")]
    assert "None" in event_categories
