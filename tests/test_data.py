import pandas as pd
import pytest

from transport_delays.data import FEATURE_COLUMNS, transform_data, validate_raw_data


@pytest.fixture
def raw_trip():
    return {
        "trip_id": "T00001",
        "date": "2023-01-01",
        "time": "05:00:00",
        "transport_type": "Bus",
        "route_id": "Route_1",
        "origin_station": "Station_1",
        "destination_station": "Station_2",
        "scheduled_departure": "23:50:00",
        "scheduled_arrival": "00:20:00",
        "actual_departure_delay_min": 12,
        "actual_arrival_delay_min": 3,
        "weather_condition": "Rain",
        "temperature_C": 5.1,
        "humidity_percent": 52,
        "wind_speed_kmh": 46,
        "precipitation_mm": 13.0,
        "event_type": "None",
        "event_attendance_est": 500,
        "traffic_congestion_index": 81,
        "holiday": 0,
        "peak_hour": 1,
        "weekday": 6,
        "season": "Winter",
        "delayed": 1,
    }


def test_transform_engineers_time_features_and_excludes_post_trip_delays(raw_trip):
    transformed = transform_data(pd.DataFrame([raw_trip]))

    assert transformed.loc[0, "day_of_week"] == 6
    assert transformed.loc[0, "scheduled_trip_duration_min"] == 30
    assert transformed.loc[0, "delayed"] == 1
    assert set(FEATURE_COLUMNS).issubset(transformed.columns)
    assert "actual_arrival_delay_min" not in transformed.columns
    assert "actual_departure_delay_min" not in transformed.columns


def test_validation_rejects_duplicate_trip_ids(raw_trip):
    data = pd.DataFrame([raw_trip, raw_trip])

    with pytest.raises(ValueError, match="duplicate"):
        validate_raw_data(data)


def test_validation_rejects_non_binary_target(raw_trip):
    raw_trip["delayed"] = 2

    with pytest.raises(ValueError, match="only 0 or 1"):
        validate_raw_data(pd.DataFrame([raw_trip]))


def test_transform_converts_numeric_strings(raw_trip):
    raw_trip["temperature_C"] = "5.1"
    raw_trip["holiday"] = "0"

    transformed = transform_data(pd.DataFrame([raw_trip]))

    assert pd.api.types.is_numeric_dtype(transformed["temperature_C"])
    assert pd.api.types.is_numeric_dtype(transformed["holiday"])
    assert transformed.loc[0, "temperature_C"] == 5.1
