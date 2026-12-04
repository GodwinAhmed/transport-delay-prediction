"""Input validation and feature engineering for the transport dataset."""

import pandas as pd

TARGET_COLUMN = "delayed"
ID_COLUMN = "trip_id"
DATE_COLUMN = "trip_date"

REQUIRED_COLUMNS = (
    "trip_id",
    "date",
    "time",
    "transport_type",
    "route_id",
    "origin_station",
    "destination_station",
    "scheduled_departure",
    "scheduled_arrival",
    "actual_departure_delay_min",
    "actual_arrival_delay_min",
    "weather_condition",
    "temperature_C",
    "humidity_percent",
    "wind_speed_kmh",
    "precipitation_mm",
    "event_type",
    "event_attendance_est",
    "traffic_congestion_index",
    "holiday",
    "peak_hour",
    "weekday",
    "season",
    "delayed",
)

NUMERIC_SOURCE_COLUMNS = (
    "actual_departure_delay_min",
    "actual_arrival_delay_min",
    "temperature_C",
    "humidity_percent",
    "wind_speed_kmh",
    "precipitation_mm",
    "event_attendance_est",
    "traffic_congestion_index",
    "holiday",
    "peak_hour",
    "weekday",
    "delayed",
)

CATEGORICAL_FEATURES = (
    "transport_type",
    "route_id",
    "origin_station",
    "destination_station",
    "weather_condition",
    "event_type",
    "season",
)

NUMERIC_FEATURES = (
    "temperature_C",
    "humidity_percent",
    "wind_speed_kmh",
    "precipitation_mm",
    "event_attendance_est",
    "traffic_congestion_index",
    "holiday",
    "peak_hour",
    "trip_hour",
    "trip_minute",
    "day_of_week",
    "month",
    "scheduled_departure_minute",
    "scheduled_trip_duration_min",
)

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def validate_raw_data(data: pd.DataFrame) -> None:
    """Raise a clear error if the source table cannot be safely processed."""
    if data.empty:
        raise ValueError("The input CSV contains no rows.")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(
            "The input CSV is missing required columns: "
            + ", ".join(missing_columns)
        )

    if data[ID_COLUMN].isna().any():
        raise ValueError("Column 'trip_id' contains missing values.")
    if data[ID_COLUMN].duplicated().any():
        raise ValueError("Column 'trip_id' contains duplicate values.")

    target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("Column 'delayed' must contain only 0 or 1 values.")

    for column in NUMERIC_SOURCE_COLUMNS:
        converted = pd.to_numeric(data[column], errors="coerce")
        invalid = data[column].notna() & converted.isna()
        if invalid.any():
            raise ValueError(f"Column '{column}' contains non-numeric values.")

    timestamp = pd.to_datetime(
        data["date"].astype(str) + " " + data["time"].astype(str),
        errors="coerce",
    )
    if timestamp.isna().any():
        raise ValueError("Columns 'date' and 'time' contain invalid timestamps.")

    for column in ("scheduled_departure", "scheduled_arrival"):
        parsed = pd.to_timedelta(data[column].astype(str), errors="coerce")
        if parsed.isna().any():
            raise ValueError(f"Column '{column}' contains invalid times.")


def transform_data(data: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready columns and remove identifiers and post-trip leakage."""
    validate_raw_data(data)
    transformed = data.copy()
    timestamp = pd.to_datetime(
        transformed["date"].astype(str) + " " + transformed["time"].astype(str)
    )
    scheduled_departure = pd.to_timedelta(
        transformed["scheduled_departure"].astype(str)
    )
    scheduled_arrival = pd.to_timedelta(transformed["scheduled_arrival"].astype(str))

    transformed[DATE_COLUMN] = timestamp.dt.strftime("%Y-%m-%d")
    transformed["trip_hour"] = timestamp.dt.hour
    transformed["trip_minute"] = timestamp.dt.minute
    transformed["day_of_week"] = timestamp.dt.day_of_week
    transformed["month"] = timestamp.dt.month
    transformed["scheduled_departure_minute"] = (
        scheduled_departure.dt.total_seconds() // 60
    )
    duration_minutes = (
        scheduled_arrival.dt.total_seconds()
        - scheduled_departure.dt.total_seconds()
    ) // 60
    transformed["scheduled_trip_duration_min"] = duration_minutes.where(
        duration_minutes >= 0, duration_minutes + 24 * 60
    )

    for column in NUMERIC_SOURCE_COLUMNS:
        transformed[column] = pd.to_numeric(transformed[column])

    transformed[TARGET_COLUMN] = pd.to_numeric(
        transformed[TARGET_COLUMN], errors="raise"
    ).astype("int64")
    return transformed.loc[
        :, [ID_COLUMN, DATE_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
    ]
