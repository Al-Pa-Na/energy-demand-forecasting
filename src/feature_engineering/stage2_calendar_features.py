import argparse
import calendar
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "data/processed/stage2/calendar_features"
)

AUDIT_DIR = (
    ROOT / "outputs/stage2/technical/task_1_1"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MONTHS = [
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
]

INTERVAL_MINUTES = 15
SLOTS_PER_DAY = 96
SLOTS_PER_WEEK = 672


# ============================================================
# UTILITIES
# ============================================================

def sql_path(path):

    return str(path).replace(
        "\\", "/"
    ).replace(
        "'", "''"
    )


def month_bounds(month):

    origin = pd.Timestamp(
        f"{month}-01"
    )

    next_month = (
        origin
        + pd.offsets.MonthBegin(1)
    )

    return origin, next_month


def cyclical_encoding(values, period):

    angle = (
        2.0
        * np.pi
        * values
        / period
    )

    return (
        np.sin(angle).astype("float32"),
        np.cos(angle).astype("float32")
    )


# ============================================================
# CALENDAR FEATURE GENERATION
# ============================================================

def generate_calendar(month):

    origin, next_month = (
        month_bounds(month)
    )

    days_in_month = (
        next_month - origin
    ).days

    expected_rows = (
        days_in_month
        * SLOTS_PER_DAY
    )

    # Generate all possible interval-start timestamps.
    #
    # This is a calendar dimension, not a submission.
    # Actual forecasting keys will be joined later.

    starts = pd.date_range(

        start=origin,

        end=next_month,

        freq="15min",

        inclusive="left"
    )

    ends = starts + pd.Timedelta(
        minutes=INTERVAL_MINUTES
    )

    df = pd.DataFrame({

        "INTERVAL_END_TIME": ends,

        "interval_start": starts,

        "forecast_origin": origin,
    })

    # --------------------------------------------------------
    # A. Intraday features
    # --------------------------------------------------------

    df["hour"] = (
        starts.hour.astype("int8")
    )

    df["minute"] = (
        starts.minute.astype("int8")
    )

    df["slot"] = (

        starts.hour * 4

        + starts.minute // 15

    ).astype("int16")

    # --------------------------------------------------------
    # B. Weekly features
    # --------------------------------------------------------

    # ISO weekday:
    # Monday = 1, Sunday = 7

    df["weekday"] = (

        starts.dayofweek + 1

    ).astype("int8")

    df["is_weekend"] = (

        starts.dayofweek >= 5

    ).astype("int8")

    df["is_monday"] = (

        starts.dayofweek == 0

    ).astype("int8")

    df["is_friday"] = (

        starts.dayofweek == 4

    ).astype("int8")

    df["iso_week"] = (

        starts.isocalendar().week

        .to_numpy(dtype=np.int16)
    )

    df["iso_year"] = (

        starts.isocalendar().year

        .to_numpy(dtype=np.int16)
    )

    df["weekly_slot"] = (

        (
            df["weekday"].astype("int16") - 1
        ) * SLOTS_PER_DAY

        + df["slot"].astype("int16")

    ).astype("int16")

    # --------------------------------------------------------
    # C. Monthly and annual features
    # --------------------------------------------------------

    df["year"] = (
        starts.year.astype("int16")
    )

    df["month"] = (
        starts.month.astype("int8")
    )

    df["day_of_month"] = (
        starts.day.astype("int8")
    )

    df["days_in_month"] = (
        np.int8(days_in_month)
    )

    df["day_of_year"] = (
        starts.dayofyear.astype("int16")
    )

    df["quarter"] = (
        starts.quarter.astype("int8")
    )

    df["is_leap_year"] = (

        starts.is_leap_year

    ).astype("int8")

    df["days_in_year"] = np.where(

        df["is_leap_year"] == 1,

        366,

        365

    ).astype("int16")

    # --------------------------------------------------------
    # D. Calendar boundaries
    # --------------------------------------------------------

    df["is_month_start_day"] = (

        starts.day == 1

    ).astype("int8")

    df["is_month_end_day"] = (

        starts.day == days_in_month

    ).astype("int8")

    df["is_first_week"] = (

        starts.day <= 7

    ).astype("int8")

    df["is_last_week"] = (

        starts.day > days_in_month - 7

    ).astype("int8")

    df["is_week_start_day"] = (

        starts.dayofweek == 0

    ).astype("int8")

    df["week_of_month"] = (

        (starts.day - 1) // 7 + 1

    ).astype("int8")

    # --------------------------------------------------------
    # E. Forecast horizon
    # --------------------------------------------------------

    df["forecast_day"] = (

        starts.day - 1

    ).astype("int8")

    df["forecast_interval"] = np.arange(

        expected_rows,

        dtype=np.int32
    )

    df["forecast_hours"] = (

        df["forecast_interval"]

        * 0.25

    ).astype("float32")

    df["forecast_fraction"] = (

        df["forecast_interval"]

        / expected_rows

    ).astype("float32")

    df["days_remaining_after_day"] = (

        days_in_month

        - df["day_of_month"]

    ).astype("int8")

    # --------------------------------------------------------
    # F. Generic time-of-day categories
    # --------------------------------------------------------

    # These are deterministic time bands.
    # They are not empirical peak-hour classifications.
    #
    # 0 = Night       : 00:00-05:59
    # 1 = Morning     : 06:00-11:59
    # 2 = Afternoon   : 12:00-17:59
    # 3 = Evening     : 18:00-23:59

    df["time_band"] = (

        df["hour"] // 6

    ).astype("int8")

    df["is_night"] = (

        df["time_band"] == 0

    ).astype("int8")

    df["is_morning"] = (

        df["time_band"] == 1

    ).astype("int8")

    df["is_afternoon"] = (

        df["time_band"] == 2

    ).astype("int8")

    df["is_evening"] = (

        df["time_band"] == 3

    ).astype("int8")

    # --------------------------------------------------------
    # G. Cyclical daily encoding
    # --------------------------------------------------------

    df["daily_sin"], df["daily_cos"] = (

        cyclical_encoding(

            df["slot"].to_numpy(),

            SLOTS_PER_DAY
        )
    )

    # Second harmonic captures twice-daily patterns.

    df["daily_sin_2"], df["daily_cos_2"] = (

        cyclical_encoding(

            2 * df["slot"].to_numpy(),

            SLOTS_PER_DAY
        )
    )

    # --------------------------------------------------------
    # H. Cyclical weekly encoding
    # --------------------------------------------------------

    df["weekday_sin"], df["weekday_cos"] = (

        cyclical_encoding(

            df["weekday"].to_numpy() - 1,

            7
        )
    )

    df["weekly_sin"], df["weekly_cos"] = (

        cyclical_encoding(

            df["weekly_slot"].to_numpy(),

            SLOTS_PER_WEEK
        )
    )

    # --------------------------------------------------------
    # I. Cyclical annual encoding
    # --------------------------------------------------------

    annual_position = (

        df["day_of_year"].to_numpy() - 1

        + df["slot"].to_numpy()

        / SLOTS_PER_DAY
    )

    df["annual_sin"], df["annual_cos"] = (

        cyclical_encoding(

            annual_position,

            df["days_in_year"].to_numpy()
        )
    )

    df["month_sin"], df["month_cos"] = (

        cyclical_encoding(

            df["month"].to_numpy() - 1,

            12
        )
    )

    return df


# ============================================================
# CALENDAR VALIDATION
# ============================================================

def validate_calendar(df, month):

    origin, next_month = (
        month_bounds(month)
    )

    year, month_number = map(

        int,

        month.split("-")
    )

    expected_days = calendar.monthrange(

        year,

        month_number

    )[1]

    expected_rows = (

        expected_days

        * SLOTS_PER_DAY
    )

    rows = len(df)

    unique_keys = (

        df["INTERVAL_END_TIME"]

        .nunique()
    )

    null_values = int(

        df.isna().sum().sum()
    )

    duplicates = rows - unique_keys

    assert rows == expected_rows, (
        "Incorrect calendar row count"
    )

    assert duplicates == 0, (
        "Duplicate calendar timestamps"
    )

    assert null_values == 0, (
        "Unexpected null calendar features"
    )

    assert (

        df["interval_start"].min()

        == origin

    ), "Incorrect calendar start"

    assert (

        df["INTERVAL_END_TIME"].min()

        == origin + pd.Timedelta(minutes=15)

    ), "Incorrect first interval-end time"

    assert (

        df["INTERVAL_END_TIME"].max()

        == next_month

    ), "Incorrect final interval-end time"

    assert (

        df["interval_start"].max()

        == next_month - pd.Timedelta(minutes=15)

    ), "Incorrect last interval-start time"

    assert (

        df["slot"].between(0, 95)

    ).all(), "Invalid daily slot"

    assert (

        df["weekday"].between(1, 7)

    ).all(), "Invalid ISO weekday"

    assert (

        df["weekly_slot"].between(0, 671)

    ).all(), "Invalid weekly slot"

    assert (

        df["forecast_interval"].to_numpy()

        == np.arange(expected_rows)

    ).all(), "Invalid forecast horizon"

    # Ensure exactly 96 calendar intervals per day.

    daily_counts = df.groupby(

        df["interval_start"].dt.date

    ).size()

    assert len(daily_counts) == expected_days

    assert (

        daily_counts == SLOTS_PER_DAY

    ).all(), "Incomplete calendar days"

    # Ensure interval-end timestamps are 15 minutes apart.

    differences = (

        df["INTERVAL_END_TIME"]

        .diff()

        .dropna()
    )

    assert (

        differences == pd.Timedelta(minutes=15)

    ).all(), "Calendar interval discontinuity"

    # Validate numeric ranges.

    numeric = df.select_dtypes(

        include=[np.number]
    )

    assert np.isfinite(

        numeric.to_numpy()

    ).all(), "Non-finite calendar features"

    # Validate cyclical encodings.

    cyclical_pairs = [
        ("daily_sin", "daily_cos"),

        ("daily_sin_2", "daily_cos_2"),

        ("weekday_sin", "weekday_cos"),

        ("weekly_sin", "weekly_cos"),

        ("annual_sin", "annual_cos"),

        ("month_sin", "month_cos"),
    ]

    for sine_col, cosine_col in cyclical_pairs:

        magnitude = (

            df[sine_col].to_numpy() ** 2

            + df[cosine_col].to_numpy() ** 2
        )

        assert np.allclose(

            magnitude,

            1.0,

            atol=1e-6

        ), (
            f"Cyclical encoding failed: "
            f"{sine_col}"
        )

    # Check that exactly one time-of-day category
    # is enabled for every interval.

    time_bands = [

        "is_night",

        "is_morning",

        "is_afternoon",

        "is_evening",
    ]

    assert (

        df[time_bands].sum(axis=1) == 1

    ).all(), "Time-band classification failure"

    # Calendar dimension must never contain labels
    # or actual electrical measurements.

    prohibited_columns = [

        "actual_target",

        "Int-kWh-I",

        "prediction",

        "actual_demand",
    ]

    assert not any(

        column in df.columns

        for column in prohibited_columns

    ), "Prohibited data in calendar dimension"

    audit = {

        "month": month,

        "forecast_origin": origin,

        "calendar_rows": rows,

        "expected_rows": expected_rows,

        "unique_timestamps": unique_keys,

        "calendar_days": expected_days,

        "weekend_days": int(

            df["is_weekend"].sum()

            / SLOTS_PER_DAY
        ),

        "weekday_days": int(

            (
                df["is_weekend"] == 0
            ).sum()

            / SLOTS_PER_DAY
        ),

        "first_interval_end":

            df["INTERVAL_END_TIME"].min(),

        "last_interval_end":

            df["INTERVAL_END_TIME"].max(),

        "calendar_feature_columns":

            len(df.columns) - 3,

        "duplicate_keys": duplicates,

        "null_values": null_values,

        "cyclical_pairs_validated":

            len(cyclical_pairs),

        "status": "PASS",
    }

    return audit


# ============================================================
# PARQUET EXPORT
# ============================================================

def save_calendar(df, month):

    output_path = (

        OUTPUT_DIR

        / f"{month}_calendar_features.parquet"
    )

    temporary = (

        OUTPUT_DIR

        / f"{month}_calendar_features.tmp.parquet"
    )

    if temporary.exists():

        temporary.unlink()

    con = duckdb.connect()

    try:

        con.register(

            "calendar_df",

            df
        )

        con.execute(f"""
            COPY calendar_df

            TO '{sql_path(temporary)}'

            (
                FORMAT PARQUET,

                COMPRESSION ZSTD
            )
        """)

    finally:

        con.close()

    temporary.replace(

        output_path
    )

    return output_path


# ============================================================
# MONTHLY EXECUTION
# ============================================================

def run_month(month):

    print("\n" + "=" * 60)

    print(
        f"GENERATING CALENDAR FEATURES: {month}"
    )

    print("=" * 60)

    df = generate_calendar(month)

    audit = validate_calendar(

        df,

        month
    )

    path = save_calendar(

        df,

        month
    )

    audit_path = (

        AUDIT_DIR

        / f"{month}_calendar_feature_audit.csv"
    )

    pd.DataFrame([audit]).to_csv(

        audit_path,

        index=False
    )

    print(
        f"Forecast origin      : "
        f"{audit['forecast_origin']}"
    )

    print(
        f"Calendar days        : "
        f"{audit['calendar_days']}"
    )

    print(
        f"Calendar intervals   : "
        f"{audit['calendar_rows']:,}"
    )

    print(
        f"Unique timestamps    : "
        f"{audit['unique_timestamps']:,}"
    )

    print(
        f"Weekdays             : "
        f"{audit['weekday_days']}"
    )

    print(
        f"Weekend days         : "
        f"{audit['weekend_days']}"
    )

    print(
        f"Calendar features    : "
        f"{audit['calendar_feature_columns']}"
    )

    print(
        f"First interval end   : "
        f"{audit['first_interval_end']}"
    )

    print(
        f"Last interval end    : "
        f"{audit['last_interval_end']}"
    )

    print(
        f"Duplicate timestamps : "
        f"{audit['duplicate_keys']}"
    )

    print(
        f"Null feature values  : "
        f"{audit['null_values']}"
    )

    print(
        f"Cyclical pairs passed: "
        f"{audit['cyclical_pairs_validated']}"
    )

    print(
        f"Output: {path.name}"
    )

    print(
        "Calendar validation: PASS"
    )

    print("\n--- MIDNIGHT BOUNDARY CHECK ---")

    print(

        df[
            [
                "INTERVAL_END_TIME",

                "interval_start",

                "hour",

                "slot",

                "weekday",

                "forecast_day"
            ]
        ].tail(3).to_string(index=False)
    )

    print("\n--- DAILY COVERAGE ---")

    print(

        df.groupby(

            "weekday"

        ).size().to_string()
    )


# ============================================================
# CONSOLIDATED AUDIT
# ============================================================

def consolidate():

    parts = []

    for month in MONTHS:

        audit_path = (

            AUDIT_DIR

            / f"{month}_calendar_feature_audit.csv"
        )

        parquet_path = (

            OUTPUT_DIR

            / f"{month}_calendar_features.parquet"
        )

        if not audit_path.exists():

            raise FileNotFoundError(
                audit_path
            )

        if not parquet_path.exists():

            raise FileNotFoundError(
                parquet_path
            )

        audit = pd.read_csv(

            audit_path
        )

        assert len(audit) == 1

        assert (

            audit["status"] == "PASS"

        ).all()

        parts.append(audit)

    consolidated = pd.concat(

        parts,

        ignore_index=True
    )

    assert len(consolidated) == 12

    assert (

        consolidated["duplicate_keys"] == 0

    ).all()

    assert (

        consolidated["null_values"] == 0

    ).all()

    assert (

        consolidated["calendar_rows"]

        == consolidated["expected_rows"]

    ).all()

    # Nov 2025-Oct 2026 covers 365 calendar days.

    assert (

        consolidated["calendar_rows"].sum()

        == 365 * SLOTS_PER_DAY
    )

    output_path = (

        AUDIT_DIR

        / "calendar_features_consolidated_audit.csv"
    )

    consolidated.to_csv(

        output_path,

        index=False
    )

    print("\n--- CONSOLIDATED CALENDAR AUDIT ---")

    print(

        consolidated[
            [
                "month",

                "calendar_days",

                "calendar_rows",

                "weekday_days",

                "weekend_days",

                "calendar_feature_columns",

                "status",
            ]
        ].to_string(index=False)
    )

    print(

        f"\nMonths generated: "
        f"{len(consolidated)}"
    )

    print(

        f"Total calendar intervals: "

        f"{consolidated['calendar_rows'].sum():,}"
    )

    print(
        "Duplicate timestamps: 0"
    )

    print(
        "Null calendar features: 0"
    )

    print(
        "Calendar feature validation: PASS"
    )

    print(
        f"Consolidated audit: {output_path.name}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--month",

        choices=MONTHS + ["all"],

        default=None
    )

    parser.add_argument(

        "--consolidate",

        action="store_true"
    )

    args = parser.parse_args()

    print(
        "--- STAGE 2 TECHNICAL TASK 1.1(B) ---"
    )

    print(
        "Advanced temporal and calendar features"
    )

    print(
        f"Interval resolution: "
        f"{INTERVAL_MINUTES} minutes"
    )

    print(
        f"Daily calendar slots: "
        f"{SLOTS_PER_DAY}"
    )

    print(
        "Future actual telemetry required: NO"
    )

    if args.month == "all":

        for month in MONTHS:

            run_month(month)

        consolidate()

    elif args.month:

        run_month(args.month)

    elif args.consolidate:

        consolidate()

    else:

        parser.error(

            "Specify --month or --consolidate"
        )

    print(
        "\n--- CALENDAR FEATURE GENERATION COMPLETE ---"
    )


if __name__ == "__main__":

    main()