import argparse
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

OPERATIONAL_DIR = (
    ROOT / "data/processed/operational_features"
)

STATISTICS_DIR = (
    ROOT / "outputs/operational_analysis/statistics"
)

CALENDAR_DIR = (
    ROOT / "data/processed/stage2/calendar_features"
)

GEOGRAPHICAL_DIR = (
    ROOT / "data/processed/stage2/geographical_features"
)

EVENT_DIR = (
    OPERATIONAL_DIR / "calendar"
)

OUTPUT_DIR = (
    ROOT / "data/processed/stage2/external_features"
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

WEATHER_REFERENCE = (

    STATISTICS_DIR

    / "historical_weather_reference_profiles.csv"
)

WEATHER_MAPPING = (

    STATISTICS_DIR

    / "circle_weather_location_mapping.csv"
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

WEATHER_FEATURES = [

    "climate_temperature_mean",

    "climate_temperature_std",

    "climate_temperature_p10",

    "climate_temperature_p90",

    "climate_humidity_mean",

    "climate_apparent_temperature_mean",

    "climate_precipitation_mean",

    "climate_rain_probability",

    "climate_wind_speed_mean",

    "climate_cloud_cover_mean",

    "climate_solar_radiation_mean",

    "climate_cooling_proxy_mean",
]

GENERAL_EVENT_FLAGS = [

    "is_event_day",

    "is_festival",

    "is_commemorative_day",

    "is_government_holiday",

    "is_optional_holiday",

    "is_special_workday",

    "is_weekend_listed_event",

    "is_pre_event_day",

    "is_post_event_day",
]

# Fixed-date observance indicators are separate
# from official holiday declarations.

FIXED_DATE_OBSERVANCES = {

    "fixed_republic_day": (1, 26),

    "fixed_utkal_divas": (4, 1),

    "fixed_independence_day": (8, 15),

    "fixed_gandhi_jayanti": (10, 2),

    "fixed_christmas": (12, 25),
}


# ============================================================
# UTILITIES
# ============================================================

def sql_path(path):

    return str(path).replace(
        "\\", "/"
    ).replace(
        "'", "''"
    )


def read_parquet(path):

    if not path.exists():

        raise FileNotFoundError(path)

    con = duckdb.connect()

    try:

        return con.execute(f"""
            SELECT *

            FROM read_parquet(
                '{sql_path(path)}'
            )
        """).df()

    finally:

        con.close()


def parquet_columns(path):

    con = duckdb.connect()

    try:

        return con.execute(f"""
            DESCRIBE

            SELECT *

            FROM read_parquet(
                '{sql_path(path)}'
            )
        """).df()["column_name"].tolist()

    finally:

        con.close()


def save_parquet(df, path):

    temporary = path.with_name(

        path.stem + ".tmp.parquet"
    )

    if temporary.exists():

        temporary.unlink()

    con = duckdb.connect()

    try:

        con.register(
            "external_df",
            df
        )

        con.execute(f"""
            COPY external_df

            TO '{sql_path(temporary)}'

            (
                FORMAT PARQUET,

                COMPRESSION ZSTD
            )
        """)

    finally:

        con.close()

    temporary.replace(path)

    print(
        f"Saved: {path.name}"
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


# ============================================================
# WEATHER REFERENCE LOADING
# ============================================================

def load_weather_reference():

    if not WEATHER_REFERENCE.exists():

        raise FileNotFoundError(
            WEATHER_REFERENCE
        )

    if not WEATHER_MAPPING.exists():

        raise FileNotFoundError(
            WEATHER_MAPPING
        )

    weather = pd.read_csv(
        WEATHER_REFERENCE
    )

    mapping = pd.read_csv(
        WEATHER_MAPPING
    )

    required_weather = [

        "weather_location",

        "month",

        "hour",

        "weather_reference_samples",

        *WEATHER_FEATURES
    ]

    missing_weather = [

        column

        for column in required_weather

        if column not in weather.columns
    ]

    assert not missing_weather, (
        f"Missing weather statistics: {missing_weather}"
    )

    required_mapping = [

        "circle",

        "weather_location"
    ]

    assert all(

        column in mapping.columns

        for column in required_mapping
    )

    weather = weather[
        required_weather
    ].copy()

    mapping = mapping[
        required_mapping
    ].copy()

    weather["weather_location"] = (

        weather["weather_location"]

        .astype("string")

        .str.strip()

        .str.lower()
    )

    mapping["weather_location"] = (

        mapping["weather_location"]

        .astype("string")

        .str.strip()

        .str.lower()
    )

    mapping["circle"] = (

        mapping["circle"]

        .astype("string")

        .str.strip()
    )

    weather["month"] = (

        pd.to_numeric(
            weather["month"],
            errors="raise"
        )

        .astype("int16")
    )

    weather["hour"] = (

        pd.to_numeric(
            weather["hour"],
            errors="raise"
        )

        .astype("int16")
    )

    assert weather["month"].between(
        1, 12
    ).all()

    assert weather["hour"].between(
        0, 23
    ).all()

    assert (

        weather["weather_reference_samples"] > 0

    ).all()

    duplicate_weather = int(

        weather.duplicated(

            subset=[
                "weather_location",
                "month",
                "hour"
            ]
        ).sum()
    )

    duplicate_mapping = int(

        mapping.duplicated(

            subset=["circle"]
        ).sum()
    )

    assert duplicate_weather == 0, (
        "Duplicate weather reference profiles"
    )

    assert duplicate_mapping == 0, (
        "Duplicate circle-location mappings"
    )

    assert not mapping.isna().any().any()

    assert not weather.isna().any().any()

    assert np.isfinite(

        weather[
            WEATHER_FEATURES
        ].to_numpy(dtype="float64")

    ).all()

    assert (

        weather["climate_rain_probability"]

        .between(0, 1)

    ).all()

    assert (

        weather["climate_humidity_mean"]

        .between(0, 100)

    ).all()

    assert (

        weather["climate_temperature_p10"]

        <= weather["climate_temperature_p90"]

    ).all()

    nonnegative = [

        "climate_temperature_std",

        "climate_precipitation_mean",

        "climate_wind_speed_mean",

        "climate_solar_radiation_mean",

        "climate_cooling_proxy_mean",
    ]

    assert (

        weather[nonnegative] >= 0

    ).all().all()

    metadata = read_parquet(

        GEOGRAPHICAL_DIR

        / "feeder_metadata.parquet"
    )

    circles = (

        metadata[
            ["circle", "circle_id"]
        ]

        .drop_duplicates()

        .sort_values("circle_id")

        .reset_index(drop=True)
    )

    assert (

        circles["circle"].nunique()

        == len(circles)
    )

    assert (

        circles["circle_id"].nunique()

        == len(circles)
    )

    circles["circle"] = (

        circles["circle"]

        .astype("string")

        .str.strip()
    )

    circles = circles.merge(

        mapping,

        on="circle",

        how="left",

        validate="one_to_one"
    )

    missing_locations = int(

        circles["weather_location"]

        .isna()

        .sum()
    )

    assert missing_locations == 0, (
        "Missing weather-location mappings"
    )

    mapped_locations = set(

        circles["weather_location"]
    )

    reference_locations = set(

        weather["weather_location"]
    )

    assert (

        mapped_locations

        <= reference_locations
    ), "Mapped weather location unavailable"

    print("\n--- WEATHER REFERENCE VALIDATION ---")

    print(
        f"Weather reference rows: {len(weather):,}"
    )

    print(
        f"Weather locations     : "
        f"{len(reference_locations)}"
    )

    print(
        f"Mapped circles        : {len(circles)}"
    )

    print(
        f"Weather features      : {len(WEATHER_FEATURES)}"
    )

    print(
        f"Duplicate weather keys: {duplicate_weather}"
    )

    print(
        f"Missing mappings      : {missing_locations}"
    )

    print(
        "Reference climatology : 2020-2024 "
        "(Stage 1 provenance)"
    )

    print(
        "Actual future weather : EXCLUDED"
    )

    print(
        "Weather reference validation: PASS"
    )

    return weather, circles


# ============================================================
# DISCOVER AS-OF CALENDAR SNAPSHOTS
# ============================================================

def discover_calendar_snapshots():

    snapshots = []

    pattern = re.compile(

        r"calendar_asof_(\d{4}-\d{2}-\d{2})"
    )

    for path in EVENT_DIR.rglob("*.parquet"):

        match = pattern.fullmatch(
            path.stem
        )

        if match:

            snapshots.append({

                "cutoff": pd.Timestamp(
                    match.group(1)
                ),

                "path": path,
            })

    snapshots.sort(

        key=lambda item: item["cutoff"]
    )

    # Read only the column names from snapshots.
    # Never access future snapshot event values
    # when producing an earlier forecast.

    columns = set(
        GENERAL_EVENT_FLAGS
    )

    for snapshot in snapshots:

        snapshot_columns = parquet_columns(

            snapshot["path"]
        )

        columns.update(

            column

            for column in snapshot_columns

            if column.startswith("event_")

            and column != "event_name"
        )

    # If no snapshots are found, the main calendar
    # may only be inspected for its schema.

    main_calendar = (

        EVENT_DIR

        / "odisha_calendar.parquet"
    )

    if main_calendar.exists():

        columns.update(

            column

            for column in parquet_columns(
                main_calendar
            )

            if column.startswith("event_")

            and column != "event_name"
        )

    event_columns = sorted(columns)

    print("\n--- EVENT CALENDAR DISCOVERY ---")

    print(
        f"As-of snapshots: {len(snapshots)}"
    )

    for snapshot in snapshots:

        print(

            f"{snapshot['cutoff'].date()}"

            f" | {snapshot['path'].name}"
        )

    print(
        f"Announcement-dependent event features: "
        f"{len(event_columns)}"
    )

    return snapshots, event_columns


# ============================================================
# SELECT ORIGIN-AVAILABLE EVENT CALENDAR
# ============================================================

def select_snapshot(origin, snapshots):

    requested_cutoff = (

        origin

        - pd.Timedelta(days=1)
    ).normalize()

    eligible = [

        item

        for item in snapshots

        if item["cutoff"] <= requested_cutoff
    ]

    if not eligible:

        return None

    return eligible[-1]


def generate_event_features(
    month,
    snapshots,
    event_columns
):

    origin, next_month = month_bounds(
        month
    )

    dates = pd.date_range(

        start=origin,

        end=next_month,

        freq="D",

        inclusive="left"
    )

    result = pd.DataFrame({

        "date": dates
    })

    selected = select_snapshot(

        origin,

        snapshots
    )

    prefixed = {

        column: f"fest_{column}"

        for column in event_columns
    }

    # --------------------------------------------------------
    # Announcement-dependent festival features
    # --------------------------------------------------------

    if selected is None:

        for feature in prefixed.values():

            result[feature] = np.nan

        result["festival_calendar_available"] = 0

        snapshot_date = None
        snapshot_name = None

        print(
            "No origin-eligible event snapshot."
        )

        print(
            "Announcement-dependent event "
            "features remain UNKNOWN."
        )

    else:

        snapshot_date = selected["cutoff"]

        snapshot_name = selected["path"].name

        assert snapshot_date < origin

        events = read_parquet(

            selected["path"]
        )

        assert "date" in events.columns

        events["date"] = pd.to_datetime(

            events["date"]

        ).dt.normalize()

        events = events[

            (events["date"] >= origin)

            & (events["date"] < next_month)
        ].copy()

        assert not events.duplicated(

            subset=["date"]

        ).any(), "Duplicate event dates"

        available_columns = [

            column

            for column in event_columns

            if column in events.columns
        ]

        for column in available_columns:

            events[column] = pd.to_numeric(

                events[column],

                errors="raise"
            )

            nonnull = events[
                column
            ].dropna()

            assert nonnull.isin(

                [0, 1]

            ).all(), (
                f"Invalid event indicator: {column}"
            )

        events = events[

            ["date"]

            + available_columns
        ].rename(

            columns=prefixed
        )

        # A calendar snapshot row is available
        # even if all event flags for that date are zero.

        events[
            "festival_calendar_available"
        ] = 1

        result = result.merge(

            events,

            on="date",

            how="left",

            validate="one_to_one"
        )

        result[
            "festival_calendar_available"
        ] = (

            result[
                "festival_calendar_available"
            ]

            .fillna(0)

            .astype("int8")
        )

        # Schema differences are handled using nulls,
        # not false zero-event flags.

        for feature in prefixed.values():

            if feature not in result.columns:

                result[feature] = np.nan

        print(
            f"Calendar snapshot: {snapshot_name}"
        )

        print(
            f"Calendar cutoff  : {snapshot_date.date()}"
        )

    result[
        "festival_calendar_available"
    ] = result[
        "festival_calendar_available"
    ].astype("int8")

    for feature in prefixed.values():

        result[feature] = (

            result[feature]

            .astype("float32")
        )

    # --------------------------------------------------------
    # Deterministic fixed-date observances
    # --------------------------------------------------------

    for feature, (month_number, day) in (

        FIXED_DATE_OBSERVANCES.items()
    ):

        result[feature] = (

            (

                result["date"].dt.month

                == month_number
            )

            &

            (

                result["date"].dt.day

                == day
            )

        ).astype("int8")

    # A missing calendar date must not be interpreted
    # as a known non-festival date.

    missing_dates = result[

        result["festival_calendar_available"] == 0
    ]

    assert missing_dates[

        list(prefixed.values())

    ].isna().all().all()

    covered_days = int(

        result["festival_calendar_available"]

        .sum()
    )

    print(
        f"Festival calendar covered days: "
        f"{covered_days}/{len(result)}"
    )

    return result, {

        "snapshot_date": snapshot_date,

        "snapshot_name": snapshot_name,

        "covered_days": covered_days,

        "calendar_days": len(result),

        "event_feature_count": len(event_columns),

        "fixed_observance_count":

            len(FIXED_DATE_OBSERVANCES),
    }


# ============================================================
# MONTHLY EXTERNAL FEATURE GENERATION
# ============================================================

def generate_month(
    month,
    weather,
    circles,
    snapshots,
    event_columns
):

    print("\n" + "=" * 60)

    print(
        f"GENERATING EXTERNAL FEATURES: {month}"
    )

    print("=" * 60)

    origin, next_month = month_bounds(
        month
    )

    path = (

        CALENDAR_DIR

        / f"{month}_calendar_features.parquet"
    )

    calendar_df = read_parquet(path)

    calendar_df = calendar_df[

        [
            "INTERVAL_END_TIME",

            "interval_start",

            "forecast_origin",

            "month",

            "hour"
        ]
    ].copy()

    for column in [

        "INTERVAL_END_TIME",

        "interval_start",

        "forecast_origin",
    ]:

        calendar_df[column] = pd.to_datetime(

            calendar_df[column]
        )

    assert (

        calendar_df["forecast_origin"] == origin

    ).all()

    assert (

        calendar_df["interval_start"] >= origin

    ).all()

    assert (

        calendar_df["interval_start"] < next_month

    ).all()

    assert not calendar_df.duplicated(

        subset=["INTERVAL_END_TIME"]

    ).any()

    # Date belongs to interval start, not interval end.
    # This correctly assigns midnight-ending readings
    # to the preceding calendar day.

    calendar_df["date"] = (

        calendar_df["interval_start"]

        .dt.normalize()
    )

    expected_rows = (

        len(calendar_df)

        * len(circles)
    )

    # Generate a compact circle-interval lookup.
    # No feeder-level expansion is performed here.

    combined = calendar_df.merge(

        circles,

        how="cross"
    )

    assert len(combined) == expected_rows

    # --------------------------------------------------------
    # Weather integration
    # --------------------------------------------------------

    combined = combined.merge(

        weather,

        on=[
            "weather_location",
            "month",
            "hour"
        ],

        how="left",

        validate="many_to_one"
    )

    missing_weather = int(

        combined[WEATHER_FEATURES]

        .isna()

        .any(axis=1)

        .sum()
    )

    assert missing_weather == 0, (
        "Missing climatology reference profiles"
    )

    combined["weather_climatology_available"] = 1

    # --------------------------------------------------------
    # Festival integration
    # --------------------------------------------------------

    events, event_audit = generate_event_features(

        month,

        snapshots,

        event_columns
    )

    combined = combined.merge(

        events,

        on="date",

        how="left",

        validate="many_to_one"
    )

    assert (

        combined[
            "festival_calendar_available"
        ].notna()

    ).all()

    assert len(combined) == expected_rows, (
        "External joins changed the row count"
    )

    duplicate_keys = int(

        combined.duplicated(

            subset=[
                "circle_id",
                "INTERVAL_END_TIME"
            ]

        ).sum()
    )

    assert duplicate_keys == 0, (
        "Duplicate circle-interval keys"
    )

    weather_columns = (

        WEATHER_FEATURES

        + [
            "weather_reference_samples",
            "weather_climatology_available"
        ]
    )

    festival_columns = [

        f"fest_{column}"

        for column in event_columns
    ]

    selected_columns = [

        "circle",

        "circle_id",

        "INTERVAL_END_TIME",

        "forecast_origin",

        *weather_columns,

        *festival_columns,

        "festival_calendar_available",

        *FIXED_DATE_OBSERVANCES.keys(),
    ]

    final = combined[
        selected_columns
    ].copy()

    # Store weather statistics using compact numeric types.

    for column in WEATHER_FEATURES:

        final[column] = (

            final[column].astype("float32")
        )

    final["weather_reference_samples"] = (

        final["weather_reference_samples"]

        .astype("int32")
    )

    final["weather_climatology_available"] = (

        final["weather_climatology_available"]

        .astype("int8")
    )

    assert not final[

        weather_columns

    ].isna().any().any()

    assert np.isfinite(

        final[
            weather_columns
        ].to_numpy(dtype="float64")

    ).all()

    assert not any(

        column in final.columns

        for column in [

            "actual_target",

            "Int-kWh-I",

            "actual_temperature",

            "actual_precipitation",
        ]
    )

    available_event_rows = int(

        final[
            "festival_calendar_available"
        ].sum()
    )

    assert available_event_rows == (

        event_audit["covered_days"]

        * 96

        * len(circles)
    )

    output_path = (

        OUTPUT_DIR

        / f"{month}_external_features.parquet"
    )

    save_parquet(

        final,

        output_path
    )

    audit = {

        "month": month,

        "forecast_origin": origin,

        "circles": len(circles),

        "calendar_intervals": len(calendar_df),

        "external_feature_rows": len(final),

        "expected_rows": expected_rows,

        "duplicate_keys": duplicate_keys,

        "missing_weather_rows": missing_weather,

        "weather_features": len(WEATHER_FEATURES),

        "weather_reference_period": "2020-2024",

        "weather_type": "historical_climatology",

        "festival_snapshot_date":

            event_audit["snapshot_date"],

        "festival_snapshot_name":

            event_audit["snapshot_name"],

        "festival_calendar_days":

            event_audit["calendar_days"],

        "festival_calendar_covered_days":

            event_audit["covered_days"],

        "festival_available_rows":

            available_event_rows,

        "festival_unknown_rows":

            len(final) - available_event_rows,

        "announcement_dependent_features":

            event_audit["event_feature_count"],

        "fixed_date_features":

            event_audit["fixed_observance_count"],

        "external_numeric_features":

            len(final.columns) - 4,

        "actual_future_weather_used": False,

        "status": "PASS",
    }

    audit_path = (

        AUDIT_DIR

        / f"{month}_external_feature_audit.csv"
    )

    pd.DataFrame(

        [audit]

    ).to_csv(

        audit_path,

        index=False
    )

    print(
        f"\nCalendar intervals : {len(calendar_df):,}"
    )

    print(
        f"Circles            : {len(circles)}"
    )

    print(
        f"External rows      : {len(final):,}"
    )

    print(
        f"Duplicate keys     : {duplicate_keys}"
    )

    print(
        f"Missing weather    : {missing_weather}"
    )

    print(
        f"Festival available : {available_event_rows:,}"
    )

    print(
        f"Festival unknown   : "
        f"{len(final) - available_event_rows:,}"
    )

    print(
        f"Numeric features   : "
        f"{audit['external_numeric_features']}"
    )

    print(
        "Future actual weather used: NO"
    )

    print(
        "External feature validation: PASS"
    )


# ============================================================
# CONSOLIDATED VALIDATION
# ============================================================

def consolidate():

    audits = []

    for month in MONTHS:

        audit_path = (

            AUDIT_DIR

            / f"{month}_external_feature_audit.csv"
        )

        profile_path = (

            OUTPUT_DIR

            / f"{month}_external_features.parquet"
        )

        if not audit_path.exists():

            raise FileNotFoundError(
                audit_path
            )

        if not profile_path.exists():

            raise FileNotFoundError(
                profile_path
            )

        audit = pd.read_csv(
            audit_path
        )

        assert len(audit) == 1

        assert (

            audit["status"] == "PASS"

        ).all()

        audits.append(audit)

    consolidated = pd.concat(

        audits,

        ignore_index=True
    )

    assert len(consolidated) == 12

    assert (

        consolidated["duplicate_keys"] == 0

    ).all()

    assert (

        consolidated["missing_weather_rows"] == 0

    ).all()

    assert (

        consolidated["external_feature_rows"]

        == consolidated["expected_rows"]

    ).all()

    selected = consolidated[

        consolidated[
            "festival_snapshot_date"
        ].notna()
    ]

    assert (

        pd.to_datetime(

            selected["festival_snapshot_date"]
        )

        <

        pd.to_datetime(

            selected["forecast_origin"]
        )

    ).all(), "Future event snapshot detected"

    assert (

        consolidated["actual_future_weather_used"]

        .astype(str)

        .str.lower()

        == "false"

    ).all()

    output_path = (

        AUDIT_DIR

        / "external_features_consolidated_audit.csv"
    )

    consolidated.to_csv(

        output_path,

        index=False
    )

    print(
        "\n--- CONSOLIDATED EXTERNAL FEATURE AUDIT ---"
    )

    print(

        consolidated[
            [
                "month",

                "external_feature_rows",

                "missing_weather_rows",

                "festival_snapshot_date",

                "festival_calendar_covered_days",

                "festival_calendar_days",

                "status"
            ]
        ].to_string(index=False)
    )

    unknown_months = consolidated[

        consolidated["festival_calendar_covered_days"]

        < consolidated["festival_calendar_days"]
    ]

    print("\n--- COVERAGE SUMMARY ---")

    print(
        f"Months generated: {len(consolidated)}"
    )

    print(
        f"External feature rows: "

        f"{consolidated['external_feature_rows'].sum():,}"
    )

    print(
        f"Months with incomplete event availability: "
        f"{len(unknown_months)}"
    )

    if not unknown_months.empty:

        print(

            unknown_months[
                [
                    "month",

                    "festival_calendar_covered_days",

                    "festival_calendar_days",
                ]
            ].to_string(index=False)
        )

        print(
            "Unavailable event features remain NULL."
        )

    print(
        "Future actual weather used: NO"
    )

    print(
        "Calendar cutoff violations: 0"
    )

    print(
        "External feature validation: PASS"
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
        "--- STAGE 2 TECHNICAL TASK 1.1(E) ---"
    )

    print(
        "Weather and festival feature integration"
    )

    print(
        "Weather source: existing Stage 1 climatology"
    )

    print(
        "External API calls required: NO"
    )

    if args.consolidate and not args.month:

        consolidate()

        return

    if not args.month:

        parser.error(

            "Specify --month or --consolidate"
        )

    weather, circles = load_weather_reference()

    snapshots, event_columns = (

        discover_calendar_snapshots()
    )

    if args.month == "all":

        for month in MONTHS:

            generate_month(

                month,

                weather,

                circles,

                snapshots,

                event_columns
            )

        consolidate()

    else:

        generate_month(

            args.month,

            weather,

            circles,

            snapshots,

            event_columns
        )

    print(
        "\n--- EXTERNAL FEATURE GENERATION COMPLETE ---"
    )


if __name__ == "__main__":

    main()