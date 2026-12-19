import argparse
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

LOAD_DIR = ROOT / "data/processed/load_survey"

OUTPUT_DIR = (
    ROOT / "data/processed/stage2/historical_profiles"
)

AUDIT_DIR = (
    ROOT / "outputs/stage2/technical/task_1_1"
)

TEMP_DIR = AUDIT_DIR / "_duckdb_temp"

for directory in [
    OUTPUT_DIR,
    AUDIT_DIR,
    TEMP_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

TARGET = "Int-kWh-I"

MEMORY_LIMIT = "2GB"
THREADS = 1

WINDOWS = [7, 14, 28]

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

PROFILE_TYPES = {

    "historical_profiles": {
        "keys": [
            "METER_CODE",
            "slot"
        ],

        "expected_multiplier": 1,

        "weekday_adjustment": False,
    },

    "weekday_slot_profiles": {
        "keys": [
            "METER_CODE",
            "weekday",
            "slot"
        ],

        "expected_multiplier": 1,

        "weekday_adjustment": True,
    },

    "feeder_profiles": {
        "keys": [
            "METER_CODE"
        ],

        "expected_multiplier": 96,

        "weekday_adjustment": False,
    },
}


# ============================================================
# CONNECTION AND INPUT DISCOVERY
# ============================================================

def sql_path(path):

    return str(path).replace(
        "\\", "/"
    ).replace(
        "'", "''"
    )


def connect():

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{MEMORY_LIMIT}'"
    )

    con.execute(
        f"SET threads = {THREADS}"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    con.execute(
        f"""
        SET temp_directory = '{sql_path(TEMP_DIR)}'
        """
    )

    return con


def register_load_data(con):

    files = sorted(
        LOAD_DIR.rglob("*.parquet")
    )

    if not files:

        raise FileNotFoundError(
            f"No processed load data found: {LOAD_DIR}"
        )

    file_list = ", ".join(

        f"'{sql_path(path)}'"

        for path in files
    )

    con.execute(f"""
        CREATE TEMP VIEW source_load AS

        SELECT *

        FROM read_parquet(
            [{file_list}],
            union_by_name = true
        )
    """)

    columns = con.execute("""
        DESCRIBE source_load
    """).df()["column_name"].tolist()

    required = [
        "METER_CODE",
        "INTERVAL_END_TIME",
        TARGET,
    ]

    missing = [

        column

        for column in required

        if column not in columns
    ]

    if missing:

        raise ValueError(
            f"Missing source columns: {missing}"
        )

    print(
        f"Processed load files: {len(files)}"
    )

    print(
        f"Required source columns: PASS"
    )

    return files


# ============================================================
# FORECAST ORIGIN
# ============================================================

def get_origin(month):

    return datetime.strptime(
        month,
        "%Y-%m"
    )


# ============================================================
# HISTORICAL DATA PREPARATION
# ============================================================

def prepare_history(con, origin):

    earliest = (
        origin - timedelta(days=28)
    )

    origin_sql = origin.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    earliest_sql = earliest.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    con.execute(
        "DROP TABLE IF EXISTS history"
    )

    con.execute(
        "DROP TABLE IF EXISTS history_raw"
    )

    # INTERVAL_END_TIME marks the END of a
    # 15-minute measurement interval.
    #
    # A reading ending exactly at forecast origin
    # belongs to the immediately preceding interval.
    #
    # The 28-day window therefore starts after
    # earliest and ends at or before origin.

    con.execute(f"""
        CREATE TEMP TABLE history_raw AS

        WITH selected AS (

            SELECT

                CAST(
                    METER_CODE AS VARCHAR
                ) AS METER_CODE,

                CAST(
                    INTERVAL_END_TIME AS TIMESTAMP
                ) AS interval_end,

                CAST(
                    "{TARGET}" AS DOUBLE
                ) AS demand

            FROM source_load

            WHERE CAST(
                INTERVAL_END_TIME AS TIMESTAMP
            ) > TIMESTAMP '{earliest_sql}'

            AND CAST(
                INTERVAL_END_TIME AS TIMESTAMP
            ) <= TIMESTAMP '{origin_sql}'

        )

        SELECT

            *,

            interval_end
                - INTERVAL '15 minutes'
                AS interval_start

        FROM selected
    """)

    (
        source_rows,
        invalid_demand,
        invalid_meter
    ) = con.execute("""
        SELECT

            COUNT(*),

            COUNT(*) FILTER (

                WHERE demand IS NULL

                   OR NOT isfinite(demand)

                   OR demand < 0
            ),

            COUNT(*) FILTER (

                WHERE METER_CODE IS NULL

                   OR TRIM(METER_CODE) = ''
            )

        FROM history_raw
    """).fetchone()

    invalid_alignment = con.execute("""
        SELECT COUNT(*)

        FROM history_raw

        WHERE

            date_part(
                'minute',
                interval_start
            ) % 15 != 0

            OR date_part(
                'microseconds',
                interval_start
            ) != 0

            OR date_part(
                'second',
                interval_start
            ) != 0
    """).fetchone()[0]

    assert invalid_meter == 0, (
        "Invalid historical meter keys"
    )

    assert invalid_alignment == 0, (
        "Non-15-minute aligned timestamps"
    )

    con.execute("""
        CREATE TEMP TABLE history AS

        SELECT

            METER_CODE,

            interval_end,

            interval_start,

            demand,

            CAST(

                date_part(
                    'hour',
                    interval_start
                ) * 4

                + FLOOR(

                    date_part(
                        'minute',
                        interval_start
                    ) / 15
                )

                AS INTEGER

            ) AS slot,

            CAST(

                date_part(
                    'isodow',
                    interval_start
                )

                AS INTEGER

            ) AS weekday

        FROM history_raw

        WHERE demand IS NOT NULL

          AND isfinite(demand)

          AND demand >= 0
    """)

    (
        valid_rows,
        unique_keys,
        meters,
        minimum_time,
        maximum_time,
        invalid_slots
    ) = con.execute("""
        SELECT

            COUNT(*),

            COUNT(
                DISTINCT (
                    METER_CODE,
                    interval_end
                )
            ),

            COUNT(
                DISTINCT METER_CODE
            ),

            MIN(interval_end),

            MAX(interval_end),

            COUNT(*) FILTER (

                WHERE slot < 0

                   OR slot > 95

                   OR weekday < 1

                   OR weekday > 7
            )

        FROM history
    """).fetchone()

    assert valid_rows > 0, (
        "No valid historical observations"
    )

    assert valid_rows == unique_keys, (
        "Duplicate historical keys detected"
    )

    assert invalid_slots == 0, (
        "Invalid derived calendar slots"
    )

    assert maximum_time <= origin, (
        "Future information detected"
    )

    assert minimum_time > earliest, (
        "Historical window boundary failure"
    )

    assert (
        valid_rows + invalid_demand
        == source_rows
    ), "History reconciliation failed"

    print("\n--- HISTORY VALIDATION ---")

    print(
        f"Historical window start: {earliest}"
    )

    print(
        f"Historical window end  : {origin}"
    )

    print(
        f"Source observations    : {source_rows:,}"
    )

    print(
        f"Valid observations     : {valid_rows:,}"
    )

    print(
        f"Invalid demand excluded: {invalid_demand:,}"
    )

    print(
        f"Unique historical keys : {unique_keys:,}"
    )

    print(
        f"Historical meters      : {meters:,}"
    )

    print(
        f"Latest historical end  : {maximum_time}"
    )

    print(
        "Historical cutoff validation: PASS"
    )

    con.execute(
        "DROP TABLE history_raw"
    )

    return {
        "source_rows": source_rows,
        "valid_history_rows": valid_rows,
        "invalid_demand_rows": invalid_demand,
        "historical_meters": meters,
        "earliest_history_end": minimum_time,
        "latest_history_end": maximum_time,
        "cutoff_status": "PASS",
    }


# ============================================================
# HISTORICAL WINDOW FEATURE EXPRESSIONS
# ============================================================

def generate_feature_expressions(
    origin,
    multiplier,
    weekday_adjustment
):

    expressions = []

    for days in WINDOWS:

        start = (
            origin - timedelta(days=days)
        ).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        condition = (
            f"interval_end > TIMESTAMP '{start}'"
        )

        expected = (
            days // 7
            if weekday_adjustment
            else days * multiplier
        )

        expressions.extend([

            f"""
            AVG(demand) FILTER (
                WHERE {condition}
            ) AS mean_{days}d
            """,

            f"""
            STDDEV_SAMP(demand) FILTER (
                WHERE {condition}
            ) AS std_{days}d
            """,

            f"""
            MIN(demand) FILTER (
                WHERE {condition}
            ) AS min_{days}d
            """,

            f"""
            MAX(demand) FILTER (
                WHERE {condition}
            ) AS max_{days}d
            """,

            f"""
            COUNT(*) FILTER (
                WHERE {condition}
            ) AS count_{days}d
            """,

            f"""
            CAST(

                COUNT(*) FILTER (
                    WHERE {condition}
                )

                AS DOUBLE

            ) / {expected}
                AS coverage_{days}d
            """,

            f"""
            MAX(interval_end) FILTER (
                WHERE {condition}
            ) AS latest_history_end_{days}d
            """,
        ])

    return expressions


# ============================================================
# PROFILE GENERATION AND VALIDATION
# ============================================================

def generate_profile(
    con,
    month,
    origin,
    profile_name,
    configuration,
    history_rows
):

    keys = configuration["keys"]

    group_keys = ", ".join(keys)

    features = generate_feature_expressions(

        origin,

        configuration[
            "expected_multiplier"
        ],

        configuration[
            "weekday_adjustment"
        ]
    )

    origin_sql = origin.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    con.execute(
        "DROP TABLE IF EXISTS profile"
    )

    con.execute(f"""
        CREATE TEMP TABLE profile AS

        WITH grouped AS (

            SELECT

                {group_keys},

                {", ".join(features)}

            FROM history

            GROUP BY {group_keys}
        )

        SELECT

            *,

            TIMESTAMP '{origin_sql}'
                AS forecast_origin,

            date_diff(

                'minute',

                latest_history_end_28d,

                TIMESTAMP '{origin_sql}'

            ) / 60.0
                AS hours_since_latest_history

        FROM grouped
    """)

    distinct_keys = (
        group_keys

        if len(keys) == 1

        else f"({group_keys})"
    )

    (
        rows,
        unique_keys,
        total_history_support,
        average_coverage,
        maximum_timestamp,
        invalid_counts,
        invalid_coverage
    ) = con.execute(f"""
        SELECT

            COUNT(*),

            COUNT(
                DISTINCT {distinct_keys}
            ),

            SUM(count_28d),

            AVG(coverage_28d),

            MAX(latest_history_end_28d),

            COUNT(*) FILTER (

                WHERE count_7d > count_14d

                   OR count_14d > count_28d

                   OR count_7d < 0

                   OR count_14d < 0

                   OR count_28d <= 0
            ),

            COUNT(*) FILTER (

                WHERE coverage_7d < 0

                   OR coverage_7d > 1

                   OR coverage_14d < 0

                   OR coverage_14d > 1

                   OR coverage_28d <= 0

                   OR coverage_28d > 1
            )

        FROM profile
    """).fetchone()

    assert rows == unique_keys, (
        f"{profile_name}: duplicate profile keys"
    )

    assert total_history_support == history_rows, (
        f"{profile_name}: history support mismatch"
    )

    assert invalid_counts == 0, (
        f"{profile_name}: invalid observation counts"
    )

    assert invalid_coverage == 0, (
        f"{profile_name}: invalid coverage"
    )

    assert maximum_timestamp <= origin, (
        f"{profile_name}: cutoff violation"
    )

    for days in WINDOWS:

        invalid_features = con.execute(f"""
            SELECT COUNT(*)

            FROM profile

            WHERE

                (

                    count_{days}d = 0

                    AND (

                        mean_{days}d IS NOT NULL

                        OR min_{days}d IS NOT NULL

                        OR max_{days}d IS NOT NULL

                        OR latest_history_end_{days}d
                            IS NOT NULL
                    )
                )

                OR

                (

                    count_{days}d > 0

                    AND (

                        mean_{days}d IS NULL

                        OR NOT isfinite(mean_{days}d)

                        OR mean_{days}d < 0

                        OR min_{days}d IS NULL

                        OR max_{days}d IS NULL

                        OR min_{days}d > max_{days}d

                        OR latest_history_end_{days}d
                            > forecast_origin
                    )
                )

                OR

                (

                    count_{days}d >= 2

                    AND (

                        std_{days}d IS NULL

                        OR NOT isfinite(std_{days}d)

                        OR std_{days}d < 0
                    )
                )

                OR

                (

                    count_{days}d < 2

                    AND std_{days}d IS NOT NULL
                )
        """).fetchone()[0]

        assert invalid_features == 0, (
            f"{profile_name}: "
            f"{days}-day feature validation failed"
        )

    output_path = (
        OUTPUT_DIR
        / f"{month}_{profile_name}.parquet"
    )

    # Write to a temporary file before replacing a
    # previously generated profile.

    temporary_path = (
        OUTPUT_DIR
        / f"{month}_{profile_name}.tmp.parquet"
    )

    if temporary_path.exists():

        temporary_path.unlink()

    con.execute(f"""
        COPY profile

        TO '{sql_path(temporary_path)}'

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """)

    temporary_path.replace(output_path)

    print(
        f"\n--- PROFILE: {profile_name} ---"
    )

    print(
        f"Profile rows          : {rows:,}"
    )

    print(
        f"Unique profile keys   : {unique_keys:,}"
    )

    print(
        f"Historical support    : "
        f"{total_history_support:,}"
    )

    print(
        f"Mean 28-day coverage  : "
        f"{average_coverage * 100:.2f}%"
    )

    print(
        f"Latest history        : {maximum_timestamp}"
    )

    print(
        f"Invalid counts        : {invalid_counts}"
    )

    print(
        f"Invalid coverage      : {invalid_coverage}"
    )

    print(
        f"Output                : {output_path.name}"
    )

    print(
        "Profile validation: PASS"
    )

    con.execute(
        "DROP TABLE profile"
    )

    return {

        "month": month,

        "forecast_origin": origin,

        "profile_type": profile_name,

        "profile_rows": rows,

        "unique_profile_keys": unique_keys,

        "history_support_rows":
            total_history_support,

        "mean_28d_coverage":
            average_coverage,

        "latest_history_end":
            maximum_timestamp,

        "invalid_counts":
            invalid_counts,

        "invalid_coverage":
            invalid_coverage,

        "status": "PASS",
    }


# ============================================================
# MONTHLY FEATURE GENERATION
# ============================================================

def generate_month(con, month):

    origin = get_origin(month)

    print("\n" + "=" * 60)

    print(
        f"GENERATING HISTORICAL PROFILES: {month}"
    )

    print("=" * 60)

    print(
        f"Forecast origin: {origin}"
    )

    history_audit = prepare_history(
        con,
        origin
    )

    profile_audits = []

    for profile_name, configuration in (
        PROFILE_TYPES.items()
    ):

        result = generate_profile(

            con,

            month,

            origin,

            profile_name,

            configuration,

            history_audit[
                "valid_history_rows"
            ]
        )

        result.update(
            history_audit
        )

        profile_audits.append(
            result
        )

    audit_df = pd.DataFrame(
        profile_audits
    )

    audit_path = (

        AUDIT_DIR

        / f"{month}_historical_profile_audit.csv"
    )

    audit_df.to_csv(
        audit_path,
        index=False
    )

    con.execute(
        "DROP TABLE history"
    )

    print(
        f"\nMonthly historical profile audit: "
        f"{audit_path.name}"
    )

    print(
        "Monthly feature validation: PASS"
    )


# ============================================================
# CONSOLIDATION
# ============================================================

def consolidate():

    audits = []

    for month in MONTHS:

        path = (
            AUDIT_DIR

            / f"{month}_historical_profile_audit.csv"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing historical audit: {path}"
            )

        monthly = pd.read_csv(path)

        assert len(monthly) == 3

        assert (
            monthly["status"] == "PASS"
        ).all()

        for name in PROFILE_TYPES:

            profile_path = (

                OUTPUT_DIR

                / f"{month}_{name}.parquet"
            )

            assert profile_path.exists()

            assert (
                profile_path.stat().st_size > 0
            )

        audits.append(
            monthly
        )

    final_audit = pd.concat(

        audits,

        ignore_index=True
    )

    assert len(final_audit) == 36

    assert (
        final_audit["status"] == "PASS"
    ).all()

    actual_latest = pd.to_datetime(
        final_audit["latest_history_end"]
    )

    actual_origin = pd.to_datetime(
        final_audit["forecast_origin"]
    )

    assert (
        actual_latest <= actual_origin
    ).all()

    output = (

        AUDIT_DIR

        / "historical_profiles_consolidated_audit.csv"
    )

    final_audit.to_csv(
        output,
        index=False
    )

    print("\n--- CONSOLIDATED PROFILE AUDIT ---")

    print(
        final_audit[
            [
                "month",
                "profile_type",
                "profile_rows",
                "historical_meters",
                "mean_28d_coverage",
                "status"
            ]
        ].to_string(index=False)
    )

    print(
        "\nMonths generated: 12"
    )

    print(
        "Profile datasets: 36"
    )

    print(
        "Cutoff violations: 0"
    )

    print(
        f"Consolidated audit: {output.name}"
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
        "--- STAGE 2 TECHNICAL TASK 1.1(A) ---"
    )

    print(
        "Cutoff-safe historical demand profiles"
    )

    print(
        f"Forecast target: {TARGET}"
    )

    print(
        f"Memory limit: {MEMORY_LIMIT}"
    )

    print(
        f"Threads: {THREADS}"
    )

    print(
        f"Historical windows: {WINDOWS}"
    )

    if args.consolidate and not args.month:

        consolidate()

        return

    if not args.month:

        parser.error(
            "Specify --month or --consolidate"
        )

    con = connect()

    try:

        register_load_data(con)

        if args.month == "all":

            for month in MONTHS:

                generate_month(
                    con,
                    month
                )

            consolidate()

        else:

            generate_month(
                con,
                args.month
            )

    finally:

        con.close()

    print(
        "\n--- HISTORICAL PROFILE GENERATION COMPLETE ---"
    )


if __name__ == "__main__":
    main()
