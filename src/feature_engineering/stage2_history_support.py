import argparse
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

LOAD_DIR = (
    ROOT / "data/processed/load_survey"
)

HISTORY_DIR = (
    ROOT / "data/processed/stage2/historical_profiles"
)

GEO_DIR = (
    ROOT / "data/processed/stage2/geographical_features"
)

OUTPUT_DIR = (
    ROOT / "data/processed/stage2/history_support"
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

EXPECTED_METERS = 1477
SLOTS_PER_DAY = 96

HISTORY_START = datetime(
    2025, 10, 1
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


# ============================================================
# UTILITIES
# ============================================================

def sql_path(path):

    return str(path).replace(

        "\\", "/"

    ).replace(

        "'", "''"
    )


def sql_timestamp(value):

    return value.strftime(
        "%Y-%m-%d %H:%M:%S"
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

    con.execute(f"""
        SET temp_directory = '{sql_path(TEMP_DIR)}'
    """)

    return con


# ============================================================
# REGISTER INPUT DATA
# ============================================================

def register_inputs(con):

    files = sorted(
        LOAD_DIR.rglob("*.parquet")
    )

    if not files:

        raise FileNotFoundError(
            LOAD_DIR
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

    metadata_path = (

        GEO_DIR

        / "feeder_metadata.parquet"
    )

    if not metadata_path.exists():

        raise FileNotFoundError(
            metadata_path
        )

    con.execute(f"""
        CREATE TEMP TABLE master AS

        SELECT *

        FROM read_parquet(
            '{sql_path(metadata_path)}'
        )
    """)

    rows, unique_meters = con.execute("""
        SELECT

            COUNT(*),

            COUNT(DISTINCT METER_CODE)

        FROM master
    """).fetchone()

    assert rows == EXPECTED_METERS

    assert rows == unique_meters

    print(
        f"Processed load files: {len(files)}"
    )

    print(
        f"Registered meters: {rows:,}"
    )

    print(
        "Master validation: PASS"
    )


# ============================================================
# LONG-HISTORY PROFILE GENERATION
# ============================================================

def prepare_long_history(con, origin):

    effective_90d_start = max(

        HISTORY_START,

        origin - timedelta(days=90)
    )

    available_days_all = (

        origin - HISTORY_START

    ).days

    available_days_90 = (

        origin - effective_90d_start

    ).days

    origin_sql = sql_timestamp(origin)

    start_sql = sql_timestamp(
        HISTORY_START
    )

    cutoff_90_sql = sql_timestamp(
        effective_90d_start
    )

    con.execute("""
        DROP TABLE IF EXISTS long_history
    """)

    # All-history statistics only use observations
    # within the declared historical dataset period.
    #
    # Interval-end observations at the forecast origin
    # belong to the preceding measurement interval.

    con.execute(f"""
        CREATE TEMP TABLE long_history AS

        WITH readings AS (

            SELECT

                CAST(
                    METER_CODE AS VARCHAR
                ) AS METER_CODE,

                CAST(

                    INTERVAL_END_TIME AS TIMESTAMP

                ) AS interval_end,

                CAST(

                    INTERVAL_END_TIME AS TIMESTAMP

                ) - INTERVAL '15 minutes'

                    AS interval_start,

                CAST(
                    "{TARGET}" AS DOUBLE
                ) AS demand

            FROM source_load

            WHERE CAST(

                INTERVAL_END_TIME AS TIMESTAMP

            ) > TIMESTAMP '{start_sql}'

            AND CAST(

                INTERVAL_END_TIME AS TIMESTAMP

            ) <= TIMESTAMP '{origin_sql}'

            AND isfinite(

                CAST("{TARGET}" AS DOUBLE)
            )

            AND CAST(

                "{TARGET}" AS DOUBLE

            ) >= 0
        ),

        slotted AS (

            SELECT

                METER_CODE,

                interval_end,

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

                ) AS slot

            FROM readings
        )

        SELECT

            METER_CODE,

            slot,

            COUNT(*) AS count_all,

            AVG(demand) AS mean_all,

            STDDEV_SAMP(demand) AS std_all,

            SUM(demand) AS sum_all,

            MAX(interval_end)

                AS latest_history_end_all,

            COUNT(*) FILTER (

                WHERE interval_end

                    > TIMESTAMP '{cutoff_90_sql}'

            ) AS count_90d,

            AVG(demand) FILTER (

                WHERE interval_end

                    > TIMESTAMP '{cutoff_90_sql}'

            ) AS mean_90d,

            STDDEV_SAMP(demand) FILTER (

                WHERE interval_end

                    > TIMESTAMP '{cutoff_90_sql}'

            ) AS std_90d,

            SUM(demand) FILTER (

                WHERE interval_end

                    > TIMESTAMP '{cutoff_90_sql}'

            ) AS sum_90d

        FROM slotted

        GROUP BY

            METER_CODE,

            slot
    """)

    (

        rows,

        meters,

        observations,

        latest_history,

        invalid_counts

    ) = con.execute(f"""
        SELECT

            COUNT(*),

            COUNT(DISTINCT METER_CODE),

            SUM(count_all),

            MAX(latest_history_end_all),

            COUNT(*) FILTER (

                WHERE count_all <= 0

                   OR count_all > {available_days_all}

                   OR count_90d < 0

                   OR count_90d > {available_days_90}

                   OR count_90d > count_all

                   OR slot < 0

                   OR slot > 95
            )

        FROM long_history
    """).fetchone()

    assert rows > 0

    assert invalid_counts == 0, (
        "Invalid long-history support counts"
    )

    assert latest_history <= origin, (
        "Long-history cutoff violation"
    )

    missing_master = con.execute("""
        SELECT COUNT(*)

        FROM long_history h

        ANTI JOIN master m

        ON h.METER_CODE = m.METER_CODE
    """).fetchone()[0]

    assert missing_master == 0

    print("\n--- LONG-HISTORY PROFILES ---")

    print(
        f"Historical feeder-slot profiles: {rows:,}"
    )

    print(
        f"All-history observations      : "
        f"{observations:,}"
    )

    print(
        f"Historical meters             : {meters:,}"
    )

    print(
        f"Available history days        : "
        f"{available_days_all}"
    )

    print(
        f"Effective 90-day window       : "
        f"{available_days_90} days"
    )

    print(
        f"Latest historical interval    : "
        f"{latest_history}"
    )

    print(
        "Long-history cutoff validation: PASS"
    )

    return {

        "all_history_days": available_days_all,

        "window_90_days": available_days_90,

        "all_history_observations": observations,

        "latest_history_end": latest_history,
    }


# ============================================================
# REGISTER RECENT AND GEOGRAPHICAL PROFILES
# ============================================================

def register_month_profiles(con, month):

    recent_path = (

        HISTORY_DIR

        / f"{month}_historical_profiles.parquet"
    )

    geo_path = (

        GEO_DIR

        / f"{month}_geographical_slot_profiles.parquet"
    )

    for path in [

        recent_path,

        geo_path
    ]:

        if not path.exists():

            raise FileNotFoundError(path)

    con.execute("""
        DROP VIEW IF EXISTS recent
    """)

    con.execute("""
        DROP VIEW IF EXISTS geography
    """)

    con.execute(f"""
        CREATE TEMP VIEW recent AS

        SELECT *

        FROM read_parquet(
            '{sql_path(recent_path)}'
        )
    """)

    con.execute(f"""
        CREATE TEMP VIEW geography AS

        SELECT *

        FROM read_parquet(
            '{sql_path(geo_path)}'
        )
    """)

    origin_sql = sql_timestamp(

        datetime.strptime(
            month,
            "%Y-%m"
        )
    )

    invalid_recent = con.execute(f"""
        SELECT COUNT(*)

        FROM recent

        WHERE forecast_origin
                != TIMESTAMP '{origin_sql}'

           OR latest_history_end_28d
                > TIMESTAMP '{origin_sql}'
    """).fetchone()[0]

    invalid_geo = con.execute(f"""
        SELECT COUNT(*)

        FROM geography

        WHERE forecast_origin
                != TIMESTAMP '{origin_sql}'

           OR geo_latest_history_end_28d
                > TIMESTAMP '{origin_sql}'
    """).fetchone()[0]

    assert invalid_recent == 0

    assert invalid_geo == 0

    print(
        "Recent and geographical cutoff checks: PASS"
    )


# ============================================================
# FEEDER-LEVEL HISTORICAL SUPPORT
# ============================================================

def prepare_feeder_support(con):

    con.execute("""
        DROP TABLE IF EXISTS feeder_support
    """)

    con.execute("""
        CREATE TEMP TABLE feeder_support AS

        WITH older AS (

            SELECT

                METER_CODE,

                SUM(count_all)

                    AS feeder_count_all,

                SUM(count_90d)

                    AS feeder_count_90d,

                SUM(sum_all)

                    / SUM(count_all)

                    AS feeder_mean_all,

                MAX(latest_history_end_all)

                    AS feeder_latest_history_end

            FROM long_history

            GROUP BY METER_CODE
        ),

        current_history AS (

            SELECT

                METER_CODE,

                SUM(count_7d)

                    AS feeder_count_7d,

                SUM(count_14d)

                    AS feeder_count_14d,

                SUM(count_28d)

                    AS feeder_count_28d,

                MAX(latest_history_end_28d)

                    AS feeder_latest_recent_end

            FROM recent

            GROUP BY METER_CODE
        )

        SELECT

            m.METER_CODE,

            COALESCE(

                o.feeder_count_all,

                0

            ) AS feeder_count_all,

            COALESCE(

                o.feeder_count_90d,

                0

            ) AS feeder_count_90d,

            COALESCE(

                c.feeder_count_7d,

                0

            ) AS feeder_count_7d,

            COALESCE(

                c.feeder_count_14d,

                0

            ) AS feeder_count_14d,

            COALESCE(

                c.feeder_count_28d,

                0

            ) AS feeder_count_28d,

            o.feeder_mean_all,

            o.feeder_latest_history_end,

            c.feeder_latest_recent_end

        FROM master m

        LEFT JOIN older o

        ON m.METER_CODE = o.METER_CODE

        LEFT JOIN current_history c

        ON m.METER_CODE = c.METER_CODE
    """)

    rows = con.execute("""
        SELECT COUNT(*)

        FROM feeder_support
    """).fetchone()[0]

    assert rows == EXPECTED_METERS

    invalid = con.execute("""
        SELECT COUNT(*)

        FROM feeder_support

        WHERE

            feeder_count_7d > feeder_count_14d

            OR feeder_count_14d > feeder_count_28d

            OR feeder_count_28d > feeder_count_90d

            OR feeder_count_90d > feeder_count_all
    """).fetchone()[0]

    assert invalid == 0

    print(
        "Feeder support validation: PASS"
    )


# ============================================================
# GENERATE ALL REGISTERED FEEDER-SLOT COMBINATIONS
# ============================================================

def generate_support_features(
    con,
    month,
    origin,
    history_audit
):

    origin_sql = sql_timestamp(origin)

    days_all = history_audit[
        "all_history_days"
    ]

    days_90 = history_audit[
        "window_90_days"
    ]

    global_mean = con.execute("""
        SELECT

            SUM(sum_all)

            / SUM(count_all)

        FROM long_history
    """).fetchone()[0]

    assert global_mean is not None

    assert global_mean >= 0

    # Create a compact lookup over all registered meters
    # and all 96 daily slots.
    #
    # This is NOT the forecast submission key set.
    # Exact forecast keys will be selected in Task 1.1(G).

    con.execute("""
        DROP TABLE IF EXISTS support_features
    """)

    con.execute(f"""
        CREATE TEMP TABLE support_features AS

        WITH grid AS (

            SELECT

                m.METER_CODE,

                m.substation_id,

                m.division_id,

                m.circle_id,

                m.system_id,

                CAST(

                    s.slot

                    AS INTEGER

                ) AS slot

            FROM master m

            CROSS JOIN range(96) AS s(slot)
        ),

        joined AS (

            SELECT

                g.METER_CODE,

                g.slot,

                COALESCE(

                    r.count_7d,

                    0

                ) AS support_count_7d,

                COALESCE(

                    r.count_14d,

                    0

                ) AS support_count_14d,

                COALESCE(

                    r.count_28d,

                    0

                ) AS support_count_28d,

                COALESCE(

                    h.count_90d,

                    0

                ) AS support_count_90d,

                COALESCE(

                    h.count_all,

                    0

                ) AS support_count_all,

                r.mean_28d

                    AS seed_recent_mean,

                h.mean_90d

                    AS support_mean_90d,

                h.std_90d

                    AS support_std_90d,

                h.mean_all

                    AS support_mean_all,

                h.std_all

                    AS support_std_all,

                h.latest_history_end_all

                    AS slot_latest_history_end,

                f.feeder_count_7d,

                f.feeder_count_14d,

                f.feeder_count_28d,

                f.feeder_count_90d,

                f.feeder_count_all,

                f.feeder_mean_all,

                f.feeder_latest_history_end,

                ss.geo_equal_mean_28d

                    AS seed_substation_mean,

                dv.geo_equal_mean_28d

                    AS seed_division_mean,

                ci.geo_equal_mean_28d

                    AS seed_circle_mean,

                sy.geo_equal_mean_28d

                    AS seed_system_mean,

                COALESCE(

                    ss.geo_supporting_feeders_28d,

                    0

                ) AS seed_substation_support,

                COALESCE(

                    dv.geo_supporting_feeders_28d,

                    0

                ) AS seed_division_support,

                COALESCE(

                    ci.geo_supporting_feeders_28d,

                    0

                ) AS seed_circle_support,

                COALESCE(

                    sy.geo_supporting_feeders_28d,

                    0

                ) AS seed_system_support

            FROM grid g

            LEFT JOIN recent r

            ON g.METER_CODE = r.METER_CODE

            AND g.slot = r.slot

            LEFT JOIN long_history h

            ON g.METER_CODE = h.METER_CODE

            AND g.slot = h.slot

            LEFT JOIN feeder_support f

            ON g.METER_CODE = f.METER_CODE

            LEFT JOIN geography ss

            ON ss.hierarchy_level = 'substation'

            AND g.substation_id = ss.hierarchy_id

            AND g.slot = ss.slot

            LEFT JOIN geography dv

            ON dv.hierarchy_level = 'division'

            AND g.division_id = dv.hierarchy_id

            AND g.slot = dv.slot

            LEFT JOIN geography ci

            ON ci.hierarchy_level = 'circle'

            AND g.circle_id = ci.hierarchy_id

            AND g.slot = ci.slot

            LEFT JOIN geography sy

            ON sy.hierarchy_level = 'system'

            AND g.system_id = sy.hierarchy_id

            AND g.slot = sy.slot
        ),

        classified AS (

            SELECT

                *,

                CASE

                    WHEN support_count_28d > 0

                        THEN 'warm'

                    WHEN feeder_count_28d > 0

                        THEN 'missing_slot'

                    WHEN feeder_count_all > 0

                        THEN 'dormant'

                    ELSE 'true_cold'

                END AS history_category,

                CASE

                    WHEN support_count_28d > 0

                        THEN 0

                    WHEN feeder_count_28d > 0

                        THEN 1

                    WHEN feeder_count_all > 0

                        THEN 2

                    ELSE 3

                END AS history_category_id,

                CASE

                    WHEN seed_recent_mean IS NOT NULL

                        THEN 'feeder_slot_28d'

                    WHEN support_mean_90d IS NOT NULL

                        THEN 'feeder_slot_90d'

                    WHEN support_mean_all IS NOT NULL

                        THEN 'feeder_slot_all'

                    WHEN seed_substation_mean IS NOT NULL

                        THEN 'substation_slot'

                    WHEN seed_division_mean IS NOT NULL

                        THEN 'division_slot'

                    WHEN seed_circle_mean IS NOT NULL

                        THEN 'circle_slot'

                    WHEN seed_system_mean IS NOT NULL

                        THEN 'system_slot'

                    ELSE 'global_history'

                END AS seed_fallback_level,

                COALESCE(

                    seed_recent_mean,

                    support_mean_90d,

                    support_mean_all,

                    seed_substation_mean,

                    seed_division_mean,

                    seed_circle_mean,

                    seed_system_mean,

                    {float(global_mean)}

                ) AS seed_fallback_prediction

            FROM joined
        )

        SELECT

            *,

            CAST(

                support_count_7d

                AS DOUBLE

            ) / 7 AS support_coverage_7d,

            CAST(

                support_count_14d

                AS DOUBLE

            ) / 14 AS support_coverage_14d,

            CAST(

                support_count_28d

                AS DOUBLE

            ) / 28 AS support_coverage_28d,

            CAST(

                support_count_90d

                AS DOUBLE

            ) / {days_90} AS support_coverage_90d,

            CAST(

                support_count_all

                AS DOUBLE

            ) / {days_all} AS support_coverage_all,

            CAST(

                feeder_count_28d

                AS DOUBLE

            ) / (28 * 96)

                AS feeder_history_coverage_28d,

            CAST(

                support_count_28d = 0

                AS INTEGER

            ) AS missing_recent_slot,

            CAST(

                feeder_count_28d = 0

                AS INTEGER

            ) AS missing_recent_feeder,

            CAST(

                feeder_count_all = 0

                AS INTEGER

            ) AS true_cold_feeder,

            date_diff(

                'minute',

                slot_latest_history_end,

                TIMESTAMP '{origin_sql}'

            ) / 60.0

                AS slot_hours_since_history,

            date_diff(

                'minute',

                feeder_latest_history_end,

                TIMESTAMP '{origin_sql}'

            ) / 60.0

                AS feeder_hours_since_history,

            TIMESTAMP '{origin_sql}'

                AS forecast_origin

        FROM classified
    """)


# ============================================================
# VALIDATION
# ============================================================

def validate_support(
    con,
    month,
    history_audit
):

    rows, unique_keys, meters = con.execute("""
        SELECT

            COUNT(*),

            COUNT(

                DISTINCT (
                    METER_CODE,
                    slot
                )
            ),

            COUNT(DISTINCT METER_CODE)

        FROM support_features
    """).fetchone()

    expected_rows = (

        EXPECTED_METERS

        * SLOTS_PER_DAY
    )

    assert rows == expected_rows

    assert rows == unique_keys

    assert meters == EXPECTED_METERS

    invalid_predictions = con.execute("""
        SELECT COUNT(*)

        FROM support_features

        WHERE

            seed_fallback_prediction IS NULL

            OR NOT isfinite(
                seed_fallback_prediction
            )

            OR seed_fallback_prediction < 0
    """).fetchone()[0]

    assert invalid_predictions == 0

    invalid_counts = con.execute("""
        SELECT COUNT(*)

        FROM support_features

        WHERE

            support_count_7d > support_count_14d

            OR support_count_14d
                > support_count_28d

            OR support_count_28d
                > support_count_90d

            OR support_count_90d
                > support_count_all

            OR support_count_7d < 0
    """).fetchone()[0]

    assert invalid_counts == 0

    invalid_coverage = con.execute("""
        SELECT COUNT(*)

        FROM support_features

        WHERE

            support_coverage_7d NOT BETWEEN 0 AND 1

            OR support_coverage_14d NOT BETWEEN 0 AND 1

            OR support_coverage_28d NOT BETWEEN 0 AND 1

            OR support_coverage_90d NOT BETWEEN 0 AND 1

            OR support_coverage_all NOT BETWEEN 0 AND 1

            OR feeder_history_coverage_28d

                NOT BETWEEN 0 AND 1
    """).fetchone()[0]

    assert invalid_coverage == 0

    future_history = con.execute("""
        SELECT COUNT(*)

        FROM support_features

        WHERE

            slot_latest_history_end

                > forecast_origin

            OR feeder_latest_history_end

                > forecast_origin

            OR slot_hours_since_history < 0

            OR feeder_hours_since_history < 0
    """).fetchone()[0]

    assert future_history == 0

    invalid_categories = con.execute("""
        SELECT COUNT(*)

        FROM support_features

        WHERE

            CASE

                WHEN history_category = 'warm'

                    THEN support_count_28d <= 0

                WHEN history_category = 'missing_slot'

                    THEN

                        support_count_28d != 0

                        OR feeder_count_28d <= 0

                WHEN history_category = 'dormant'

                    THEN

                        feeder_count_28d != 0

                        OR feeder_count_all <= 0

                WHEN history_category = 'true_cold'

                    THEN feeder_count_all != 0

                ELSE TRUE
            END
    """).fetchone()[0]

    assert invalid_categories == 0

    # Confirm that the complete support grid preserves
    # all original historical observation counts.

    for days in [7, 14, 28]:

        original = con.execute(f"""
            SELECT SUM(count_{days}d)

            FROM recent
        """).fetchone()[0]

        assembled = con.execute(f"""
            SELECT SUM(support_count_{days}d)

            FROM support_features
        """).fetchone()[0]

        assert original == assembled, (
            f"History support mismatch: {days} days"
        )

    total_all = con.execute("""
        SELECT SUM(support_count_all)

        FROM support_features
    """).fetchone()[0]

    assert total_all == (

        history_audit[
            "all_history_observations"
        ]
    )

    categories = con.execute("""
        SELECT

            history_category,

            COUNT(*) AS profile_rows,

            COUNT(DISTINCT METER_CODE)

                AS meters,

            100.0 * COUNT(*)

                / (SELECT COUNT(*)

                   FROM support_features)

                AS percentage_rows

        FROM support_features

        GROUP BY history_category

        ORDER BY profile_rows DESC
    """).df()

    fallback_levels = con.execute("""
        SELECT

            seed_fallback_level,

            COUNT(*) AS profile_rows,

            COUNT(DISTINCT METER_CODE)

                AS meters,

            100.0 * COUNT(*)

                / (SELECT COUNT(*)

                   FROM support_features)

                AS percentage_rows

        FROM support_features

        GROUP BY seed_fallback_level

        ORDER BY profile_rows DESC
    """).df()

    # Meter counts in different slot categories
    # can overlap. Profile row counts are disjoint.

    categories.insert(
        0,
        "month",
        month
    )

    fallback_levels.insert(
        0,
        "month",
        month
    )

    categories.to_csv(

        AUDIT_DIR

        / f"{month}_history_categories.csv",

        index=False
    )

    fallback_levels.to_csv(

        AUDIT_DIR

        / f"{month}_seed_fallback_levels.csv",

        index=False
    )

    print("\n--- HISTORY CATEGORIES ---")

    print(

        categories.to_string(
            index=False
        )
    )

    print("\n--- INITIAL FALLBACK LEVELS ---")

    print(

        fallback_levels.to_string(
            index=False
        )
    )

    columns = con.execute("""
        DESCRIBE support_features
    """).df()

    numeric_features = len(

        columns[

            columns["column_type"].str.contains(

                "INT|DOUBLE|FLOAT|DECIMAL|HUGEINT",

                regex=True
            )
        ]
    ) - 1

    audit = {

        "month": month,

        "profile_rows": rows,

        "unique_keys": unique_keys,

        "registered_meters": meters,

        "numeric_support_features":

            numeric_features,

        "long_history_observations":

            total_all,

        "invalid_predictions":

            invalid_predictions,

        "invalid_counts":

            invalid_counts,

        "invalid_coverage":

            invalid_coverage,

        "cutoff_violations":

            future_history,

        "invalid_categories":

            invalid_categories,

        "status": "PASS",
    }

    pd.DataFrame([audit]).to_csv(

        AUDIT_DIR

        / f"{month}_history_support_audit.csv",

        index=False
    )

    print("\n--- SUPPORT FEATURE VALIDATION ---")

    print(
        f"Registered feeder-slot rows: {rows:,}"
    )

    print(
        f"Unique feeder-slot keys    : {unique_keys:,}"
    )

    print(
        f"Registered meters          : {meters:,}"
    )

    print(
        f"Numeric support features   : {numeric_features}"
    )

    print(
        f"Invalid fallback values    : {invalid_predictions}"
    )

    print(
        f"Cutoff violations          : {future_history}"
    )

    print(
        "History support conservation: PASS"
    )

    print(
        "Support feature validation: PASS"
    )


# ============================================================
# SAVE SUPPORT DATASET
# ============================================================

def save_support(con, month):

    output = (

        OUTPUT_DIR

        / f"{month}_history_support.parquet"
    )

    temporary = (

        OUTPUT_DIR

        / f"{month}_history_support.tmp.parquet"
    )

    if temporary.exists():

        temporary.unlink()

    con.execute(f"""
        COPY support_features

        TO '{sql_path(temporary)}'

        (
            FORMAT PARQUET,

            COMPRESSION ZSTD
        )
    """)

    temporary.replace(output)

    print(
        f"Saved: {output.name}"
    )


# ============================================================
# MONTHLY EXECUTION
# ============================================================

def run_month(con, month):

    print("\n" + "=" * 60)

    print(
        f"GENERATING HISTORY SUPPORT: {month}"
    )

    print("=" * 60)

    origin = datetime.strptime(

        month,

        "%Y-%m"
    )

    print(
        f"Forecast origin: {origin}"
    )

    history_audit = prepare_long_history(

        con,

        origin
    )

    register_month_profiles(

        con,

        month
    )

    prepare_feeder_support(
        con
    )

    generate_support_features(

        con,

        month,

        origin,

        history_audit
    )

    validate_support(

        con,

        month,

        history_audit
    )

    save_support(

        con,

        month
    )

    con.execute("""
        DROP TABLE support_features
    """)

    con.execute("""
        DROP TABLE feeder_support
    """)

    con.execute("""
        DROP TABLE long_history
    """)


# ============================================================
# CONSOLIDATED AUDIT
# ============================================================

def consolidate():

    audits = []

    categories = []

    fallbacks = []

    for month in MONTHS:

        audit = pd.read_csv(

            AUDIT_DIR

            / f"{month}_history_support_audit.csv"
        )

        category = pd.read_csv(

            AUDIT_DIR

            / f"{month}_history_categories.csv"
        )

        fallback = pd.read_csv(

            AUDIT_DIR

            / f"{month}_seed_fallback_levels.csv"
        )

        output = (

            OUTPUT_DIR

            / f"{month}_history_support.parquet"
        )

        assert output.exists()

        assert len(audit) == 1

        assert (

            audit["status"] == "PASS"

        ).all()

        audits.append(audit)

        categories.append(category)

        fallbacks.append(fallback)

    consolidated = pd.concat(

        audits,

        ignore_index=True
    )

    category_summary = pd.concat(

        categories,

        ignore_index=True
    )

    fallback_summary = pd.concat(

        fallbacks,

        ignore_index=True
    )

    expected_rows = (

        EXPECTED_METERS

        * SLOTS_PER_DAY
    )

    assert len(consolidated) == 12

    assert (

        consolidated["profile_rows"]

        == expected_rows

    ).all()

    assert (

        consolidated["invalid_predictions"] == 0

    ).all()

    assert (

        consolidated["cutoff_violations"] == 0

    ).all()

    assert (

        category_summary.groupby("month")[

            "profile_rows"

        ].sum() == expected_rows

    ).all()

    assert (

        fallback_summary.groupby("month")[

            "profile_rows"

        ].sum() == expected_rows

    ).all()

    consolidated.to_csv(

        AUDIT_DIR

        / "history_support_consolidated_audit.csv",

        index=False
    )

    category_summary.to_csv(

        AUDIT_DIR

        / "history_categories_consolidated.csv",

        index=False
    )

    fallback_summary.to_csv(

        AUDIT_DIR

        / "seed_fallback_levels_consolidated.csv",

        index=False
    )

    print(
        "\n--- CONSOLIDATED HISTORY SUPPORT ---"
    )

    print(

        consolidated[
            [
                "month",

                "profile_rows",

                "registered_meters",

                "numeric_support_features",

                "invalid_predictions",

                "cutoff_violations",

                "status"
            ]
        ].to_string(index=False)
    )

    print(
        "\n--- MONTHLY HISTORY CATEGORY COUNTS ---"
    )

    pivot = category_summary.pivot(

        index="month",

        columns="history_category",

        values="profile_rows"

    ).fillna(0).astype("int64")

    print(pivot.to_string())

    print(
        "\nMonths generated: 12"
    )

    print(
        f"Total support profiles: "

        f"{consolidated['profile_rows'].sum():,}"
    )

    print(
        "Invalid fallback predictions: 0"
    )

    print(
        "Cutoff violations: 0"
    )

    print(
        "History support validation: PASS"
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
        "--- STAGE 2 TECHNICAL TASK 1.1(F) ---"
    )

    print(
        "Cold-start and missing-history features"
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
        "Historical windows: "
        "7, 14, 28, 90 and all available history"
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

        register_inputs(con)

        if args.month == "all":

            for month in MONTHS:

                run_month(

                    con,

                    month
                )

            consolidate()

        else:

            run_month(

                con,

                args.month
            )

    finally:

        con.close()

    print(
        "\n--- HISTORY SUPPORT GENERATION COMPLETE ---"
    )


if __name__ == "__main__":

    main()