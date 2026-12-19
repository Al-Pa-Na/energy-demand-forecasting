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

OUTPUT_DIR = (
    ROOT / "data/processed/stage2/electrical_features"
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

# Original electrical columns and their SQL-safe names.

RAW_COLUMNS = {

    "IR": "ir",
    "IY": "iy",
    "IB": "ib",

    "VR": "vr",
    "VY": "vy",
    "VB": "vb",

    "Int-kVAh-I": "apparent_import",

    "Int-kVAh-E": "apparent_export",

    "Int-kVArh-Q1": "reactive_q1",

    "Int-kVArh-Q2": "reactive_q2",

    "Int-kVArh-Q3": "reactive_q3",

    "Int-kVArh-Q4": "reactive_q4",

    "Int-kWh-E": "active_export",

    "THD-IR": "thd_ir",

    "THD-IY": "thd_iy",

    "THD-IB": "thd_ib",

    "THD-VR": "thd_vr",

    "THD-VY": "thd_vy",

    "THD-VB": "thd_vb",

    "TermTemp": "terminal_temperature",

    "CSQ": "signal_quality",
}

SIGNALS = [

    "current_mean",

    "voltage_mean",

    "current_imbalance",

    "voltage_imbalance",

    "apparent_import",

    "apparent_export",

    "reactive_q1",

    "reactive_q2",

    "reactive_q3",

    "reactive_q4",

    "active_export",

    "current_thd_mean",

    "voltage_thd_mean",

    "terminal_temperature",

    "signal_quality",
]


# ============================================================
# DATABASE CONNECTION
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

    con.execute(f"""
        SET temp_directory = '{sql_path(TEMP_DIR)}'
    """)

    return con


# ============================================================
# REGISTER PROCESSED LOAD DATA
# ============================================================

def register_load_data(con):

    files = sorted(
        LOAD_DIR.rglob("*.parquet")
    )

    if not files:

        raise FileNotFoundError(
            f"No processed load files: {LOAD_DIR}"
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

    available = set(

        con.execute(
            "DESCRIBE source_load"
        ).df()["column_name"]
    )

    required = {

        "METER_CODE",

        "INTERVAL_END_TIME",

        TARGET,

        *RAW_COLUMNS.keys()
    }

    missing = sorted(
        required - available
    )

    if missing:

        raise ValueError(

            f"Missing electrical columns: {missing}"
        )

    print(
        f"Processed load files: {len(files)}"
    )

    print(
        f"Raw electrical channels: {len(RAW_COLUMNS)}"
    )

    print(
        f"Engineered signals: {len(SIGNALS)}"
    )

    print(
        "Required source columns: PASS"
    )


# ============================================================
# ELECTRICAL MEASUREMENT CLEANING
# ============================================================

def clean_expression(source, alias):

    value = (
        f'TRY_CAST("{source}" AS DOUBLE)'
    )

    # Temperature may legitimately be negative.
    # Other selected source channels are magnitudes,
    # separate directional energy quantities or indices.
    #
    # No arbitrary upper clipping thresholds are applied.

    condition = (
        f"isfinite({value})"
    )

    if alias != "terminal_temperature":

        condition += (
            f" AND {value} >= 0"
        )

    return f"""
        CASE

            WHEN {condition}

            THEN {value}

            ELSE NULL

        END AS {alias}
    """


# ============================================================
# PREPARE CUTOFF-SAFE ELECTRICAL HISTORY
# ============================================================

def prepare_history(con, month):

    origin = datetime.strptime(

        month,

        "%Y-%m"
    )

    earliest = (
        origin - timedelta(days=28)
    )

    start_sql = earliest.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    origin_sql = origin.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    expressions = [

        clean_expression(source, alias)

        for source, alias in RAW_COLUMNS.items()
    ]

    target_value = (
        f'TRY_CAST("{TARGET}" AS DOUBLE)'
    )

    con.execute("""
        DROP TABLE IF EXISTS electrical_history
    """)

    con.execute(f"""
        CREATE TEMP TABLE electrical_history AS

        WITH cleaned AS (

            SELECT

                CAST(
                    METER_CODE AS VARCHAR
                ) AS METER_CODE,

                CAST(
                    INTERVAL_END_TIME AS TIMESTAMP
                ) AS interval_end,

                CAST(
                    INTERVAL_END_TIME AS TIMESTAMP
                )

                    - INTERVAL '15 minutes'

                    AS interval_start,

                {", ".join(expressions)}

            FROM source_load

            WHERE CAST(

                INTERVAL_END_TIME AS TIMESTAMP

            ) > TIMESTAMP '{start_sql}'

            AND CAST(

                INTERVAL_END_TIME AS TIMESTAMP

            ) <= TIMESTAMP '{origin_sql}'

            AND isfinite({target_value})

            AND {target_value} >= 0
        ),

        phase_statistics AS (

            SELECT

                *,

                (ir + iy + ib) / 3.0

                    AS current_mean,

                (vr + vy + vb) / 3.0

                    AS voltage_mean,

                (

                    thd_ir + thd_iy + thd_ib

                ) / 3.0

                    AS current_thd_mean,

                (

                    thd_vr + thd_vy + thd_vb

                ) / 3.0

                    AS voltage_thd_mean

            FROM cleaned
        )

        SELECT

            METER_CODE,

            interval_end,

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

            current_mean,

            voltage_mean,

            CASE

                WHEN current_mean > 0

                THEN 100.0 *

                    GREATEST(

                        ABS(ir - current_mean),

                        ABS(iy - current_mean),

                        ABS(ib - current_mean)

                    ) / current_mean

                WHEN current_mean = 0

                THEN 0.0

                ELSE NULL

            END AS current_imbalance,

            CASE

                WHEN voltage_mean > 0

                THEN 100.0 *

                    GREATEST(

                        ABS(vr - voltage_mean),

                        ABS(vy - voltage_mean),

                        ABS(vb - voltage_mean)

                    ) / voltage_mean

                ELSE NULL

            END AS voltage_imbalance,

            apparent_import,

            apparent_export,

            reactive_q1,

            reactive_q2,

            reactive_q3,

            reactive_q4,

            active_export,

            current_thd_mean,

            voltage_thd_mean,

            terminal_temperature,

            signal_quality

        FROM phase_statistics
    """)

    (

        rows,

        unique_keys,

        meters,

        earliest_history,

        latest_history,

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

            COUNT(DISTINCT METER_CODE),

            MIN(interval_end),

            MAX(interval_end),

            COUNT(*) FILTER (

                WHERE slot < 0

                   OR slot > 95

                   OR METER_CODE IS NULL
            )

        FROM electrical_history
    """).fetchone()

    assert rows > 0

    assert rows == unique_keys, (
        "Duplicate electrical history keys"
    )

    assert invalid_slots == 0, (
        "Invalid electrical historical slots"
    )

    assert earliest_history > earliest, (
        "Historical window start violation"
    )

    assert latest_history <= origin, (
        "Historical cutoff violation"
    )

    # Reconcile the electrical history population
    # with the demand history from Component A.

    historical_profile = (

        HISTORY_DIR

        / f"{month}_historical_profiles.parquet"
    )

    if not historical_profile.exists():

        raise FileNotFoundError(
            historical_profile
        )

    expected_support = con.execute(f"""
        SELECT SUM(count_28d)

        FROM read_parquet(
            '{sql_path(historical_profile)}'
        )
    """).fetchone()[0]

    assert rows == expected_support, (
        "Electrical and demand history support mismatch"
    )

    print(
        "\n--- ELECTRICAL HISTORY VALIDATION ---"
    )

    print(
        f"Historical observations: {rows:,}"
    )

    print(
        f"Demand history support : {expected_support:,}"
    )

    print(
        f"Unique keys            : {unique_keys:,}"
    )

    print(
        f"Historical meters      : {meters:,}"
    )

    print(
        f"Latest historical end  : {latest_history}"
    )

    print(
        "Historical support reconciliation: PASS"
    )

    print(
        "Historical cutoff validation: PASS"
    )

    return {

        "origin": origin,

        "history_rows": rows,

        "historical_meters": meters,

        "latest_history_end": latest_history,
    }


# ============================================================
# GENERATE ELECTRICAL PROFILE EXPRESSIONS
# ============================================================

def profile_expressions(origin):

    cutoff_7d = (

        origin - timedelta(days=7)

    ).strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    expressions = [

        "COUNT(*) AS elec_history_count_28d",

        f"""
        COUNT(*) FILTER (

            WHERE interval_end
                > TIMESTAMP '{cutoff_7d}'

        ) AS elec_history_count_7d
        """,

        """
        MAX(interval_end)

            AS elec_latest_history_end
        """,
    ]

    for signal in SIGNALS:

        expressions.extend([

            f"""
            AVG({signal}) FILTER (

                WHERE interval_end
                    > TIMESTAMP '{cutoff_7d}'

            ) AS elec_{signal}_mean_7d
            """,

            f"""
            AVG({signal})

                AS elec_{signal}_mean_28d
            """,

            f"""
            STDDEV_SAMP({signal})

                AS elec_{signal}_std_28d
            """,

            f"""
            COUNT({signal}) FILTER (

                WHERE interval_end
                    > TIMESTAMP '{cutoff_7d}'

            ) AS elec_{signal}_count_7d
            """,

            f"""
            COUNT({signal})

                AS elec_{signal}_count_28d
            """,
        ])

    return expressions


# ============================================================
# PROFILE GENERATION
# ============================================================

def generate_profiles(con, month, history):

    origin = history["origin"]

    origin_sql = origin.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    expressions = profile_expressions(
        origin
    )

    con.execute("""
        DROP TABLE IF EXISTS electrical_profiles
    """)

    con.execute(f"""
        CREATE TEMP TABLE electrical_profiles AS

        SELECT

            METER_CODE,

            slot,

            {", ".join(expressions)},

            TIMESTAMP '{origin_sql}'

                AS forecast_origin

        FROM electrical_history

        GROUP BY

            METER_CODE,

            slot
    """)

    (

        rows,

        unique_keys,

        total_support,

        latest_history

    ) = con.execute("""
        SELECT

            COUNT(*),

            COUNT(

                DISTINCT (
                    METER_CODE,
                    slot
                )
            ),

            SUM(elec_history_count_28d),

            MAX(elec_latest_history_end)

        FROM electrical_profiles
    """).fetchone()

    assert rows == unique_keys, (
        "Duplicate electrical profile keys"
    )

    assert (

        total_support == history["history_rows"]

    ), "Electrical support conservation failed"

    assert latest_history <= origin, (
        "Electrical profile cutoff violation"
    )

    invalid_base = con.execute("""
        SELECT COUNT(*)

        FROM electrical_profiles

        WHERE

            elec_history_count_7d < 0

            OR elec_history_count_7d > 7

            OR elec_history_count_28d <= 0

            OR elec_history_count_28d > 28

            OR elec_history_count_7d
                > elec_history_count_28d
    """).fetchone()[0]

    assert invalid_base == 0, (
        "Invalid electrical history support"
    )

    # Reconcile electrical profile keys with
    # historical demand profile keys.

    reference = (

        HISTORY_DIR

        / f"{month}_historical_profiles.parquet"
    )

    missing = con.execute(f"""
        SELECT COUNT(*)

        FROM electrical_profiles e

        ANTI JOIN read_parquet(

            '{sql_path(reference)}'

        ) h

        ON e.METER_CODE = h.METER_CODE

        AND e.slot = h.slot
    """).fetchone()[0]

    unexpected = con.execute(f"""
        SELECT COUNT(*)

        FROM read_parquet(

            '{sql_path(reference)}'

        ) h

        ANTI JOIN electrical_profiles e

        ON h.METER_CODE = e.METER_CODE

        AND h.slot = e.slot
    """).fetchone()[0]

    assert missing == 0

    assert unexpected == 0

    audit_records = []

    print(
        "\n--- ELECTRICAL SIGNAL VALIDATION ---"
    )

    for signal in SIGNALS:

        prefix = f"elec_{signal}"

        additional_checks = ""

        if signal != "terminal_temperature":

            additional_checks = f"""
                OR {prefix}_mean_7d < 0

                OR {prefix}_mean_28d < 0
            """

        invalid = con.execute(f"""
            SELECT COUNT(*)

            FROM electrical_profiles

            WHERE

                {prefix}_count_7d < 0

                OR {prefix}_count_28d < 0

                OR {prefix}_count_7d
                    > {prefix}_count_28d

                OR {prefix}_count_7d
                    > elec_history_count_7d

                OR {prefix}_count_28d
                    > elec_history_count_28d

                OR (

                    {prefix}_count_7d = 0

                    AND {prefix}_mean_7d
                        IS NOT NULL
                )

                OR (

                    {prefix}_count_7d > 0

                    AND (

                        {prefix}_mean_7d IS NULL

                        OR NOT isfinite(
                            {prefix}_mean_7d
                        )
                    )
                )

                OR (

                    {prefix}_count_28d = 0

                    AND {prefix}_mean_28d
                        IS NOT NULL
                )

                OR (

                    {prefix}_count_28d > 0

                    AND (

                        {prefix}_mean_28d IS NULL

                        OR NOT isfinite(
                            {prefix}_mean_28d
                        )
                    )
                )

                OR (

                    {prefix}_count_28d >= 2

                    AND (

                        {prefix}_std_28d IS NULL

                        OR NOT isfinite(
                            {prefix}_std_28d
                        )

                        OR {prefix}_std_28d < 0
                    )
                )

                OR (

                    {prefix}_count_28d < 2

                    AND {prefix}_std_28d
                        IS NOT NULL
                )

                {additional_checks}
        """).fetchone()[0]

        assert invalid == 0, (
            f"Invalid electrical signal: {signal}"
        )

        (

            count_7d,

            count_28d,

            missing_groups_7d,

            missing_groups_28d

        ) = con.execute(f"""
            SELECT

                SUM({prefix}_count_7d),

                SUM({prefix}_count_28d),

                COUNT(*) FILTER (

                    WHERE {prefix}_count_7d = 0
                ),

                COUNT(*) FILTER (

                    WHERE {prefix}_count_28d = 0
                )

            FROM electrical_profiles
        """).fetchone()

        valid_coverage = (

            count_28d

            / history["history_rows"]

            * 100
        )

        print(
            f"{signal:25s} | "
            f"valid readings={valid_coverage:7.2f}% "
            f"| PASS"
        )

        audit_records.append({

            "month": month,

            "signal": signal,

            "valid_observations_7d": count_7d,

            "valid_observations_28d": count_28d,

            "missing_groups_7d": missing_groups_7d,

            "missing_groups_28d": missing_groups_28d,

            "valid_reading_pct_28d": valid_coverage,

            "invalid_features": invalid,

            "status": "PASS",
        })

    signal_audit = pd.DataFrame(
        audit_records
    )

    signal_audit.to_csv(

        AUDIT_DIR

        / f"{month}_electrical_signal_audit.csv",

        index=False
    )

    # Final compact lookup contains:
    # 75 signal statistics + 2 support counts,
    # 2 join keys and 2 cutoff-related timestamps.

    output_path = (

        OUTPUT_DIR

        / f"{month}_electrical_profiles.parquet"
    )

    temporary = (

        OUTPUT_DIR

        / f"{month}_electrical_profiles.tmp.parquet"
    )

    if temporary.exists():

        temporary.unlink()

    con.execute(f"""
        COPY electrical_profiles

        TO '{sql_path(temporary)}'

        (
            FORMAT PARQUET,

            COMPRESSION ZSTD
        )
    """)

    temporary.replace(
        output_path
    )

    feature_count = (

        len(SIGNALS) * 5 + 2
    )

    audit = pd.DataFrame([{

        "month": month,

        "forecast_origin": origin,

        "profile_rows": rows,

        "unique_profile_keys": unique_keys,

        "historical_meters":

            history["historical_meters"],

        "history_support_rows":

            total_support,

        "electrical_signals":

            len(SIGNALS),

        "numeric_electrical_features":

            feature_count,

        "missing_profile_keys": missing,

        "unexpected_profile_keys": unexpected,

        "latest_history_end": latest_history,

        "invalid_features":

            int(
                signal_audit[
                    "invalid_features"
                ].sum()
            ),

        "status": "PASS",
    }])

    audit_path = (

        AUDIT_DIR

        / f"{month}_electrical_feature_audit.csv"
    )

    audit.to_csv(

        audit_path,

        index=False
    )

    print("\n--- ELECTRICAL PROFILE SUMMARY ---")

    print(
        f"Profile rows       : {rows:,}"
    )

    print(
        f"Unique profile keys: {unique_keys:,}"
    )

    print(
        f"Electrical signals : {len(SIGNALS)}"
    )

    print(
        f"Numeric features   : {feature_count}"
    )

    print(
        f"Missing keys       : {missing}"
    )

    print(
        f"Unexpected keys    : {unexpected}"
    )

    print(
        f"Output             : {output_path.name}"
    )

    print(
        "Electrical feature validation: PASS"
    )

    con.execute("""
        DROP TABLE electrical_profiles
    """)

    con.execute("""
        DROP TABLE electrical_history
    """)


# ============================================================
# MONTHLY EXECUTION
# ============================================================

def run_month(con, month):

    print("\n" + "=" * 60)

    print(
        f"GENERATING ELECTRICAL FEATURES: {month}"
    )

    print("=" * 60)

    history = prepare_history(

        con,

        month
    )

    generate_profiles(

        con,

        month,

        history
    )


# ============================================================
# CONSOLIDATED VALIDATION
# ============================================================

def consolidate():

    monthly_audits = []
    signal_audits = []

    for month in MONTHS:

        profile_path = (

            OUTPUT_DIR

            / f"{month}_electrical_profiles.parquet"
        )

        audit_path = (

            AUDIT_DIR

            / f"{month}_electrical_feature_audit.csv"
        )

        signal_path = (

            AUDIT_DIR

            / f"{month}_electrical_signal_audit.csv"
        )

        for path in [

            profile_path,

            audit_path,

            signal_path
        ]:

            if not path.exists():

                raise FileNotFoundError(
                    path
                )

        audit = pd.read_csv(
            audit_path
        )

        signals = pd.read_csv(
            signal_path
        )

        assert len(audit) == 1

        assert len(signals) == len(SIGNALS)

        assert (

            audit["status"] == "PASS"

        ).all()

        assert (

            signals["status"] == "PASS"

        ).all()

        monthly_audits.append(
            audit
        )

        signal_audits.append(
            signals
        )

    consolidated = pd.concat(

        monthly_audits,

        ignore_index=True
    )

    consolidated_signals = pd.concat(

        signal_audits,

        ignore_index=True
    )

    assert len(consolidated) == 12

    assert len(consolidated_signals) == 180

    assert (

        consolidated["invalid_features"] == 0

    ).all()

    assert (

        consolidated["missing_profile_keys"] == 0

    ).all()

    assert (

        consolidated["unexpected_profile_keys"] == 0

    ).all()

    assert (

        pd.to_datetime(
            consolidated["latest_history_end"]
        )

        <=

        pd.to_datetime(
            consolidated["forecast_origin"]
        )

    ).all()

    consolidated.to_csv(

        AUDIT_DIR

        / "electrical_features_consolidated_audit.csv",

        index=False
    )

    consolidated_signals.to_csv(

        AUDIT_DIR

        / "electrical_signals_consolidated_audit.csv",

        index=False
    )

    print(
        "\n--- CONSOLIDATED ELECTRICAL AUDIT ---"
    )

    print(

        consolidated[
            [
                "month",

                "profile_rows",

                "historical_meters",

                "electrical_signals",

                "numeric_electrical_features",

                "status",
            ]
        ].to_string(index=False)
    )

    print(
        "\n--- SIGNAL AVAILABILITY SUMMARY ---"
    )

    availability = (

        consolidated_signals

        .groupby("signal")[

            "valid_reading_pct_28d"

        ]

        .agg(

            ["min", "mean", "max"]
        )

        .round(4)
    )

    print(
        availability.to_string()
    )

    print(
        "\nMonths generated: 12"
    )

    print(
        f"Electrical signals: {len(SIGNALS)}"
    )

    print(
        "Monthly signal validations: 180"
    )

    print(
        "Cutoff violations: 0"
    )

    print(
        "Electrical feature validation: PASS"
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
        "--- STAGE 2 TECHNICAL TASK 1.1(D) ---"
    )

    print(
        "Cutoff-safe historical electrical features"
    )

    print(
        f"Memory limit: {MEMORY_LIMIT}"
    )

    print(
        f"Threads: {THREADS}"
    )

    print(
        "Historical windows: 7 and 28 days"
    )

    print(
        "Future electrical telemetry: EXCLUDED"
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
        "\n--- ELECTRICAL FEATURE GENERATION COMPLETE ---"
    )


if __name__ == "__main__":

    main()