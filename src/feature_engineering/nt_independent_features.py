
import argparse
import csv
from pathlib import Path
from datetime import datetime

import duckdb


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = ROOT / "data" / "processed" / "load_survey"

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "stage2"
    / "nontechnical" / "features"
)

REPORT_DIR = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_2"
)

TEMP_DIR = REPORT_DIR / "duckdb_temp"

BENCHMARK_FILE = (
    ROOT / "outputs" / "stage2" / "nontechnical"
    / "task_2_1" / "baseline_corrected_monthly_metrics.csv"
)

TARGET = "Int-kWh-I"

KEYS = {"METER_CODE", "INTERVAL_END_TIME"}

META = {"METER_CODE", "circle", "division", "substation"}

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


# ==========================================================
# SQL HELPERS
# ==========================================================

def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def file_expression(path):

    p = quote(path.as_posix())

    if path.suffix.lower() == ".parquet":
        return f"read_parquet({p})"

    return f"read_csv_auto({p}, all_varchar=true)"


def get_columns(con, expression):

    result = con.execute(
        f"DESCRIBE SELECT * FROM {expression}"
    ).fetchall()

    return {row[0] for row in result}


def get_month_bounds(month):

    origin = datetime.strptime(month, "%Y-%m")

    if origin.month == 12:
        end = origin.replace(
            year=origin.year + 1,
            month=1
        )
    else:
        end = origin.replace(month=origin.month + 1)

    return origin.isoformat(" "), end.isoformat(" ")


# ==========================================================
# CONNECTION
# ==========================================================

def connect():

    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET preserve_insertion_order=false")

    con.execute(
        f"SET temp_directory="
        f"{quote(TEMP_DIR.as_posix())}"
    )

    return con


# ==========================================================
# DISCOVER PROCESSED LOAD DATA
# ==========================================================

def register_load_data(con):

    files = []
    all_columns = set()

    for path in sorted(SOURCE_DIR.rglob("*.parquet")):

        cols = get_columns(con, file_expression(path))

        if KEYS.issubset(cols):
            files.append(path)
            all_columns.update(cols)

    if not files or TARGET not in all_columns:
        raise RuntimeError(
            "Required processed load data not found."
        )

    file_list = "[" + ", ".join(
        quote(p.as_posix()) for p in files
    ) + "]"

    con.execute(
        f"""
        CREATE TEMP VIEW load_data AS

        SELECT

            CAST(METER_CODE AS VARCHAR) AS METER_CODE,

            CAST(INTERVAL_END_TIME AS TIMESTAMP)
                AS INTERVAL_END_TIME,

            TRY_CAST("{TARGET}" AS DOUBLE) AS target

        FROM read_parquet(
            {file_list},
            union_by_name=true
        )
        """
    )

    print(f"Processed load files: {len(files)}")

    return files


# ==========================================================
# DISCOVER FEEDER MASTER
# ==========================================================

def register_feeder_master(con, load_files):

    master_candidates = []

    for path in (ROOT / "data").rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {".csv", ".parquet"}:
            continue

        if "feeder_master" not in str(path).lower():
            continue

        expr = file_expression(path)

        if META.issubset(get_columns(con, expr)):
            master_candidates.append(path)

    if master_candidates:

        path = sorted(master_candidates)[0]

        source = file_expression(path)

        print(f"Feeder master: {path.relative_to(ROOT)}")

    else:

        # Alternative: reuse metadata already joined
        # into the Stage 1 processed dataset.

        eligible = [
            p for p in load_files
            if META.issubset(
                get_columns(con, file_expression(p))
            )
        ]

        if not eligible:
            raise RuntimeError(
                "Feeder master was not found. "
                "Provide the existing Stage 1 "
                "feeder master location."
            )

        file_list = "[" + ", ".join(
            quote(p.as_posix()) for p in eligible
        ) + "]"

        source = (
            f"read_parquet({file_list}, "
            f"union_by_name=true)"
        )

        print("Using existing joined feeder metadata.")

    con.execute(
        f"""
        CREATE TEMP TABLE feeder_master AS

        SELECT DISTINCT

            CAST(METER_CODE AS VARCHAR) AS METER_CODE,

            CAST(circle AS VARCHAR) AS circle,

            CAST(division AS VARCHAR) AS division,

            CAST(substation AS VARCHAR) AS substation

        FROM {source}

        WHERE METER_CODE IS NOT NULL
        """
    )

    total, unique = con.execute(
        """
        SELECT COUNT(*), COUNT(DISTINCT METER_CODE)
        FROM feeder_master
        """
    ).fetchone()

    if total == 0 or total != unique:
        raise RuntimeError(
            "Feeder metadata contains conflicting keys."
        )

    print(f"Feeder metadata rows: {total:,}")


# ==========================================================
# BENCHMARK ROW COUNTS
# ==========================================================

def expected_rows():

    counts = {}

    with BENCHMARK_FILE.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            if row["model"] == "B8":
                counts[row["month"]] = int(row["rows"])

    counts["2026-10"] = 3_771_493

    return counts


# ==========================================================
# BUILD MONTHLY FEATURES
# ==========================================================

def generate_features(con, month, expected):

    origin, end = get_month_bounds(month)

    print(f"\n--- GENERATING {month} FEATURES ---")
    print(f"Forecast origin: {origin}")

    # Historical actuals strictly before forecast origin.
    # Interval ending exactly at origin belongs
    # to the preceding 15-minute interval.

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE history AS

        SELECT

            METER_CODE,

            INTERVAL_END_TIME
                - INTERVAL '15 minutes' AS interval_start,

            target,

            CAST(
                date_part(
                    'hour',
                    INTERVAL_END_TIME
                        - INTERVAL '15 minutes'
                ) * 4

                + FLOOR(
                    date_part(
                        'minute',
                        INTERVAL_END_TIME
                            - INTERVAL '15 minutes'
                    ) / 15
                )
                AS INTEGER
            ) AS slot

        FROM load_data

        WHERE INTERVAL_END_TIME <= TIMESTAMP '{origin}'

          AND INTERVAL_END_TIME >
              TIMESTAMP '{origin}' - INTERVAL '28 days'

          AND METER_CODE IS NOT NULL

          AND target IS NOT NULL

          AND isfinite(target)

          AND target >= 0
        """
    )

    # Slot-wise historical features.

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE slot_profiles AS

        SELECT

            METER_CODE,
            slot,

            AVG(target) FILTER (
                WHERE interval_start >=
                TIMESTAMP '{origin}' - INTERVAL '7 days'
            ) AS mean_7d,

            AVG(target) FILTER (
                WHERE interval_start >=
                TIMESTAMP '{origin}' - INTERVAL '14 days'
            ) AS mean_14d,

            AVG(target) AS mean_28d,

            STDDEV_POP(target) AS std_28d,

            COUNT(*) FILTER (
                WHERE interval_start >=
                TIMESTAMP '{origin}' - INTERVAL '7 days'
            ) AS count_7d,

            COUNT(*) FILTER (
                WHERE interval_start >=
                TIMESTAMP '{origin}' - INTERVAL '14 days'
            ) AS count_14d,

            COUNT(*) AS count_28d,

            MAX(interval_start) AS latest_history

        FROM history

        GROUP BY METER_CODE, slot
        """
    )

    invalid = con.execute(
        f"""
        SELECT COUNT(*)

        FROM slot_profiles

        WHERE latest_history >= TIMESTAMP '{origin}'

           OR count_7d > 7

           OR count_14d > 14

           OR count_28d > 28
        """
    ).fetchone()[0]

    if invalid:
        raise RuntimeError(
            "Historical cutoff or coverage check failed."
        )

    # Feeder-level historical features.

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE feeder_profiles AS

        SELECT

            METER_CODE,

            AVG(target) AS feeder_mean_28d,

            STDDEV_POP(target) AS feeder_std_28d,

            MAX(target) AS feeder_max_28d,

            COUNT(*) AS feeder_observations_28d

        FROM history

        GROUP BY METER_CODE
        """
    )

    # Labels are used only for supervised learning.
    # October labels are never used.

    if month == "2026-10":

        label_expression = "NULL::DOUBLE"
        label_filter = ""

    else:

        label_expression = "target"

        label_filter = """
            AND target IS NOT NULL
            AND isfinite(target)
            AND target >= 0
        """

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE forecast_keys AS

        SELECT

            METER_CODE,

            INTERVAL_END_TIME,

            INTERVAL_END_TIME
                - INTERVAL '15 minutes'
                AS interval_start,

            {label_expression} AS actual_target

        FROM load_data

        WHERE INTERVAL_END_TIME > TIMESTAMP '{origin}'

          AND INTERVAL_END_TIME <= TIMESTAMP '{end}'

          {label_filter}
        """
    )

    rows, unique_keys, meters = con.execute(
        """
        SELECT

            COUNT(*),

            COUNT(
                DISTINCT (METER_CODE, INTERVAL_END_TIME)
            ),

            COUNT(DISTINCT METER_CODE)

        FROM forecast_keys
        """
    ).fetchone()

    if rows == 0 or rows != unique_keys:
        raise RuntimeError(
            "Missing or duplicate forecast keys."
        )

    if month in expected and rows != expected[month]:
        raise RuntimeError(
            f"Benchmark row-count mismatch for {month}: "
            f"expected {expected[month]:,}, got {rows:,}"
        )

    if month == "2026-10" and meters != 1387:
        raise RuntimeError(
            "October meter-count mismatch."
        )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE model_features AS

        WITH calendar AS (

            SELECT

                *,

                CAST(
                    date_part('hour', interval_start)
                    AS INTEGER
                ) AS hour,

                CAST(
                    date_part('hour', interval_start) * 4
                    + FLOOR(
                        date_part('minute', interval_start)
                        / 15
                    )
                    AS INTEGER
                ) AS slot,

                CAST(
                    date_part('dow', interval_start)
                    AS INTEGER
                ) AS weekday,

                CAST(
                    date_part('day', interval_start)
                    AS INTEGER
                ) AS day_of_month,

                CAST(
                    date_part('month', interval_start)
                    AS INTEGER
                ) AS month

            FROM forecast_keys
        )

        SELECT

            k.METER_CODE,

            k.INTERVAL_END_TIME,

            k.actual_target,

            m.circle,

            m.division,

            m.substation,

            k.hour,

            k.slot,

            k.weekday,

            k.day_of_month,

            k.month,

            CASE
                WHEN k.weekday IN (0, 6)
                THEN 1 ELSE 0
            END AS is_weekend,

            SIN(2 * PI() * k.slot / 96) AS slot_sin,

            COS(2 * PI() * k.slot / 96) AS slot_cos,

            SIN(2 * PI() * k.month / 12) AS month_sin,

            COS(2 * PI() * k.month / 12) AS month_cos,

            p.mean_7d,

            p.mean_14d,

            p.mean_28d,

            p.std_28d,

            COALESCE(p.count_7d, 0) AS count_7d,

            COALESCE(p.count_14d, 0) AS count_14d,

            COALESCE(p.count_28d, 0) AS count_28d,

            COALESCE(p.count_7d, 0) / 7.0
                AS coverage_7d,

            COALESCE(p.count_14d, 0) / 14.0
                AS coverage_14d,

            COALESCE(p.count_28d, 0) / 28.0
                AS coverage_28d,

            f.feeder_mean_28d,

            f.feeder_std_28d,

            f.feeder_max_28d,

            COALESCE(
                f.feeder_observations_28d, 0
            ) AS feeder_observations_28d,

            CASE
                WHEN p.count_28d IS NULL
                THEN 1 ELSE 0
            END AS missing_history

        FROM calendar k

        LEFT JOIN feeder_master m
            ON k.METER_CODE = m.METER_CODE

        LEFT JOIN slot_profiles p
            ON k.METER_CODE = p.METER_CODE
            AND k.slot = p.slot

        LEFT JOIN feeder_profiles f
            ON k.METER_CODE = f.METER_CODE
        """
    )

    (
        output_rows,
        missing_history,
        missing_metadata,
        labels,
        avg_coverage,
    ) = con.execute(
        """
        SELECT

            COUNT(*),

            SUM(missing_history),

            SUM(
                CASE
                    WHEN circle IS NULL
                      OR division IS NULL
                      OR substation IS NULL
                    THEN 1 ELSE 0
                END
            ),

            COUNT(actual_target),

            AVG(coverage_28d)

        FROM model_features
        """
    ).fetchone()

    if output_rows != rows:
        raise RuntimeError("Feature join changed row count.")

    if missing_metadata:
        raise RuntimeError("Missing feeder metadata.")

    if month == "2026-10" and labels != 0:
        raise RuntimeError("October target leakage.")

    if month != "2026-10" and labels != rows:
        raise RuntimeError("Historical label count mismatch.")

    output_path = OUTPUT_DIR / f"{month}_features.parquet"

    con.execute(
        f"""
        COPY model_features

        TO {quote(output_path.as_posix())}

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )

    print(f"Forecast rows          : {rows:,}")
    print(f"Unique keys            : {unique_keys:,}")
    print(f"Unique feeders         : {meters:,}")
    print(f"Missing history rows   : {missing_history:,}")
    print(f"Missing metadata rows  : {missing_metadata:,}")
    print(f"Available target labels: {labels:,}")
    print(f"Average 28-day coverage: {avg_coverage:.2%}")
    print(f"Output: {output_path.relative_to(ROOT)}")
    print("Feature validation: PASS")

    return {
        "month": month,
        "forecast_rows": rows,
        "unique_keys": unique_keys,
        "meters": meters,
        "missing_history_rows": missing_history,
        "missing_metadata_rows": missing_metadata,
        "target_labels": labels,
        "mean_28d_coverage": avg_coverage,
        "status": "PASS",
    }


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--month",
        choices=MONTHS + ["all"],
        default="2026-05"
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("--- STAGE 2 - NON-TECHNICAL TASK 2.2 ---")
    print(f"Target      : {TARGET}")
    print(f"Memory limit: {MEMORY_LIMIT}")
    print(f"Threads     : {THREADS}")

    con = connect()

    try:

        files = register_load_data(con)

        register_feeder_master(con, files)

        expected = expected_rows()

        months = (
            MONTHS
            if args.month == "all"
            else [args.month]
        )

        results = []

        for month in months:

            result = generate_features(
                con, month, expected
            )

            results.append(result)

        report_name = (
            "feature_generation_audit.csv"
            if args.month == "all"
            else f"{args.month}_feature_audit.csv"
        )

        report_path = REPORT_DIR / report_name

        with report_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0].keys())
            )

            writer.writeheader()
            writer.writerows(results)

        print("\n--- FEATURE GENERATION COMPLETE ---")
        print(f"Months generated: {len(results)}")
        print(f"Audit report: {report_path.relative_to(ROOT)}")

    finally:
        con.close()


if __name__ == "__main__":
    main()
