
import argparse
import csv
import math
import shutil
from pathlib import Path
from datetime import datetime

import duckdb


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/processed/stage2")
LOAD_DIR = Path("data/processed/load_survey")

MODEL_DIR = ROOT / "model_ready"

FEATURE_REPORT = Path(
    "outputs/stage2/technical/task_1_1"
)

ANCHOR_REPORT = Path(
    "outputs/stage2/technical/task_1_2"
)

TEST_FILE = Path(
    "data/raw/extracted/dataset/statement_1/"
    "test/feeder_load_survey/2026-10.parquet"
)

MASTER = ROOT / "geographical_features/feeder_metadata.parquet"

TARGET = "Int-kWh-I"

MONTHS = [
    "2025-11", "2025-12",
    "2026-01", "2026-02", "2026-03",
    "2026-04", "2026-05", "2026-06",
    "2026-07", "2026-08", "2026-09",
    "2026-10"
]

DEVELOPMENT = [
    "2026-05", "2026-06", "2026-07"
]

VALIDATION = [
    "2026-08", "2026-09"
]

SCORED_MONTHS = DEVELOPMENT + VALIDATION

EXPECTED_ROWS = {
    "2025-11": 3435357,
    "2025-12": 3464371,
    "2026-01": 3590374,
    "2026-02": 3181989,
    "2026-03": 3558285,
    "2026-04": 3528283,
    "2026-05": 3678110,
    "2026-06": 3540233,
    "2026-07": 3650381,
    "2026-08": 3679329,
    "2026-09": 2577159,
    "2026-10": 3771493,
}

B8_MONTHLY = {
    "2026-05": 25.5868,
    "2026-06": 21.4245,
    "2026-07": 33.7046,
    "2026-08": 22.4027,
    "2026-09": 20.8432,
}

B8_POOLED = {
    "development": 26.465108502142595,
    "all_scored_months": 24.884812103971484,
}

ANCHORS = [
    "anchor_seed",
    "anchor_support_shrink",
    "anchor_recent_adaptive",
    "anchor_multiscale",
]

MEMORY_LIMIT = "2GB"
THREADS = 1


# ============================================================
# UTILITIES
# ============================================================

def quote(name):
    return '"' + str(name).replace('"', '""') + '"'


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def parquet(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    return f"read_parquet({literal(path.resolve().as_posix())})"


def connect():
    con = duckdb.connect()

    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET preserve_insertion_order=false")

    temp_dir = MODEL_DIR / "_duckdb_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    con.execute(
        f"SET temp_directory={literal(temp_dir.resolve().as_posix())}"
    )

    return con


def write_csv(path, records):
    if not records:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


def read_csv(path):
    with Path(path).open(
        newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def month_bounds(month):
    origin = datetime.strptime(month, "%Y-%m")

    if origin.month == 12:
        end = origin.replace(
            year=origin.year + 1,
            month=1
        )
    else:
        end = origin.replace(month=origin.month + 1)

    return origin, end


def month_file(month):
    return MODEL_DIR / f"{month}_model_features.parquet"


def schema(con, relation):
    records = con.execute(
        f"DESCRIBE SELECT * FROM {relation}"
    ).fetchall()

    return {row[0]: row[1] for row in records}


def is_numeric(dtype):
    dtype = dtype.upper()

    return (
        "INT" in dtype
        or dtype in {
            "FLOAT", "DOUBLE", "REAL", "BOOLEAN"
        }
        or dtype.startswith("DECIMAL")
    )


def assert_columns(con, relation, columns):
    available = schema(con, relation)
    missing = set(columns) - set(available)

    if missing:
        raise RuntimeError(
            f"{relation}: missing columns {sorted(missing)}"
        )


def create_view(con, name, path):
    con.execute(
        f"CREATE VIEW {name} AS SELECT * FROM {parquet(path)}"
    )


def check_cutoff(con, view, origin):
    columns = schema(con, view)

    assert "forecast_origin" in columns, (
        f"Missing forecast_origin in {view}"
    )

    origin_sql = f"TIMESTAMP {literal(origin)}"

    checks = [
        f"CAST(forecast_origin AS TIMESTAMP) "
        f"IS DISTINCT FROM {origin_sql}"
    ]

    for column, dtype in columns.items():

        if (
            "latest" in column.lower()
            and "TIMESTAMP" in dtype.upper()
        ):
            checks.append(
                f"{quote(column)} > {origin_sql}"
            )

    count = con.execute(
        f"""
        SELECT COUNT(*)
        FROM {view}
        WHERE {" OR ".join(checks)}
        """
    ).fetchone()[0]

    assert count == 0, (
        f"{view}: {count} cutoff violations"
    )


# ============================================================
# MODEL FEATURE MANIFEST
# ============================================================

def add_feature(
    expressions,
    manifest,
    alias,
    source_column,
    output_column,
    group,
    categorical=False,
    default_model=True
):

    if any(
        x["feature"] == output_column
        for x in manifest
    ):
        raise RuntimeError(
            f"Duplicate feature: {output_column}"
        )

    dtype = "INTEGER" if categorical else "FLOAT"

    raw = f"{alias}.{quote(source_column)}"

    if categorical:
        expression = f"CAST({raw} AS INTEGER)"
    else:
        expression = (
            f"CASE WHEN isfinite(CAST({raw} AS DOUBLE)) "
            f"THEN CAST({raw} AS FLOAT) ELSE NULL END"
        )

    expressions.append(
        f"{expression} AS {quote(output_column)}"
    )

    manifest.append({
        "feature": output_column,
        "group": group,
        "source": f"{alias}.{source_column}",
        "dtype": dtype,
        "categorical": int(categorical),
        "default_model": int(default_model),
    })


def profile_features(
    con,
    relation,
    alias,
    prefix,
    expressions,
    manifest
):

    available = schema(con, relation)

    for window in [7, 14, 28]:

        for statistic in [
            "mean", "std", "min", "max",
            "count", "coverage"
        ]:

            column = f"{statistic}_{window}d"

            if column in available:

                add_feature(
                    expressions,
                    manifest,
                    alias,
                    column,
                    prefix + column,
                    "historical_demand"
                )


# ============================================================
# SOURCE KEYS AND LABELS
# ============================================================

def build_keys(con, month, origin, end):

    origin_sql = f"TIMESTAMP {literal(origin)}"
    end_sql = f"TIMESTAMP {literal(end)}"

    if month == "2026-10":

        con.execute(f"""
            CREATE TEMP TABLE base_keys AS

            SELECT
                CAST(METER_CODE AS VARCHAR) AS METER_CODE,

                CAST(INTERVAL_END_TIME AS TIMESTAMP)
                    AS INTERVAL_END_TIME,

                CAST(NULL AS DOUBLE) AS actual_target

            FROM {parquet(TEST_FILE)}
        """)

    else:

        files = sorted(LOAD_DIR.rglob("*.parquet"))

        if not files:
            raise FileNotFoundError(LOAD_DIR)

        paths = "[" + ", ".join(
            literal(p.resolve().as_posix())
            for p in files
        ) + "]"

        con.execute(f"""
            CREATE TEMP TABLE base_keys AS

            SELECT
                CAST(METER_CODE AS VARCHAR) AS METER_CODE,

                CAST(INTERVAL_END_TIME AS TIMESTAMP)
                    AS INTERVAL_END_TIME,

                CAST({quote(TARGET)} AS DOUBLE)
                    AS actual_target

            FROM read_parquet(
                {paths},
                union_by_name=true
            )

            WHERE
                CAST(INTERVAL_END_TIME AS TIMESTAMP)
                    > {origin_sql}

                AND CAST(INTERVAL_END_TIME AS TIMESTAMP)
                    <= {end_sql}

                AND {quote(TARGET)} IS NOT NULL

                AND isfinite(
                    CAST({quote(TARGET)} AS DOUBLE)
                )

                AND {quote(TARGET)} >= 0
        """)

    rows, unique_keys, bad_keys = con.execute(f"""
        SELECT
            COUNT(*),

            COUNT(DISTINCT (
                METER_CODE,
                INTERVAL_END_TIME
            )),

            COUNT(*) FILTER (
                WHERE METER_CODE IS NULL
                   OR INTERVAL_END_TIME IS NULL
                   OR INTERVAL_END_TIME <= {origin_sql}
                   OR INTERVAL_END_TIME > {end_sql}
            )

        FROM base_keys
    """).fetchone()

    assert rows == EXPECTED_ROWS[month], (
        month, rows, EXPECTED_ROWS[month]
    )

    assert rows == unique_keys
    assert bad_keys == 0

    print(f"Source forecast keys: {rows:,}")
    print("Source key validation: PASS")


# ============================================================
# TASK 1.1(G): FINAL DATASET ASSEMBLY
# ============================================================

def assemble_month(month):

    print("\n" + "=" * 65)
    print(f"MODEL-READY FEATURE ASSEMBLY: {month}")
    print("=" * 65)

    origin, end = month_bounds(month)

    print(f"Forecast origin: {origin}")

    con = connect()

    try:

        build_keys(con, month, origin, end)

        sources = {

            "historical": ROOT /
                "historical_profiles" /
                f"{month}_historical_profiles.parquet",

            "weekday_profile": ROOT /
                "historical_profiles" /
                f"{month}_weekday_slot_profiles.parquet",

            "feeder_profile": ROOT /
                "historical_profiles" /
                f"{month}_feeder_profiles.parquet",

            "calendar": ROOT /
                "calendar_features" /
                f"{month}_calendar_features.parquet",

            "geography": ROOT /
                "geographical_features" /
                f"{month}_geographical_slot_profiles.parquet",

            "electrical": ROOT /
                "electrical_features" /
                f"{month}_electrical_profiles.parquet",

            "external": ROOT /
                "external_features" /
                f"{month}_external_features.parquet",

            "history_support": ROOT /
                "history_support" /
                f"{month}_history_support.parquet",
        }

        for name, path in sources.items():
            create_view(con, name, path)
            check_cutoff(con, name, origin)

        create_view(con, "metadata", MASTER)

        print("All feature-source cutoff checks: PASS")

        assert_columns(
            con, "history_support",
            [
                "METER_CODE", "slot",
                "history_category",
                "history_category_id",
                "seed_fallback_level",
                "seed_fallback_prediction",
                "support_count_7d",
                "support_count_28d",
                "support_mean_90d",
                "seed_recent_mean",
            ]
        )

        assert_columns(
            con, "calendar",
            ["INTERVAL_END_TIME", "slot", "weekday"]
        )

        assert_columns(
            con, "metadata",
            [
                "METER_CODE", "meter_id",
                "circle_id", "division_id",
                "substation_id", "system_id"
            ]
        )

        expressions = [
            "k.METER_CODE",
            "k.INTERVAL_END_TIME",
            "k.actual_target",
            "c.forecast_origin",
            "s.history_category",
            "s.seed_fallback_level",
        ]

        manifest = []

        # ----------------------------------------------------
        # 1. Historical demand profiles
        # ----------------------------------------------------

        profile_features(
            con, "historical", "h",
            "demand_slot_",
            expressions, manifest
        )

        profile_features(
            con, "weekday_profile", "w",
            "demand_weekday_",
            expressions, manifest
        )

        profile_features(
            con, "feeder_profile", "f",
            "demand_feeder_",
            expressions, manifest
        )

        # ----------------------------------------------------
        # 2. Calendar features
        # ----------------------------------------------------

        for column, dtype in schema(
            con, "calendar"
        ).items():

            if not is_numeric(dtype):
                continue

            add_feature(
                expressions, manifest,
                "c", column, column,
                "calendar"
            )

        # ----------------------------------------------------
        # 3. Static geographical metadata
        # ----------------------------------------------------

        for column, dtype in schema(
            con, "metadata"
        ).items():

            if column not in {
                "meter_id",
                "circle_id",
                "division_id",
                "substation_id",
                "substation_registered_meters",
                "division_registered_meters",
                "circle_registered_meters",
                "system_registered_meters",
            }:
                continue

            add_feature(
                expressions, manifest,
                "m", column, column,
                "geographical_metadata",
                categorical=column.endswith("_id")
            )

        # ----------------------------------------------------
        # 4. Geographical historical profiles
        # ----------------------------------------------------

        levels = [
            ("substation", "g0"),
            ("division", "g1"),
            ("circle", "g2"),
            ("system", "g3"),
        ]

        geo_columns = [
            "geo_weighted_mean_7d",
            "geo_weighted_mean_14d",
            "geo_weighted_mean_28d",
            "geo_equal_mean_28d",
            "geo_supporting_feeders_28d",
            "geo_registered_coverage_28d",
            "geo_feeder_support_pct_28d",
        ]

        geo_schema = schema(con, "geography")

        for level, alias in levels:

            for column in geo_columns:

                if column not in geo_schema:
                    continue

                add_feature(
                    expressions, manifest,
                    alias, column,
                    f"{level}_{column}",
                    "geographical_history"
                )

        # ----------------------------------------------------
        # 5. Historical electrical features
        # ----------------------------------------------------

        for column, dtype in schema(
            con, "electrical"
        ).items():

            if (
                column.startswith("elec_")
                and is_numeric(dtype)
            ):

                add_feature(
                    expressions, manifest,
                    "e", column, column,
                    "electrical_history"
                )

        # ----------------------------------------------------
        # 6. Weather and festival features
        # ----------------------------------------------------

        for column, dtype in schema(
            con, "external"
        ).items():

            if not is_numeric(dtype):
                continue

            if column.startswith(
                ("climate_", "weather_")
            ):
                group = "weather_climatology"
                enabled = True

            elif column.startswith("fest_"):
                group = "festival_asof"
                enabled = False

            elif column == "festival_calendar_available":
                group = "festival_asof"
                enabled = False

            elif column.startswith("fixed_"):
                group = "fixed_calendar"
                enabled = True

            else:
                continue

            add_feature(
                expressions, manifest,
                "x", column, column,
                group,
                default_model=enabled
            )

        # ----------------------------------------------------
        # 7. History support and fallback features
        # ----------------------------------------------------

        for column, dtype in schema(
            con, "history_support"
        ).items():

            if not is_numeric(dtype):
                continue

            allowed = (
                column.startswith((
                    "support_",
                    "seed_",
                    "feeder_",
                    "slot_hours_",
                    "missing_recent_"
                ))
                or column in {
                    "history_category_id",
                    "true_cold_feeder"
                }
            )

            if not allowed:
                continue

            add_feature(
                expressions, manifest,
                "s", column, column,
                "history_support",
                categorical=(
                    column == "history_category_id"
                )
            )

        # ----------------------------------------------------
        # SUPPORT-AWARE ANCHOR CANDIDATES
        # Formulas fixed before development evaluation.
        # ----------------------------------------------------

        anchor_expressions = {

            "anchor_seed": """
                CAST(
                    s.seed_fallback_prediction AS DOUBLE
                )
            """,

            "anchor_support_shrink": """
                CASE

                    WHEN s.support_count_28d > 0
                     AND s.seed_recent_mean IS NOT NULL
                     AND s.support_mean_90d IS NOT NULL

                    THEN (
                        s.support_count_28d
                            * s.seed_recent_mean
                        + 7.0 * s.support_mean_90d
                    ) / (s.support_count_28d + 7.0)

                    ELSE s.seed_fallback_prediction

                END
            """,

            "anchor_recent_adaptive": """
                CASE

                    WHEN s.support_count_7d >= 4
                     AND h.mean_7d IS NOT NULL
                     AND s.seed_recent_mean IS NOT NULL

                    THEN
                        (
                            s.support_count_7d / 7.0
                        ) * h.mean_7d

                        + (
                            1.0 - s.support_count_7d / 7.0
                        ) * s.seed_recent_mean

                    ELSE s.seed_fallback_prediction

                END
            """,

            "anchor_multiscale": """
                CASE

                    WHEN s.support_count_7d >= 4
                     AND h.mean_7d IS NOT NULL
                     AND h.mean_14d IS NOT NULL
                     AND h.mean_28d IS NOT NULL

                    THEN
                        0.40 * h.mean_7d
                        + 0.35 * h.mean_14d
                        + 0.25 * h.mean_28d

                    ELSE s.seed_fallback_prediction

                END
            """,
        }

        for name, expression in anchor_expressions.items():

            expressions.append(
                f"CAST(({expression}) AS DOUBLE) "
                f"AS {quote(name)}"
            )

            manifest.append({
                "feature": name,
                "group": "anchor_candidate",
                "source": "cutoff_safe_history_formula",
                "dtype": "DOUBLE",
                "categorical": 0,
                "default_model": 0,
            })

        # ----------------------------------------------------
        # BUILD THE FULL MONTH
        # ----------------------------------------------------

        joins = """

            FROM base_keys k

            LEFT JOIN metadata m
                ON k.METER_CODE = m.METER_CODE

            LEFT JOIN calendar c
                ON k.INTERVAL_END_TIME
                    = c.INTERVAL_END_TIME

            LEFT JOIN historical h
                ON k.METER_CODE = h.METER_CODE
                AND c.slot = h.slot

            LEFT JOIN weekday_profile w
                ON k.METER_CODE = w.METER_CODE
                AND c.slot = w.slot
                AND c.weekday = w.weekday

            LEFT JOIN feeder_profile f
                ON k.METER_CODE = f.METER_CODE

            LEFT JOIN electrical e
                ON k.METER_CODE = e.METER_CODE
                AND c.slot = e.slot

            LEFT JOIN history_support s
                ON k.METER_CODE = s.METER_CODE
                AND c.slot = s.slot

            LEFT JOIN external x
                ON m.circle_id = x.circle_id
                AND k.INTERVAL_END_TIME
                    = x.INTERVAL_END_TIME
        """

        for level, alias in levels:

            joins += f"""

                LEFT JOIN geography {alias}

                    ON {alias}.hierarchy_level
                        = '{level}'

                    AND {alias}.hierarchy_id
                        = m.{level}_id

                    AND {alias}.slot = c.slot
            """

        # Verify that the external lookup covers every key.
        # Historical demand/electrical features may be missing.

        missing_external = con.execute("""
            SELECT COUNT(*)

            FROM base_keys k

            LEFT JOIN metadata m
                ON k.METER_CODE = m.METER_CODE

            LEFT JOIN external x
                ON m.circle_id = x.circle_id

                AND k.INTERVAL_END_TIME
                    = x.INTERVAL_END_TIME

            WHERE x.INTERVAL_END_TIME IS NULL
        """).fetchone()[0]

        assert missing_external == 0, (
            f"Missing external keys: {missing_external}"
        )

        query = (
            "SELECT\n"
            + ",\n".join(expressions)
            + "\n"
            + joins
        )

        output = month_file(month)

        temporary = output.with_suffix(
            ".tmp.parquet"
        )

        temporary.unlink(missing_ok=True)

        print(f"Candidate features: {len(manifest)}")

        print(
            "Default modelling features:",
            sum(x["default_model"] for x in manifest)
        )

        print("Writing full-month dataset...")

        con.execute(f"""

            COPY ({query})

            TO {literal(temporary.resolve().as_posix())}

            (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                ROW_GROUP_SIZE 65536
            )
        """)

        # ----------------------------------------------------
        # FULL DATASET VALIDATION
        # ----------------------------------------------------

        relation = parquet(temporary)

        invalid_anchor = " OR ".join(

            f"{quote(a)} IS NULL "
            f"OR NOT isfinite({quote(a)}) "
            f"OR {quote(a)} < 0"

            for a in ANCHORS
        )

        audit = con.execute(f"""

            SELECT

                COUNT(*),

                COUNT(DISTINCT (
                    METER_CODE,
                    INTERVAL_END_TIME
                )),

                COUNT(DISTINCT METER_CODE),

                COUNT(actual_target),

                COUNT(*) FILTER (
                    WHERE meter_id IS NULL
                ),

                COUNT(*) FILTER (
                    WHERE slot IS NULL
                ),

                COUNT(*) FILTER (
                    WHERE history_category IS NULL
                ),

                COUNT(*) FILTER (
                    WHERE {invalid_anchor}
                ),

                COUNT(*) FILTER (
                    WHERE forecast_origin
                        IS DISTINCT FROM
                            TIMESTAMP {literal(origin)}
                ),

                COALESCE(SUM(actual_target), 0)

            FROM {relation}

        """).fetchone()

        (
            rows,
            unique_keys,
            meters,
            labels,
            missing_metadata,
            missing_calendar,
            missing_support,
            invalid_predictions,
            invalid_origins,
            target_sum
        ) = audit

        assert rows == EXPECTED_ROWS[month]
        assert unique_keys == rows

        assert missing_metadata == 0
        assert missing_calendar == 0
        assert missing_support == 0
        assert invalid_predictions == 0
        assert invalid_origins == 0

        if month == "2026-10":
            assert labels == 0
            assert meters == 1387
        else:
            assert labels == rows

        # The source keys are unique and the assembly uses
        # only LEFT JOINs without row filters.
        # Equal row counts and uniqueness establish that
        # the original keys were preserved.

        manifest_path = (
            FEATURE_REPORT / "model_feature_manifest.csv"
        )

        if manifest_path.exists():

            previous = read_csv(manifest_path)

            previous_columns = [
                row["feature"] for row in previous
            ]

            current_columns = [
                row["feature"] for row in manifest
            ]

            assert previous_columns == current_columns, (
                "Feature schema differs between months"
            )

        else:

            write_csv(manifest_path, manifest)

        temporary.replace(output)

        report = {
            "month": month,
            "forecast_rows": rows,
            "unique_keys": unique_keys,
            "meters": meters,
            "target_labels": labels,
            "target_sum": target_sum,
            "candidate_features": len(manifest),
            "default_features": sum(
                x["default_model"]
                for x in manifest
            ),
            "missing_metadata": missing_metadata,
            "missing_calendar": missing_calendar,
            "missing_support": missing_support,
            "invalid_anchors": invalid_predictions,
            "cutoff_violations": invalid_origins,
            "file_size_mb": (
                output.stat().st_size / (1024 ** 2)
            ),
            "status": "PASS",
        }

        write_csv(
            FEATURE_REPORT /
            f"{month}_model_feature_audit.csv",
            [report]
        )

        print("\n--- MODEL-READY VALIDATION ---")

        for key, value in report.items():
            print(f"{key:25}: {value}")

        print(f"Saved: {output.name}")
        print("Model-ready feature assembly: PASS")

    finally:
        con.close()


# ============================================================
# CONSOLIDATE TASK 1.1
# ============================================================

def consolidate_features():

    records = []

    for month in MONTHS:

        path = (
            FEATURE_REPORT /
            f"{month}_model_feature_audit.csv"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        if not month_file(month).exists():
            raise FileNotFoundError(month_file(month))

        row = read_csv(path)[0]

        assert row["status"] == "PASS"

        records.append(row)

    total_rows = sum(
        int(r["forecast_rows"])
        for r in records
    )

    assert total_rows == sum(EXPECTED_ROWS.values())

    write_csv(
        FEATURE_REPORT /
        "model_feature_consolidated_audit.csv",
        records
    )

    print("\n--- CONSOLIDATED FEATURE DATASETS ---")

    print(f"Months generated: {len(records)}")
    print(f"Total forecast rows: {total_rows:,}")

    print(
        "Default model features:",
        records[0]["default_features"]
    )

    print(
        "Total file size (MB):",
        round(sum(
            float(r["file_size_mb"])
            for r in records
        ), 2)
    )

    print("All 12 model-ready datasets: PASS")


# ============================================================
# TASK 1.2: ANCHOR EVALUATION
# ============================================================

def score_anchors():

    con = connect()
    results = []

    try:

        for month in SCORED_MONTHS:

            print("\n" + "=" * 65)
            print(f"ANCHOR EVALUATION: {month}")
            print("=" * 65)

            relation = parquet(month_file(month))

            for model in ANCHORS:

                row = con.execute(f"""

                    SELECT

                        COUNT(actual_target),

                        SUM(actual_target),

                        SUM({quote(model)}),

                        SUM(
                            ABS(
                                {quote(model)}
                                - actual_target
                            )
                        ),

                        SUM(
                            POWER(
                                {quote(model)}
                                - actual_target,
                                2
                            )
                        )

                    FROM {relation}

                    WHERE actual_target IS NOT NULL

                """).fetchone()

                n, actual, pred, ae, se = row

                assert n == EXPECTED_ROWS[month]
                assert actual > 0

                wape = 100 * ae / actual
                mae = ae / n
                rmse = math.sqrt(se / n)

                bias = (
                    100 * (pred - actual) / actual
                )

                result = {
                    "month": month,
                    "model": model,
                    "scored_rows": n,
                    "actual_sum": actual,
                    "pred_sum": pred,
                    "abs_error": ae,
                    "sq_error": se,
                    "wape_pct": wape,
                    "mae": mae,
                    "rmse": rmse,
                    "bias_pct": bias,
                    "B8_wape_pct": B8_MONTHLY[month],
                    "improvement_pp": (
                        B8_MONTHLY[month] - wape
                    ),
                }

                results.append(result)

                print(
                    f"{model:25} "
                    f"WAPE={wape:9.4f}% "
                    f"Bias={bias:9.4f}%"
                )

            write_csv(
                ANCHOR_REPORT /
                f"{month}_anchor_metrics.csv",

                [
                    r for r in results
                    if r["month"] == month
                ]
            )

    finally:
        con.close()

    write_csv(
        ANCHOR_REPORT / "anchor_monthly_metrics.csv",
        results
    )

    return results


# ============================================================
# POOLED METRICS
# ============================================================

def pool(records):

    n = sum(r["scored_rows"] for r in records)

    actual = sum(r["actual_sum"] for r in records)

    pred = sum(r["pred_sum"] for r in records)

    ae = sum(r["abs_error"] for r in records)

    se = sum(r["sq_error"] for r in records)

    assert n > 0 and actual > 0

    return {
        "scored_rows": n,
        "actual_sum": actual,
        "pred_sum": pred,
        "abs_error": ae,
        "sq_error": se,
        "wape_pct": 100 * ae / actual,
        "mae": ae / n,
        "rmse": math.sqrt(se / n),
        "bias_pct": 100 * (pred - actual) / actual,
    }


def compare_pooled(results):

    all_records = []

    groups = {
        "development": DEVELOPMENT,
        "validation": VALIDATION,
        "all_scored_months": SCORED_MONTHS,
    }

    for group, months in groups.items():

        for model in ANCHORS:

            selected = [
                r for r in results

                if r["month"] in months
                and r["model"] == model
            ]

            metrics = pool(selected)

            reference = B8_POOLED.get(group)

            result = {
                "group": group,
                "model": model,
                **metrics,
                "B8_wape_pct": reference,
                "improvement_pp": (
                    reference - metrics["wape_pct"]
                    if reference is not None
                    else None
                ),
            }

            all_records.append(result)

    write_csv(
        ANCHOR_REPORT / "anchor_pooled_metrics.csv",
        all_records
    )

    print("\n--- POOLED ANCHOR RESULTS ---")

    for row in all_records:

        print(
            f"{row['group']:20} "
            f"{row['model']:25} "
            f"WAPE={row['wape_pct']:.4f}%"
        )

    return all_records


# ============================================================
# CHRONOLOGICAL ANCHOR SELECTION
# ============================================================

def best_anchor(results, eligible_months):

    if not eligible_months:
        return "anchor_seed"

    scores = {}

    for model in ANCHORS:

        records = [
            r for r in results

            if r["month"] in eligible_months
            and r["model"] == model
        ]

        scores[model] = pool(records)["wape_pct"]

    return min(
        ANCHORS,
        key=lambda model: scores[model]
    )


def choose_anchor(results, pooled):

    development = [
        r for r in pooled
        if r["group"] == "development"
    ]

    winner = min(
        development,
        key=lambda r: r["wape_pct"]
    )

    selected = winner["model"]

    policy = []
    chronological_results = []

    for month in MONTHS:

        # Only completed development months may influence
        # a forecast at the current origin.

        eligible = [
            m for m in DEVELOPMENT
            if m < month
        ]

        chosen = best_anchor(results, eligible)

        policy.append({
            "forecast_month": month,
            "selected_anchor": chosen,
            "selection_months": (
                ";".join(eligible)
                if eligible
                else "predefined_seed"
            ),
            "status": (
                "unscored"
                if month == "2026-10"
                else "historical"
            ),
        })

        if month in SCORED_MONTHS:

            matching = next(

                r for r in results

                if r["month"] == month
                and r["model"] == chosen
            )

            chronological_results.append(matching)

    write_csv(
        ANCHOR_REPORT / "anchor_selection_policy.csv",
        policy
    )

    write_csv(
        ANCHOR_REPORT /
        "chronological_anchor_metrics.csv",
        chronological_results
    )

    chronological_pooled = []

    for group, months in {
        "development": DEVELOPMENT,
        "validation": VALIDATION,
        "all_scored_months": SCORED_MONTHS
    }.items():

        metrics = pool([

            r for r in chronological_results
            if r["month"] in months

        ])

        chronological_pooled.append({
            "group": group,
            "model": "chronologically_selected_anchor",
            **metrics,
        })

    write_csv(
        ANCHOR_REPORT /
        "chronological_anchor_pooled_metrics.csv",
        chronological_pooled
    )

    print("\n--- SELECTED DEVELOPMENT ANCHOR ---")

    print(f"Selected anchor : {selected}")

    print(
        f"Development WAPE: {winner['wape_pct']:.4f}%"
    )

    print(
        f"B8 WAPE         : "
        f"{B8_POOLED['development']:.4f}%"
    )

    print(
        f"Improvement     : "
        f"{winner['improvement_pp']:.4f} pp"
    )

    return selected, policy


# ============================================================
# SAVE SELECTED FORECASTS
# ============================================================

def export_anchor_forecasts(policy):

    con = connect()

    output_dir = ROOT / "anchor_forecasts"
    output_dir.mkdir(parents=True, exist_ok=True)

    audits = []

    try:

        for row in policy:

            month = row["forecast_month"]
            model = row["selected_anchor"]

            relation = parquet(month_file(month))

            output = (
                output_dir /
                f"{month}_selected_anchor.parquet"
            )

            temporary = output.with_suffix(
                ".tmp.parquet"
            )

            temporary.unlink(missing_ok=True)

            con.execute(f"""

                COPY (

                    SELECT

                        METER_CODE,
                        INTERVAL_END_TIME,
                        forecast_origin,
                        actual_target,
                        history_category,
                        seed_fallback_level,

                        {literal(model)}
                            AS selected_anchor,

                        CAST({quote(model)} AS DOUBLE)
                            AS anchor_prediction

                    FROM {relation}

                )

                TO {literal(
                    temporary.resolve().as_posix()
                )}

                (
                    FORMAT PARQUET,
                    COMPRESSION ZSTD,
                    ROW_GROUP_SIZE 65536
                )
            """)

            n, unique_keys, labels, invalid = (
                con.execute(f"""

                    SELECT

                        COUNT(*),

                        COUNT(DISTINCT (
                            METER_CODE,
                            INTERVAL_END_TIME
                        )),

                        COUNT(actual_target),

                        COUNT(*) FILTER (

                            WHERE anchor_prediction IS NULL

                            OR NOT isfinite(
                                anchor_prediction
                            )

                            OR anchor_prediction < 0
                        )

                    FROM {parquet(temporary)}

                """).fetchone()
            )

            assert n == EXPECTED_ROWS[month]
            assert unique_keys == n
            assert invalid == 0

            if month == "2026-10":
                assert labels == 0

            temporary.replace(output)

            audits.append({
                "month": month,
                "anchor": model,
                "forecast_rows": n,
                "unique_keys": unique_keys,
                "target_labels": labels,
                "invalid_predictions": invalid,
                "status": "PASS",
            })

            print(
                f"{month}: {model}, "
                f"{n:,} predictions saved"
            )

    finally:
        con.close()

    write_csv(
        ANCHOR_REPORT /
        "anchor_forecast_validation.csv",
        audits
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

def run_anchor_experiment():

    print("\n--- TECHNICAL TASK 1.2 ---")
    print("Support-aware forecasting anchors")

    results = score_anchors()

    pooled = compare_pooled(results)

    development_rows = pool([

        r for r in results

        if r["model"] == ANCHORS[0]
        and r["month"] in DEVELOPMENT

    ])

    all_rows = pool([

        r for r in results
        if r["model"] == ANCHORS[0]

    ])

    assert development_rows["scored_rows"] == 10868724
    assert all_rows["scored_rows"] == 17125212

    assert math.isclose(
        all_rows["actual_sum"],
        20906788.8,
        rel_tol=1e-8,
        abs_tol=0.01
    ), "Target denominator differs from frozen benchmark"

    selected, policy = choose_anchor(results, pooled)

    export_anchor_forecasts(policy)

    selected_all = next(

        r for r in pooled

        if r["model"] == selected

        and r["group"] == "all_scored_months"
    )

    anchor_status = (
        "beats_B8"
        if selected_all["improvement_pp"] > 0
        else "does_not_beat_B8"
    )

    summary = f"""# Stage 2 Technical Task 1.2

## Support-aware forecasting anchor

Selected development candidate: {selected}

Selection period: May-July 2026.

August-September were not used to select the candidate.

All-scored-month retrospective WAPE:
{selected_all["wape_pct"]:.6f}%

Frozen B8 benchmark:
{B8_POOLED["all_scored_months"]:.6f}%

Benchmark difference:
{selected_all["improvement_pp"]:.6f} percentage points.

Benchmark status: {anchor_status}

The retrospective selected-candidate development
results are not independent validation results.

Chronological selections and scores are provided
separately in the policy and metrics files.

October forecasts remain unscored.

The anchor is a candidate for subsequent residual
learning, not an automatic replacement for B8.
"""

    (
        ANCHOR_REPORT / "anchor_experiment_report.md"
    ).write_text(summary, encoding="utf-8")

    print("\n--- FINAL ANCHOR VALIDATION ---")

    print("Common evaluation observations: 17,125,212")
    print("Benchmark denominator reconciliation: PASS")
    print("Chronological anchor selection: PASS")
    print("Saved forecasting months: 12")
    print("October forecasts: 3,771,493")
    print("October remains UNSCORED")
    print("Anchor experiment validation: PASS")

    print("\n--- TECHNICAL TASK 1.2 COMPLETE ---")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--month",
        choices=MONTHS + ["all"],
        default="all"
    )

    parser.add_argument(
        "--anchor-only",
        action="store_true"
    )

    parser.add_argument(
        "--assemble-only",
        action="store_true"
    )

    args = parser.parse_args()

    for path in [
        MODEL_DIR,
        FEATURE_REPORT,
        ANCHOR_REPORT,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    print("--- STAGE 2 TECHNICAL BATCH 1 ---")

    print("Task 1.1(G): Model-ready feature assembly")
    print("Task 1.2: Support-aware forecasting anchor")

    print(f"Memory limit: {MEMORY_LIMIT}")
    print(f"Threads: {THREADS}")

    free_gb = (
        shutil.disk_usage(MODEL_DIR).free / 1024 ** 3
    )

    print(f"Available disk space: {free_gb:.2f} GB")

    if not args.anchor_only:

        months = (
            MONTHS
            if args.month == "all"
            else [args.month]
        )

        for month in months:
            assemble_month(month)

        if args.month == "all":
            consolidate_features()

    if args.assemble_only:
        return

    if args.anchor_only or args.month == "all":

        run_anchor_experiment()

        print("\n" + "=" * 65)
        print("TECHNICAL BATCH 1 COMPLETE")
        print("Task 1.1: COMPLETE")
        print("Task 1.2: COMPLETE")
        print("=" * 65)


if __name__ == "__main__":
    main()
