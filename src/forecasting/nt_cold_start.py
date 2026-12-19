
import argparse
from pathlib import Path

import duckdb
import pandas as pd

import nt_catboost as common

from src.feature_engineering import nt_independent_features as feature_source


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = common.ROOT

OUTPUT_DIR = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_5"
)

PREDICTION_DIR = OUTPUT_DIR / "predictions"

TEMP_DIR = OUTPUT_DIR / "duckdb_temp"

CATBOOST_DIR = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_3"
    / "predictions"
)

XGBOOST_DIR = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_4"
    / "predictions"
)

FOLDS = common.FOLDS


# ==========================================================
# CONNECTION
# ==========================================================

def connect():

    con = duckdb.connect()

    con.execute("SET memory_limit='2GB'")

    con.execute("SET threads=1")

    con.execute("SET preserve_insertion_order=false")

    con.execute(
        "SET temp_directory="
        + common.quote(TEMP_DIR.as_posix())
    )

    return con


# ==========================================================
# HISTORICAL PROFILES
# ==========================================================

def build_historical_profiles(con, origin):

    print("\n--- BUILDING HISTORICAL FALLBACKS ---")

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE historical_slot AS

        WITH historical AS (

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                target,

                INTERVAL_END_TIME
                    - INTERVAL '15 minutes'
                    AS interval_start

            FROM load_data

            WHERE INTERVAL_END_TIME
                    <= TIMESTAMP '{origin}'

              AND METER_CODE IS NOT NULL

              AND target IS NOT NULL

              AND isfinite(target)

              AND target >= 0
        )

        SELECT

            METER_CODE,

            CAST(
                date_part('hour', interval_start) * 4

                + FLOOR(
                    date_part(
                        'minute', interval_start
                    ) / 15
                )

                AS INTEGER

            ) AS slot,

            AVG(target) FILTER (

                WHERE interval_start >=
                    TIMESTAMP '{origin}'
                    - INTERVAL '90 days'

            ) AS mean_90d,

            AVG(target) AS mean_all,

            COUNT(*) AS count_all,

            COUNT(*) FILTER (

                WHERE interval_start >=
                    TIMESTAMP '{origin}'
                    - INTERVAL '28 days'

            ) AS count_recent,

            MAX(interval_start) AS latest_history

        FROM historical

        GROUP BY METER_CODE, slot
        """
    )

    # Classify feeders by their available history.

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE feeder_history AS

        SELECT

            METER_CODE,

            SUM(count_all) AS observations_all,

            SUM(count_recent) AS observations_recent

        FROM historical_slot

        GROUP BY METER_CODE
        """
    )

    # Attach feeder metadata to historical profiles.

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE peer_profiles AS

        SELECT

            h.METER_CODE,

            h.slot,

            h.mean_90d,

            m.circle,

            m.division,

            m.substation

        FROM historical_slot h

        INNER JOIN feeder_master m

        ON h.METER_CODE = m.METER_CODE

        WHERE h.mean_90d IS NOT NULL
        """
    )

    # Each peer feeder contributes one slot-wise mean.
    # This avoids weighting the profiles solely by
    # the number of observations reported by a feeder.

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE substation_profiles AS

        SELECT

            circle,

            division,

            substation,

            slot,

            AVG(mean_90d) AS fallback

        FROM peer_profiles

        GROUP BY circle, division, substation, slot
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE division_profiles AS

        SELECT

            circle,

            division,

            slot,

            AVG(mean_90d) AS fallback

        FROM peer_profiles

        GROUP BY circle, division, slot
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE circle_profiles AS

        SELECT

            circle,

            slot,

            AVG(mean_90d) AS fallback

        FROM peer_profiles

        GROUP BY circle, slot
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE system_profiles AS

        SELECT

            slot,

            AVG(mean_90d) AS fallback

        FROM peer_profiles

        GROUP BY slot
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE global_profile AS

        SELECT

            COALESCE(
                AVG(mean_90d),
                AVG(mean_all)
            ) AS fallback

        FROM historical_slot
        """
    )

    leakage = con.execute(
        f"""
        SELECT COUNT(*)

        FROM historical_slot

        WHERE latest_history
            >= TIMESTAMP '{origin}'
        """
    ).fetchone()[0]

    if leakage:

        raise RuntimeError(
            "Historical data leakage detected."
        )

    print("Historical cutoff validation: PASS")


# ==========================================================
# GENERATE FALLBACK FORECASTS
# ==========================================================

def build_forecasts(con, month):

    features = common.read_expression(
        common.feature_path(month)
    )

    catboost_path = (
        CATBOOST_DIR / f"{month}_catboost.parquet"
    )

    xgboost_path = (
        XGBOOST_DIR / f"{month}_xgboost.parquet"
    )

    catboost = common.read_expression(
        catboost_path
    )

    xgboost = common.read_expression(
        xgboost_path
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE forecasts AS

        WITH candidates AS (

            SELECT

                f.METER_CODE,

                f.INTERVAL_END_TIME,

                f.actual_target,

                f.count_28d,

                f.mean_28d,

                CASE

                    WHEN h.observations_all IS NULL

                    THEN 'true_cold'

                    WHEN h.observations_recent = 0

                    THEN 'dormant'

                    WHEN f.count_28d = 0

                    THEN 'missing_slot'

                    ELSE 'warm'

                END AS history_category,

                CASE

                    WHEN f.mean_28d IS NOT NULL
                    THEN 'feeder_slot_28d'

                    WHEN s.mean_90d IS NOT NULL
                    THEN 'feeder_slot_90d'

                    WHEN s.mean_all IS NOT NULL
                    THEN 'feeder_slot_all_history'

                    WHEN sub.fallback IS NOT NULL
                    THEN 'substation_slot'

                    WHEN d.fallback IS NOT NULL
                    THEN 'division_slot'

                    WHEN c.fallback IS NOT NULL
                    THEN 'circle_slot'

                    WHEN sys.fallback IS NOT NULL
                    THEN 'system_slot'

                    ELSE 'system_overall'

                END AS fallback_level,

                COALESCE(

                    f.mean_28d,

                    s.mean_90d,

                    s.mean_all,

                    sub.fallback,

                    d.fallback,

                    c.fallback,

                    sys.fallback,

                    g.fallback

                ) AS fallback_prediction,

                cb.prediction AS catboost_prediction,

                xb.prediction AS xgboost_prediction

            FROM {features} f

            LEFT JOIN feeder_history h

                ON f.METER_CODE = h.METER_CODE

            LEFT JOIN historical_slot s

                ON f.METER_CODE = s.METER_CODE

                AND f.slot = s.slot

            LEFT JOIN substation_profiles sub

                ON f.circle = sub.circle

                AND f.division = sub.division

                AND f.substation = sub.substation

                AND f.slot = sub.slot

            LEFT JOIN division_profiles d

                ON f.circle = d.circle

                AND f.division = d.division

                AND f.slot = d.slot

            LEFT JOIN circle_profiles c

                ON f.circle = c.circle

                AND f.slot = c.slot

            LEFT JOIN system_profiles sys

                ON f.slot = sys.slot

            CROSS JOIN global_profile g

            LEFT JOIN {catboost} cb

                ON f.METER_CODE = cb.METER_CODE

                AND f.INTERVAL_END_TIME =
                    cb.INTERVAL_END_TIME

            LEFT JOIN {xgboost} xb

                ON f.METER_CODE = xb.METER_CODE

                AND f.INTERVAL_END_TIME =
                    xb.INTERVAL_END_TIME
        )

        SELECT

            *,

            CASE

                WHEN count_28d = 0

                THEN fallback_prediction

                ELSE catboost_prediction

            END AS catboost_hybrid,

            CASE

                WHEN count_28d = 0

                THEN fallback_prediction

                ELSE xgboost_prediction

            END AS xgboost_hybrid

        FROM candidates
        """
    )


# ==========================================================
# VALIDATE GENERATED FORECASTS
# ==========================================================

def validate_forecasts(con, month, expected):

    result = con.execute(
        """
        SELECT

            COUNT(*),

            COUNT(
                DISTINCT (
                    METER_CODE,
                    INTERVAL_END_TIME
                )
            ),

            COUNT(actual_target),

            SUM(

                CASE

                    WHEN fallback_prediction IS NULL

                      OR NOT isfinite(fallback_prediction)

                      OR fallback_prediction < 0

                    THEN 1 ELSE 0

                END
            ),

            SUM(

                CASE

                    WHEN catboost_prediction IS NULL

                      OR xgboost_prediction IS NULL

                      OR NOT isfinite(catboost_prediction)

                      OR NOT isfinite(xgboost_prediction)

                      OR catboost_prediction < 0

                      OR xgboost_prediction < 0

                    THEN 1 ELSE 0

                END
            ),

            SUM(

                CASE

                    WHEN count_28d = 0

                    THEN 1 ELSE 0

                END
            )

        FROM forecasts
        """
    ).fetchone()

    (
        rows,
        unique_keys,
        labels,
        invalid_fallback,
        invalid_models,
        missing_history,
    ) = result

    if rows != expected or rows != unique_keys:

        raise RuntimeError(
            "Forecast key validation failed."
        )

    if invalid_fallback or invalid_models:

        raise RuntimeError(
            "Invalid prediction values detected."
        )

    if month == "2026-10" and labels != 0:

        raise RuntimeError(
            "October target leakage detected."
        )

    if month != "2026-10" and labels != rows:

        raise RuntimeError(
            "Historical label-count mismatch."
        )

    print("\n--- FORECAST VALIDATION ---")

    print(f"Forecast rows       : {rows:,}")

    print(f"Unique keys         : {unique_keys:,}")

    print(f"Missing-history rows: {missing_history:,}")

    print(f"Invalid fallbacks   : {invalid_fallback}")

    print(f"Invalid ML forecasts: {invalid_models}")

    print("Forecast validation : PASS")


# ==========================================================
# CATEGORY AND FALLBACK REPORTS
# ==========================================================

def generate_reports(con, month):

    categories = con.execute(
        """
        SELECT

            history_category,

            COUNT(*) AS rows,

            COUNT(DISTINCT METER_CODE) AS feeders,

            100.0 * COUNT(*) /
                SUM(COUNT(*)) OVER ()
                AS percentage_rows

        FROM forecasts

        GROUP BY history_category

        ORDER BY rows DESC
        """
    ).df()

    categories.to_csv(

        OUTPUT_DIR
        / f"{month}_history_categories.csv",

        index=False
    )

    levels = con.execute(
        """
        SELECT

            fallback_level,

            COUNT(*) AS rows,

            COUNT(DISTINCT METER_CODE) AS feeders,

            100.0 * COUNT(*) /
                SUM(COUNT(*)) OVER ()
                AS percentage_rows

        FROM forecasts

        GROUP BY fallback_level

        ORDER BY rows DESC
        """
    ).df()

    levels.to_csv(

        OUTPUT_DIR
        / f"{month}_fallback_usage.csv",

        index=False
    )

    print("\n--- HISTORY CATEGORIES ---")

    print(
        categories.to_string(index=False)
    )

    print("\n--- FALLBACK LEVEL USAGE ---")

    print(
        levels.to_string(index=False)
    )


# ==========================================================
# MODEL EVALUATION BY HISTORY CATEGORY
# ==========================================================

def evaluate_models(con, month):

    model_columns = {

        "HistoricalFallback":
            "fallback_prediction",

        "CatBoost":
            "catboost_prediction",

        "XGBoost":
            "xgboost_prediction",

        "CatBoostHybrid":
            "catboost_hybrid",

        "XGBoostHybrid":
            "xgboost_hybrid",
    }

    parts = []

    for model, column in model_columns.items():

        parts.append(
            f"""
            SELECT

                '{model}' AS model,

                history_category,

                actual_target,

                {column} AS prediction

            FROM forecasts
            """
        )

    combined = "\nUNION ALL\n".join(parts)

    metrics = con.execute(
        f"""
        WITH model_rows AS (

            {combined}
        ),

        aggregated AS (

            SELECT

                model,

                COALESCE(
                    history_category,
                    'ALL'
                ) AS history_category,

                COUNT(*) AS prediction_rows,

                COUNT(actual_target) AS scored_rows,

                SUM(actual_target) AS actual_sum,

                SUM(prediction) FILTER (

                    WHERE actual_target IS NOT NULL

                ) AS pred_sum,

                SUM(
                    ABS(actual_target - prediction)
                ) AS abs_error,

                SUM(
                    POWER(actual_target - prediction, 2)
                ) AS sq_error

            FROM model_rows

            GROUP BY GROUPING SETS (

                (model, history_category),

                (model)
            )
        )

        SELECT

            '{month}' AS month,

            *,

            100.0 * abs_error
                / NULLIF(actual_sum, 0)
                AS wape_pct,

            abs_error
                / NULLIF(scored_rows, 0)
                AS mae,

            SQRT(
                sq_error
                / NULLIF(scored_rows, 0)
            ) AS rmse,

            100.0 * (pred_sum - actual_sum)
                / NULLIF(actual_sum, 0)
                AS bias_pct

        FROM aggregated

        ORDER BY history_category, wape_pct
        """
    ).df()

    metrics.to_csv(

        OUTPUT_DIR
        / f"{month}_cold_start_metrics.csv",

        index=False
    )

    if month == "2026-10":

        print("\nOctober forecasts: UNSCORED")

    else:

        print("\n--- OVERALL MODEL COMPARISON ---")

        overall = metrics[
            metrics["history_category"] == "ALL"
        ]

        print(

            overall[[
                "model",
                "scored_rows",
                "wape_pct",
                "mae",
                "bias_pct",
            ]].to_string(index=False)

        )

        print("\n--- MISSING-HISTORY PERFORMANCE ---")

        affected = metrics[

            ~metrics["history_category"].isin(
                ["ALL", "warm"]
            )
        ]

        print(

            affected[[
                "model",
                "history_category",
                "scored_rows",
                "wape_pct",
                "mae",
            ]].to_string(index=False)

        )

    output_file = (

        PREDICTION_DIR

        / f"{month}_cold_start.parquet"
    )

    con.execute(
        f"""
        COPY forecasts

        TO {common.quote(output_file.as_posix())}

        (
            FORMAT PARQUET,

            COMPRESSION ZSTD
        )
        """
    )

    print(f"\nSaved predictions: {output_file.name}")

    print("Monthly cold-start evaluation: PASS")


# ==========================================================
# POOLED METRICS
# ==========================================================

def consolidate():

    frames = []

    for month in FOLDS:

        path = (

            OUTPUT_DIR

            / f"{month}_cold_start_metrics.csv"
        )

        frames.append(
            pd.read_csv(path)
        )

    metrics = pd.concat(
        frames,
        ignore_index=True
    )

    metrics.to_csv(

        OUTPUT_DIR
        / "cold_start_monthly_metrics.csv",

        index=False
    )

    scored = metrics[

        metrics["scored_rows"] > 0

    ].copy()

    # Pool errors using additive quantities.
    # October is excluded because actuals are withheld.

    periods = {

        "development":
            FOLDS[:3],

        "all_scored_months":
            FOLDS[:5],
    }

    pooled_frames = []

    for period, months in periods.items():

        subset = scored[

            scored["month"].isin(months)
        ]

        pooled = subset.groupby(

            ["model", "history_category"],

            as_index=False

        )[[
            "scored_rows",
            "actual_sum",
            "pred_sum",
            "abs_error",
            "sq_error",
        ]].sum()

        pooled.insert(
            0,
            "period",
            period
        )

        pooled["wape_pct"] = (

            100 * pooled["abs_error"]

            / pooled["actual_sum"].replace(0, float("nan"))
        )

        pooled["mae"] = (

            pooled["abs_error"]

            / pooled["scored_rows"]
        )

        pooled["rmse"] = (

            pooled["sq_error"]

            / pooled["scored_rows"]

        ) ** 0.5

        pooled["bias_pct"] = (

            100 * (
                pooled["pred_sum"]
                - pooled["actual_sum"]
            )

            / pooled["actual_sum"].replace(0, float("nan"))
        )

        pooled_frames.append(pooled)

    final = pd.concat(

        pooled_frames,

        ignore_index=True
    )

    final.to_csv(

        OUTPUT_DIR
        / "cold_start_pooled_metrics.csv",

        index=False
    )

    print("\n--- POOLED MODEL RESULTS ---")

    print(

        final[

            final["history_category"] == "ALL"

        ][[
            "period",
            "model",
            "wape_pct",
            "mae",
            "bias_pct",
        ]].to_string(index=False)
    )

    print("\nCold-start consolidation complete.")


# ==========================================================
# PROCESS ONE MONTH
# ==========================================================

def run_month(con, month):

    print(f"\n{'=' * 60}")

    print(f"COLD-START FORECAST: {month}")

    print(f"{'=' * 60}")

    origin, _ = feature_source.get_month_bounds(
        month
    )

    expected = common.verify_keys(

        con,

        month
    )

    print(f"Forecast origin: {origin}")

    build_historical_profiles(

        con,

        origin
    )

    build_forecasts(

        con,

        month
    )

    validate_forecasts(

        con,

        month,

        expected
    )

    generate_reports(

        con,

        month
    )

    evaluate_models(

        con,

        month
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--month",

        choices=FOLDS + ["all"],

        default="2026-05"
    )

    parser.add_argument(

        "--consolidate",

        action="store_true"
    )

    args = parser.parse_args()

    for directory in [

        OUTPUT_DIR,

        PREDICTION_DIR,

        TEMP_DIR,
    ]:

        directory.mkdir(

            parents=True,

            exist_ok=True
        )

    if args.consolidate:

        consolidate()

        return

    print(
        "--- STAGE 2 NON-TECHNICAL TASK 2.5 ---"
    )

    print(
        "Hierarchical cold-start forecasting"
    )

    con = connect()

    try:

        files = feature_source.register_load_data(
            con
        )

        feature_source.register_feeder_master(

            con,

            files
        )

        months = (

            FOLDS

            if args.month == "all"

            else [args.month]
        )

        for month in months:

            run_month(

                con,

                month
            )

        if args.month == "all":

            consolidate()

        print(
            "\n--- COLD-START EXPERIMENT COMPLETE ---"
        )

    finally:

        con.close()


if __name__ == "__main__":

    main()
