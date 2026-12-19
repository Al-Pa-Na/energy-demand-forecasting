
import argparse
import json
import math

import catboost
import numpy as np
import pandas as pd
import xgboost as xgb

import nt_catboost as common
import nt_xgboost as xgb_tools
import nt_cold_start as cold

from src.feature_engineering import nt_independent_features as source


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = common.ROOT

OUTPUT_DIR = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_6"
)

TEMP_DIR = OUTPUT_DIR / "duckdb_temp"

CATBOOST_MODELS = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_3" / "models"
)

XGBOOST_MODELS = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_4" / "models"
)

FOLDS = common.FOLDS

SEED = 42

SCENARIOS = {
    "control": "TRUE",

    "random_25": (
        f"hash(METER_CODE, INTERVAL_END_TIME, {SEED})"
        " % 100 >= 25"
    ),

    "slot_block_25": (
        f"hash(METER_CODE, slot, {SEED})"
        " % 100 >= 25"
    ),
}


# ==========================================================
# CONNECTION
# ==========================================================

def connect():

    import duckdb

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
# PREPARE HISTORICAL DATA
# ==========================================================

def prepare_history(con, origin):

    # Recent observations eligible for simulated dropout.

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE recent_original AS

        SELECT

            METER_CODE,

            INTERVAL_END_TIME,

            INTERVAL_END_TIME
                - INTERVAL '15 minutes'
                AS interval_start,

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

    # Older history is kept intact.
    # It is excluded from the dropout window.

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE older_slots AS

        WITH older AS (

            SELECT

                METER_CODE,

                target,

                INTERVAL_END_TIME
                    - INTERVAL '15 minutes'
                    AS interval_start

            FROM load_data

            WHERE INTERVAL_END_TIME <=
                TIMESTAMP '{origin}' - INTERVAL '28 days'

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
                    date_part('minute', interval_start) / 15
                )

                AS INTEGER

            ) AS slot,

            AVG(target) FILTER (

                WHERE interval_start >=
                    TIMESTAMP '{origin}' - INTERVAL '90 days'

            ) AS older_90d,

            AVG(target) AS older_all,

            COUNT(*) AS older_count

        FROM older

        GROUP BY METER_CODE, slot
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE older_feeders AS

        SELECT DISTINCT METER_CODE

        FROM older_slots
        """
    )

    # Geographic profiles are derived only from
    # older history, never from artificially removed data.

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE older_peers AS

        SELECT

            o.METER_CODE,

            o.slot,

            o.older_90d,

            m.circle,

            m.division,

            m.substation

        FROM older_slots o

        INNER JOIN feeder_master m

        ON o.METER_CODE = m.METER_CODE

        WHERE o.older_90d IS NOT NULL
        """
    )

    groups = {

        "substation": "circle, division, substation, slot",

        "division": "circle, division, slot",

        "circle": "circle, slot",

        "system": "slot",
    }

    for level, columns in groups.items():

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE peer_{level} AS

            SELECT

                {columns},

                AVG(older_90d) AS peer_mean

            FROM older_peers

            GROUP BY {columns}
            """
        )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE older_global AS

        SELECT

            COALESCE(
                AVG(older_90d),
                AVG(older_all)
            ) AS peer_mean

        FROM older_slots
        """
    )

    count = con.execute(
        "SELECT COUNT(*) FROM recent_original"
    ).fetchone()[0]

    if count == 0:

        raise RuntimeError(
            "No eligible recent history."
        )

    print(
        f"Original 28-day history: {count:,} readings"
    )

    return count


# ==========================================================
# SIMULATE MISSING DATA
# ==========================================================

def create_scenario(
    con,
    month,
    origin,
    scenario,
    original_count
):

    condition = SCENARIOS[scenario]

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE retained_history AS

        SELECT *

        FROM recent_original

        WHERE {condition}
        """
    )

    retained = con.execute(
        "SELECT COUNT(*) FROM retained_history"
    ).fetchone()[0]

    if retained > original_count:

        raise RuntimeError(
            "Invalid retained-history count."
        )

    # Recalculate every recent historical feature
    # used by our trained models.

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE stressed_slots AS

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

            COUNT(*) AS count_28d

        FROM retained_history

        GROUP BY METER_CODE, slot
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE stressed_feeders AS

        SELECT

            METER_CODE,

            AVG(target) AS feeder_mean_28d,

            STDDEV_POP(target) AS feeder_std_28d,

            MAX(target) AS feeder_max_28d,

            COUNT(*) AS feeder_observations_28d

        FROM retained_history

        GROUP BY METER_CODE
        """
    )

    features = common.read_expression(
        common.feature_path(month)
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE stressed_features AS

        SELECT

            f.* REPLACE (

                s.mean_7d AS mean_7d,

                s.mean_14d AS mean_14d,

                s.mean_28d AS mean_28d,

                s.std_28d AS std_28d,

                COALESCE(s.count_7d, 0) AS count_7d,

                COALESCE(s.count_14d, 0) AS count_14d,

                COALESCE(s.count_28d, 0) AS count_28d,

                COALESCE(s.count_7d, 0) / 7.0
                    AS coverage_7d,

                COALESCE(s.count_14d, 0) / 14.0
                    AS coverage_14d,

                COALESCE(s.count_28d, 0) / 28.0
                    AS coverage_28d,

                r.feeder_mean_28d
                    AS feeder_mean_28d,

                r.feeder_std_28d
                    AS feeder_std_28d,

                r.feeder_max_28d
                    AS feeder_max_28d,

                COALESCE(
                    r.feeder_observations_28d, 0
                ) AS feeder_observations_28d,

                CASE

                    WHEN s.count_28d IS NULL

                    THEN 1 ELSE 0

                END AS missing_history
            ),

            CASE

                WHEN f.count_28d > 0

                 AND s.count_28d IS NULL

                THEN 1 ELSE 0

            END AS newly_missing_history,

            CASE

                WHEN r.METER_CODE IS NULL

                 AND old.METER_CODE IS NULL

                THEN 1 ELSE 0

            END AS no_available_history,

            COALESCE(

                s.mean_28d,

                o.older_90d,

                o.older_all,

                ps.peer_mean,

                pd.peer_mean,

                pc.peer_mean,

                sy.peer_mean,

                g.peer_mean

            ) AS stress_fallback

        FROM {features} f

        LEFT JOIN stressed_slots s

            ON f.METER_CODE = s.METER_CODE

            AND f.slot = s.slot

        LEFT JOIN stressed_feeders r

            ON f.METER_CODE = r.METER_CODE

        LEFT JOIN older_feeders old

            ON f.METER_CODE = old.METER_CODE

        LEFT JOIN older_slots o

            ON f.METER_CODE = o.METER_CODE

            AND f.slot = o.slot

        LEFT JOIN peer_substation ps

            ON f.circle = ps.circle

            AND f.division = ps.division

            AND f.substation = ps.substation

            AND f.slot = ps.slot

        LEFT JOIN peer_division pd

            ON f.circle = pd.circle

            AND f.division = pd.division

            AND f.slot = pd.slot

        LEFT JOIN peer_circle pc

            ON f.circle = pc.circle

            AND f.slot = pc.slot

        LEFT JOIN peer_system sy

            ON f.slot = sy.slot

        CROSS JOIN older_global g
        """
    )

    (
        rows,
        unique_keys,
        missing,
        newly_missing,
        coverage,
        invalid
    ) = con.execute(
        """
        SELECT

            COUNT(*),

            COUNT(DISTINCT (
                METER_CODE,
                INTERVAL_END_TIME
            )),

            SUM(missing_history),

            SUM(newly_missing_history),

            AVG(coverage_28d),

            SUM(

                CASE

                    WHEN stress_fallback IS NULL

                      OR NOT isfinite(stress_fallback)

                      OR stress_fallback < 0

                    THEN 1 ELSE 0

                END
            )

        FROM stressed_features
        """
    ).fetchone()

    if rows != unique_keys or invalid:

        raise RuntimeError(

            "Stress feature validation failed."
        )

    dropout_pct = (

        100 * (
            original_count - retained
        ) / original_count
    )

    print(f"\n--- SCENARIO: {scenario} ---")

    print(
        f"Historical dropout: {dropout_pct:.4f}%"
    )

    print(f"Forecast rows: {rows:,}")

    print(f"Missing-history rows: {missing:,}")

    print(
        f"Newly missing-history rows: "
        f"{newly_missing:,}"
    )

    print(
        f"Mean historical coverage: "
        f"{coverage:.2%}"
    )

    return {

        "month": month,

        "scenario": scenario,

        "original_history_rows": original_count,

        "retained_history_rows": retained,

        "dropout_pct": dropout_pct,

        "forecast_rows": rows,

        "missing_history_rows": missing,

        "newly_missing_history_rows": newly_missing,

        "mean_28d_coverage": coverage,

        "invalid_fallbacks": invalid,
    }


# ==========================================================
# LOAD TRAINED MODELS
# ==========================================================

def load_models(month):

    cb = catboost.CatBoostRegressor()

    cb.load_model(
        str(
            CATBOOST_MODELS
            / f"{month}_catboost.cbm"
        )
    )

    xb = xgb.XGBRegressor()

    xb.load_model(
        str(
            XGBOOST_MODELS
            / f"{month}_xgboost.ubj"
        )
    )

    metadata_path = (

        XGBOOST_MODELS

        / f"{month}_preprocessing.json"
    )

    with metadata_path.open(
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return cb, xb, metadata


# ==========================================================
# EVALUATE MODEL ROBUSTNESS
# ==========================================================

def evaluate_scenario(
    con,
    month,
    scenario,
    cb,
    xb,
    metadata,
    expected_rows
):

    features = metadata["features"]

    mappings = metadata["category_mappings"]

    model_names = [

        "CatBoost",

        "XGBoost",

        "StressHistoricalFallback",

        "XGBoostGuarded",
    ]

    stats = {

        name: {

            "rows": 0,

            "scored_rows": 0,

            "actual_sum": 0.0,

            "pred_sum": 0.0,

            "forecast_sum": 0.0,

            "abs_error": 0.0,

            "sq_error": 0.0,
        }

        for name in model_names
    }

    query = con.execute(
        "SELECT * FROM stressed_features"
    )

    while True:

        frame = query.fetch_df_chunk(
            vectors_per_chunk=32
        )

        if frame.empty:
            break

        X = common.prepare_X(
            frame,
            features
        )

        cb_pred = np.maximum(

            cb.predict(
                X,
                thread_count=4
            ),

            0.0
        )

        X_xgb, _ = xgb_tools.encode_categories(

            X,

            mappings
        )

        xb_pred = np.maximum(

            xb.predict(X_xgb).astype(np.float64),

            0.0
        )

        fallback = frame[
            "stress_fallback"
        ].to_numpy(dtype=np.float64)

        # Use the historical fallback for missing slots
        # only when some feeder-specific history exists.
        #
        # An entirely unseen feeder retains its
        # XGBoost prediction rather than being
        # automatically assigned a geographical mean.

        use_fallback = (

            (frame["missing_history"].to_numpy() == 1)

            &

            (frame["no_available_history"].to_numpy() == 0)
        )

        guarded = np.where(

            use_fallback,

            fallback,

            xb_pred
        )

        predictions = {

            "CatBoost": cb_pred,

            "XGBoost": xb_pred,

            "StressHistoricalFallback": fallback,

            "XGBoostGuarded": guarded,
        }

        actual = frame["actual_target"].to_numpy(

            dtype=np.float64,

            na_value=np.nan
        )

        valid = np.isfinite(actual)

        for name, prediction in predictions.items():

            if not np.isfinite(prediction).all():

                raise RuntimeError(

                    f"Invalid predictions: {name}"
                )

            if (prediction < 0).any():

                raise RuntimeError(

                    f"Negative predictions: {name}"
                )

            error = (

                actual[valid]

                - prediction[valid]
            )

            record = stats[name]

            record["rows"] += len(frame)

            record["scored_rows"] += int(
                valid.sum()
            )

            record["actual_sum"] += float(
                actual[valid].sum()
            )

            record["pred_sum"] += float(
                prediction[valid].sum()
            )

            record["forecast_sum"] += float(
                prediction.sum()
            )

            record["abs_error"] += float(
                np.abs(error).sum()
            )

            record["sq_error"] += float(
                np.square(error).sum()
            )

    results = []

    for name, record in stats.items():

        if record["rows"] != expected_rows:

            raise RuntimeError(

                "Evaluation row-count mismatch."
            )

        rows = record["scored_rows"]

        actual = record["actual_sum"]

        if month == "2026-10" and rows != 0:

            raise RuntimeError(

                "October target leakage."
            )

        if month != "2026-10" and rows != expected_rows:

            raise RuntimeError(

                "Historical target-count mismatch."
            )

        record["month"] = month

        record["scenario"] = scenario

        record["model"] = name

        record["wape_pct"] = (

            100 * record["abs_error"] / actual

            if actual > 0

            else None
        )

        record["mae"] = (

            record["abs_error"] / rows

            if rows

            else None
        )

        record["rmse"] = (

            math.sqrt(record["sq_error"] / rows)

            if rows

            else None
        )

        record["bias_pct"] = (

            100 * (
                record["pred_sum"] - actual
            ) / actual

            if actual > 0

            else None
        )

        results.append(record)

    report = pd.DataFrame(results)

    if month == "2026-10":

        print("\nOctober: unscored predictions")

        print(

            report[[
                "model",
                "rows",
                "forecast_sum",
            ]].to_string(index=False)

        )

    else:

        print("\n--- STRESS TEST RESULTS ---")

        print(

            report[[
                "model",
                "wape_pct",
                "mae",
                "rmse",
                "bias_pct",
            ]].to_string(index=False)

        )

    print("Scenario validation: PASS")

    return results


# ==========================================================
# ONE-MONTH EXPERIMENT
# ==========================================================

def run_month(con, month):

    print(f"\n{'=' * 60}")

    print(f"MISSING-DATA STRESS TEST: {month}")

    print(f"{'=' * 60}")

    origin, _ = source.get_month_bounds(
        month
    )

    expected_rows = common.verify_keys(

        con,

        month
    )

    original_count = prepare_history(

        con,

        origin
    )

    cb, xb, metadata = load_models(
        month
    )

    audits = []

    results = []

    for scenario in SCENARIOS:

        audit = create_scenario(

            con,

            month,

            origin,

            scenario,

            original_count
        )

        if audit["forecast_rows"] != expected_rows:

            raise RuntimeError(

                "Stress scenario changed forecast keys."
            )

        audits.append(audit)

        results.extend(

            evaluate_scenario(

                con,

                month,

                scenario,

                cb,

                xb,

                metadata,

                expected_rows
            )
        )

    pd.DataFrame(audits).to_csv(

        OUTPUT_DIR
        / f"{month}_stress_audit.csv",

        index=False
    )

    pd.DataFrame(results).to_csv(

        OUTPUT_DIR
        / f"{month}_stress_metrics.csv",

        index=False
    )

    print("\nMonthly robustness evaluation: PASS")


# ==========================================================
# CONSOLIDATE RESULTS
# ==========================================================

def consolidate():

    metrics = pd.concat(

        [

            pd.read_csv(

                OUTPUT_DIR
                / f"{month}_stress_metrics.csv"
            )

            for month in FOLDS

        ],

        ignore_index=True
    )

    audits = pd.concat(

        [

            pd.read_csv(

                OUTPUT_DIR
                / f"{month}_stress_audit.csv"
            )

            for month in FOLDS

        ],

        ignore_index=True
    )

    metrics.to_csv(

        OUTPUT_DIR
        / "stress_monthly_metrics.csv",

        index=False
    )

    audits.to_csv(

        OUTPUT_DIR
        / "stress_scenario_audit.csv",

        index=False
    )

    periods = {

        "development": FOLDS[:3],

        "all_scored_months": FOLDS[:5],
    }

    reports = []

    for period, months in periods.items():

        selected = metrics[

            metrics["month"].isin(months)

            &

            (metrics["scored_rows"] > 0)
        ]

        pooled = selected.groupby(

            ["model", "scenario"],

            as_index=False

        )[[
            "scored_rows",
            "actual_sum",
            "pred_sum",
            "abs_error",
            "sq_error",
        ]].sum()

        pooled.insert(0, "period", period)

        pooled["wape_pct"] = (

            100 * pooled["abs_error"]

            / pooled["actual_sum"]
        )

        pooled["mae"] = (

            pooled["abs_error"]

            / pooled["scored_rows"]
        )

        control = pooled[

            pooled["scenario"] == "control"

        ].set_index("model")["wape_pct"]

        pooled["control_wape_pct"] = (

            pooled["model"].map(control)
        )

        pooled["degradation_pp"] = (

            pooled["wape_pct"]

            - pooled["control_wape_pct"]
        )

        reports.append(pooled)

    result = pd.concat(

        reports,

        ignore_index=True
    )

    result.to_csv(

        OUTPUT_DIR
        / "stress_pooled_metrics.csv",

        index=False
    )

    print("\n--- POOLED ROBUSTNESS RESULTS ---")

    print(

        result[[
            "period",
            "model",
            "scenario",
            "wape_pct",
            "degradation_pp",
        ]].to_string(index=False)

    )

    print("\nStress-test consolidation complete.")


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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.consolidate:

        consolidate()

        return

    print(
        "--- STAGE 2 NON-TECHNICAL TASK 2.6 ---"
    )

    print("Missing-data robustness testing")

    con = connect()

    try:

        files = source.register_load_data(
            con
        )

        source.register_feeder_master(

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

            "\n--- ROBUSTNESS EXPERIMENT COMPLETE ---"
        )

    finally:

        con.close()


if __name__ == "__main__":

    main()
