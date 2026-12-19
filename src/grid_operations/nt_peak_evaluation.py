
import argparse
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    ROOT / "outputs" / "stage2" / "nontechnical"
    / "task_2_5" / "predictions"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "stage2" / "nontechnical"
    / "task_2_7"
)

TEMP_DIR = OUTPUT_DIR / "duckdb_temp"

BASELINE_REFERENCE = (
    ROOT / "outputs" / "stage2" / "nontechnical"
    / "task_2_1" / "baseline_peak_operational_metrics.csv"
)

MONTHS = [
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
]

EMPIRICAL_PEAK_HOURS = [7, 8, 18, 22]

EVENING_HOURS = [18, 19, 20, 21]

MIN_COVERAGE = 0.90

MODELS = {
    "CatBoost": "catboost_prediction",
    "XGBoost": "xgboost_prediction",
    "HistoricalFallback": "fallback_prediction",
    "CatBoostHybrid": "catboost_hybrid",
    "XGBoostHybrid": "xgboost_hybrid",
}

MEMORY_LIMIT = "2GB"


# ==========================================================
# CONNECTION
# ==========================================================

def quote(value):

    return "'" + str(value).replace("'", "''") + "'"


def connect():

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit='{MEMORY_LIMIT}'"
    )

    con.execute("SET threads=1")

    con.execute(
        "SET temp_directory="
        + quote(TEMP_DIR.as_posix())
    )

    return con


# ==========================================================
# SYSTEM-LEVEL AGGREGATION
# ==========================================================

def aggregate_system(con, month):

    path = (
        SOURCE_DIR
        / f"{month}_cold_start.parquet"
    )

    if not path.exists():

        raise FileNotFoundError(path)

    source = (
        f"read_parquet({quote(path.as_posix())})"
    )

    (
        rows,
        unique,
        meters,
        labels
    ) = con.execute(
        f"""
        SELECT

            COUNT(*),

            COUNT(DISTINCT (
                METER_CODE,
                INTERVAL_END_TIME
            )),

            COUNT(DISTINCT METER_CODE),

            COUNT(actual_target)

        FROM {source}
        """
    ).fetchone()

    if rows == 0 or rows != unique:

        raise RuntimeError(
            "Invalid prediction keys."
        )

    if month == "2026-10":

        if rows != 3_771_493 or labels != 0:

            raise RuntimeError(
                "Invalid October prediction contract."
            )

    elif labels != rows:

        raise RuntimeError(
            "Invalid historical target coverage."
        )

    model_sums = ",\n".join(

        f'SUM({column}) AS "{name}"'

        for name, column in MODELS.items()
    )

    # Use exactly the same available meters for
    # actual and predicted aggregate demand.

    system = con.execute(
        f"""
        WITH aggregated AS (

            SELECT

                CAST(
                    INTERVAL_END_TIME AS TIMESTAMP
                )
                    - INTERVAL '15 minutes'
                    AS interval_start,

                COUNT(DISTINCT METER_CODE)
                    AS reporting_meters,

                COUNT(*) AS contributing_rows,

                COUNT(actual_target)
                    AS available_labels,

                SUM(actual_target)
                    AS actual_demand,

                LIST(
                    METER_CODE ORDER BY METER_CODE
                ) AS feeder_set,

                {model_sums}

            FROM {source}

            GROUP BY INTERVAL_END_TIME
        )

        SELECT

            * EXCLUDE (feeder_set),

            COALESCE(

                feeder_set = LAG(feeder_set) OVER (

                    ORDER BY interval_start
                ),

                FALSE

            ) AS same_cohort_as_previous

        FROM aggregated

        ORDER BY interval_start
        """
    ).df()

    if int(system["contributing_rows"].sum()) != rows:

        raise RuntimeError(
            "Aggregation row reconciliation failed."
        )

    system["coverage"] = (

        system["reporting_meters"] / meters
    )

    system["qualified"] = (

        system["coverage"] >= MIN_COVERAGE
    )

    system["hour"] = (

        system["interval_start"].dt.hour
    )

    system["date"] = (

        system["interval_start"].dt.date
    )

    system["empirical_peak"] = (

        system["hour"].isin(
            EMPIRICAL_PEAK_HOURS
        )
    )

    system["evening_peak"] = (

        system["hour"].isin(
            EVENING_HOURS
        )
    )

    for name in MODELS:

        if not np.isfinite(system[name]).all():

            raise RuntimeError(
                f"Invalid aggregate forecasts: {name}"
            )

        if (system[name] < 0).any():

            raise RuntimeError(
                f"Negative aggregate forecasts: {name}"
            )

    qualified = int(
        system["qualified"].sum()
    )

    print("\n--- SYSTEM COVERAGE ---")

    print(f"Feeder observations : {rows:,}")

    print(f"Unique meters       : {meters:,}")

    print(f"System intervals    : {len(system):,}")

    print(f"Qualified intervals : {qualified:,}")

    print(
        f"Mean coverage       : "
        f"{system['coverage'].mean():.2%}"
    )

    system.to_csv(

        OUTPUT_DIR
        / f"{month}_system_intervals.csv",

        index=False
    )

    return system


# ==========================================================
# ACCURACY METRICS
# ==========================================================

def accuracy(actual, prediction):

    valid = np.isfinite(actual) & np.isfinite(prediction)

    actual = actual[valid]

    prediction = prediction[valid]

    count = len(actual)

    if count == 0:

        return {

            "scored_intervals": 0,

            "actual_sum": 0.0,

            "pred_sum": 0.0,

            "abs_error": 0.0,

            "sq_error": 0.0,

            "wape_pct": np.nan,

            "mae": np.nan,

            "rmse": np.nan,

            "bias_pct": np.nan,
        }

    error = prediction - actual

    actual_sum = float(actual.sum())

    pred_sum = float(prediction.sum())

    abs_error = float(np.abs(error).sum())

    sq_error = float(np.square(error).sum())

    return {

        "scored_intervals": count,

        "actual_sum": actual_sum,

        "pred_sum": pred_sum,

        "abs_error": abs_error,

        "sq_error": sq_error,

        "wape_pct": (

            100 * abs_error / actual_sum

            if actual_sum > 0 else np.nan
        ),

        "mae": abs_error / count,

        "rmse": math.sqrt(sq_error / count),

        "bias_pct": (

            100 * (pred_sum - actual_sum)
                / actual_sum

            if actual_sum > 0 else np.nan
        ),
    }


# ==========================================================
# PEAK-HOUR METRICS
# ==========================================================

def evaluate_peak_hours(system, month):

    reference = pd.read_csv(BASELINE_REFERENCE)

    reference = reference[

        (reference["month"] == month)

        &

        (reference["model"] == "B8")
    ]

    scopes = {

        "all_qualified":
            system["qualified"],

        "empirical_peak":
            system["qualified"]
            & system["empirical_peak"],

        "evening":
            system["qualified"]
            & system["evening_peak"],
    }

    results = []

    for scope, mask in scopes.items():

        selected = system.loc[mask]

        for model in MODELS:

            result = accuracy(

                selected["actual_demand"].to_numpy(
                    dtype=float,
                    na_value=np.nan
                ),

                selected[model].to_numpy(
                    dtype=float
                )
            )

            result["month"] = month

            result["scope"] = scope

            result["model"] = model

            result["eligible_intervals"] = len(selected)

            result["B8_reference_wape_pct"] = np.nan

            result["B8_aggregate_match"] = False

            result["improvement_vs_B8_pp"] = np.nan

            ref = reference[

                reference["scope"] == scope
            ]

            if not ref.empty:

                ref = ref.iloc[0]

                result["B8_reference_wape_pct"] = (

                    ref["wape_pct"]
                )

                matched = (

                    result["scored_intervals"] > 0

                    and result["scored_intervals"]
                        == int(ref["rows"])

                    and math.isclose(

                        result["actual_sum"],

                        float(ref["actual_sum"]),

                        rel_tol=1e-7,

                        abs_tol=0.1
                    )
                )

                result["B8_aggregate_match"] = matched

                if matched:

                    result["improvement_vs_B8_pp"] = (

                        float(ref["wape_pct"])

                        - result["wape_pct"]
                    )

            results.append(result)

    report = pd.DataFrame(results)

    report.to_csv(

        OUTPUT_DIR
        / f"{month}_peak_hour_metrics.csv",

        index=False
    )

    print("\n--- PEAK-HOUR PERFORMANCE ---")

    print(

        report[[
            "scope",
            "model",
            "eligible_intervals",
            "wape_pct",
            "B8_aggregate_match",
        ]].to_string(index=False)
    )


# ==========================================================
# DAILY PEAK MAGNITUDE AND TIMING
# ==========================================================

def evaluate_daily_peaks(system, month):

    rows = []

    qualified_days = 0

    for date, frame in system.groupby("date"):

        frame = frame.sort_values(
            "interval_start"
        )

        # Require a full day of 96 intervals,
        # each meeting the reporting threshold.

        if len(frame) != 96:

            continue

        if not frame["qualified"].all():

            continue

        if not frame["interval_start"].diff().iloc[1:].eq(
            pd.Timedelta(minutes=15)
        ).all():

            continue

        qualified_days += 1

        has_labels = (

            frame["actual_demand"].notna().all()
        )

        if has_labels:

            actual_index = (

                frame["actual_demand"].idxmax()
            )

            actual_peak = float(

                frame.loc[
                    actual_index,
                    "actual_demand"
                ]
            )

            actual_time = frame.loc[

                actual_index,

                "interval_start"
            ]

        else:

            actual_peak = np.nan

            actual_time = pd.NaT

        for model in MODELS:

            pred_index = frame[model].idxmax()

            pred_peak = float(

                frame.loc[pred_index, model]
            )

            pred_time = frame.loc[

                pred_index,

                "interval_start"
            ]

            if has_labels:

                magnitude_error = (

                    pred_peak - actual_peak
                )

                timing_error = abs(

                    (
                        pred_time - actual_time
                    ).total_seconds()

                    / 60
                )

            else:

                magnitude_error = np.nan

                timing_error = np.nan

            rows.append({

                "month": month,

                "date": date,

                "model": model,

                "actual_peak": actual_peak,

                "predicted_peak": pred_peak,

                "actual_peak_time": actual_time,

                "predicted_peak_time": pred_time,

                "peak_error": magnitude_error,

                "absolute_peak_error":
                    abs(magnitude_error),

                "timing_error_minutes": timing_error,
            })

    columns = [

        "month",
        "date",
        "model",
        "actual_peak",
        "predicted_peak",
        "actual_peak_time",
        "predicted_peak_time",
        "peak_error",
        "absolute_peak_error",
        "timing_error_minutes",
    ]

    report = pd.DataFrame(
        rows,
        columns=columns
    )

    report.to_csv(

        OUTPUT_DIR
        / f"{month}_daily_peak_detail.csv",

        index=False
    )

    print("\n--- DAILY PEAK EVALUATION ---")

    print(
        f"Qualified complete days: {qualified_days}"
    )

    if month == "2026-10":

        print("October daily forecasts: UNSCORED")

    else:

        summarize_daily_peaks(report)


def summarize_daily_peaks(report):

    results = []

    if report.empty:

        return pd.DataFrame()

    eligible = report[

        report["actual_peak"].notna()
    ]

    for model, frame in eligible.groupby("model"):

        actual_sum = frame["actual_peak"].sum()

        abs_error = frame[
            "absolute_peak_error"
        ].sum()

        results.append({

            "model": model,

            "scored_days": len(frame),

            "peak_wape_pct": (

                100 * abs_error / actual_sum

                if actual_sum > 0 else np.nan
            ),

            "peak_mae": frame[
                "absolute_peak_error"
            ].mean(),

            "peak_bias_pct": (

                100 * frame["peak_error"].sum()
                    / actual_sum

                if actual_sum > 0 else np.nan
            ),

            "timing_mae_minutes": frame[
                "timing_error_minutes"
            ].mean(),

            "within_60_minutes_pct": (

                100 * frame[
                    "timing_error_minutes"
                ].le(60).mean()
            ),
        })

    result = pd.DataFrame(results)

    if not result.empty:

        print(
            result.to_string(index=False)
        )

    return result


# ==========================================================
# RAMP EVALUATION
# ==========================================================

def evaluate_ramps(system, month):

    # Ramps are evaluated only between consecutive
    # 15-minute intervals with the same reporting
    # feeder cohort and qualified coverage.
    #
    # This avoids confusing changes in the available
    # meter population with physical demand ramps.

    consecutive = system[

        "interval_start"

    ].diff().eq(
        pd.Timedelta(minutes=15)
    )

    qualified_pairs = (

        consecutive

        & system["same_cohort_as_previous"]

        & system["qualified"]

        & system["qualified"].shift(
            1, fill_value=False
        )
    )

    actual_ramp = system[
        "actual_demand"
    ].diff()

    results = []

    for model in MODELS:

        predicted_ramp = system[model].diff()

        valid = (

            qualified_pairs

            & actual_ramp.notna()

            & predicted_ramp.notna()
        )

        errors = (

            predicted_ramp[valid]
            - actual_ramp[valid]
        )

        count = int(valid.sum())

        abs_error = float(
            errors.abs().sum()
        )

        sq_error = float(
            (errors ** 2).sum()
        )

        results.append({

            "month": month,

            "model": model,

            "eligible_pairs":
                int(qualified_pairs.sum()),

            "scored_pairs": count,

            "ramp_abs_error_sum": abs_error,

            "ramp_sq_error_sum": sq_error,

            "ramp_mae": (

                abs_error / count

                if count else np.nan
            ),

            "ramp_rmse": (

                math.sqrt(sq_error / count)

                if count else np.nan
            ),

            "direction_accuracy_pct": (

                100 * (
                    np.sign(actual_ramp[valid])

                    ==

                    np.sign(predicted_ramp[valid])
                ).mean()

                if count else np.nan
            ),
        })

    report = pd.DataFrame(results)

    report.to_csv(

        OUTPUT_DIR
        / f"{month}_ramp_metrics.csv",

        index=False
    )

    print("\n--- RAMP EVALUATION ---")

    print(
        report[[
            "model",
            "scored_pairs",
            "ramp_mae",
            "ramp_rmse",
        ]].to_string(index=False)
    )


# ==========================================================
# RUN ONE MONTH
# ==========================================================

def run_month(con, month):

    print(f"\n{'=' * 60}")

    print(f"PEAK DEMAND EVALUATION: {month}")

    print(f"{'=' * 60}")

    system = aggregate_system(
        con,
        month
    )

    evaluate_peak_hours(
        system,
        month
    )

    evaluate_daily_peaks(
        system,
        month
    )

    evaluate_ramps(
        system,
        month
    )

    print("\nPeak demand evaluation: PASS")


# ==========================================================
# CONSOLIDATE REPORTS
# ==========================================================

def consolidate():

    peak = pd.concat(

        [

            pd.read_csv(

                OUTPUT_DIR
                / f"{month}_peak_hour_metrics.csv"
            )

            for month in MONTHS
        ],

        ignore_index=True
    )

    daily = pd.concat(

        [

            pd.read_csv(

                OUTPUT_DIR
                / f"{month}_daily_peak_detail.csv"
            )

            for month in MONTHS
        ],

        ignore_index=True
    )

    ramps = pd.concat(

        [

            pd.read_csv(

                OUTPUT_DIR
                / f"{month}_ramp_metrics.csv"
            )

            for month in MONTHS
        ],

        ignore_index=True
    )

    peak.to_csv(

        OUTPUT_DIR / "peak_monthly_metrics.csv",

        index=False
    )

    daily.to_csv(

        OUTPUT_DIR / "daily_peak_all_months.csv",

        index=False
    )

    ramps.to_csv(

        OUTPUT_DIR / "ramp_monthly_metrics.csv",

        index=False
    )

    # Pool scored peak intervals only.

    valid = peak[

        peak["scored_intervals"] > 0
    ]

    pooled = valid.groupby(

        ["scope", "model"],

        as_index=False

    )[[
        "scored_intervals",
        "actual_sum",
        "pred_sum",
        "abs_error",
        "sq_error",
    ]].sum()

    pooled["wape_pct"] = (

        100 * pooled["abs_error"]

        / pooled["actual_sum"].replace(
            0, np.nan
        )
    )

    pooled["mae"] = (

        pooled["abs_error"]

        / pooled["scored_intervals"]
    )

    pooled["rmse"] = np.sqrt(

        pooled["sq_error"]

        / pooled["scored_intervals"]
    )

    pooled["bias_pct"] = (

        100 * (
            pooled["pred_sum"]
            - pooled["actual_sum"]
        )

        / pooled["actual_sum"].replace(
            0, np.nan
        )
    )

    pooled.to_csv(

        OUTPUT_DIR
        / "peak_pooled_metrics.csv",

        index=False
    )

    print("\n--- POOLED PEAK-HOUR METRICS ---")

    print(

        pooled[[
            "scope",
            "model",
            "scored_intervals",
            "wape_pct",
            "mae",
        ]].to_string(index=False)

    )

    daily_summary = summarize_daily_peaks(
        daily
    )

    daily_summary.to_csv(

        OUTPUT_DIR
        / "daily_peak_pooled_metrics.csv",

        index=False
    )

    ramp_valid = ramps[

        ramps["scored_pairs"] > 0
    ]

    ramp_pooled = ramp_valid.groupby(

        "model",

        as_index=False

    )[[
        "scored_pairs",
        "ramp_abs_error_sum",
        "ramp_sq_error_sum",
    ]].sum()

    ramp_pooled["ramp_mae"] = (

        ramp_pooled["ramp_abs_error_sum"]

        / ramp_pooled["scored_pairs"]
    )

    ramp_pooled["ramp_rmse"] = np.sqrt(

        ramp_pooled["ramp_sq_error_sum"]

        / ramp_pooled["scored_pairs"]
    )

    ramp_pooled.to_csv(

        OUTPUT_DIR
        / "ramp_pooled_metrics.csv",

        index=False
    )

    print("\n--- POOLED RAMP METRICS ---")

    print(
        ramp_pooled.to_string(index=False)
    )

    print("\nPeak evaluation consolidation complete.")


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
        "--- STAGE 2 NON-TECHNICAL TASK 2.7 ---"
    )

    print("Peak demand and ramp evaluation")

    print(
        f"Minimum reporting coverage: "
        f"{MIN_COVERAGE:.0%}"
    )

    print(
        f"Empirical peak hours: "
        f"{EMPIRICAL_PEAK_HOURS}"
    )

    con = connect()

    try:

        months = (

            MONTHS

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

            "\n--- PEAK DEMAND EXPERIMENT COMPLETE ---"
        )

    finally:

        con.close()


if __name__ == "__main__":

    main()
