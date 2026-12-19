
import argparse
import csv
import gc
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from catboost import CatBoostRegressor


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    ROOT / "data" / "processed" / "stage2"
    / "nontechnical" / "features"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_3"
)

BENCHMARK_FILE = (
    ROOT / "outputs" / "stage2" / "nontechnical"
    / "task_2_1" / "baseline_corrected_monthly_metrics.csv"
)

PREDICTION_DIR = OUTPUT_DIR / "predictions"
MODEL_DIR = OUTPUT_DIR / "models"
TEMP_DIR = OUTPUT_DIR / "duckdb_temp"

TRAIN_LIMIT = 750_000

SEED = 42

MEMORY_LIMIT = "2GB"

TARGET = "actual_target"

KEYS = ["METER_CODE", "INTERVAL_END_TIME"]

CATEGORICAL = [
    "METER_CODE",
    "circle",
    "division",
    "substation",
]

FOLDS = [
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
]

PARAMETERS = {
    "iterations": 300,
    "depth": 7,
    "learning_rate": 0.05,
    "loss_function": "MAE",
    "random_seed": SEED,
    "thread_count": 4,
    "task_type": "CPU",
    "verbose": 50,
    "allow_writing_files": False,
}


# ==========================================================
# HELPERS
# ==========================================================

def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def identifier(value):
    return '"' + value.replace('"', '""') + '"'


def feature_path(month):

    path = FEATURE_DIR / f"{month}_features.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def read_expression(path):

    return f"read_parquet({quote(path.as_posix())})"


def load_benchmarks():

    benchmarks = {}

    with BENCHMARK_FILE.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            if row["model"] == "B8":
                benchmarks[row["month"]] = row

    return benchmarks


def write_report(path, rows):

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================================
# DATABASE CONNECTION
# ==========================================================

def connect():

    con = duckdb.connect()

    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")

    con.execute("SET threads=1")

    con.execute("SET preserve_insertion_order=false")

    con.execute(
        f"SET temp_directory="
        f"{quote(TEMP_DIR.as_posix())}"
    )

    return con


# ==========================================================
# BASELINE KEY ALIGNMENT
# ==========================================================

def baseline_path(month):

    root = ROOT / "outputs" / "forecasting"

    if month == "2026-10":

        return (
            root / "baselines"
            / "october_baseline_candidate_corrected.parquet"
        )

    if month <= "2026-07":

        return (
            root / "backtests"
            / f"{month}_all_baselines.parquet"
        )

    return (
        root / "baselines"
        / f"{month}_all_baselines.parquet"
    )


def verify_keys(con, month):

    features = read_expression(feature_path(month))

    path = baseline_path(month)

    if not path.exists():
        raise FileNotFoundError(path)

    baseline = read_expression(path)

    rows = con.execute(
        f"SELECT COUNT(*) FROM {features}"
    ).fetchone()[0]

    missing_in_baseline = con.execute(
        f"""
        SELECT COUNT(*)

        FROM {features} f

        ANTI JOIN {baseline} b

        ON f.METER_CODE = b.METER_CODE

        AND f.INTERVAL_END_TIME = b.INTERVAL_END_TIME
        """
    ).fetchone()[0]

    missing_in_features = con.execute(
        f"""
        SELECT COUNT(*)

        FROM {baseline} b

        ANTI JOIN {features} f

        ON b.METER_CODE = f.METER_CODE

        AND b.INTERVAL_END_TIME = f.INTERVAL_END_TIME
        """
    ).fetchone()[0]

    print(f"Evaluation rows: {rows:,}")
    print(f"Keys missing in baseline: {missing_in_baseline}")
    print(f"Keys missing in features: {missing_in_features}")

    if missing_in_baseline or missing_in_features:

        raise RuntimeError(
            "Exact baseline key alignment failed."
        )

    print("Baseline key alignment: PASS")

    return rows


# ==========================================================
# MODEL FEATURE PREPARATION
# ==========================================================

def get_features(con, month):

    expression = read_expression(feature_path(month))

    schema = con.execute(
        f"DESCRIBE SELECT * FROM {expression}"
    ).fetchall()

    excluded = {
        "INTERVAL_END_TIME",
        "actual_target",
    }

    features = [
        row[0] for row in schema
        if row[0] not in excluded
    ]

    if not set(CATEGORICAL).issubset(features):
        raise RuntimeError("Missing categorical features.")

    return features


def prepare_X(frame, features):

    X = frame[features].copy()

    for column in features:

        if column in CATEGORICAL:

            X[column] = (
                X[column]
                .fillna("__MISSING__")
                .astype(str)
            )

        else:

            X[column] = pd.to_numeric(
                X[column],
                errors="raise"
            ).astype("float32")

    return X


# ==========================================================
# CHRONOLOGICAL TRAINING SAMPLE
# ==========================================================

def load_training_data(con, month, features):

    files = sorted(
        path for path in FEATURE_DIR.glob(
            "*_features.parquet"
        )
        if path.name[:7] < month
    )

    if not files:
        raise RuntimeError("No eligible training months.")

    file_list = "[" + ", ".join(
        quote(p.as_posix()) for p in files
    ) + "]"

    columns = ", ".join(
        identifier(column)
        for column in features
    )

    print("\n--- TRAINING MONTHS ---")

    for path in files:
        print(path.name[:7])

    frame = con.execute(
        f"""
        SELECT

            {columns},

            actual_target

        FROM read_parquet({file_list})

        WHERE actual_target IS NOT NULL

          AND isfinite(actual_target)

          AND actual_target >= 0

        ORDER BY hash(
            METER_CODE,
            INTERVAL_END_TIME,
            {SEED}
        )

        LIMIT {TRAIN_LIMIT}
        """
    ).df()

    X = prepare_X(frame, features)

    y = frame[TARGET].to_numpy(dtype=np.float32)

    print(f"Training observations: {len(X):,}")
    print(f"Input features: {len(features)}")

    return X, y


# ==========================================================
# FULL-MONTH BATCH PREDICTION
# ==========================================================

def predict_month(con, model, month, features):

    expression = read_expression(feature_path(month))

    output_path = (
        PREDICTION_DIR / f"{month}_catboost.parquet"
    )

    temp_path = output_path.with_suffix(".tmp")

    writer = None

    rows = 0
    scored_rows = 0
    actual_sum = 0.0
    pred_sum = 0.0
    abs_error = 0.0
    sq_error = 0.0

    query = con.execute(
        f"SELECT * FROM {expression}"
    )

    try:

        while True:

            frame = query.fetch_df_chunk(
                vectors_per_chunk=32
            )

            if frame.empty:
                break

            X = prepare_X(frame, features)

            prediction = np.maximum(
                model.predict(X, thread_count=4),
                0.0
            )

            if not np.isfinite(prediction).all():
                raise RuntimeError(
                    "Non-finite predictions detected."
                )

            actual = frame[TARGET].to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            valid = np.isfinite(actual)

            error = actual[valid] - prediction[valid]

            rows += len(frame)

            scored_rows += int(valid.sum())

            actual_sum += float(actual[valid].sum())

            pred_sum += float(prediction[valid].sum())

            abs_error += float(
                np.abs(error).sum()
            )

            sq_error += float(
                np.square(error).sum()
            )

            predictions = pd.DataFrame({
                "METER_CODE": frame["METER_CODE"],
                "INTERVAL_END_TIME":
                    frame["INTERVAL_END_TIME"],
                "actual_target": actual,
                "prediction": prediction,
            })

            table = pa.Table.from_pandas(
                predictions,
                preserve_index=False
            )

            if writer is None:

                writer = pq.ParquetWriter(
                    temp_path,
                    table.schema,
                    compression="zstd"
                )

            writer.write_table(table)

            if rows % 655360 < len(frame):
                print(f"Predicted rows: {rows:,}")

    finally:

        if writer is not None:
            writer.close()

    if rows == 0:
        raise RuntimeError("No predictions generated.")

    if month == "2026-10" and scored_rows != 0:
        raise RuntimeError("October labels detected.")

    temp_path.replace(output_path)

    wape = (
        100 * abs_error / actual_sum
        if actual_sum > 0 else None
    )

    mae = (
        abs_error / scored_rows
        if scored_rows else None
    )

    rmse = (
        math.sqrt(sq_error / scored_rows)
        if scored_rows else None
    )

    bias = (
        100 * (pred_sum - actual_sum) / actual_sum
        if actual_sum > 0 else None
    )

    return {
        "month": month,
        "model": "CatBoost",
        "prediction_rows": rows,
        "scored_rows": scored_rows,
        "actual_sum": actual_sum,
        "pred_sum": pred_sum,
        "abs_error": abs_error,
        "sq_error": sq_error,
        "wape_pct": wape,
        "mae": mae,
        "rmse": rmse,
        "bias_pct": bias,
    }


# ==========================================================
# TRAIN AND EVALUATE ONE FOLD
# ==========================================================

def run_fold(con, month, benchmarks):

    print(f"\n{'=' * 60}")
    print(f"CATBOOST FORECAST FOLD: {month}")
    print(f"{'=' * 60}")

    expected = verify_keys(con, month)

    features = get_features(con, month)

    X_train, y_train = load_training_data(
        con, month, features
    )

    training_rows = len(X_train)

    model = CatBoostRegressor(**PARAMETERS)

    print("\n--- TRAINING CATBOOST ---")

    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL
    )

    del X_train, y_train
    gc.collect()

    model_path = MODEL_DIR / f"{month}_catboost.cbm"

    model.save_model(str(model_path))

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.get_feature_importance(),
    })

    importance.sort_values(
        "importance",
        ascending=False
    ).to_csv(
        OUTPUT_DIR / f"{month}_feature_importance.csv",
        index=False
    )

    print("\n--- FULL-MONTH PREDICTION ---")

    result = predict_month(
        con, model, month, features
    )

    result["training_rows"] = training_rows

    result["B8_wape_pct"] = None

    result["improvement_pp"] = None

    if result["prediction_rows"] != expected:
        raise RuntimeError("Prediction count mismatch.")

    if month in benchmarks:

        reference = benchmarks[month]

        if result["scored_rows"] != int(reference["rows"]):
            raise RuntimeError("Scored row-count mismatch.")

        if not math.isclose(
            result["actual_sum"],
            float(reference["actual_sum"]),
            rel_tol=1e-7,
            abs_tol=0.1
        ):
            raise RuntimeError("Actual demand sum mismatch.")

        b8 = float(reference["corrected_wape_pct"])

        result["B8_wape_pct"] = b8

        result["improvement_pp"] = (
            b8 - result["wape_pct"]
        )

        print("\n--- EVALUATION RESULTS ---")
        print(f"CatBoost WAPE: {result['wape_pct']:.4f}%")
        print(f"B8 WAPE      : {b8:.4f}%")
        print(f"MAE          : {result['mae']:.6f}")
        print(f"RMSE         : {result['rmse']:.6f}")
        print(f"Bias         : {result['bias_pct']:.4f}%")
        print(
            f"Improvement  : "
            f"{result['improvement_pp']:.4f} pp"
        )

    else:

        print("October forecast: UNSCORED")

    print(f"Total predictions: {expected:,}")
    print("Fold validation: PASS")

    del model
    gc.collect()

    return result


# ==========================================================
# POOLED METRICS
# ==========================================================

def pooled_metrics(results, benchmarks):

    reports = []

    groups = {
        "development": [
            "2026-05", "2026-06", "2026-07"
        ],
        "all_scored_months": [
            "2026-05", "2026-06", "2026-07",
            "2026-08", "2026-09"
        ],
    }

    for group, months in groups.items():

        subset = [
            row for row in results
            if row["month"] in months
        ]

        actual = sum(
            row["actual_sum"] for row in subset
        )

        error = sum(
            row["abs_error"] for row in subset
        )

        count = sum(
            row["scored_rows"] for row in subset
        )

        baseline_error = sum(
            float(benchmarks[m]["abs_error"])
            for m in months
        )

        baseline_wape = 100 * baseline_error / actual

        model_wape = 100 * error / actual

        reports.append({
            "group": group,
            "model": "CatBoost",
            "rows": count,
            "wape_pct": model_wape,
            "mae": error / count,
            "B8_wape_pct": baseline_wape,
            "improvement_pp":
                baseline_wape - model_wape,
        })

        print(
            f"{group}: "
            f"CatBoost={model_wape:.4f}%, "
            f"B8={baseline_wape:.4f}%"
        )

    return reports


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

    args = parser.parse_args()

    for directory in [
        OUTPUT_DIR,
        PREDICTION_DIR,
        MODEL_DIR,
        TEMP_DIR,
    ]:

        directory.mkdir(
            parents=True, exist_ok=True
        )

    print("--- STAGE 2 NON-TECHNICAL TASK 2.3 ---")
    print("Model: CatBoost")
    print(f"Training limit: {TRAIN_LIMIT:,}")
    print("Execution device: CPU")

    con = connect()

    benchmarks = load_benchmarks()

    months = (
        FOLDS if args.month == "all"
        else [args.month]
    )

    try:

        results = []

        for month in months:

            result = run_fold(
                con, month, benchmarks
            )

            results.append(result)

            write_report(
                OUTPUT_DIR / f"{month}_metrics.csv",
                [result]
            )

        if args.month == "all":

            write_report(
                OUTPUT_DIR / "catboost_monthly_metrics.csv",
                results
            )

            pooled = pooled_metrics(
                results, benchmarks
            )

            write_report(
                OUTPUT_DIR / "catboost_pooled_metrics.csv",
                pooled
            )

        print("\n--- CATBOOST EXPERIMENT COMPLETE ---")

    finally:

        con.close()


if __name__ == "__main__":
    main()
