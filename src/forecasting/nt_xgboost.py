
import argparse
import csv
import gc
import json
import math

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb

import nt_catboost as common


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = common.ROOT

OUTPUT_DIR = (
    ROOT / "outputs" / "stage2"
    / "nontechnical" / "task_2_4"
)

PREDICTION_DIR = OUTPUT_DIR / "predictions"

MODEL_DIR = OUTPUT_DIR / "models"

TEMP_DIR = OUTPUT_DIR / "duckdb_temp"

CATBOOST_METRICS = (
    ROOT / "outputs" / "stage2" / "nontechnical"
    / "task_2_3" / "catboost_monthly_metrics.csv"
)

FOLDS = common.FOLDS

CATEGORICAL = common.CATEGORICAL

PARAMETERS = {
    "n_estimators": 300,
    "max_depth": 7,
    "learning_rate": 0.05,
    "objective": "reg:absoluteerror",
    "eval_metric": "mae",
    "tree_method": "hist",
    "enable_categorical": True,
    "max_bin": 256,
    "n_jobs": 4,
    "random_state": 42,
    "device": "cpu",
}


# ==========================================================
# DATABASE CONNECTION
# ==========================================================

def connect():

    con = duckdb.connect()

    con.execute("SET memory_limit='2GB'")

    con.execute("SET threads=1")

    con.execute("SET preserve_insertion_order=false")

    con.execute(
        f"SET temp_directory="
        f"{common.quote(TEMP_DIR.as_posix())}"
    )

    return con


# ==========================================================
# CATEGORICAL FEATURE PREPARATION
# ==========================================================

def encode_categories(X, mappings=None):

    X = X.copy()

    if mappings is None:

        mappings = {}

        for column in CATEGORICAL:

            mappings[column] = sorted(
                X[column].dropna().unique().tolist()
            )

    for column in CATEGORICAL:

        # Explicitly convert previously unseen categories
        # to missing values before categorical encoding.
        #
        # This prevents the Pandas4Warning and preserves
        # training-only category mappings.

        values = X[column].where(
            X[column].isin(mappings[column])
        )

        X[column] = pd.Categorical(
            values,
            categories=mappings[column]
        )

    return X, mappings


# ==========================================================
# LOAD CATBOOST REFERENCE METRICS
# ==========================================================

def load_catboost_reference():

    reference = {}

    with CATBOOST_METRICS.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            if row["wape_pct"]:

                reference[row["month"]] = float(
                    row["wape_pct"]
                )

    return reference


# ==========================================================
# FULL-MONTH PREDICTION
# ==========================================================

def predict_month(
    con,
    model,
    month,
    features,
    mappings,
    expected_rows
):

    source = common.read_expression(
        common.feature_path(month)
    )

    output_path = (
        PREDICTION_DIR / f"{month}_xgboost.parquet"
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
        f"SELECT * FROM {source}"
    )

    try:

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

            X, _ = encode_categories(
                X,
                mappings
            )

            prediction = np.maximum(
                model.predict(X).astype(np.float64),
                0.0
            )

            if not np.isfinite(prediction).all():

                raise RuntimeError(
                    "Non-finite predictions detected."
                )

            actual = frame["actual_target"].to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            valid = np.isfinite(actual)

            error = (
                actual[valid] - prediction[valid]
            )

            rows += len(frame)

            scored_rows += int(
                valid.sum()
            )

            actual_sum += float(
                actual[valid].sum()
            )

            pred_sum += float(
                prediction[valid].sum()
            )

            abs_error += float(
                np.abs(error).sum()
            )

            sq_error += float(
                np.square(error).sum()
            )

            predictions = pd.DataFrame({

                "METER_CODE":
                    frame["METER_CODE"],

                "INTERVAL_END_TIME":
                    frame["INTERVAL_END_TIME"],

                "actual_target":
                    actual,

                "prediction":
                    prediction,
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

                print(
                    f"Predicted rows: {rows:,}"
                )

    finally:

        if writer is not None:

            writer.close()

    # ======================================================
    # PREDICTION VALIDATION
    # ======================================================

    if rows != expected_rows:

        raise RuntimeError(
            "Prediction row-count mismatch."
        )

    if month == "2026-10":

        if scored_rows != 0:

            raise RuntimeError(
                "October target leakage."
            )

    elif scored_rows != rows:

        raise RuntimeError(
            "Historical label coverage mismatch."
        )

    temp_path.replace(output_path)

    return {

        "month": month,

        "model": "XGBoost",

        "prediction_rows": rows,

        "scored_rows": scored_rows,

        "actual_sum": actual_sum,

        "pred_sum": pred_sum,

        "abs_error": abs_error,

        "sq_error": sq_error,

        "wape_pct": (

            100 * abs_error / actual_sum

            if actual_sum > 0

            else None
        ),

        "mae": (

            abs_error / scored_rows

            if scored_rows

            else None
        ),

        "rmse": (

            math.sqrt(sq_error / scored_rows)

            if scored_rows

            else None
        ),

        "bias_pct": (

            100 * (
                pred_sum - actual_sum
            ) / actual_sum

            if actual_sum > 0

            else None
        ),
    }


# ==========================================================
# TRAIN AND EVALUATE ONE FOLD
# ==========================================================

def run_fold(
    con,
    month,
    benchmarks,
    catboost_reference
):

    print(f"\n{'=' * 60}")

    print(
        f"XGBOOST FORECAST FOLD: {month}"
    )

    print(f"{'=' * 60}")

    # Verify exact baseline evaluation keys.

    expected_rows = common.verify_keys(
        con,
        month
    )

    # Retrieve the same features used by CatBoost.

    features = common.get_features(
        con,
        month
    )

    # Retrieve the same deterministic training sample.

    X_train, y_train = common.load_training_data(
        con,
        month,
        features
    )

    training_rows = len(X_train)

    X_train, mappings = encode_categories(
        X_train
    )

    # ======================================================
    # MODEL TRAINING
    # ======================================================

    model = xgb.XGBRegressor(
        **PARAMETERS
    )

    print("\n--- TRAINING XGBOOST ---")

    model.fit(

        X_train,

        y_train,

        eval_set=[
            (X_train, y_train)
        ],

        verbose=50
    )

    del X_train, y_train

    gc.collect()

    # ======================================================
    # SAVE TRAINED MODEL
    # ======================================================

    model_path = (
        MODEL_DIR / f"{month}_xgboost.ubj"
    )

    model.save_model(
        str(model_path)
    )

    # Save feature order, categorical mappings
    # and model configuration for reproducibility.

    metadata_path = (
        MODEL_DIR / f"{month}_preprocessing.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            {

                "features":
                    features,

                "category_mappings":
                    mappings,

                "parameters":
                    PARAMETERS,
            },

            file,

            indent=2
        )

    # ======================================================
    # FEATURE IMPORTANCE
    # ======================================================

    importance = pd.DataFrame({

        "feature":
            features,

        "importance":
            model.feature_importances_,
    })

    importance.sort_values(

        "importance",

        ascending=False

    ).to_csv(

        OUTPUT_DIR
        / f"{month}_feature_importance.csv",

        index=False
    )

    # ======================================================
    # MONTHLY FORECASTING
    # ======================================================

    print("\n--- FULL-MONTH PREDICTION ---")

    result = predict_month(

        con,

        model,

        month,

        features,

        mappings,

        expected_rows
    )

    result["training_rows"] = training_rows

    result["B8_wape_pct"] = None

    result["CatBoost_wape_pct"] = None

    result["improvement_vs_B8_pp"] = None

    result["improvement_vs_CatBoost_pp"] = None

    # ======================================================
    # BASELINE AND CATBOOST COMPARISON
    # ======================================================

    if month in benchmarks:

        reference = benchmarks[month]

        if result["scored_rows"] != int(
            reference["rows"]
        ):

            raise RuntimeError(
                "Scored row-count mismatch."
            )

        if not math.isclose(

            result["actual_sum"],

            float(reference["actual_sum"]),

            rel_tol=1e-7,

            abs_tol=0.1
        ):

            raise RuntimeError(
                "Actual demand sum mismatch."
            )

        b8 = float(
            reference["corrected_wape_pct"]
        )

        catboost = catboost_reference[month]

        wape = result["wape_pct"]

        result["B8_wape_pct"] = b8

        result["CatBoost_wape_pct"] = catboost

        result["improvement_vs_B8_pp"] = (
            b8 - wape
        )

        result["improvement_vs_CatBoost_pp"] = (
            catboost - wape
        )

        print("\n--- EVALUATION RESULTS ---")

        print(
            f"XGBoost WAPE : {wape:.4f}%"
        )

        print(
            f"B8 WAPE      : {b8:.4f}%"
        )

        print(
            f"CatBoost WAPE: {catboost:.4f}%"
        )

        print(
            f"MAE          : "
            f"{result['mae']:.6f}"
        )

        print(
            f"RMSE         : "
            f"{result['rmse']:.6f}"
        )

        print(
            f"Bias         : "
            f"{result['bias_pct']:.4f}%"
        )

        print(

            f"Improvement vs B8      : "

            f"{b8 - wape:.4f} pp"
        )

        print(

            f"Improvement vs CatBoost: "

            f"{catboost - wape:.4f} pp"
        )

    else:

        print("October forecast: UNSCORED")

    print(

        f"Total predictions: "

        f"{result['prediction_rows']:,}"
    )

    print("Fold validation: PASS")

    del model

    gc.collect()

    return result


# ==========================================================
# CONSOLIDATE SAVED EXPERIMENTS
# ==========================================================

def consolidate(benchmarks):

    rows = []

    for month in FOLDS:

        path = (
            OUTPUT_DIR / f"{month}_metrics.csv"
        )

        with path.open(

            newline="",

            encoding="utf-8"

        ) as file:

            rows.append(
                next(csv.DictReader(file))
            )

    # Save consolidated monthly results.

    common.write_report(

        OUTPUT_DIR
        / "xgboost_monthly_metrics.csv",

        rows
    )

    # Development and overall scored periods.

    groups = {

        "development":
            FOLDS[:3],

        "all_scored_months":
            FOLDS[:5],
    }

    pooled = []

    for name, months in groups.items():

        selected = [

            row for row in rows

            if row["month"] in months
        ]

        actual_sum = sum(

            float(row["actual_sum"])

            for row in selected
        )

        abs_error = sum(

            float(row["abs_error"])

            for row in selected
        )

        scored_rows = sum(

            int(row["scored_rows"])

            for row in selected
        )

        baseline_error = sum(

            float(benchmarks[m]["abs_error"])

            for m in months
        )

        baseline_wape = (
            100 * baseline_error / actual_sum
        )

        model_wape = (
            100 * abs_error / actual_sum
        )

        pooled.append({

            "group": name,

            "model": "XGBoost",

            "rows": scored_rows,

            "wape_pct": model_wape,

            "mae": abs_error / scored_rows,

            "B8_wape_pct": baseline_wape,

            "improvement_pp":
                baseline_wape - model_wape,
        })

        print(

            f"{name}: "

            f"XGBoost={model_wape:.4f}%, "

            f"B8={baseline_wape:.4f}%"
        )

    common.write_report(

        OUTPUT_DIR
        / "xgboost_pooled_metrics.csv",

        pooled
    )

    print(
        "XGBoost consolidation complete."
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

        MODEL_DIR,

        TEMP_DIR,
    ]:

        directory.mkdir(

            parents=True,

            exist_ok=True
        )

    benchmarks = common.load_benchmarks()

    # Consolidation-only mode avoids retraining.

    if args.consolidate:

        consolidate(benchmarks)

        return

    catboost_reference = (
        load_catboost_reference()
    )

    print(
        "--- STAGE 2 NON-TECHNICAL TASK 2.4 ---"
    )

    print("Model: XGBoost")

    print(

        f"Training limit: "

        f"{common.TRAIN_LIMIT:,}"
    )

    print("Execution device: CPU")

    con = connect()

    months = (

        FOLDS

        if args.month == "all"

        else [args.month]
    )

    try:

        for month in months:

            result = run_fold(

                con,

                month,

                benchmarks,

                catboost_reference
            )

            common.write_report(

                OUTPUT_DIR
                / f"{month}_metrics.csv",

                [result]
            )

        if args.month == "all":

            consolidate(benchmarks)

        print(
            "\n--- XGBOOST EXPERIMENT COMPLETE ---"
        )

    finally:

        con.close()


if __name__ == "__main__":

    main()
