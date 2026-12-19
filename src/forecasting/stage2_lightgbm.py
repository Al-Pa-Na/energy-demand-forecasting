
import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/processed/stage2")

FEATURE_DIR = ROOT / "model_ready"
MODEL_DIR = ROOT / "lightgbm/models"
PRED_DIR = ROOT / "lightgbm/predictions"

REPORT_DIRECT = Path(
    "outputs/stage2/technical/task_1_3"
)

REPORT_RESIDUAL = Path(
    "outputs/stage2/technical/task_1_4"
)

MANIFEST = Path(
    "outputs/stage2/technical/task_1_1/"
    "model_feature_manifest.csv"
)

ANCHOR_POLICY = Path(
    "outputs/stage2/technical/task_1_2/"
    "anchor_selection_policy.csv"
)

MONTHS = [
    "2025-11", "2025-12",
    "2026-01", "2026-02", "2026-03",
    "2026-04", "2026-05", "2026-06",
    "2026-07", "2026-08", "2026-09",
    "2026-10"
]

FOLDS = MONTHS[6:]

DEVELOPMENT = [
    "2026-05", "2026-06", "2026-07"
]

VALIDATION = [
    "2026-08", "2026-09"
]

SCORED = DEVELOPMENT + VALIDATION

EXPECTED_ROWS = dict(zip(
    MONTHS,
    [
        3435357, 3464371, 3590374, 3181989,
        3558285, 3528283, 3678110, 3540233,
        3650381, 3679329, 2577159, 3771493
    ]
))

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

MODELS = {
    "LightGBMDirect": "pred_direct",
    "LightGBMResidual": "pred_residual",
    "LightGBMLogRatio": "pred_log_ratio",
    "SelectedAnchor": "anchor_prediction",
}

TRAIN_LIMIT = 400_000
ITERATIONS = 250
THREADS = 2
SEED = 42

PARAMS = {
    "objective": "regression_l1",
    "metric": "mae",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 9,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "max_bin": 127,
    "histogram_pool_size": 256,
    "force_col_wise": True,
    "deterministic": True,
    "num_threads": THREADS,
    "seed": SEED,
    "verbosity": -1,
}


# ============================================================
# UTILITIES
# ============================================================

def quote(name):
    return '"' + str(name).replace('"', '""') + '"'


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def connect():

    con = duckdb.connect()

    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=1")
    con.execute("SET preserve_insertion_order=false")

    temp = ROOT / "lightgbm/_duckdb_temp"
    temp.mkdir(parents=True, exist_ok=True)

    con.execute(
        f"SET temp_directory="
        f"{literal(temp.resolve().as_posix())}"
    )

    return con


def feature_file(month):

    path = FEATURE_DIR / f"{month}_model_features.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def parquet(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    return (
        f"read_parquet("
        f"{literal(path.resolve().as_posix())})"
    )


def prediction_file(month):
    return PRED_DIR / f"{month}_lightgbm_predictions.parquet"


def read_csv(path):

    with Path(path).open(
        newline="", encoding="utf-8"
    ) as f:

        return list(csv.DictReader(f))


def write_csv(path, rows):

    if not rows:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def load_configuration():

    manifest = read_csv(MANIFEST)

    features = [
        r["feature"]

        for r in manifest

        if int(r["default_model"]) == 1
    ]

    categories = [
        r["feature"]

        for r in manifest

        if int(r["categorical"]) == 1

        and int(r["default_model"]) == 1
    ]

    forbidden = {
        "actual_target",
        "Int-kWh-I",
        "INTERVAL_END_TIME",
        "forecast_origin",
        "METER_CODE",
    }

    assert not forbidden.intersection(features)

    assert len(features) == len(set(features))

    features.append("active_anchor")

    policy = {
        r["forecast_month"]: r

        for r in read_csv(ANCHOR_POLICY)
    }

    for month in FOLDS:

        assert month in policy

        anchor = policy[month]["selected_anchor"]

        assert anchor in {
            "anchor_seed",
            "anchor_support_shrink",
            "anchor_recent_adaptive",
            "anchor_multiscale",
        }

        selection_months = (
            policy[month]["selection_months"]
        )

        if selection_months != "predefined_seed":

            for selected_month in selection_months.split(";"):

                assert selected_month in DEVELOPMENT
                assert selected_month < month

    return features, categories, policy


def prepare_features(frame, features, categories):

    X = frame[features].copy()

    category_set = set(categories)

    for column in features:

        if column in category_set:

            X[column] = (
                X[column]
                .fillna(-1)
                .astype("int32")
            )

        else:

            X[column] = X[column].astype("float32")

            X[column] = X[column].replace(
                [np.inf, -np.inf], np.nan
            )

    return X


def select_features(features, anchor):

    columns = [
        quote(c)
        for c in features
        if c != "active_anchor"
    ]

    columns.append(
        f"{quote(anchor)} AS active_anchor"
    )

    return ", ".join(columns)


# ============================================================
# CHRONOLOGICAL TRAINING SAMPLE
# ============================================================

def load_training(month, features, categories, anchor):

    training_months = [
        m for m in MONTHS if m < month
    ]

    assert training_months

    total_available = sum(
        EXPECTED_ROWS[m]
        for m in training_months
    )

    sample_fraction = min(
        1.0,
        TRAIN_LIMIT / total_available
    )

    threshold = max(
        1,
        int(sample_fraction * 1_000_000)
    )

    projection = select_features(
        features, anchor
    )

    frames = []
    sample_audit = []

    con = connect()

    try:

        for training_month in training_months:

            assert training_month < month

            relation = parquet(
                feature_file(training_month)
            )

            frame = con.execute(f"""

                SELECT

                    {projection},

                    actual_target

                FROM {relation}

                WHERE actual_target IS NOT NULL

                AND isfinite(actual_target)

                AND actual_target >= 0

                AND (
                    hash(
                        METER_CODE,
                        INTERVAL_END_TIME,
                        {SEED}
                    ) % 1000000
                ) < {threshold}

            """).fetchdf()

            original_rows = EXPECTED_ROWS[training_month]

            sample_audit.append({
                "forecast_month": month,
                "training_month": training_month,
                "available_rows": original_rows,
                "sampled_rows": len(frame),
                "selected_anchor": anchor,
                "cutoff_status": "PASS",
            })

            frames.append(frame)

            print(
                f"{training_month}: "
                f"{len(frame):,} sampled rows"
            )

    finally:
        con.close()

    train = pd.concat(
        frames,
        ignore_index=True
    )

    del frames
    gc.collect()

    if len(train) > TRAIN_LIMIT:

        train = train.sample(
            n=TRAIN_LIMIT,
            random_state=SEED
        ).reset_index(drop=True)

    X = prepare_features(
        train,
        features,
        categories
    )

    y = train["actual_target"].to_numpy(
        dtype=np.float64
    )

    a = train["active_anchor"].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(y).all()
    assert np.isfinite(a).all()

    assert (y >= 0).all()
    assert (a >= 0).all()

    assert len(X) == len(y) == len(a)

    del train
    gc.collect()

    write_csv(
        REPORT_DIRECT /
        f"{month}_training_sample_audit.csv",
        sample_audit
    )

    print(f"Training rows: {len(X):,}")
    print(f"Input features: {len(features)}")

    return X, y, a, training_months


# ============================================================
# TRAIN DIRECT, RESIDUAL AND LOG-RATIO MODELS
# ============================================================

def train_models(month, X, y, a, categories):

    targets = {

        "direct": y,

        "residual": y - a,

        "log_ratio": (
            np.log1p(y) - np.log1p(a)
        ),
    }

    models = {}
    training_records = []
    importance_records = []

    dataset = lgb.Dataset(

        X,

        label=targets["direct"],

        categorical_feature=categories,

        free_raw_data=True,

        params={
            "max_bin": PARAMS["max_bin"],
            "min_data_in_leaf": PARAMS["min_data_in_leaf"],
        }
    )

    dataset.construct()

    for model_name, target in targets.items():

        print("\n" + "-" * 60)
        print(f"TRAINING LIGHTGBM: {model_name}")
        print("-" * 60)

        assert np.isfinite(target).all()

        dataset.set_label(target)

        start = time.perf_counter()

        model = lgb.train(

            PARAMS,

            dataset,

            num_boost_round=ITERATIONS,

            valid_sets=[dataset],

            valid_names=["training"],

            callbacks=[
                lgb.log_evaluation(period=50)
            ]
        )

        elapsed = time.perf_counter() - start

        model_path = (
            MODEL_DIR /
            f"{month}_{model_name}.txt"
        )

        model.save_model(str(model_path))

        models[model_name] = model

        final_train_mae = float(
            model.best_score["training"]["l1"]
        ) if "l1" in model.best_score["training"] else float(
            next(iter(model.best_score["training"].values()))
        )

        training_records.append({
            "month": month,
            "model": model_name,
            "training_rows": len(target),
            "features": X.shape[1],
            "iterations": model.current_iteration(),
            "training_target_mean": float(
                np.mean(target)
            ),
            "training_target_std": float(
                np.std(target)
            ),
            "training_objective_mae": final_train_mae,
            "training_seconds": elapsed,
            "model_file": model_path.name,
        })

        gains = model.feature_importance(
            importance_type="gain"
        )

        splits = model.feature_importance(
            importance_type="split"
        )

        for feature, gain, split in zip(
            model.feature_name(),
            gains,
            splits
        ):

            importance_records.append({
                "month": month,
                "model": model_name,
                "feature": feature,
                "importance_gain": float(gain),
                "importance_split": int(split),
            })

        print(f"Training seconds: {elapsed:.2f}")
        print(f"Saved: {model_path.name}")

        gc.collect()

    write_csv(
        REPORT_RESIDUAL /
        f"{month}_training_metrics.csv",
        training_records
    )

    write_csv(
        REPORT_RESIDUAL /
        f"{month}_feature_importance.csv",
        importance_records
    )

    del dataset
    del targets

    gc.collect()

    return models


# ============================================================
# FULL-MONTH BATCHED PREDICTION
# ============================================================

def predict_month(
    month,
    models,
    features,
    categories,
    anchor
):

    con = connect()

    projection = select_features(
        features, anchor
    )

    relation = parquet(feature_file(month))

    output = prediction_file(month)

    temporary = output.with_suffix(
        ".tmp.parquet"
    )

    temporary.unlink(missing_ok=True)

    writer = None
    total_rows = 0

    start = time.perf_counter()

    print("\n--- FULL-MONTH PREDICTION ---")

    try:

        result = con.execute(f"""

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                actual_target,

                history_category,

                {projection}

            FROM {relation}

        """)

        while True:

            frame = result.fetch_df_chunk(
                vectors_per_chunk=32
            )

            if frame.empty:
                break

            X = prepare_features(
                frame,
                features,
                categories
            )

            a = frame["active_anchor"].to_numpy(
                dtype=np.float64
            )

            assert np.isfinite(a).all()
            assert (a >= 0).all()

            direct = models["direct"].predict(
                X,
                num_threads=THREADS
            )

            residual = models["residual"].predict(
                X,
                num_threads=THREADS
            )

            log_ratio = models["log_ratio"].predict(
                X,
                num_threads=THREADS
            )

            assert np.isfinite(direct).all()
            assert np.isfinite(residual).all()
            assert np.isfinite(log_ratio).all()

            direct = np.maximum(direct, 0.0)

            residual = np.maximum(
                a + residual,
                0.0
            )

            log_prediction = (
                np.log1p(a) + log_ratio
            )

            # Guard against numerical overflow.
            # Raise an error rather than hide instability.

            assert (
                log_prediction < 700
            ).all(), "Log-ratio overflow risk"

            log_ratio_prediction = np.maximum(
                np.expm1(log_prediction),
                0.0
            )

            for values in [
                direct,
                residual,
                log_ratio_prediction
            ]:

                assert np.isfinite(values).all()
                assert (values >= 0).all()

            output_frame = pd.DataFrame({

                "METER_CODE":
                    frame["METER_CODE"],

                "INTERVAL_END_TIME":
                    frame["INTERVAL_END_TIME"],

                "actual_target":
                    frame["actual_target"].astype("float64"),

                "history_category":
                    frame["history_category"],

                "active_anchor_name":
                    anchor,

                "anchor_prediction":
                    a,

                "pred_direct":
                    direct,

                "pred_residual":
                    residual,

                "pred_log_ratio":
                    log_ratio_prediction,
            })

            table = pa.Table.from_pandas(
                output_frame,
                preserve_index=False
            )

            if writer is None:

                writer = pq.ParquetWriter(

                    temporary,

                    table.schema,

                    compression="zstd"
                )

            writer.write_table(table)

            previous_rows = total_rows

            total_rows += len(frame)

            if (
                total_rows // 500000
                > previous_rows // 500000
            ):

                print(
                    f"Predicted rows: "
                    f"{total_rows:,}"
                )

            del frame, X, table, output_frame
            del direct, residual, log_ratio
            del log_ratio_prediction, log_prediction

    finally:

        if writer is not None:
            writer.close()

        con.close()

    elapsed = time.perf_counter() - start

    assert total_rows == EXPECTED_ROWS[month]

    temporary.replace(output)

    print(f"Total forecasts: {total_rows:,}")
    print(f"Inference seconds: {elapsed:.2f}")

    write_csv(
        REPORT_RESIDUAL /
        f"{month}_inference_metrics.csv",

        [{
            "month": month,
            "forecast_rows": total_rows,
            "inference_seconds": elapsed,
            "rows_per_second": (
                total_rows / max(elapsed, 1e-9)
            ),
            "prediction_file_mb": (
                output.stat().st_size / 1024 ** 2
            ),
        }]
    )

    return output


# ============================================================
# FORECAST VALIDATION AND EVALUATION
# ============================================================

def evaluate_month(month):

    con = connect()

    rows_out = []

    try:

        relation = parquet(prediction_file(month))

        source = parquet(feature_file(month))

        invalid_conditions = " OR ".join(

            f"{quote(column)} IS NULL "

            f"OR NOT isfinite({quote(column)}) "

            f"OR {quote(column)} < 0"

            for column in MODELS.values()
        )

        (
            rows,
            unique_keys,
            labels,
            meters,
            invalid,
            null_keys,
        ) = con.execute(f"""

            SELECT

                COUNT(*),

                COUNT(DISTINCT (
                    METER_CODE,
                    INTERVAL_END_TIME
                )),

                COUNT(actual_target),

                COUNT(DISTINCT METER_CODE),

                COUNT(*) FILTER (
                    WHERE {invalid_conditions}
                ),

                COUNT(*) FILTER (
                    WHERE METER_CODE IS NULL
                       OR INTERVAL_END_TIME IS NULL
                )

            FROM {relation}

        """).fetchone()

        assert rows == EXPECTED_ROWS[month]
        assert unique_keys == rows
        assert invalid == 0
        assert null_keys == 0

        # Exact forecast-key alignment.

        missing_keys = con.execute(f"""

            SELECT COUNT(*)

            FROM (

                SELECT
                    METER_CODE,
                    INTERVAL_END_TIME

                FROM {source}

                EXCEPT

                SELECT
                    METER_CODE,
                    INTERVAL_END_TIME

                FROM {relation}
            )

        """).fetchone()[0]

        assert missing_keys == 0

        if month == "2026-10":

            assert labels == 0
            assert meters == 1387

        else:

            assert labels == rows

        print("\n--- FORECAST EVALUATION ---")

        for model, column in MODELS.items():

            if labels == 0:

                metrics = {

                    "scored_rows": 0,
                    "actual_sum": None,
                    "pred_sum": None,
                    "abs_error": None,
                    "sq_error": None,
                    "wape_pct": None,
                    "mae": None,
                    "rmse": None,
                    "bias_pct": None,
                }

                print(f"{model}: UNSCORED")

            else:

                n, actual, pred, ae, se = (
                    con.execute(f"""

                        SELECT

                            COUNT(actual_target),

                            SUM(actual_target),

                            SUM({quote(column)}),

                            SUM(ABS(
                                {quote(column)}
                                - actual_target
                            )),

                            SUM(POWER(
                                {quote(column)}
                                - actual_target,
                                2
                            ))

                        FROM {relation}

                        WHERE actual_target IS NOT NULL

                    """).fetchone()
                )

                assert n == rows
                assert actual > 0

                metrics = {

                    "scored_rows": n,
                    "actual_sum": actual,
                    "pred_sum": pred,
                    "abs_error": ae,
                    "sq_error": se,

                    "wape_pct":
                        100.0 * ae / actual,

                    "mae":
                        ae / n,

                    "rmse":
                        math.sqrt(se / n),

                    "bias_pct":
                        100.0 * (pred - actual) / actual,
                }

                print(
                    f"{model:23} "
                    f"WAPE={metrics['wape_pct']:9.4f}% "
                    f"MAE={metrics['mae']:.6f}"
                )

            reference = B8_MONTHLY.get(month)

            improvement = (

                reference - metrics["wape_pct"]

                if reference is not None

                and metrics["wape_pct"] is not None

                else None
            )

            rows_out.append({

                "month": month,

                "model": model,

                "forecast_rows": rows,

                **metrics,

                "B8_wape_pct": reference,

                "improvement_pp": improvement,
            })

        if month != "2026-10":

            source_sum = con.execute(f"""

                SELECT SUM(actual_target)
                FROM {source}

            """).fetchone()[0]

            assert math.isclose(

                source_sum,

                rows_out[0]["actual_sum"],

                rel_tol=1e-10,

                abs_tol=0.001
            )

        validation = {

            "month": month,
            "forecast_rows": rows,
            "unique_keys": unique_keys,
            "meters": meters,
            "scored_rows": labels,
            "missing_keys": missing_keys,
            "invalid_predictions": invalid,
            "null_keys": null_keys,
            "status": "PASS",
        }

        write_csv(
            REPORT_RESIDUAL /
            f"{month}_fold_validation.csv",
            [validation]
        )

        print("Exact forecast key alignment: PASS")
        print("Finite nonnegative predictions: PASS")
        print("Fold validation: PASS")

    finally:
        con.close()

    write_csv(

        REPORT_DIRECT /
        f"{month}_direct_metrics.csv",

        [
            r for r in rows_out

            if r["model"] in {
                "LightGBMDirect",
                "SelectedAnchor"
            }
        ]
    )

    write_csv(

        REPORT_RESIDUAL /
        f"{month}_lightgbm_metrics.csv",

        rows_out
    )

    return rows_out


# ============================================================
# COMPLETE CHRONOLOGICAL FOLD
# ============================================================

def run_fold(month, features, categories, policy, force):

    marker = (
        REPORT_RESIDUAL /
        f"{month}_completed.json"
    )

    anchor = policy[month]["selected_anchor"]

    configuration = {

        "month": month,

        "training_limit": TRAIN_LIMIT,

        "iterations": ITERATIONS,

        "anchor": anchor,

        "features": features,

        "categories": categories,

        "parameters": PARAMS,
    }

    if (
        not force

        and marker.exists()

        and prediction_file(month).exists()

        and (
            REPORT_RESIDUAL /
            f"{month}_lightgbm_metrics.csv"
        ).exists()

        and all(

            (
                MODEL_DIR /
                f"{month}_{name}.txt"
            ).exists()

            for name in [
                "direct", "residual", "log_ratio"
            ]
        )
    ):

        completed = json.loads(
            marker.read_text(encoding="utf-8")
        )

        if completed == configuration:

            print(
                f"{month}: already completed; skipping"
            )

            return

    marker.unlink(missing_ok=True)

    print("\n" + "=" * 65)
    print(f"LIGHTGBM FORECAST FOLD: {month}")
    print("=" * 65)

    print(f"Anchor: {anchor}")
    print(f"Forecast rows: {EXPECTED_ROWS[month]:,}")

    print("\n--- TRAINING MONTHS ---")

    X, y, a, train_months = load_training(

        month,

        features,

        categories,

        anchor
    )

    models = train_models(
        month, X, y, a, categories
    )

    del X, y, a
    gc.collect()

    predict_month(

        month,

        models,

        features,

        categories,

        anchor
    )

    del models
    gc.collect()

    evaluate_month(month)

    configuration_path = (
        MODEL_DIR /
        f"{month}_configuration.json"
    )

    configuration_path.write_text(

        json.dumps(
            {
                **configuration,
                "training_months": train_months,
            },
            indent=2
        ),

        encoding="utf-8"
    )

    marker.write_text(

        json.dumps(
            configuration,
            indent=2
        ),

        encoding="utf-8"
    )

    print(f"\n{month}: COMPLETED")


# ============================================================
# POOLED RESULTS
# ============================================================

def consolidate():

    records = []

    numeric_fields = [
        "actual_sum",
        "pred_sum",
        "abs_error",
        "sq_error",
        "wape_pct",
        "mae",
        "rmse",
        "bias_pct",
        "B8_wape_pct",
        "improvement_pp",
    ]

    for month in FOLDS:

        marker = (
            REPORT_RESIDUAL /
            f"{month}_completed.json"
        )

        if not marker.exists():
            raise RuntimeError(
                f"Incomplete fold: {month}"
            )

        path = (
            REPORT_RESIDUAL /
            f"{month}_lightgbm_metrics.csv"
        )

        for row in read_csv(path):

            row["forecast_rows"] = int(
                row["forecast_rows"]
            )

            row["scored_rows"] = int(
                row["scored_rows"]
            )

            for field in numeric_fields:

                row[field] = (
                    float(row[field])

                    if row[field] not in {"", None}

                    else None
                )

            records.append(row)

    write_csv(

        REPORT_RESIDUAL /
        "lightgbm_monthly_metrics.csv",

        records
    )

    write_csv(

        REPORT_DIRECT /
        "lightgbm_direct_monthly_metrics.csv",

        [
            r for r in records

            if r["model"] in {
                "LightGBMDirect",
                "SelectedAnchor"
            }
        ]
    )

    pooled = []

    groups = {

        "development": DEVELOPMENT,

        "validation": VALIDATION,

        "all_scored_months": SCORED,
    }

    for group, months in groups.items():

        for model in MODELS:

            selected = [

                r for r in records

                if r["month"] in months

                and r["model"] == model
            ]

            assert len(selected) == len(months)

            n = sum(
                r["scored_rows"]
                for r in selected
            )

            actual = sum(
                r["actual_sum"]
                for r in selected
            )

            pred = sum(
                r["pred_sum"]
                for r in selected
            )

            ae = sum(
                r["abs_error"]
                for r in selected
            )

            se = sum(
                r["sq_error"]
                for r in selected
            )

            assert n == sum(
                EXPECTED_ROWS[m]
                for m in months
            )

            if group == "all_scored_months":

                assert math.isclose(

                    actual,

                    20906788.8,

                    rel_tol=1e-8,

                    abs_tol=0.01
                )

            wape = 100.0 * ae / actual

            reference = B8_POOLED.get(group)

            pooled.append({

                "group": group,
                "model": model,
                "scored_rows": n,
                "actual_sum": actual,
                "pred_sum": pred,
                "abs_error": ae,
                "sq_error": se,
                "wape_pct": wape,
                "mae": ae / n,
                "rmse": math.sqrt(se / n),
                "bias_pct": (
                    100 * (pred - actual) / actual
                ),
                "B8_wape_pct": reference,
                "improvement_pp": (

                    reference - wape

                    if reference is not None

                    else None
                ),
            })

    for row in pooled:

        anchor_reference = next(

            r["wape_pct"]

            for r in pooled

            if r["group"] == row["group"]

            and r["model"] == "SelectedAnchor"
        )

        row["anchor_wape_pct"] = anchor_reference

        row["improvement_vs_anchor_pp"] = (

            anchor_reference - row["wape_pct"]
        )

    write_csv(

        REPORT_RESIDUAL /
        "lightgbm_pooled_metrics.csv",

        pooled
    )

    write_csv(

        REPORT_DIRECT /
        "lightgbm_direct_pooled_metrics.csv",

        [
            r for r in pooled

            if r["model"] in {
                "LightGBMDirect",
                "SelectedAnchor"
            }
        ]
    )

    print("\n--- FINAL POOLED RESULTS ---")

    table = pd.DataFrame(pooled)

    print(

        table[[
            "group",
            "model",
            "wape_pct",
            "mae",
            "bias_pct",
            "improvement_pp",
            "improvement_vs_anchor_pp"
        ]].to_string(index=False)
    )

    development_candidates = [

        r for r in pooled

        if r["group"] == "development"

        and r["model"] != "SelectedAnchor"
    ]

    winner = min(

        development_candidates,

        key=lambda r: r["wape_pct"]
    )

    write_csv(

        REPORT_RESIDUAL /
        "development_model_candidate.csv",

        [{

            "model": winner["model"],

            "selection_period": "May-July 2026",

            "development_wape_pct":
                winner["wape_pct"],

            "improvement_vs_B8_pp":
                winner["improvement_pp"],

            "improvement_vs_anchor_pp":
                winner["improvement_vs_anchor_pp"],

            "status":
                "candidate_not_final_model",
        }]
    )

    print("\n--- DEVELOPMENT MODEL CANDIDATE ---")

    print(winner["model"])

    print(
        f"Development WAPE: "
        f"{winner['wape_pct']:.4f}%"
    )

    print("\n--- FINAL VALIDATION ---")

    print("Completed forecasting folds: 6")
    print("Scored observations: 17,125,212")
    print("Saved LightGBM models: 18")
    print("Saved prediction files: 6")
    print("October predictions: 3,771,493")
    print("October remains UNSCORED")
    print("Pooled metric validation: PASS")

    print("\nTASK 1.3: COMPLETE")
    print("TASK 1.4: COMPLETE")


# ============================================================
# MAIN
# ============================================================

def main():

    global TRAIN_LIMIT, ITERATIONS

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--month",

        choices=FOLDS + ["all"],

        default="all"
    )

    parser.add_argument(

        "--train-limit",

        type=int,

        default=TRAIN_LIMIT
    )

    parser.add_argument(

        "--iterations",

        type=int,

        default=ITERATIONS
    )

    parser.add_argument(

        "--consolidate",

        action="store_true"
    )

    parser.add_argument(

        "--force",

        action="store_true"
    )

    args = parser.parse_args()

    TRAIN_LIMIT = args.train_limit
    ITERATIONS = args.iterations

    assert TRAIN_LIMIT > 0
    assert ITERATIONS > 0

    for path in [

        MODEL_DIR,

        PRED_DIR,

        REPORT_DIRECT,

        REPORT_RESIDUAL
    ]:

        path.mkdir(
            parents=True,
            exist_ok=True
        )

    print("--- STAGE 2 TECHNICAL BATCH 2 ---")
    print("Task 1.3: Direct LightGBM")
    print("Task 1.4: Residual and log-ratio LightGBM")

    print(f"Training limit: {TRAIN_LIMIT:,}")
    print(f"Iterations: {ITERATIONS}")
    print(f"Training threads: {THREADS}")
    print("Execution device: CPU")

    if args.consolidate:

        consolidate()

        return

    features, categories, policy = (
        load_configuration()
    )

    print(f"Features: {len(features)}")
    print(f"Categorical features: {len(categories)}")

    months = (
        FOLDS
        if args.month == "all"
        else [args.month]
    )

    for month in months:

        run_fold(

            month,

            features,

            categories,

            policy,

            args.force
        )

    if args.month == "all":

        consolidate()

        print("\n--- TECHNICAL BATCH 2 COMPLETE ---")


if __name__ == "__main__":
    main()
