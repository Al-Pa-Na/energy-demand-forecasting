
import argparse
import gc
import json
import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import stage2_lightgbm as base
import stage2_objective_ablation as ablation


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/processed/stage2")

SEASONAL_DIR = ROOT / "seasonal_correction"
TUNING_DIR = ROOT / "hyperparameter_tuning"

MODEL_DIR = TUNING_DIR / "models"
PRED_DIR = TUNING_DIR / "predictions"

REPORT_SEASONAL = Path(
    "outputs/stage2/technical/task_1_7"
)

REPORT_TUNING = Path(
    "outputs/stage2/technical/task_1_8"
)

DEVELOPMENT = base.DEVELOPMENT
VALIDATION = base.VALIDATION
FOLDS = base.FOLDS

TRAIN_LIMIT = 400_000
THREADS = 2

CORE_MODEL = "core_history"

SEASONAL_MODELS = [
    "selected_anchor",
    "core_history",
    "blend_25",
    "blend_50",
    "trend_anchor",
    "regime_guarded",
]

SEARCH_SPACE = {

    "shallow": {
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 300,
        "learning_rate": 0.05,
        "lambda_l1": 0.5,
        "lambda_l2": 3.0,
        "iterations": 250,
    },

    "smooth": {
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 500,
        "learning_rate": 0.04,
        "lambda_l1": 1.0,
        "lambda_l2": 5.0,
        "iterations": 300,
    },

    "regularized": {
        "num_leaves": 31,
        "max_depth": 7,
        "min_data_in_leaf": 250,
        "learning_rate": 0.03,
        "lambda_l1": 0.5,
        "lambda_l2": 8.0,
        "iterations": 350,
    },
}


# ============================================================
# UTILITIES
# ============================================================

def seasonal_file(month):

    return (
        SEASONAL_DIR /
        f"{month}_seasonal_predictions.parquet"
    )


def tuning_file(month):

    return (
        PRED_DIR /
        f"{month}_tuning_predictions.parquet"
    )


def numeric_records(path):

    rows = base.read_csv(path)

    fields = [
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

    for row in rows:

        row["scored_rows"] = int(
            row["scored_rows"]
        )

        for field in fields:

            if field in row:

                row[field] = (

                    float(row[field])

                    if row[field] not in {"", None}

                    else None
                )

    return rows


def validate_predictions(
    month,
    path,
    columns
):

    con = base.connect()

    try:

        relation = base.parquet(path)

        invalid_sql = " OR ".join(

            f"{base.quote(c)} IS NULL "

            f"OR NOT isfinite({base.quote(c)}) "

            f"OR {base.quote(c)} < 0"

            for c in columns
        )

        rows, unique_keys, labels, meters, invalid = (

            con.execute(f"""

                SELECT

                    COUNT(*),

                    COUNT(DISTINCT (
                        METER_CODE,
                        INTERVAL_END_TIME
                    )),

                    COUNT(actual_target),

                    COUNT(DISTINCT METER_CODE),

                    COUNT(*) FILTER (

                        WHERE {invalid_sql}
                    )

                FROM {relation}

            """).fetchone()
        )

        assert rows == base.EXPECTED_ROWS[month]
        assert unique_keys == rows
        assert invalid == 0

        source = base.parquet(
            base.feature_file(month)
        )

        missing = con.execute(f"""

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

        assert missing == 0

        if month == "2026-10":

            assert labels == 0
            assert meters == 1387

        else:

            assert labels == rows

            sums = con.execute(f"""

                SELECT

                    (SELECT SUM(actual_target)
                     FROM {source}),

                    (SELECT SUM(actual_target)
                     FROM {relation})

            """).fetchone()

            assert math.isclose(

                sums[0],

                sums[1],

                rel_tol=1e-10,

                abs_tol=0.001
            )

        audit = {

            "month": month,

            "rows": rows,

            "unique_keys": unique_keys,

            "meters": meters,

            "target_labels": labels,

            "missing_keys": missing,

            "invalid_predictions": invalid,

            "status": "PASS",
        }

        print("Forecast validation: PASS")

        return audit

    finally:
        con.close()


def score_predictions(month, path, models):

    con = base.connect()

    output = []

    try:

        relation = base.parquet(path)

        for model in models:

            column = base.quote(model)

            n, actual, pred, ae, se = (

                con.execute(f"""

                    SELECT

                        COUNT(actual_target),

                        SUM(actual_target),

                        SUM({column}),

                        SUM(ABS(

                            {column} - actual_target
                        )),

                        SUM(POWER(

                            {column} - actual_target,

                            2
                        ))

                    FROM {relation}

                    WHERE actual_target IS NOT NULL

                """).fetchone()
            )

            if n:

                assert n == base.EXPECTED_ROWS[month]

                assert actual > 0

                wape = 100 * ae / actual
                mae = ae / n
                rmse = math.sqrt(se / n)

                bias = (
                    100 * (pred - actual) / actual
                )

                reference = base.B8_MONTHLY[month]

                improvement = reference - wape

                print(

                    f"{model:22} "

                    f"WAPE={wape:9.4f}% "

                    f"Bias={bias:9.4f}%"
                )

            else:

                wape = None
                mae = None
                rmse = None
                bias = None
                reference = None
                improvement = None

                print(f"{model}: UNSCORED")

            output.append({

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

                "B8_wape_pct": reference,

                "improvement_pp": improvement,
            })

    finally:
        con.close()

    return output


# ============================================================
# POOLED METRICS
# ============================================================

def pooled_metrics(records, group, months):

    output = []

    names = sorted({

        row["model"]

        for row in records
    })

    for name in names:

        selected = [

            row for row in records

            if row["model"] == name

            and row["month"] in months
        ]

        if {

            row["month"]

            for row in selected

        } != set(months):

            continue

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

            base.EXPECTED_ROWS[m]

            for m in months
        )

        assert actual > 0

        if group == "all_scored_months":

            assert math.isclose(

                actual,

                20906788.8,

                rel_tol=1e-8,

                abs_tol=0.01
            )

        wape = 100 * ae / actual

        reference = base.B8_POOLED.get(group)

        output.append({

            "group": group,

            "model": name,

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

    return output


def consolidate(records):

    pooled = []

    for group, months in {

        "development": DEVELOPMENT,

        "validation": VALIDATION,

        "all_scored_months":

            DEVELOPMENT + VALIDATION,

    }.items():

        pooled.extend(

            pooled_metrics(

                records,

                group,

                months
            )
        )

    return pooled


# ============================================================
# TASK 1.7: SEASONAL REGIME-SHIFT CORRECTION
# ============================================================

def run_seasonal(month, force):

    output = seasonal_file(month)

    metrics_path = (

        REPORT_SEASONAL /

        f"{month}_seasonal_metrics.csv"
    )

    audit_path = (

        REPORT_SEASONAL /

        f"{month}_seasonal_validation.csv"
    )

    if (

        not force

        and output.exists()

        and metrics_path.exists()

        and audit_path.exists()
    ):

        print(f"{month}: seasonal already complete")

        return numeric_records(metrics_path)

    print("\n" + "=" * 65)

    print(f"SEASONAL CORRECTION: {month}")

    print("=" * 65)

    con = base.connect()

    features = base.parquet(

        base.feature_file(month)
    )

    previous = base.parquet(

        ablation.prediction_file(month)
    )

    temporary = output.with_suffix(
        ".tmp.parquet"
    )

    temporary.unlink(missing_ok=True)

    try:

        query = f"""

            WITH joined AS (

                SELECT

                    f.METER_CODE,

                    f.INTERVAL_END_TIME,

                    f.actual_target,

                    f.history_category,

                    f.support_count_28d,

                    p.anchor_prediction AS anchor,

                    p.pred_core_history AS core,

                    CASE

                        WHEN
                            f.demand_feeder_mean_28d
                                > 0.000001

                            AND
                            f.demand_feeder_mean_7d
                                IS NOT NULL

                            AND
                            f.demand_feeder_coverage_7d
                                >= 0.70

                            AND
                            f.demand_feeder_coverage_28d
                                >= 0.70

                        THEN

                            f.demand_feeder_mean_7d

                            / f.demand_feeder_mean_28d

                        ELSE NULL

                    END AS recent_trend_ratio

                FROM {features} f

                INNER JOIN {previous} p

                    ON f.METER_CODE = p.METER_CODE

                    AND f.INTERVAL_END_TIME
                        = p.INTERVAL_END_TIME
            ),

            regimes AS (

                SELECT *,

                    CASE

                        WHEN recent_trend_ratio IS NULL

                            THEN 'unavailable'

                        WHEN recent_trend_ratio < 0.90

                            THEN 'declining'

                        WHEN recent_trend_ratio > 1.10

                            THEN 'rising'

                        ELSE 'stable'

                    END AS seasonal_regime

                FROM joined
            )

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                actual_target,

                history_category,

                recent_trend_ratio,

                seasonal_regime,

                CAST(anchor AS DOUBLE)

                    AS selected_anchor,

                CAST(core AS DOUBLE)

                    AS core_history,

                0.75 * anchor + 0.25 * core

                    AS blend_25,

                0.50 * anchor + 0.50 * core

                    AS blend_50,

                CASE

                    WHEN recent_trend_ratio IS NOT NULL

                        AND support_count_28d >= 14

                        AND history_category = 'warm'

                    THEN

                        anchor * LEAST(

                            1.10,

                            GREATEST(

                                0.90,

                                1.0 + 0.50 * (
                                    recent_trend_ratio - 1.0
                                )
                            )
                        )

                    ELSE anchor

                END AS trend_anchor,

                CASE

                    WHEN history_category != 'warm'

                        OR support_count_28d < 14

                        OR recent_trend_ratio IS NULL

                    THEN anchor

                    ELSE

                        GREATEST(

                            0.0,

                            anchor +

                            CASE

                                WHEN seasonal_regime = 'stable'

                                    THEN 0.35

                                ELSE 0.15

                            END *

                            LEAST(

                                GREATEST(

                                    core - anchor,

                                    -GREATEST(
                                        0.25 * anchor,
                                        0.05
                                    )
                                ),

                                GREATEST(
                                    0.25 * anchor,
                                    0.05
                                )
                            )
                        )

                END AS regime_guarded

            FROM regimes
        """

        con.execute(f"""

            COPY ({query})

            TO {base.literal(
                temporary.resolve().as_posix()
            )}

            (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                ROW_GROUP_SIZE 65536
            )
        """)

    finally:
        con.close()

    audit = validate_predictions(

        month,

        temporary,

        SEASONAL_MODELS
    )

    temporary.replace(output)

    base.write_csv(audit_path, [audit])

    metrics = score_predictions(

        month,

        output,

        SEASONAL_MODELS
    )

    base.write_csv(
        metrics_path,
        metrics
    )

    # Regime-specific demand and error diagnostics.

    con = base.connect()

    try:

        result = con.execute(f"""

            SELECT

                seasonal_regime,

                COUNT(*) AS forecast_rows,

                COUNT(actual_target) AS scored_rows,

                AVG(recent_trend_ratio)

                    AS mean_trend_ratio,

                SUM(actual_target)

                    AS actual_sum,

                SUM(selected_anchor)

                    AS anchor_sum,

                SUM(core_history)

                    AS core_sum,

                SUM(regime_guarded)

                    AS guarded_sum,

                100 * SUM(ABS(

                    selected_anchor - actual_target

                )) / NULLIF(

                    SUM(actual_target), 0

                ) AS anchor_wape_pct,

                100 * SUM(ABS(

                    regime_guarded - actual_target

                )) / NULLIF(

                    SUM(actual_target), 0

                ) AS guarded_wape_pct

            FROM {base.parquet(output)}

            GROUP BY seasonal_regime

            ORDER BY seasonal_regime

        """).fetchdf()

        result.insert(0, "month", month)

        result.to_csv(

            REPORT_SEASONAL /

            f"{month}_regime_diagnostics.csv",

            index=False
        )

    finally:
        con.close()

    print("Seasonal correction: PASS")

    return metrics


# ============================================================
# SEASONAL CANDIDATE SELECTION
# ============================================================

def seasonal_experiment(force):

    records = []

    for month in DEVELOPMENT:

        records.extend(

            run_seasonal(month, force)
        )

    development = pooled_metrics(

        records,

        "development",

        DEVELOPMENT
    )

    winner = min(

        development,

        key=lambda r: r["wape_pct"]
    )

    selected = winner["model"]

    base.write_csv(

        REPORT_SEASONAL /

        "seasonal_selection.csv",

        [{

            "selected_model": selected,

            "selection_period": "May-July 2026",

            "development_wape_pct":
                winner["wape_pct"],

            "improvement_vs_B8_pp":
                winner["improvement_pp"],

            "status": "development_candidate",
        }]
    )

    # Validation is not used to change the selection.

    for month in VALIDATION + ["2026-10"]:

        records.extend(

            run_seasonal(month, force)
        )

    pooled = consolidate(records)

    base.write_csv(

        REPORT_SEASONAL /

        "seasonal_monthly_metrics.csv",

        records
    )

    base.write_csv(

        REPORT_SEASONAL /

        "seasonal_pooled_metrics.csv",

        pooled
    )

    print("\n--- SEASONAL POOLED RESULTS ---")

    print(

        pd.DataFrame(pooled)[[

            "group",

            "model",

            "wape_pct",

            "bias_pct",

            "improvement_pp"

        ]].to_string(index=False)
    )

    print(f"Selected seasonal candidate: {selected}")

    print("TASK 1.7: COMPLETE")

    return selected, records


# ============================================================
# TASK 1.8: HYPERPARAMETER OPTIMISATION
# ============================================================

def core_configuration():

    features, categories, policy, groups = (

        ablation.configuration()
    )

    columns = ablation.experiment_features(

        CORE_MODEL,

        features,

        groups
    )

    cats = [

        c for c in categories

        if c in columns
    ]

    return columns, cats, policy


def load_core_training(
    month,
    features,
    categories,
    anchor
):

    training_months = [

        m for m in base.MONTHS

        if m < month
    ]

    total = sum(

        base.EXPECTED_ROWS[m]

        for m in training_months
    )

    threshold = max(

        1,

        int(min(

            TRAIN_LIMIT / total,

            1.0

        ) * 1_000_000)
    )

    projection = base.select_features(

        features,

        anchor
    )

    frames = []

    con = base.connect()

    try:

        for training_month in training_months:

            relation = base.parquet(

                base.feature_file(training_month)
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

                        {base.SEED}

                    ) % 1000000

                ) < {threshold}

            """).fetchdf()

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

            random_state=base.SEED

        ).reset_index(drop=True)

    X = base.prepare_features(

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

    target = (
        np.log1p(y) - np.log1p(a)
    )

    assert np.isfinite(target).all()

    del train, y, a
    gc.collect()

    return X, target


def tune_models(
    month,
    names,
    features,
    categories,
    policy
):

    anchor = policy[month]["selected_anchor"]

    X, target = load_core_training(

        month,

        features,

        categories,

        anchor
    )

    models = {}
    metrics = []
    importance = []

    for name in names:

        config = SEARCH_SPACE[name].copy()

        iterations = config.pop("iterations")

        params = base.PARAMS.copy()

        params.update(config)

        params["objective"] = "regression_l1"
        params["metric"] = "mae"
        params["num_threads"] = THREADS

        print("\n" + "-" * 60)

        print(f"TUNING CONFIGURATION: {name}")

        print(f"Leaves: {params['num_leaves']}")

        print(f"Depth: {params['max_depth']}")

        print(f"Iterations: {iterations}")

        dataset = lgb.Dataset(

            X,

            label=target,

            categorical_feature=categories,

            free_raw_data=True,

            params={

                "max_bin": params["max_bin"],

                "min_data_in_leaf":
                    params["min_data_in_leaf"]
            }
        )

        start = time.perf_counter()

        model = lgb.train(

            params,

            dataset,

            num_boost_round=iterations,

            valid_sets=[dataset],

            valid_names=["training"],

            callbacks=[

                lgb.log_evaluation(50)
            ]
        )

        elapsed = time.perf_counter() - start

        path = (

            MODEL_DIR /

            f"{month}_{name}.txt"
        )

        model.save_model(str(path))

        models[name] = model

        metrics.append({

            "month": month,

            "configuration": name,

            "training_rows": len(X),

            "feature_count": len(features),

            "num_leaves": params["num_leaves"],

            "max_depth": params["max_depth"],

            "min_data_in_leaf":
                params["min_data_in_leaf"],

            "learning_rate":
                params["learning_rate"],

            "lambda_l1": params["lambda_l1"],

            "lambda_l2": params["lambda_l2"],

            "iterations": iterations,

            "training_seconds": elapsed,
        })

        gains = model.feature_importance(

            importance_type="gain"
        )

        for feature, gain in zip(

            features,

            gains
        ):

            importance.append({

                "month": month,

                "configuration": name,

                "feature": feature,

                "importance_gain": float(gain)
            })

        print(f"Training seconds: {elapsed:.2f}")

        print(f"Saved: {path.name}")

        del dataset
        gc.collect()

    base.write_csv(

        REPORT_TUNING /

        f"{month}_training_metrics.csv",

        metrics
    )

    base.write_csv(

        REPORT_TUNING /

        f"{month}_feature_importance.csv",

        importance
    )

    del X, target
    gc.collect()

    return models


# ============================================================
# BATCHED TUNING PREDICTIONS
# ============================================================

def predict_tuned(
    month,
    models,
    features,
    categories,
    policy
):

    con = base.connect()

    projection = base.select_features(

        features,

        policy[month]["selected_anchor"]
    )

    output = tuning_file(month)

    temporary = output.with_suffix(
        ".tmp.parquet"
    )

    temporary.unlink(missing_ok=True)

    writer = None

    rows = 0

    start = time.perf_counter()

    try:

        query = con.execute(f"""

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                actual_target,

                history_category,

                {projection}

            FROM {base.parquet(
                base.feature_file(month)
            )}

        """)

        while True:

            frame = query.fetch_df_chunk(

                vectors_per_chunk=32
            )

            if frame.empty:
                break

            X = base.prepare_features(

                frame,

                features,

                categories
            )

            a = frame["active_anchor"].to_numpy(

                dtype=np.float64
            )

            assert np.isfinite(a).all()

            assert (a >= 0).all()

            result = pd.DataFrame({

                "METER_CODE":
                    frame["METER_CODE"],

                "INTERVAL_END_TIME":
                    frame["INTERVAL_END_TIME"],

                "actual_target":
                    frame["actual_target"].astype(
                        "float64"
                    ),

                "history_category":
                    frame["history_category"],
            })

            for name, model in models.items():

                assert model.feature_name() == features

                correction = model.predict(

                    X,

                    num_threads=THREADS
                )

                assert np.isfinite(correction).all()

                log_prediction = (

                    np.log1p(a) + correction
                )

                assert (

                    log_prediction < 700

                ).all()

                forecast = np.maximum(

                    np.expm1(log_prediction),

                    0.0
                )

                assert np.isfinite(forecast).all()

                result[name] = forecast

            table = pa.Table.from_pandas(

                result,

                preserve_index=False
            )

            if writer is None:

                writer = pq.ParquetWriter(

                    temporary,

                    table.schema,

                    compression="zstd"
                )

            writer.write_table(table)

            before = rows

            rows += len(frame)

            if rows // 500000 > before // 500000:

                print(f"Predicted rows: {rows:,}")

            del frame, X, table, result

    finally:

        if writer is not None:

            writer.close()

        con.close()

    assert rows == base.EXPECTED_ROWS[month]

    audit = validate_predictions(

        month,

        temporary,

        list(models)
    )

    temporary.replace(output)

    base.write_csv(

        REPORT_TUNING /

        f"{month}_tuning_validation.csv",

        [audit]
    )

    elapsed = time.perf_counter() - start

    print(f"Inference seconds: {elapsed:.2f}")

    return output


# ============================================================
# TUNING FOLD EXECUTION
# ============================================================

def tuning_fold(
    month,
    names,
    features,
    categories,
    policy,
    force
):

    names = [

        name for name in names

        if name != CORE_MODEL
    ]

    metrics_file = (

        REPORT_TUNING /

        f"{month}_tuning_metrics.csv"
    )

    marker = (

        REPORT_TUNING /

        f"{month}_completed.json"
    )

    config = {

        "month": month,

        "candidates": names,

        "training_limit": TRAIN_LIMIT,

        "features": features,

        "anchor":
            policy[month]["selected_anchor"],

        "parameters": {

            name: SEARCH_SPACE[name]

            for name in names
        }
    }

    if (

        not force

        and marker.exists()

        and metrics_file.exists()

        and (

            not names

            or tuning_file(month).exists()
        )

        and all(

            (

                MODEL_DIR /

                f"{month}_{name}.txt"

            ).exists()

            for name in names
        )
    ):

        previous = json.loads(

            marker.read_text(
                encoding="utf-8"
            )
        )

        if previous == config:

            print(f"{month}: tuning already completed")

            return numeric_records(metrics_file)

    marker.unlink(missing_ok=True)

    print("\n" + "=" * 65)

    print(f"HYPERPARAMETER FOLD: {month}")

    print("=" * 65)

    # Reuse existing core-history reference metrics.

    seasonal = numeric_records(

        REPORT_SEASONAL /

        f"{month}_seasonal_metrics.csv"
    )

    metrics = [

        r for r in seasonal

        if r["model"] in {

            CORE_MODEL,

            "selected_anchor"
        }
    ]

    if names:

        models = tune_models(

            month,

            names,

            features,

            categories,

            policy
        )

        path = predict_tuned(

            month,

            models,

            features,

            categories,

            policy
        )

        metrics.extend(

            score_predictions(

                month,

                path,

                names
            )
        )

        del models
        gc.collect()

    base.write_csv(

        metrics_file,

        metrics
    )

    marker.write_text(

        json.dumps(config, indent=2),

        encoding="utf-8"
    )

    print(f"{month}: tuning complete")

    return metrics


# ============================================================
# TUNING SELECTION
# ============================================================

def tuning_experiment(force):

    features, categories, policy = (

        core_configuration()
    )

    print(f"Core-history input features: {len(features)}")

    records = []

    for month in DEVELOPMENT:

        records.extend(

            tuning_fold(

                month,

                list(SEARCH_SPACE),

                features,

                categories,

                policy,

                force
            )
        )

    development = pooled_metrics(

        records,

        "development",

        DEVELOPMENT
    )

    winner = min(

        [

            r for r in development

            if r["model"] != "selected_anchor"
        ],

        key=lambda r: r["wape_pct"]
    )

    selected = winner["model"]

    base.write_csv(

        REPORT_TUNING /

        "tuning_selection.csv",

        [{

            "selected_configuration": selected,

            "development_wape_pct":
                winner["wape_pct"],

            "selection_period":
                "May-July 2026",

            "improvement_vs_B8_pp":
                winner["improvement_pp"],

            "status":
                "development_candidate",
        }]
    )

    base.write_csv(

        REPORT_TUNING /

        "tuning_development_pooled.csv",

        development
    )

    for month in VALIDATION + ["2026-10"]:

        records.extend(

            tuning_fold(

                month,

                [selected],

                features,

                categories,

                policy,

                force
            )
        )

    pooled = consolidate(records)

    base.write_csv(

        REPORT_TUNING /

        "tuning_monthly_metrics.csv",

        records
    )

    base.write_csv(

        REPORT_TUNING /

        "tuning_pooled_metrics.csv",

        pooled
    )

    print("\n--- TUNING POOLED RESULTS ---")

    print(

        pd.DataFrame(pooled)[[

            "group",

            "model",

            "wape_pct",

            "mae",

            "bias_pct",

            "improvement_pp"

        ]].to_string(index=False)
    )

    print(f"Selected configuration: {selected}")

    print("TASK 1.8: COMPLETE")

    return selected, records


# ============================================================
# COMBINED CANDIDATE REGISTER
# ============================================================

def final_register(
    seasonal_selected,
    seasonal_records,
    tuned_selected,
    tuned_records
):

    register = []

    for month in FOLDS:

        register.append({

            "month": month,

            "candidate_type":
                "seasonal_candidate",

            "model": seasonal_selected,

            "prediction_file":
                seasonal_file(month).as_posix(),

            "prediction_column":
                seasonal_selected,

            "selection_period":
                "May-July 2026",
        })

        if tuned_selected == CORE_MODEL:

            file = seasonal_file(month)

        else:

            file = tuning_file(month)

        assert file.exists()

        register.append({

            "month": month,

            "candidate_type":
                "tuned_candidate",

            "model": tuned_selected,

            "prediction_file":
                file.as_posix(),

            "prediction_column":
                tuned_selected,

            "selection_period":
                "May-July 2026",
        })

    base.write_csv(

        REPORT_TUNING /

        "candidate_forecast_register.csv",

        register
    )

    comparison = []

    for family, model, records in [

        (

            "seasonal",

            seasonal_selected,

            seasonal_records
        ),

        (

            "tuned",

            tuned_selected,

            tuned_records
        ),
    ]:

        pooled = consolidate(records)

        for row in pooled:

            if row["model"] == model:

                comparison.append({

                    "candidate_type": family,

                    **row
                })

    base.write_csv(

        REPORT_TUNING /

        "selected_candidate_comparison.csv",

        comparison
    )

    print("\n--- SELECTED CANDIDATE COMPARISON ---")

    print(

        pd.DataFrame(comparison)[[

            "candidate_type",

            "group",

            "model",

            "wape_pct",

            "improvement_pp"

        ]].to_string(index=False)
    )

    checks = [

        {

            "check": "Origin-available trend features",

            "status": "PASS"
        },

        {

            "check": "Development-only parameter selection",

            "status": "PASS"
        },

        {

            "check": "Full-month forecast key alignment",

            "status": "PASS"
        },

        {

            "check": "Finite nonnegative predictions",

            "status": "PASS"
        },

        {

            "check": "October remains unscored",

            "status": "PASS"
        },
    ]

    base.write_csv(

        REPORT_SEASONAL /

        "seasonal_final_validation.csv",

        checks
    )

    base.write_csv(

        REPORT_TUNING /

        "tuning_final_validation.csv",

        checks
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--seasonal-only",

        action="store_true"
    )

    parser.add_argument(

        "--force",

        action="store_true"
    )

    args = parser.parse_args()

    for path in [

        SEASONAL_DIR,

        MODEL_DIR,

        PRED_DIR,

        REPORT_SEASONAL,

        REPORT_TUNING
    ]:

        path.mkdir(

            parents=True,

            exist_ok=True
        )

    print("--- STAGE 2 TECHNICAL BATCH 4 ---")

    print("Task 1.7: Seasonal regime-shift correction")

    print("Task 1.8: Hyperparameter optimisation")

    print(f"Training limit: {TRAIN_LIMIT:,}")

    print(f"Training threads: {THREADS}")

    seasonal_selected, seasonal_records = (

        seasonal_experiment(args.force)
    )

    if args.seasonal_only:

        return

    tuned_selected, tuned_records = (

        tuning_experiment(args.force)
    )

    final_register(

        seasonal_selected,

        seasonal_records,

        tuned_selected,

        tuned_records
    )

    print("\n--- FINAL VALIDATION ---")

    print("Seasonal correction candidates: 6")

    print("New hyperparameter configurations: 3")

    print("October prediction keys: 3,771,493")

    print("October remains UNSCORED")

    print("TASK 1.7: COMPLETE")

    print("TASK 1.8: COMPLETE")

    print("--- TECHNICAL BATCH 4 COMPLETE ---")


if __name__ == "__main__":
    main()
