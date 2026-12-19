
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


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/processed/stage2")

MODEL_DIR = ROOT / "objective_ablation/models"
PRED_DIR = ROOT / "objective_ablation/predictions"

OBJECTIVE_REPORT = Path(
    "outputs/stage2/technical/task_1_5"
)

ABLATION_REPORT = Path(
    "outputs/stage2/technical/task_1_6"
)

DEVELOPMENT = base.DEVELOPMENT
VALIDATION = base.VALIDATION

TRAIN_LIMIT = 400_000
ITERATIONS = 250
THREADS = 2

REFERENCE = "reference_logratio"

EXPERIMENTS = {

    "weighted_logratio": {
        "family": "objective",
        "objective": "regression_l1",
        "weighted": True,
        "exclude": [],
        "include": None,
    },

    "logratio_l2": {
        "family": "objective",
        "objective": "regression",
        "weighted": False,
        "exclude": [],
        "include": None,
    },

    "no_electrical": {
        "family": "ablation",
        "objective": "regression_l1",
        "weighted": False,
        "exclude": [
            "electrical_history"
        ],
        "include": None,
    },

    "no_external": {
        "family": "ablation",
        "objective": "regression_l1",
        "weighted": False,
        "exclude": [
            "weather_climatology",
            "fixed_calendar",
            "festival_asof"
        ],
        "include": None,
    },

    "core_history": {
        "family": "ablation",
        "objective": "regression_l1",
        "weighted": False,
        "exclude": [],
        "include": [
            "historical_demand",
            "history_support",
            "calendar",
        ],
    },
}


# ============================================================
# FEATURE CONFIGURATION
# ============================================================

def configuration():

    features, categories, policy = (
        base.load_configuration()
    )

    manifest = base.read_csv(base.MANIFEST)

    groups = {

        row["feature"]: row["group"]

        for row in manifest
    }

    groups["active_anchor"] = "anchor"

    return features, categories, policy, groups


def experiment_features(
    name,
    features,
    groups
):

    if name == REFERENCE:
        return features.copy()

    config = EXPERIMENTS[name]

    include = config["include"]
    exclude = set(config["exclude"])

    selected = []

    for feature in features:

        group = groups[feature]

        if feature == "active_anchor":

            selected.append(feature)
            continue

        if group in exclude:
            continue

        if include is not None:

            if group not in include:
                continue

        selected.append(feature)

    assert selected
    assert "active_anchor" in selected

    return selected


def save_feature_inventory(features, groups):

    inventory = []

    for name in [REFERENCE] + list(EXPERIMENTS):

        selected = experiment_features(

            name,

            features,

            groups
        )

        for feature in features:

            inventory.append({

                "experiment": name,

                "feature": feature,

                "group": groups[feature],

                "included": int(
                    feature in selected
                )
            })

    base.write_csv(

        ABLATION_REPORT /
        "feature_ablation_inventory.csv",

        inventory
    )


# ============================================================
# DETERMINISTIC TRAINING SAMPLE
# ============================================================

def load_training(
    month,
    features,
    categories,
    anchor
):

    training_months = [

        m for m in base.MONTHS
        if m < month
    ]

    available = sum(

        base.EXPECTED_ROWS[m]
        for m in training_months
    )

    fraction = min(

        1.0,

        TRAIN_LIMIT / available
    )

    threshold = max(

        1,

        int(fraction * 1_000_000)
    )

    projection = base.select_features(
        features,
        anchor
    )

    frames = []
    audits = []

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

            audits.append({

                "forecast_month": month,

                "training_month": training_month,

                "sampled_rows": len(frame),

                "cutoff_status": "PASS",
            })

            print(
                f"{training_month}: "
                f"{len(frame):,} training rows"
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

    raw_weights = 1.0 + a

    weights = raw_weights / raw_weights.mean()

    assert np.isfinite(weights).all()
    assert (weights > 0).all()

    base.write_csv(

        OBJECTIVE_REPORT /
        f"{month}_training_audit.csv",

        audits
    )

    del train, y, a, raw_weights
    gc.collect()

    return X, target, weights


# ============================================================
# REUSE EXISTING REFERENCE MODEL
# ============================================================

def load_reference(month):

    path = (
        base.MODEL_DIR /
        f"{month}_log_ratio.txt"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return lgb.Booster(
        model_file=str(path)
    )


# ============================================================
# TRAIN EXPERIMENTS
# ============================================================

def train_experiments(
    month,
    names,
    features,
    categories,
    policy,
    groups
):

    models = {
        REFERENCE: load_reference(month)
    }

    selected_features = {
        REFERENCE: features.copy()
    }

    candidates = [
        name for name in names
        if name != REFERENCE
    ]

    if not candidates:

        return models, selected_features

    anchor = policy[month]["selected_anchor"]

    print("\n--- TRAINING SAMPLE ---")

    X, target, weights = load_training(

        month,

        features,

        categories,

        anchor
    )

    training_metrics = []
    importance_records = []

    for name in candidates:

        config = EXPERIMENTS[name]

        columns = experiment_features(

            name,

            features,

            groups
        )

        selected_features[name] = columns

        cats = [
            x for x in categories
            if x in columns
        ]

        params = base.PARAMS.copy()

        params["objective"] = (
            config["objective"]
        )

        params["metric"] = "mae"
        params["num_threads"] = THREADS

        sample_weights = (

            weights

            if config["weighted"]

            else None
        )

        print("\n" + "-" * 60)

        print(f"EXPERIMENT: {name}")
        print(f"Features: {len(columns)}")
        print(f"Objective: {params['objective']}")
        print(f"Weighted: {config['weighted']}")

        dataset = lgb.Dataset(

            X[columns],

            label=target,

            weight=sample_weights,

            categorical_feature=cats,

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

            num_boost_round=ITERATIONS,

            valid_sets=[dataset],

            valid_names=["training"],

            callbacks=[
                lgb.log_evaluation(50)
            ]
        )

        elapsed = time.perf_counter() - start

        model_path = (

            MODEL_DIR /

            f"{month}_{name}.txt"
        )

        model.save_model(str(model_path))

        models[name] = model

        training_metrics.append({

            "month": month,

            "experiment": name,

            "family": config["family"],

            "objective": config["objective"],

            "weighted": config["weighted"],

            "training_rows": len(target),

            "input_features": len(columns),

            "iterations": model.current_iteration(),

            "training_seconds": elapsed,
        })

        gains = model.feature_importance(
            importance_type="gain"
        )

        for column, gain in zip(
            columns,
            gains
        ):

            importance_records.append({

                "month": month,

                "experiment": name,

                "feature": column,

                "importance_gain": float(gain)
            })

        print(f"Training seconds: {elapsed:.2f}")

        print(f"Saved: {model_path.name}")

        del dataset
        gc.collect()

    base.write_csv(

        OBJECTIVE_REPORT /
        f"{month}_experiment_training.csv",

        training_metrics
    )

    base.write_csv(

        ABLATION_REPORT /
        f"{month}_feature_importance.csv",

        importance_records
    )

    del X, target, weights
    gc.collect()

    return models, selected_features


# ============================================================
# FULL-MONTH PREDICTIONS
# ============================================================

def prediction_file(month):

    return (

        PRED_DIR /

        f"{month}_experiment_predictions.parquet"
    )


def predict_month(
    month,
    models,
    selected_features,
    features,
    categories,
    policy
):

    con = base.connect()

    anchor = policy[month]["selected_anchor"]

    projection = base.select_features(

        features,

        anchor
    )

    relation = base.parquet(
        base.feature_file(month)
    )

    output = prediction_file(month)

    temporary = output.with_suffix(
        ".tmp.parquet"
    )

    temporary.unlink(missing_ok=True)

    writer = None

    total_rows = 0

    start = time.perf_counter()

    try:

        query = con.execute(f"""

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                actual_target,

                history_category,

                {projection}

            FROM {relation}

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

            anchor_log = np.log1p(a)

            output_frame = pd.DataFrame({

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

                "anchor_prediction":
                    a,
            })

            for name, model in models.items():

                columns = selected_features[name]

                assert model.feature_name() == columns

                correction = model.predict(

                    X[columns],

                    num_threads=THREADS
                )

                assert np.isfinite(correction).all()

                log_prediction = (

                    anchor_log + correction
                )

                assert (
                    log_prediction < 700
                ).all()

                prediction = np.maximum(

                    np.expm1(log_prediction),

                    0.0
                )

                assert np.isfinite(prediction).all()

                assert (prediction >= 0).all()

                output_frame[
                    f"pred_{name}"
                ] = prediction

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
                    f"Predicted rows: {total_rows:,}"
                )

            del frame, X, table, output_frame

    finally:

        if writer is not None:

            writer.close()

        con.close()

    assert total_rows == base.EXPECTED_ROWS[month]

    temporary.replace(output)

    elapsed = time.perf_counter() - start

    base.write_csv(

        OBJECTIVE_REPORT /
        f"{month}_inference_metrics.csv",

        [{

            "month": month,

            "rows": total_rows,

            "models": len(models),

            "inference_seconds": elapsed,
        }]
    )

    print(f"Saved predictions: {total_rows:,}")

    print(f"Inference seconds: {elapsed:.2f}")


# ============================================================
# VALIDATION AND SCORING
# ============================================================

def evaluate(month, names):

    con = base.connect()

    records = []

    try:

        relation = base.parquet(
            prediction_file(month)
        )

        source = base.parquet(
            base.feature_file(month)
        )

        columns = {

            "selected_anchor":
                "anchor_prediction"
        }

        columns.update({

            name: f"pred_{name}"

            for name in names
        })

        invalid_conditions = " OR ".join(

            f"{base.quote(c)} IS NULL "

            f"OR NOT isfinite({base.quote(c)}) "

            f"OR {base.quote(c)} < 0"

            for c in columns.values()
        )

        (
            rows,
            unique_keys,
            labels,
            meters,
            invalid,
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
                )

            FROM {relation}

        """).fetchone()

        assert rows == base.EXPECTED_ROWS[month]

        assert unique_keys == rows

        assert invalid == 0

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

        print("\n--- EXPERIMENT METRICS ---")

        for name, column in columns.items():

            if name in {
                REFERENCE,
                "selected_anchor"
            }:

                family = "reference"

            else:

                family = EXPERIMENTS[name]["family"]

            n, actual_sum, pred_sum, ae, se = (

                con.execute(f"""

                    SELECT

                        COUNT(actual_target),

                        SUM(actual_target),

                        SUM({base.quote(column)}),

                        SUM(ABS(

                            {base.quote(column)}

                            - actual_target
                        )),

                        SUM(POWER(

                            {base.quote(column)}

                            - actual_target,

                            2
                        ))

                    FROM {relation}

                    WHERE actual_target IS NOT NULL

                """).fetchone()
            )

            if n:

                assert actual_sum > 0

                wape = 100 * ae / actual_sum

                mae = ae / n

                rmse = math.sqrt(se / n)

                bias = (

                    100

                    * (pred_sum - actual_sum)

                    / actual_sum
                )

                reference = base.B8_MONTHLY[month]

                improvement = reference - wape

                print(

                    f"{name:23}"

                    f"WAPE={wape:9.4f}% "

                    f"MAE={mae:.6f}"
                )

            else:

                wape = None
                mae = None
                rmse = None
                bias = None
                reference = None
                improvement = None

                print(f"{name}: UNSCORED")

            records.append({

                "month": month,

                "experiment": name,

                "family": family,

                "forecast_rows": rows,

                "scored_rows": n,

                "actual_sum": actual_sum,

                "pred_sum": pred_sum,

                "abs_error": ae,

                "sq_error": se,

                "wape_pct": wape,

                "mae": mae,

                "rmse": rmse,

                "bias_pct": bias,

                "B8_wape_pct": reference,

                "improvement_pp": improvement,
            })

        if month != "2026-10":

            original = base.read_csv(

                base.REPORT_RESIDUAL /

                f"{month}_lightgbm_metrics.csv"
            )

            old_reference = next(

                r for r in original

                if r["model"] == "LightGBMLogRatio"
            )

            new_reference = next(

                r for r in records

                if r["experiment"] == REFERENCE
            )

            assert math.isclose(

                float(
                    old_reference["wape_pct"]
                ),

                new_reference["wape_pct"],

                rel_tol=1e-6,

                abs_tol=0.0001

            ), "Previous reference model mismatch"

        validation = {

            "month": month,

            "forecast_rows": rows,

            "unique_keys": unique_keys,

            "scored_rows": labels,

            "meters": meters,

            "missing_keys": missing,

            "invalid_predictions": invalid,

            "status": "PASS",
        }

        base.write_csv(

            OBJECTIVE_REPORT /

            f"{month}_experiment_validation.csv",

            [validation]
        )

    finally:
        con.close()

    base.write_csv(

        OBJECTIVE_REPORT /

        f"{month}_all_experiment_metrics.csv",

        records
    )

    base.write_csv(

        OBJECTIVE_REPORT /

        f"{month}_objective_metrics.csv",

        [

            r for r in records

            if r["family"] in {

                "objective",

                "reference"
            }
        ]
    )

    base.write_csv(

        ABLATION_REPORT /

        f"{month}_ablation_metrics.csv",

        [

            r for r in records

            if r["family"] in {

                "ablation",

                "reference"
            }
        ]
    )

    print("Reference model reconciliation: PASS")
    print("Forecast key alignment: PASS")
    print("Fold validation: PASS")

    return records


# ============================================================
# FOLD EXECUTION AND CHECKPOINTING
# ============================================================

def marker_file(month):

    return (

        OBJECTIVE_REPORT /

        f"{month}_completed.json"
    )


def run_fold(
    month,
    candidates,
    features,
    categories,
    policy,
    groups,
    force
):

    names = list(dict.fromkeys(

        [REFERENCE] + candidates
    ))

    config = {

        "month": month,

        "experiments": names,

        "training_limit": TRAIN_LIMIT,

        "iterations": ITERATIONS,

        "anchor":
            policy[month]["selected_anchor"],

        "feature_sets": {

            name: experiment_features(

                name,

                features,

                groups
            )

            for name in names
        }
    }

    marker = marker_file(month)

    metrics_file = (

        OBJECTIVE_REPORT /

        f"{month}_all_experiment_metrics.csv"
    )

    if (

        not force

        and marker.exists()

        and metrics_file.exists()

        and prediction_file(month).exists()

        and all(

            (

                MODEL_DIR /

                f"{month}_{name}.txt"

            ).exists()

            for name in names

            if name != REFERENCE
        )
    ):

        previous = json.loads(

            marker.read_text(
                encoding="utf-8"
            )
        )

        if previous == config:

            print(
                f"{month}: completed; skipping"
            )

            return

    marker.unlink(missing_ok=True)

    print("\n" + "=" * 65)

    print(f"EXPERIMENT FOLD: {month}")

    print("=" * 65)

    print(
        f"Anchor: {policy[month]['selected_anchor']}"
    )

    models, selected = train_experiments(

        month,

        names,

        features,

        categories,

        policy,

        groups
    )

    predict_month(

        month,

        models,

        selected,

        features,

        categories,

        policy
    )

    del models
    gc.collect()

    evaluate(month, names)

    marker.write_text(

        json.dumps(config, indent=2),

        encoding="utf-8"
    )

    print(f"{month}: COMPLETE")


# ============================================================
# POOLED EVALUATION
# ============================================================

def load_monthly(months):

    results = []

    numeric = [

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

    for month in months:

        assert marker_file(month).exists()

        path = (

            OBJECTIVE_REPORT /

            f"{month}_all_experiment_metrics.csv"
        )

        for row in base.read_csv(path):

            row["scored_rows"] = int(

                row["scored_rows"]
            )

            row["forecast_rows"] = int(

                row["forecast_rows"]
            )

            for field in numeric:

                row[field] = (

                    float(row[field])

                    if row[field] not in {"", None}

                    else None
                )

            results.append(row)

    return results


def pool(records, group, months):

    output = []

    names = sorted({

        r["experiment"]

        for r in records
    })

    for name in names:

        selected = [

            r for r in records

            if r["experiment"] == name

            and r["month"] in months
        ]

        # Never compare incomplete month coverage.

        if {

            r["month"] for r in selected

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

            "experiment": name,

            "family": selected[0]["family"],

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

            "improvement_vs_B8_pp": (

                reference - wape

                if reference is not None

                else None
            ),
        })

    reference_wape = next(

        r["wape_pct"]

        for r in output

        if r["experiment"] == REFERENCE
    )

    anchor_wape = next(

        r["wape_pct"]

        for r in output

        if r["experiment"] == "selected_anchor"
    )

    for row in output:

        row["reference_wape_pct"] = reference_wape

        row["anchor_wape_pct"] = anchor_wape

        row["improvement_vs_reference_pp"] = (

            reference_wape - row["wape_pct"]
        )

        row["improvement_vs_anchor_pp"] = (

            anchor_wape - row["wape_pct"]
        )

    return output


# ============================================================
# DEVELOPMENT-ONLY CANDIDATE SELECTION
# ============================================================

def select_candidates():

    monthly = load_monthly(DEVELOPMENT)

    pooled = pool(

        monthly,

        "development",

        DEVELOPMENT
    )

    selection = []

    for family in ["objective", "ablation"]:

        candidates = [

            r for r in pooled

            if r["family"] == family

            or r["experiment"] == REFERENCE
        ]

        winner = min(

            candidates,

            key=lambda r: (

                r["wape_pct"],

                r["experiment"] != REFERENCE
            )
        )

        selection.append({

            "family": family,

            "selected_experiment":
                winner["experiment"],

            "selection_months":
                "2026-05;2026-06;2026-07",

            "development_wape_pct":
                winner["wape_pct"],

            "improvement_vs_reference_pp":
                winner["improvement_vs_reference_pp"],

            "improvement_vs_anchor_pp":
                winner["improvement_vs_anchor_pp"],

            "status":
                "selected_for_validation",
        })

    base.write_csv(

        OBJECTIVE_REPORT /

        "development_experiment_selection.csv",

        selection
    )

    base.write_csv(

        OBJECTIVE_REPORT /

        "objective_development_pooled.csv",

        [

            r for r in pooled

            if r["family"] in {
                "objective", "reference"
            }
        ]
    )

    base.write_csv(

        ABLATION_REPORT /

        "ablation_development_pooled.csv",

        [

            r for r in pooled

            if r["family"] in {
                "ablation", "reference"
            }
        ]
    )

    print("\n--- DEVELOPMENT RESULTS ---")

    print(

        pd.DataFrame(pooled)[[

            "experiment",

            "wape_pct",

            "improvement_vs_reference_pp",

            "improvement_vs_anchor_pp"

        ]].to_string(index=False)
    )

    print("\n--- SELECTED CANDIDATES ---")

    print(

        pd.DataFrame(selection)

        .to_string(index=False)
    )

    winners = list(dict.fromkeys(

        r["selected_experiment"]

        for r in selection
    ))

    return winners


# ============================================================
# FINAL CONSOLIDATION
# ============================================================

def consolidate():

    months = (

        DEVELOPMENT + VALIDATION

        + ["2026-10"]
    )

    records = load_monthly(months)

    base.write_csv(

        OBJECTIVE_REPORT /

        "all_experiment_monthly_metrics.csv",

        records
    )

    base.write_csv(

        ABLATION_REPORT /

        "ablation_monthly_metrics.csv",

        [

            r for r in records

            if r["family"] in {

                "ablation",

                "reference"
            }
        ]
    )

    pooled = []

    for group, selected_months in {

        "development": DEVELOPMENT,

        "validation": VALIDATION,

        "all_scored_months":

            DEVELOPMENT + VALIDATION

    }.items():

        pooled.extend(

            pool(

                records,

                group,

                selected_months
            )
        )

    base.write_csv(

        OBJECTIVE_REPORT /

        "all_experiment_pooled_metrics.csv",

        pooled
    )

    base.write_csv(

        ABLATION_REPORT /

        "ablation_pooled_metrics.csv",

        [

            r for r in pooled

            if r["family"] in {

                "ablation",

                "reference"
            }
        ]
    )

    base.write_csv(

        OBJECTIVE_REPORT /

        "objective_pooled_metrics.csv",

        [

            r for r in pooled

            if r["family"] in {

                "objective",

                "reference"
            }
        ]
    )

    comparison = pd.DataFrame(pooled)

    print("\n--- FINAL POOLED RESULTS ---")

    print(

        comparison[[

            "group",

            "experiment",

            "wape_pct",

            "mae",

            "bias_pct",

            "improvement_vs_reference_pp",

            "improvement_vs_anchor_pp"

        ]].to_string(index=False)
    )

    summary = [

        {

            "check":
                "Development selection only",

            "status":
                "PASS"
        },

        {

            "check":
                "Full-month key alignment",

            "status":
                "PASS"
        },

        {

            "check":
                "Pooled additive error evaluation",

            "status":
                "PASS"
        },

        {

            "check":
                "Reference model reconciliation",

            "status":
                "PASS"
        },

        {

            "check":
                "October remains unscored",

            "status":
                "PASS"
        },
    ]

    base.write_csv(

        OBJECTIVE_REPORT /

        "objective_experiment_validation.csv",

        summary
    )

    base.write_csv(

        ABLATION_REPORT /

        "ablation_experiment_validation.csv",

        summary
    )

    print("\n--- FINAL VALIDATION ---")

    print("Objective candidates evaluated: 2")

    print("Ablation candidates evaluated: 3")

    print("Development selection: PASS")

    print("October forecasts: 3,771,493")

    print("October remains UNSCORED")

    print("\nTASK 1.5: COMPLETE")

    print("TASK 1.6: COMPLETE")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--development-only",

        action="store_true"
    )

    parser.add_argument(

        "--force",

        action="store_true"
    )

    args = parser.parse_args()

    for path in [

        MODEL_DIR,

        PRED_DIR,

        OBJECTIVE_REPORT,

        ABLATION_REPORT
    ]:

        path.mkdir(

            parents=True,

            exist_ok=True
        )

    features, categories, policy, groups = (

        configuration()
    )

    print("--- STAGE 2 TECHNICAL BATCH 3 ---")

    print("Task 1.5: Objective-function experiments")

    print("Task 1.6: Feature ablation")

    print(f"Training limit: {TRAIN_LIMIT:,}")

    print(f"Iterations: {ITERATIONS}")

    print(f"Training threads: {THREADS}")

    save_feature_inventory(

        features,

        groups
    )

    # All candidates are evaluated on development folds.

    for month in DEVELOPMENT:

        run_fold(

            month,

            list(EXPERIMENTS),

            features,

            categories,

            policy,

            groups,

            args.force
        )

    # Freeze selections before inspecting validation results.

    winners = select_candidates()

    if args.development_only:

        return

    # Only development winners are carried forward.

    for month in VALIDATION + ["2026-10"]:

        run_fold(

            month,

            winners,

            features,

            categories,

            policy,

            groups,

            args.force
        )

    consolidate()

    print("\n--- TECHNICAL BATCH 3 COMPLETE ---")


if __name__ == "__main__":
    main()
