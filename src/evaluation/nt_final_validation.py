import math
import subprocess
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

STAGE2 = ROOT / "outputs/stage2/nontechnical"

FEATURE_DIR = (
    ROOT / "data/processed/stage2/nontechnical/features"
)

OUTPUT_DIR = STAGE2 / "task_2_10"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOLDS = [
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
]

SCORED_MONTHS = FOLDS[:5]
DEVELOPMENT_MONTHS = FOLDS[:3]

EXPECTED_FEATURE_ROWS = {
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

EXPECTED_SCORED_ROWS = 17125212
EXPECTED_DEVELOPMENT_ROWS = 10868724
EXPECTED_OCTOBER_ROWS = 3771493
EXPECTED_OCTOBER_METERS = 1387

B8_DEVELOPMENT_WAPE = 26.465108502142595
B8_POOLED_WAPE = 24.884812103971484

TARGET = "Int-kWh-I"

MODEL_COLUMNS = [
    "fallback_prediction",
    "catboost_prediction",
    "xgboost_prediction",
    "catboost_hybrid",
    "xgboost_hybrid",
]

TASK_NAMES = {
    "2.1": "Corrected baseline benchmarking",
    "2.2": "Independent feature preparation",
    "2.3": "CatBoost forecasting",
    "2.4": "XGBoost forecasting",
    "2.5": "Cold-start forecasting",
    "2.6": "Missing-data robustness",
    "2.7": "Peak demand and ramp evaluation",
    "2.8": "Hierarchical forecasting evaluation",
    "2.9": "Economic impact assessment",
    "2.10": "Final validation and documentation",
}

CHECKS = []


# ============================================================
# UTILITIES
# ============================================================

def close(a, b):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=1e-7,
        abs_tol=1e-5
    )


def sql_path(path):

    return str(path).replace(
        "\\", "/"
    ).replace(
        "'", "''"
    )


def task_dir(task):

    return STAGE2 / (
        "task_" + task.replace(".", "_")
    )


def check(task, name, condition, detail=""):

    status = (
        "PASS" if bool(condition)
        else "FAIL"
    )

    CHECKS.append({
        "task": task,
        "check": name,
        "status": status,
        "detail": detail,
    })

    print(
        f"[{status}] {task} | "
        f"{name} | {detail}"
    )

    return status == "PASS"


def warn(task, name, detail):

    CHECKS.append({
        "task": task,
        "check": name,
        "status": "WARNING",
        "detail": detail,
    })

    print(
        f"[WARNING] {task} | "
        f"{name} | {detail}"
    )


def read_csv(task, filename):

    path = task_dir(task) / filename

    if not path.exists():

        raise FileNotFoundError(path)

    return pd.read_csv(path)


def save_csv(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    print(f"Saved: {filename}")


def safe_run(task, function):

    try:

        print("\n" + "=" * 60)

        print(
            f"TASK {task}: "
            f"{TASK_NAMES[task]}"
        )

        print("=" * 60)

        function()

    except Exception as exc:

        check(
            task,
            "Validation execution",
            False,
            repr(exc)
        )


def connect():

    con = duckdb.connect()

    con.execute(
        "SET memory_limit = '2GB'"
    )

    con.execute(
        "SET threads = 1"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    return con


def get_prediction_path(month):

    matches = list(
        task_dir("2.5").rglob(
            f"{month}_cold_start.parquet"
        )
    )

    if len(matches) != 1:

        raise FileNotFoundError(
            f"Cold-start prediction file "
            f"for {month}: {matches}"
        )

    return matches[0]


# ============================================================
# TASK 2.1: BASELINE VALIDATION
# ============================================================

def validate_baseline():

    required = [
        "baseline_corrected_monthly_metrics.csv",
        "baseline_corrected_pooled_metrics.csv",
        "baseline_peak_operational_metrics.csv",
        "benchmark_report.md",
    ]

    for filename in required:

        path = task_dir("2.1") / filename

        check(
            "2.1",
            filename,
            path.exists()
            and path.stat().st_size > 0,
            "Frozen benchmark deliverable"
        )

    # Reconcile Stage 1 files with frozen Stage 2 copies.

    reference_dir = (
        ROOT
        / "outputs/operational_analysis/statistics"
    )

    for filename in required[:3]:

        original = reference_dir / filename

        copied = task_dir("2.1") / filename

        if original.exists() and copied.exists():

            check(
                "2.1",
                f"Frozen reference: {filename}",

                original.read_bytes()
                == copied.read_bytes(),

                "Byte-for-byte comparison"
            )

        else:

            warn(
                "2.1",
                f"Original reference unavailable: {filename}",
                "Original/copy equality not checked"
            )

    benchmark = read_csv(
        "2.8",
        "hierarchy_feeder_baseline_comparison.csv"
    )

    development = benchmark[
        benchmark["period"] == "development"
    ]

    pooled = benchmark[
        benchmark["period"] == "all_scored_months"
    ]

    check(
        "2.1",
        "Development baseline WAPE",

        len(development) == 5
        and np.allclose(
            development["B8_wape_pct"],
            B8_DEVELOPMENT_WAPE
        ),

        f"{B8_DEVELOPMENT_WAPE:.4f}%"
    )

    check(
        "2.1",
        "Pooled baseline WAPE",

        len(pooled) == 5
        and np.allclose(
            pooled["B8_wape_pct"],
            B8_POOLED_WAPE
        ),

        f"{B8_POOLED_WAPE:.4f}%"
    )


# ============================================================
# TASK 2.2: FEATURE VALIDATION
# ============================================================

def validate_features():

    audit = task_dir("2.2") / (
        "feature_generation_audit.csv"
    )

    check(
        "2.2",
        "Consolidated feature audit",
        audit.exists()
        and audit.stat().st_size > 0,
        "Feature generation results retained"
    )

    con = connect()

    rows_total = 0

    try:

        for month, expected in (
            EXPECTED_FEATURE_ROWS.items()
        ):

            path = FEATURE_DIR / (
                f"{month}_features.parquet"
            )

            if not path.exists():

                check(
                    "2.2",
                    f"{month} feature file",
                    False,
                    "File missing"
                )

                continue

            rows, labels = con.execute(f"""
                SELECT
                    COUNT(*),

                    COUNT(*) FILTER (
                        WHERE
                            actual_target IS NOT NULL
                            AND isfinite(
                                CAST(
                                    actual_target AS DOUBLE
                                )
                            )
                    )

                FROM read_parquet(
                    '{sql_path(path)}'
                )
            """).fetchone()

            expected_labels = (
                0 if month == "2026-10"
                else expected
            )

            check(
                "2.2",
                f"{month} feature rows",

                rows == expected
                and labels == expected_labels,

                f"{rows:,} rows; "
                f"{labels:,} available labels"
            )

            rows_total += rows

        check(
            "2.2",
            "Total feature observations",

            rows_total
            == sum(
                EXPECTED_FEATURE_ROWS.values()
            ),

            f"{rows_total:,} rows"
        )

    finally:

        con.close()


# ============================================================
# TASKS 2.3 AND 2.4: ML MODEL VALIDATION
# ============================================================

def validate_model(task, model, prefix):

    monthly = read_csv(
        task,
        f"{prefix}_monthly_metrics.csv"
    )

    pooled = read_csv(
        task,
        f"{prefix}_pooled_metrics.csv"
    )

    check(
        task,
        "Six monthly folds",

        len(monthly) == 6
        and set(monthly["month"]) == set(FOLDS),

        model
    )

    for month in FOLDS:

        path = task_dir(task) / (
            f"{month}_metrics.csv"
        )

        check(
            task,
            f"{month} saved metrics",
            path.exists()
            and path.stat().st_size > 0,
            "Monthly result"
        )

    october = monthly[
        monthly["month"] == "2026-10"
    ]

    check(
        task,
        "October target exclusion",

        len(october) == 1
        and (
            october["scored_rows"] == 0
        ).all(),

        "October remains unscored"
    )

    periods = {
        "development": DEVELOPMENT_MONTHS,

        "all_scored_months":
            SCORED_MONTHS,
    }

    for period, months in periods.items():

        subset = monthly[
            monthly["month"].isin(months)
        ]

        rows = int(
            subset["scored_rows"].sum()
        )

        expected_rows = (
            EXPECTED_DEVELOPMENT_ROWS
            if period == "development"
            else EXPECTED_SCORED_ROWS
        )

        actual_sum = subset["actual_sum"].sum()
        abs_error = subset["abs_error"].sum()

        calculated_wape = (
            100 * abs_error / actual_sum
        )

        calculated_mae = (
            abs_error / rows
        )

        reference = pooled[
            pooled["group"] == period
        ]

        if len(reference) != 1:

            check(
                task,
                f"{period} pooled metric",
                False,
                "Incorrect pooled row count"
            )

            continue

        reference = reference.iloc[0]

        check(
            task,
            f"{period} pooled WAPE reconciliation",

            rows == expected_rows
            and rows == int(reference["rows"])
            and close(
                calculated_wape,
                reference["wape_pct"]
            )
            and close(
                calculated_mae,
                reference["mae"]
            ),

            f"{model}: "
            f"{calculated_wape:.4f}%"
        )

    # Inventory artifacts without assuming an extension.

    model_artifacts = [

        path

        for path in task_dir(task).rglob("*")

        if path.is_file()

        and path.suffix.lower() in {
            ".cbm",
            ".json",
            ".ubj",
            ".pkl",
            ".joblib",
            ".bin",
            ".model",
        }
    ]

    if model_artifacts:

        check(
            task,
            "Saved model artifacts",

            all(
                path.stat().st_size > 0
                for path in model_artifacts
            ),

            f"{len(model_artifacts)} "
            "candidate model artifact files"
        )

    else:

        warn(
            task,
            "Model artifact inventory",
            "No model files located inside task directory"
        )


# ============================================================
# TASK 2.5: COLD-START PREDICTIONS
# ============================================================

def validate_cold_start():

    con = connect()

    prediction_inventory = []

    try:

        invalid_conditions = " OR ".join(

            f"""
            "{column}" IS NULL
            OR NOT isfinite("{column}")
            OR "{column}" < 0
            """

            for column in MODEL_COLUMNS
        )

        for month in FOLDS:

            path = get_prediction_path(month)

            (
                rows,
                meters,
                invalid,
                available_labels
            ) = con.execute(f"""
                SELECT
                    COUNT(*),

                    COUNT(DISTINCT METER_CODE),

                    COUNT(*) FILTER (
                        WHERE {invalid_conditions}
                    ),

                    COUNT(*) FILTER (
                        WHERE
                            actual_target IS NOT NULL
                            AND isfinite(
                                CAST(
                                    actual_target AS DOUBLE
                                )
                            )
                    )

                FROM read_parquet(
                    '{sql_path(path)}'
                )
            """).fetchone()

            expected = (
                EXPECTED_FEATURE_ROWS[month]
            )

            expected_labels = (
                0
                if month == "2026-10"
                else expected
            )

            check(
                "2.5",
                f"{month} candidate predictions",

                rows == expected
                and invalid == 0
                and available_labels
                == expected_labels,

                f"{rows:,} rows; "
                f"{invalid} invalid predictions"
            )

            prediction_inventory.append({
                "month": month,

                "relative_path":
                    str(path.relative_to(ROOT)),

                "rows": rows,
                "meters": meters,
                "invalid_predictions": invalid,
                "available_labels": available_labels,
            })

        save_csv(
            pd.DataFrame(prediction_inventory),
            "final_prediction_inventory.csv"
        )

        # ----------------------------------------------------
        # Independently check October candidate submission keys.
        # ----------------------------------------------------

        forecast_path = get_prediction_path(
            "2026-10"
        )

        original_test = (
            ROOT
            / "data/raw/extracted/dataset"
            / "statement_1/test/feeder_load_survey"
            / "2026-10.parquet"
        )

        corrected_reference = (
            ROOT
            / "outputs/forecasting/baselines"
            / "october_baseline_candidate_corrected.parquet"
        )

        if original_test.exists():

            reference_path = original_test
            reference_type = "original_test_keys"

        elif corrected_reference.exists():

            reference_path = corrected_reference
            reference_type = "corrected_baseline_keys"

        else:

            reference_path = (
                FEATURE_DIR
                / "2026-10_features.parquet"
            )

            reference_type = "validated_feature_keys"

            warn(
                "2.5",
                "Original October reference",
                "Original test and corrected baseline "
                "not located; using feature keys"
            )

        con.execute(f"""
            CREATE TEMP VIEW candidate_keys AS

            SELECT
                CAST(METER_CODE AS VARCHAR) AS meter,

                CAST(
                    INTERVAL_END_TIME AS TIMESTAMP
                ) AS ts

            FROM read_parquet(
                '{sql_path(forecast_path)}'
            )
        """)

        con.execute(f"""
            CREATE TEMP VIEW reference_keys AS

            SELECT
                CAST(METER_CODE AS VARCHAR) AS meter,

                CAST(
                    INTERVAL_END_TIME AS TIMESTAMP
                ) AS ts

            FROM read_parquet(
                '{sql_path(reference_path)}'
            )
        """)

        rows, unique_keys, meters = con.execute("""
            SELECT
                COUNT(*),

                COUNT(DISTINCT (meter, ts)),

                COUNT(DISTINCT meter)

            FROM candidate_keys
        """).fetchone()

        reference_rows, reference_unique = (
            con.execute("""
                SELECT
                    COUNT(*),
                    COUNT(DISTINCT (meter, ts))

                FROM reference_keys
            """).fetchone()
        )

        missing_keys = con.execute("""
            SELECT COUNT(*)

            FROM reference_keys r

            ANTI JOIN candidate_keys c

            ON r.meter = c.meter
            AND r.ts = c.ts
        """).fetchone()[0]

        unexpected_keys = con.execute("""
            SELECT COUNT(*)

            FROM candidate_keys c

            ANTI JOIN reference_keys r

            ON c.meter = r.meter
            AND c.ts = r.ts
        """).fetchone()[0]

        check(
            "2.5",
            "October exact key alignment",

            rows == EXPECTED_OCTOBER_ROWS
            and unique_keys == rows
            and meters == EXPECTED_OCTOBER_METERS
            and reference_rows == rows
            and reference_unique == rows
            and missing_keys == 0
            and unexpected_keys == 0,

            f"{rows:,} keys; "
            f"{meters:,} meters; "
            f"reference={reference_type}"
        )

        save_csv(
            pd.DataFrame([{
                "reference_type": reference_type,
                "candidate_rows": rows,
                "unique_keys": unique_keys,
                "meters": meters,
                "reference_rows": reference_rows,
                "missing_keys": missing_keys,
                "unexpected_keys": unexpected_keys,
            }]),

            "october_candidate_key_audit.csv"
        )

    finally:

        con.close()


# ============================================================
# TASK 2.6: MISSING-DATA ROBUSTNESS
# ============================================================

def validate_robustness():

    pooled = read_csv(
        "2.6",
        "stress_pooled_metrics.csv"
    )

    check(
        "2.6",
        "Pooled stress result count",
        len(pooled) == 24,
        f"{len(pooled)} results"
    )

    check(
        "2.6",
        "Pooled stress WAPE reconciliation",

        np.allclose(
            pooled["wape_pct"],

            100
            * pooled["abs_error"]
            / pooled["actual_sum"]
        ),

        "Additive error reconciliation"
    )

    check(
        "2.6",
        "Stress degradation reconciliation",

        np.allclose(
            pooled["degradation_pp"],

            pooled["wape_pct"]
            - pooled["control_wape_pct"]
        ),

        "Matched control comparison"
    )

    for month in FOLDS:

        audit = read_csv(
            "2.6",
            f"{month}_stress_audit.csv"
        )

        check(
            "2.6",
            f"{month} stress audit",

            len(audit) == 3

            and set(audit["scenario"]) == {
                "control",
                "random_25",
                "slot_block_25",
            }

            and (
                audit["forecast_rows"]
                == EXPECTED_FEATURE_ROWS[month]
            ).all()

            and (
                audit["invalid_fallbacks"] == 0
            ).all(),

            "Three scenarios; valid fallbacks"
        )


# ============================================================
# TASK 2.7: PEAK AND RAMP
# ============================================================

def validate_peak():

    peak = read_csv(
        "2.7",
        "peak_pooled_metrics.csv"
    )

    daily = read_csv(
        "2.7",
        "daily_peak_pooled_metrics.csv"
    )

    ramp = read_csv(
        "2.7",
        "ramp_pooled_metrics.csv"
    )

    check(
        "2.7",
        "Peak and evening scope coverage",

        len(peak) == 15

        and set(peak["scope"]) == {
            "all_qualified",
            "empirical_peak",
            "evening",
        },

        "Five models across three scopes"
    )

    check(
        "2.7",
        "Peak WAPE reconciliation",

        np.allclose(
            peak["wape_pct"],

            100 * peak["abs_error"]
            / peak["actual_sum"]
        ),

        "Pooled system errors"
    )

    check(
        "2.7",
        "Daily peak evaluation",

        len(daily) == 5
        and (
            daily["scored_days"] == 122
        ).all(),

        "122 qualified days"
    )

    check(
        "2.7",
        "Ramp evaluation",

        len(ramp) == 5

        and (
            ramp["scored_pairs"] == 11590
        ).all()

        and np.allclose(
            ramp["ramp_mae"],

            ramp["ramp_abs_error_sum"]
            / ramp["scored_pairs"]
        )

        and np.allclose(
            ramp["ramp_rmse"],

            np.sqrt(
                ramp["ramp_sq_error_sum"]
                / ramp["scored_pairs"]
            )
        ),

        "11,590 matched interval pairs"
    )


# ============================================================
# TASK 2.8: HIERARCHICAL EVALUATION
# ============================================================

def validate_hierarchy():

    monthly = read_csv(
        "2.8",
        "hierarchy_monthly_metrics.csv"
    )

    pooled = read_csv(
        "2.8",
        "hierarchy_pooled_metrics.csv"
    )

    cancellation = read_csv(
        "2.8",
        "hierarchy_error_cancellation.csv"
    )

    audit = read_csv(
        "2.8",
        "hierarchy_validation.csv"
    )

    check(
        "2.8",
        "Monthly hierarchy metric count",
        len(monthly) == 300,
        "Six months, five levels, five models, two scopes"
    )

    check(
        "2.8",
        "Pooled hierarchy metric count",
        len(pooled) == 150,
        "Three periods, five levels, five models, two scopes"
    )

    check(
        "2.8",
        "Monthly hierarchy audits",

        len(audit) == 6
        and (
            audit["status"] == "PASS"
        ).all(),

        "Six months passed"
    )

    october = monthly[
        monthly["month"] == "2026-10"
    ]

    check(
        "2.8",
        "October hierarchy unscored",

        len(october) == 50

        and (
            october["scored_observations"] == 0
        ).all()

        and (
            october["wape_pct"].isna()
        ).all(),

        "No invented October accuracy"
    )

    valid = pooled[
        pooled["scored_observations"] > 0
    ]

    check(
        "2.8",
        "Pooled hierarchy WAPE reconciliation",

        np.allclose(
            valid["wape_pct"],

            100 * valid["abs_error"]
            / valid["actual_sum"]
        ),

        "Errors aggregated before scoring"
    )

    matched = pooled[
        (
            pooled["period"]
            == "all_scored_months"
        )

        & (
            pooled["scope"]
            == "all_available"
        )
    ]

    check(
        "2.8",
        "Contributing feeder row conservation",

        len(matched) == 25

        and (
            matched["feeder_rows"]
            == EXPECTED_SCORED_ROWS
        ).all(),

        "Identical evaluated feeder observations"
    )

    check(
        "2.8",
        "Aggregation error cancellation",

        (
            cancellation["wape_reduction_pp"]
            >= -1e-7
        ).all(),

        "Absolute error cannot increase "
        "on identical aggregation cohorts"
    )

    figures = list(
        (
            task_dir("2.8") / "figures"
        ).glob("*.png")
    )

    check(
        "2.8",
        "Hierarchy figures",
        len(figures) >= 3,
        f"{len(figures)} PNG files"
    )


# ============================================================
# TASK 2.9: ECONOMIC VALIDATION
# ============================================================

def validate_economic():

    validation = read_csv(
        "2.9",
        "economic_validation.csv"
    )

    comparisons = read_csv(
        "2.9",
        "measured_forecast_comparisons.csv"
    )

    scenarios = read_csv(
        "2.9",
        "economic_scenarios.csv"
    )

    projection = read_csv(
        "2.9",
        "customer_financial_projection.csv"
    )

    sensitivity = read_csv(
        "2.9",
        "economic_sensitivity.csv"
    )

    check(
        "2.9",
        "Economic validation checks",

        len(validation) == 13

        and (
            validation["status"] == "PASS"
        ).all(),

        "13 economic checks"
    )

    check(
        "2.9",
        "Measured comparisons",
        len(comparisons) == 15,
        "15 matched model comparisons"
    )

    check(
        "2.9",
        "Economic scenario count",
        len(scenarios) == 45,
        "45 scenario results"
    )

    check(
        "2.9",
        "Financial projection count",
        len(projection) == 270,
        "Year zero and five projection years"
    )

    check(
        "2.9",
        "Sensitivity results",
        len(sensitivity) == 396,
        "396 sensitivity combinations"
    )

    check(
        "2.9",
        "Illustrative result labels",

        (
            scenarios["result_type"]
            == "illustrative_not_realized"
        ).all(),

        "No claimed realized monetary savings"
    )

    figures = list(
        (
            task_dir("2.9") / "figures"
        ).glob("*.png")
    )

    check(
        "2.9",
        "Economic figures",
        len(figures) >= 6,
        f"{len(figures)} PNG files"
    )


# ============================================================
# DELIVERABLE INVENTORY
# ============================================================

def create_inventory():

    inventory = []

    for task in TASK_NAMES:

        if task == "2.10":
            continue

        directory = task_dir(task)

        files = sorted(
            path

            for path in directory.rglob("*")

            if path.is_file()

            and "_duckdb_temp"
            not in path.parts
        )

        nonempty = [
            path

            for path in files

            if path.stat().st_size > 0
        ]

        check(
            task,
            "Saved deliverables",

            len(nonempty) > 0,

            f"{len(nonempty)} nonempty files"
        )

        for path in files:

            size = path.stat().st_size

            inventory.append({
                "task": task,

                "relative_path":
                    str(path.relative_to(ROOT)),

                "extension":
                    path.suffix.lower(),

                "size_bytes": size,

                "size_mb":
                    size / (1024 ** 2),

                "nonempty":
                    size > 0,
            })

    for path in sorted(
        FEATURE_DIR.glob("*_features.parquet")
    ):

        size = path.stat().st_size

        inventory.append({
            "task": "2.2",

            "relative_path":
                str(path.relative_to(ROOT)),

            "extension": ".parquet",

            "size_bytes": size,

            "size_mb":
                size / (1024 ** 2),

            "nonempty":
                size > 0,
        })

    df = pd.DataFrame(inventory)

    save_csv(
        df,
        "stage2_deliverable_inventory.csv"
    )

    if not df.empty:

        summary = (
            df.groupby("task")
            .agg(
                files=("relative_path", "count"),

                nonempty_files=(
                    "nonempty", "sum"
                ),

                total_size_mb=(
                    "size_mb", "sum"
                )
            )
            .reset_index()
        )

        save_csv(
            summary,
            "stage2_deliverable_summary.csv"
        )

        print("\n--- DELIVERABLE SUMMARY ---")

        print(
            summary.round(2).to_string(
                index=False
            )
        )

        print(
            f"Total files inventoried: "
            f"{len(df):,}"
        )

        print(
            f"Total size: "
            f"{df['size_bytes'].sum() / 1024**3:.2f} GB"
        )

    return df


# ============================================================
# GIT CONFIDENTIALITY CHECK
# ============================================================

def validate_git():

    result = subprocess.run(

        ["git", "ls-files", "-z"],

        cwd=ROOT,

        capture_output=True,

        text=True,

        encoding="utf-8",

        errors="replace",
    )

    if result.returncode != 0:

        warn(
            "2.10",
            "Git confidentiality audit",
            "Git tracked-file listing unavailable"
        )

        return

    tracked = [
        name

        for name in result.stdout.split("\0")

        if name
    ]

    suspicious = []

    sensitive_extensions = {
        ".parquet",
        ".duckdb",
        ".pkl",
        ".joblib",
        ".cbm",
        ".ubj",
        ".pt",
        ".pth",
        ".onnx",
        ".npy",
        ".npz",
        ".model",
    }

    sensitive_directories = (
        "data/",
        "outputs/",
        "models/",
    )

    allowed_placeholders = {
        ".gitkeep",
        ".gitignore",
    }

    for name in tracked:

        normalized = (
            name.replace("\\", "/").lower()
        )

        path = Path(normalized)

        if path.name in allowed_placeholders:

            continue

        reason = None

        if normalized.startswith(
            sensitive_directories
        ):

            reason = (
                "Tracked data/output/model directory"
            )

        elif path.suffix in sensitive_extensions:

            reason = (
                "Potential confidential artifact"
            )

        elif path.name == ".env":

            reason = "Potential environment secrets"

        if reason:

            suspicious.append({
                "tracked_file": name,
                "reason": reason,
            })

    save_csv(
        pd.DataFrame(
            suspicious,
            columns=[
                "tracked_file",
                "reason"
            ]
        ),

        "git_confidentiality_audit.csv"
    )

    if suspicious:

        warn(
            "2.10",
            "Git confidentiality audit",

            f"{len(suspicious)} tracked files "
            "require manual review before publishing"
        )

    else:

        check(
            "2.10",
            "Git confidentiality audit",

            True,

            f"{len(tracked)} tracked files inspected; "
            "no flagged artifact paths"
        )

    print(
        "Git audit is read-only. "
        "No files have been added, "
        "removed or published."
    )


# ============================================================
# CONSOLIDATED MODEL COMPARISON
# ============================================================

def final_comparison():

    hierarchy = read_csv(
        "2.8",
        "hierarchy_pooled_metrics.csv"
    )

    subset = hierarchy[
        (
            hierarchy["period"]
            == "all_scored_months"
        )

        & (
            hierarchy["scope"]
            == "all_available"
        )
    ]

    comparison = subset.pivot(
        index="model",

        columns="level",

        values="wape_pct"
    ).reset_index()

    comparison = comparison.rename(columns={
        "feeder": "feeder_wape_pct",

        "substation":
            "substation_wape_pct",

        "division":
            "division_wape_pct",

        "circle":
            "circle_wape_pct",

        "system":
            "system_wape_pct",
    })

    comparison["improvement_vs_B8_pp"] = (

        B8_POOLED_WAPE
        - comparison["feeder_wape_pct"]
    )

    baseline = pd.DataFrame([{
        "model": "Corrected B8",
        "feeder_wape_pct": B8_POOLED_WAPE,
        "improvement_vs_B8_pp": 0.0,
    }])

    final = pd.concat(
        [baseline, comparison],

        ignore_index=True
    ).sort_values(
        "feeder_wape_pct"
    )

    save_csv(
        final,
        "stage2_final_model_comparison.csv"
    )

    print("\n--- FINAL MODEL COMPARISON ---")

    print(
        final.round(4).to_string(
            index=False
        )
    )

    return final


# ============================================================
# TECHNICAL MEMBER HANDOVER
# ============================================================

def create_handover():

    records = [

        (
            "Reference benchmark",

            "Corrected B8: 24.8848% pooled WAPE",

            "Compare future models on matched valid keys"
        ),

        (
            "Development reference",

            "May-July B8: 26.4651% WAPE",

            "Use chronological development folds"
        ),

        (
            "Previously inspected validation",

            "August and September already evaluated",

            "Do not describe them as untouched holdouts"
        ),

        (
            "Feature preparation",

            "12 monthly feature datasets generated",

            "Reuse independently if appropriate; "
            "verify origin availability"
        ),

        (
            "CatBoost",

            "27.0373% pooled feeder WAPE",

            "Retain as experimental comparator"
        ),

        (
            "XGBoost",

            "27.0482% pooled feeder WAPE",

            "Retain as experimental comparator"
        ),

        (
            "Historical Fallback",

            "24.9591% feeder WAPE; "
            "13.6048% system WAPE",

            "Evaluate as robust reference candidate"
        ),

        (
            "Cold-start forecasting",

            "Hierarchy-based fallback generated",

            "Evaluate dormant, missing-slot "
            "and true-cold cases separately"
        ),

        (
            "Missing-data protection",

            "Guarded XGBoost improves slot-block "
            "stress WAPE by 8.7592 pp",

            "Consider reliability-aware routing"
        ),

        (
            "Peak demand",

            "Historical Fallback: "
            "11.0691% empirical peak WAPE",

            "Monitor peak-hour and daily peak errors"
        ),

        (
            "Ramp performance",

            "CatBoostHybrid ramp MAE: 17.8851",

            "Retain separate ramp evaluation"
        ),

        (
            "Hierarchy",

            "Five aggregation levels evaluated",

            "Aggregate predictions before "
            "calculating higher-level errors"
        ),

        (
            "Economic impact",

            "45 illustrative scenarios",

            "Replace cost and scaling assumptions "
            "with verified utility information"
        ),

        (
            "October forecast keys",

            "3,771,493 keys across 1,387 meters",

            "Preserve exact original keys"
        ),

        (
            "October accuracy",

            "Unscored",

            "Do not claim confirmed performance"
        ),

        (
            "Physical target scale",

            "Multiplying factor application unconfirmed",

            "Do not automatically convert recorded values"
        ),

        (
            "September coverage",

            "Incomplete reporting",

            "Do not replace missing readings with zero"
        ),

        (
            "WAPE convention",

            "Percentage in Stage 2 reports",

            "Convert to ratio where required "
            "by official scoring"
        ),

        (
            "Confidentiality",

            "Private challenge data and artifacts",

            "Keep public repository code-only"
        ),
    ]

    handover = pd.DataFrame(
        records,

        columns=[
            "component",
            "finding",
            "recommended_action"
        ]
    )

    save_csv(
        handover,
        "stage2_technical_handover.csv"
    )


# ============================================================
# TASK STATUS REGISTER
# ============================================================

def create_task_status():

    validation = pd.DataFrame(CHECKS)

    records = []

    for task, description in TASK_NAMES.items():

        subset = validation[
            validation["task"] == task
        ]

        passed = int(
            (
                subset["status"] == "PASS"
            ).sum()
        )

        failed = int(
            (
                subset["status"] == "FAIL"
            ).sum()
        )

        warnings = int(
            (
                subset["status"] == "WARNING"
            ).sum()
        )

        if failed > 0:

            status = "REVIEW_REQUIRED"

        elif len(subset) == 0:

            status = "NOT_CHECKED"

        elif warnings > 0:

            status = "PASS_WITH_WARNINGS"

        else:

            status = "COMPLETE"

        records.append({
            "task": task,
            "description": description,
            "passed_checks": passed,
            "failed_checks": failed,
            "warnings": warnings,
            "status": status,
        })

    df = pd.DataFrame(records)

    save_csv(
        df,
        "stage2_task_status.csv"
    )

    return df


# ============================================================
# FINAL RESEARCH REPORT
# ============================================================

def create_final_report(
    inventory,
    comparison,
    task_status
):

    validation = pd.DataFrame(CHECKS)

    failed = int(
        (
            validation["status"] == "FAIL"
        ).sum()
    )

    passed = int(
        (
            validation["status"] == "PASS"
        ).sum()
    )

    warnings = int(
        (
            validation["status"] == "WARNING"
        ).sum()
    )

    if failed:

        completion = (
            "REVIEW REQUIRED"
        )

    elif warnings:

        completion = (
            "VALIDATED WITH WARNINGS"
        )

    else:

        completion = (
            "VALIDATION PASSED"
        )

    lines = [

        "# Stage 2 - Non-Technical Member Final Report",

        "",

        f"Validation status: {completion}",

        "",

        "## 1. Evaluation methodology",

        "",

        f"- Forecast target: {TARGET}",

        "- Prediction resolution: 15 minutes",

        "- Development folds: May-July 2026",

        "- Previously inspected validation: "
        "August-September 2026",

        f"- Scored observations: "
        f"{EXPECTED_SCORED_ROWS:,}",

        f"- October prediction keys: "
        f"{EXPECTED_OCTOBER_ROWS:,}",

        "- October origin: 2026-10-01 00:00 IST",

        "- October labels unavailable",

        "",

        "## 2. Completed research tasks",

        "",

        "| Task | Description | Validation Status |",

        "|---|---|---|",
    ]

    for _, row in task_status.iterrows():

        lines.append(
            f"| {row['task']} | "
            f"{row['description']} | "
            f"{row['status']} |"
        )

    lines.extend([

        "",

        "## 3. Corrected baseline benchmark",

        "",

        f"- B8 development WAPE: "
        f"{B8_DEVELOPMENT_WAPE:.4f}%",

        f"- B8 pooled WAPE: "
        f"{B8_POOLED_WAPE:.4f}%",

        "- B8 remains the feeder-level reference.",

        "",

        "## 4. Independent feature preparation",

        "",

        "- Twelve monthly feature datasets.",

        "- Historical feeder-slot profiles.",

        "- Calendar and geographical features.",

        "- October features contain no scored targets.",

        "- Future actual telemetry must remain excluded.",

        "",

        "## 5. Final model comparison",

        "",

        "| Model | Feeder WAPE (%) | System WAPE (%) |",

        "|---|---:|---:|",
    ])

    for _, row in comparison.iterrows():

        feeder = (
            f"{row['feeder_wape_pct']:.4f}"
        )

        system_value = row["system_wape_pct"]

        system = (
            f"{system_value:.4f}"

            if pd.notna(system_value)

            else "Not reconciled"
        )

        lines.append(
            f"| {row['model']} | "
            f"{feeder} | {system} |"
        )

    lines.extend([

        "",

        "The corrected B8 system score is not directly "
        "asserted in this comparison.",

        "",

        "## 6. Cold-start and missing-data robustness",

        "",

        "- Historical feeder profiles and geographical "
        "fallbacks were evaluated.",

        "- Cold-start and missing-history cases require "
        "separate evaluation.",

        "- Slot-block missingness caused substantial "
        "ML forecasting deterioration.",

        "- Pooled slot-block stress WAPE:",

        "  - CatBoost: 33.7394%",

        "  - XGBoost: 37.5526%",

        "  - XGBoostGuarded: 28.7934%",

        "  - StressHistoricalFallback: 27.3937%",

        "- Guarded XGBoost improved the matched "
        "slot-block result by 8.7592 percentage points.",

        "",

        "## 7. Peak demand and ramp evaluation",

        "",

        "- Historical Fallback qualified system "
        "WAPE: 14.0950%.",

        "- Historical Fallback empirical peak "
        "WAPE: 11.0691%.",

        "- Historical Fallback evening "
        "WAPE: 11.4135%.",

        "- Historical Fallback daily peak magnitude "
        "WAPE: 13.4744%.",

        "- CatBoostHybrid ramp MAE: 17.8851 "
        "recorded aggregate units.",

        "- 122 qualified days and "
        "11,590 matched ramp pairs.",

        "",

        "## 8. Hierarchical evaluation",

        "",

        "- Feeder, substation, division, circle "
        "and system levels evaluated.",

        "- Historical Fallback was the best of the "
        "five Stage 2 candidates at every level.",

        "- Its system WAPE was 13.6048%, compared "
        "with feeder WAPE of 24.9591%.",

        "- Reporting coverage and missing intervals "
        "were kept separate from target magnitude.",

        "",

        "## 9. Economic impact assessment",

        "",

        "- 15 historical forecasting comparisons.",

        "- 45 illustrative economic scenarios.",

        "- 270 financial projection records.",

        "- 396 sensitivity scenarios.",

        "- Moderate illustrative break-even "
        "improvement: 0.9221 percentage points.",

        "- Commercial assumptions are hypothetical.",

        "- No actual financial savings "
        "or profitability have been established.",

        "",

        "## 10. Final conclusions",

        "",

        "- Corrected B8 remains the strongest "
        "feeder benchmark among the compared models.",

        "- Historical Fallback is a strong robust "
        "candidate at higher aggregation levels.",

        "- Guarded model routing has demonstrated "
        "value under simulated structured missingness.",

        "- Future models should preserve "
        "chronological validation and exact keys.",

        "- These findings support further "
        "model development but do not establish "
        "October accuracy.",

        "",

        "## 11. Limitations",

        "",

        "- August and September were previously inspected.",

        "- September observations are incomplete.",

        "- Monthly coverage denominators reflect "
        "the available monthly meter populations.",

        "- Physical energy scaling remains unconfirmed.",

        "- Missing observations are not assumed zero.",

        "- No future actual electrical telemetry "
        "may be used as a forecasting feature.",

        "- This final audit checks saved artifacts "
        "and reconciliation; it is not a complete "
        "independent source-code or leakage audit.",

        "- Confidential artifacts must not be published.",

        "",

        "## 12. Final validation summary",

        "",

        f"- Checks passed: {passed}",

        f"- Checks failed: {failed}",

        f"- Warnings: {warnings}",

        f"- Inventoried prior-task artifacts: "
        f"{len(inventory):,}",

        f"- Inventoried storage: "
        f"{inventory['size_bytes'].sum() / 1024**3:.2f} GB",

        "",

        "## 13. Outstanding validation items",

        "",
    ])

    outstanding = validation[
        validation["status"] != "PASS"
    ]

    if outstanding.empty:

        lines.append(
            "No outstanding validation items."
        )

    else:

        for _, row in outstanding.iterrows():

            lines.append(

                f"- {row['status']} "
                f"{row['task']}: "
                f"{row['check']} — "
                f"{row['detail']}"
            )

    path = OUTPUT_DIR / (
        "stage2_nontechnical_final_report.md"
    )

    path.write_text(

        "\n".join(lines),

        encoding="utf-8"
    )

    print(f"Saved: {path.name}")


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "--- STAGE 2 NON-TECHNICAL TASK 2.10 ---"
    )

    print(
        "Final validation and documentation"
    )

    print(
        f"Forecast target: {TARGET}"
    )

    print(
        "Existing artifacts only. "
        "No retraining."
    )

    safe_run(
        "2.1",
        validate_baseline
    )

    safe_run(
        "2.2",
        validate_features
    )

    safe_run(
        "2.3",

        lambda: validate_model(
            "2.3",
            "CatBoost",
            "catboost"
        )
    )

    safe_run(
        "2.4",

        lambda: validate_model(
            "2.4",
            "XGBoost",
            "xgboost"
        )
    )

    safe_run(
        "2.5",
        validate_cold_start
    )

    safe_run(
        "2.6",
        validate_robustness
    )

    safe_run(
        "2.7",
        validate_peak
    )

    safe_run(
        "2.8",
        validate_hierarchy
    )

    safe_run(
        "2.9",
        validate_economic
    )

    print("\n" + "=" * 60)

    print(
        "TASK 2.10: FINAL CONSOLIDATION"
    )

    print("=" * 60)

    inventory = create_inventory()

    comparison = final_comparison()

    create_handover()

    safe_run(
        "2.10",
        validate_git
    )

    required_final = [

        "stage2_deliverable_inventory.csv",

        "stage2_deliverable_summary.csv",

        "stage2_final_model_comparison.csv",

        "stage2_technical_handover.csv",
    ]

    for filename in required_final:

        path = OUTPUT_DIR / filename

        check(
            "2.10",
            f"Final deliverable: {filename}",

            path.exists()
            and path.stat().st_size > 0,

            "Generated"
        )

    # Generate reports and validate their creation.
    # Refresh the final status afterward so that the
    # documents contain the completed audit totals.

    task_status = create_task_status()

    create_final_report(
        inventory,
        comparison,
        task_status
    )

    report = (
        OUTPUT_DIR
        / "stage2_nontechnical_final_report.md"
    )

    check(
        "2.10",
        "Final research report",

        report.exists()
        and report.stat().st_size > 0,

        "Report generated"
    )

    validation = pd.DataFrame(CHECKS)

    save_csv(
        validation,

        "stage2_nontechnical_final_validation.csv"
    )

    task_status = create_task_status()

    create_final_report(
        inventory,
        comparison,
        task_status
    )

    passed = int(
        (
            validation["status"] == "PASS"
        ).sum()
    )

    failed = int(
        (
            validation["status"] == "FAIL"
        ).sum()
    )

    warnings = int(
        (
            validation["status"] == "WARNING"
        ).sum()
    )

    print("\n--- FINAL TASK STATUS ---")

    print(
        task_status.to_string(
            index=False
        )
    )

    print("\n--- FINAL VALIDATION SUMMARY ---")

    print(
        f"Total checks : {len(validation)}"
    )

    print(
        f"Passed       : {passed}"
    )

    print(
        f"Failed       : {failed}"
    )

    print(
        f"Warnings     : {warnings}"
    )

    print(
        "\nOctober predictions remain UNSCORED."
    )

    print(
        "Economic results remain ILLUSTRATIVE."
    )

    print(
        f"\nFinal report directory:\n"
        f"{OUTPUT_DIR}"
    )

    if failed > 0:

        print(
            "\nFINAL STATUS: REVIEW REQUIRED"
        )

        raise SystemExit(1)

    if warnings > 0:

        print(
            "\nFINAL STATUS: "
            "VALIDATED WITH WARNINGS"
        )

    else:

        print(
            "\nFINAL STATUS: "
            "ALL VALIDATION CHECKS PASSED"
        )

    print(
        "\n--- STAGE 2 NON-TECHNICAL "
        "FINAL VALIDATION COMPLETE ---"
    )


if __name__ == "__main__":
    main()