
import argparse
import math
import sys
from pathlib import Path

import pandas as pd


sys.path.insert(

    0,

    str(

        Path(__file__).resolve().parents[1]

        / "forecasting"
    )
)

from forecasting import stage2_lightgbm as base


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/processed/stage2")

JOINT_DIR = ROOT / "joint"

PRED_DIR = JOINT_DIR / "integrated_predictions"

REPORT_DIR = Path(
    "outputs/stage2/joint/task_3_1_3_2"
)

NT_DIR = Path(
    "outputs/stage2/nontechnical/"
    "task_2_5/predictions"
)

TECH_DIR = ROOT / "seasonal_correction"

META_FILE = (

    ROOT /

    "geographical_features/feeder_metadata.parquet"
)

LOAD_DIR = Path("data/processed/load_survey")

FROZEN_B8_REPORT = Path(

    "outputs/operational_analysis/statistics/"

    "baseline_corrected_pooled_metrics.csv"
)

BASELINE_DIR = Path(
    "outputs/forecasting/baselines"
)

BACKTEST_DIR = Path(
    "outputs/forecasting/backtests"
)

FOLDS = base.FOLDS

DEVELOPMENT = base.DEVELOPMENT

VALIDATION = base.VALIDATION

SCORED = DEVELOPMENT + VALIDATION


TECH_MODELS = [

    "selected_anchor",

    "core_history",

    "blend_25",

    "blend_50",
]

NT_MODELS = [

    "historical_fallback",

    "catboost",

    "xgboost",

    "catboost_hybrid",

    "xgboost_hybrid",
]

MEMBER_MODELS = TECH_MODELS + NT_MODELS

ALL_MODELS = MEMBER_MODELS + [

    "weekly_origin_proxy",

    "b8_candidate",
]

FAMILIES = {

    **{

        name: "technical"

        for name in TECH_MODELS
    },

    **{

        name: "nontechnical"

        for name in NT_MODELS
    },

    "weekly_origin_proxy": "baseline",

    "b8_candidate": "baseline",
}


# ============================================================
# PATHS AND UTILITIES
# ============================================================

def technical_file(month):

    return (

        TECH_DIR /

        f"{month}_seasonal_predictions.parquet"
    )


def nontechnical_file(month):

    return (

        NT_DIR /

        f"{month}_cold_start.parquet"
    )


def integrated_file(month):

    return (

        PRED_DIR /

        f"{month}_integrated_predictions.parquet"
    )


def b8_file(month):

    if month == "2026-10":

        path = (

            BASELINE_DIR /

            "october_baseline_candidate_corrected.parquet"
        )

        if not path.exists():

            raise FileNotFoundError(path)

        return path

    filename = f"{month}_all_baselines.parquet"

    candidates = [

        BACKTEST_DIR / filename,

        BASELINE_DIR / filename,
    ]

    if month in VALIDATION:

        candidates.reverse()

    for path in candidates:

        if path.exists():

            return path

    raise FileNotFoundError(filename)


def numeric_records(path):

    rows = base.read_csv(path)

    for row in rows:

        row["scored_rows"] = int(

            row["scored_rows"]
        )

        row["forecast_rows"] = int(

            row["forecast_rows"]
        )

        for field in [

            "actual_sum",

            "pred_sum",

            "abs_error",

            "sq_error",

            "wape_pct",

            "mae",

            "rmse",

            "bias_pct",
        ]:

            row[field] = (

                float(row[field])

                if row[field] not in {"", None}

                else None
            )

    return rows


def target_mismatch(left, right):

    return f"""

        CASE

            WHEN {left} IS NULL

                AND {right} IS NULL

            THEN 0

            WHEN {left} IS NULL

                OR {right} IS NULL

            THEN 1

            WHEN NOT isfinite(

                CAST({left} AS DOUBLE)

            )

                OR NOT isfinite(

                    CAST({right} AS DOUBLE)
                )

            THEN 1

            WHEN ABS({left} - {right})

                > 0.000001 * GREATEST(

                    1.0,

                    ABS({left})
                )

            THEN 1

            ELSE 0

        END
    """


# ============================================================
# INPUT FORECAST VALIDATION
# ============================================================

def validate_source(
    con,
    name,
    path,
    month
):

    rows, unique_keys, null_keys = (

        con.execute(f"""

            SELECT

                COUNT(*),

                COUNT(DISTINCT (

                    METER_CODE,

                    INTERVAL_END_TIME
                )),

                COUNT(*) FILTER (

                    WHERE METER_CODE IS NULL

                    OR INTERVAL_END_TIME IS NULL
                )

            FROM {base.parquet(path)}

        """).fetchone()
    )

    assert rows == base.EXPECTED_ROWS[month], (

        name,

        month,

        rows
    )

    assert unique_keys == rows

    assert null_keys == 0

    print(

        f"{name:22}: "

        f"{rows:,} unique keys"
    )


# ============================================================
# CUTOFF-SAFE WEEKLY BASELINE PROXY
# ============================================================

def build_weekly_history(con, month):

    origin = f"{month}-01 00:00:00"

    files = sorted(

        LOAD_DIR.rglob("*.parquet")
    )

    assert files

    paths = "[" + ", ".join(

        base.literal(

            path.resolve().as_posix()
        )

        for path in files

    ) + "]"

    con.execute(f"""

        CREATE TEMP TABLE weekly_history AS

        SELECT

            CAST(METER_CODE AS VARCHAR)

                AS METER_CODE,

            CAST(INTERVAL_END_TIME AS TIMESTAMP)

                AS INTERVAL_END_TIME,

            CAST("Int-kWh-I" AS DOUBLE)

                AS weekly_actual

        FROM read_parquet(

            {paths},

            union_by_name=true
        )

        WHERE

            CAST(INTERVAL_END_TIME AS TIMESTAMP)

                > TIMESTAMP '{origin}'

                    - INTERVAL '7 days'

            AND

            CAST(INTERVAL_END_TIME AS TIMESTAMP)

                <= TIMESTAMP '{origin}'

            AND "Int-kWh-I" IS NOT NULL

            AND isfinite(

                CAST("Int-kWh-I" AS DOUBLE)
            )

            AND "Int-kWh-I" >= 0

    """)

    rows, keys, latest = con.execute("""

        SELECT

            COUNT(*),

            COUNT(DISTINCT (

                METER_CODE,

                INTERVAL_END_TIME
            )),

            MAX(INTERVAL_END_TIME)

        FROM weekly_history

    """).fetchone()

    assert rows > 0

    assert keys == rows

    assert latest <= pd.Timestamp(origin)

    print(f"Weekly historical readings: {rows:,}")

    print("Weekly baseline cutoff: PASS")


# ============================================================
# JOINT TASK 3.1: FORECAST INTEGRATION
# ============================================================

def integrate_month(month):

    print("\n" + "=" * 65)

    print(f"JOINT FORECAST INTEGRATION: {month}")

    print("=" * 65)

    con = base.connect()

    origin = f"{month}-01 00:00:00"

    output = integrated_file(month)

    temporary = output.with_suffix(

        ".tmp.parquet"
    )

    temporary.unlink(missing_ok=True)

    try:

        sources = {

            "technical": technical_file(month),

            "nontechnical": nontechnical_file(month),

            "model_ready": base.feature_file(month),

            "b8": b8_file(month),
        }

        for name, path in sources.items():

            validate_source(

                con,

                name,

                path,

                month
            )

        build_weekly_history(con, month)

        tech = base.parquet(

            sources["technical"]
        )

        nt = base.parquet(

            sources["nontechnical"]
        )

        features = base.parquet(

            sources["model_ready"]
        )

        baseline = base.parquet(

            sources["b8"]
        )

        metadata = base.parquet(

            META_FILE
        )

        if month == "2026-10":

            b8_column = "b.pred_kwh_import"

            baseline_label = "0"

            b8_source = (

                "corrected_october_candidate"
            )

        else:

            b8_column = 'b."B8"'

            baseline_label = target_mismatch(

                "f.actual_target",

                "b.actual"
            )

            b8_source = (

                "historical_baseline_parquet"
            )

        query = f"""

            SELECT

                f.METER_CODE,

                f.INTERVAL_END_TIME,

                f.forecast_origin,

                f.actual_target,

                CAST(f.slot AS INTEGER)

                    AS slot,

                CAST(f.hour AS INTEGER)

                    AS hour,

                CAST(f.weekday AS INTEGER)

                    AS weekday,

                f.circle_id,

                f.division_id,

                f.substation_id,

                m.circle,

                m.division,

                m.substation,

                t.history_category,

                n.history_category

                    AS nt_history_category,

                n.fallback_level

                    AS nt_fallback_level,

                t.seasonal_regime,

                t.recent_trend_ratio,

                f.support_coverage_28d,

                f.support_count_28d,

                CAST(t.selected_anchor AS DOUBLE)

                    AS selected_anchor,

                CAST(t.core_history AS DOUBLE)

                    AS core_history,

                CAST(t.blend_25 AS DOUBLE)

                    AS blend_25,

                CAST(t.blend_50 AS DOUBLE)

                    AS blend_50,

                CAST(n.fallback_prediction AS DOUBLE)

                    AS historical_fallback,

                CAST(n.catboost_prediction AS DOUBLE)

                    AS catboost,

                CAST(n.xgboost_prediction AS DOUBLE)

                    AS xgboost,

                CAST(n.catboost_hybrid AS DOUBLE)

                    AS catboost_hybrid,

                CAST(n.xgboost_hybrid AS DOUBLE)

                    AS xgboost_hybrid,

                CAST(w.weekly_actual AS DOUBLE)

                    AS weekly_native,

                COALESCE(

                    w.weekly_actual,

                    f.anchor_seed

                ) AS weekly_origin_proxy,

                CASE

                    WHEN w.weekly_actual IS NOT NULL

                    THEN 1

                    ELSE 0

                END AS weekly_native_available,

                CAST({b8_column} AS DOUBLE)

                    AS b8_candidate,

                {base.literal(b8_source)}

                    AS b8_source,

                {target_mismatch(
                    "f.actual_target",
                    "t.actual_target"
                )} AS technical_label_mismatch,

                {target_mismatch(
                    "f.actual_target",
                    "n.actual_target"
                )} AS nontechnical_label_mismatch,

                {baseline_label}

                    AS baseline_label_mismatch

            FROM {features} f

            INNER JOIN {tech} t

                ON f.METER_CODE = t.METER_CODE

                AND f.INTERVAL_END_TIME

                    = t.INTERVAL_END_TIME

            INNER JOIN {nt} n

                ON f.METER_CODE = n.METER_CODE

                AND f.INTERVAL_END_TIME

                    = n.INTERVAL_END_TIME

            INNER JOIN {baseline} b

                ON f.METER_CODE = b.METER_CODE

                AND f.INTERVAL_END_TIME

                    = b.INTERVAL_END_TIME

            LEFT JOIN {metadata} m

                ON f.METER_CODE = m.METER_CODE

            LEFT JOIN weekly_history w

                ON f.METER_CODE = w.METER_CODE

                AND w.INTERVAL_END_TIME = (

                    f.INTERVAL_END_TIME

                    - INTERVAL '7 days'

                    * CAST(

                        CEIL(

                            date_diff(

                                'second',

                                TIMESTAMP '{origin}',

                                f.INTERVAL_END_TIME

                            ) / 604800.0

                        ) AS BIGINT
                    )
                )
        """

        print("\nWriting integrated forecasts...")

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

        relation = base.parquet(temporary)

        invalid_conditions = " OR ".join(

            f"{base.quote(name)} IS NULL "

            f"OR NOT isfinite({base.quote(name)}) "

            f"OR {base.quote(name)} < 0"

            for name in ALL_MODELS
        )

        (
            rows,

            unique_keys,

            labels,

            meters,

            invalid,

            technical_mismatch,

            nt_mismatch,

            baseline_mismatch,

            missing_metadata,

            weekly_available,

            invalid_origins,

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

                SUM(technical_label_mismatch),

                SUM(nontechnical_label_mismatch),

                SUM(baseline_label_mismatch),

                COUNT(*) FILTER (

                    WHERE circle_id IS NULL

                    OR division_id IS NULL

                    OR substation_id IS NULL

                    OR circle IS NULL

                    OR division IS NULL

                    OR substation IS NULL
                ),

                SUM(weekly_native_available),

                COUNT(*) FILTER (

                    WHERE forecast_origin

                        IS DISTINCT FROM

                            TIMESTAMP '{origin}'
                )

            FROM {relation}

        """).fetchone()

        assert rows == base.EXPECTED_ROWS[month]

        assert unique_keys == rows

        assert invalid == 0

        assert technical_mismatch == 0

        assert nt_mismatch == 0

        assert baseline_mismatch == 0

        assert missing_metadata == 0

        assert invalid_origins == 0

        if month == "2026-10":

            assert labels == 0

            assert meters == 1387

        else:

            assert labels == rows

        # Since all four source files have exactly
        # the expected number of unique keys, equal
        # joined row counts establish exact alignment.

        audit = {

            "month": month,

            "forecast_rows": rows,

            "unique_keys": unique_keys,

            "meters": meters,

            "target_labels": labels,

            "technical_label_mismatch":
                technical_mismatch,

            "nontechnical_label_mismatch":
                nt_mismatch,

            "baseline_label_mismatch":
                baseline_mismatch,

            "missing_metadata":
                missing_metadata,

            "invalid_predictions": invalid,

            "invalid_origins": invalid_origins,

            "weekly_native_rows":
                weekly_available,

            "weekly_fallback_rows":

                rows - weekly_available,

            "weekly_native_coverage_pct":

                100 * weekly_available / rows,

            "status": "PASS",
        }

        temporary.replace(output)

        base.write_csv(

            REPORT_DIR /

            f"{month}_integration_audit.csv",

            [audit]
        )

        print("\n--- INTEGRATION VALIDATION ---")

        for key, value in audit.items():

            print(f"{key:30}: {value}")

        print("Common forecast keys: PASS")

    finally:

        con.close()

    return audit


# ============================================================
# JOINT TASK 3.2: COMMON-KEY MODEL BENCHMARKING
# ============================================================

def evaluate_month(month):

    con = base.connect()

    records = []

    try:

        relation = base.parquet(

            integrated_file(month)
        )

        print("\n--- COMMON-KEY METRICS ---")

        for model in ALL_MODELS:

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

                print(

                    f"{model:23} "

                    f"WAPE={wape:9.4f}% "

                    f"Bias={bias:9.4f}%"
                )

            else:

                wape = None

                mae = None

                rmse = None

                bias = None

                print(f"{model}: UNSCORED")

            records.append({

                "month": month,

                "model": model,

                "family": FAMILIES[model],

                "forecast_rows":
                    base.EXPECTED_ROWS[month],

                "scored_rows": n,

                "actual_sum": actual,

                "pred_sum": pred,

                "abs_error": ae,

                "sq_error": se,

                "wape_pct": wape,

                "mae": mae,

                "rmse": rmse,

                "bias_pct": bias,
            })

        # Native weekly-slot results are restricted
        # to available historical weekly observations.
        # They must not be ranked against full-scope
        # WAPE results.

        weekly = con.execute(f"""

            SELECT

                COUNT(*) AS total_rows,

                COUNT(weekly_native)

                    AS native_rows,

                COUNT(*) - COUNT(weekly_native)

                    AS fallback_rows,

                COUNT(actual_target)

                    AS actual_labels,

                COUNT(*) FILTER (

                    WHERE actual_target IS NOT NULL

                    AND weekly_native IS NOT NULL

                ) AS native_scored_rows,

                SUM(actual_target) FILTER (

                    WHERE weekly_native IS NOT NULL

                ) AS native_actual_sum,

                SUM(ABS(

                    weekly_native - actual_target

                )) AS native_absolute_error,

                100 * SUM(ABS(

                    weekly_native - actual_target

                )) / NULLIF(

                    SUM(actual_target) FILTER (

                        WHERE weekly_native IS NOT NULL

                    ),

                    0

                ) AS native_subset_wape_pct

            FROM {relation}

        """).fetchdf()

        weekly.insert(0, "month", month)

        weekly["native_coverage_pct"] = (

            100

            * weekly["native_rows"]

            / weekly["total_rows"]
        )

        weekly.to_csv(

            REPORT_DIR /

            f"{month}_weekly_baseline_coverage.csv",

            index=False
        )

    finally:

        con.close()

    base.write_csv(

        REPORT_DIR /

        f"{month}_joint_monthly_metrics.csv",

        records
    )

    return records


# ============================================================
# POOLED METRICS
# ============================================================

def pool(records, group, months):

    results = []

    for model in ALL_MODELS:

        selected = [

            row for row in records

            if row["model"] == model

            and row["month"] in months
        ]

        assert len(selected) == len(months)

        n = sum(

            row["scored_rows"]

            for row in selected
        )

        actual = sum(

            row["actual_sum"]

            for row in selected
        )

        pred = sum(

            row["pred_sum"]

            for row in selected
        )

        ae = sum(

            row["abs_error"]

            for row in selected
        )

        se = sum(

            row["sq_error"]

            for row in selected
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

        reference = base.B8_POOLED.get(group)

        wape = 100 * ae / actual

        results.append({

            "group": group,

            "model": model,

            "family": FAMILIES[model],

            "scored_rows": n,

            "actual_sum": actual,

            "pred_sum": pred,

            "abs_error": ae,

            "sq_error": se,

            "wape_pct": wape,

            "mae": ae / n,

            "rmse": math.sqrt(se / n),

            "bias_pct":

                100 * (pred - actual) / actual,

            "frozen_B8_wape_pct": reference,

            "improvement_vs_frozen_B8_pp": (

                reference - wape

                if reference is not None

                else None
            ),
        })

    return results


# ============================================================
# RECONCILE BOTH MEMBERS' PREVIOUS RESULTS
# ============================================================

def reconcile_member_metrics(pooled):

    previous = {

        "selected_anchor": 24.92155338714579,

        "core_history": 26.101361850547182,

        "blend_25": 24.78097421890595,

        "blend_50": 24.967962789509823,

        "historical_fallback": 24.959059,

        "catboost": 27.037339707892237,

        "xgboost": 27.04820421010419,

        "catboost_hybrid": 27.133980,

        "xgboost_hybrid": 27.196389,
    }

    output = []

    for model, expected in previous.items():

        current = next(

            row["wape_pct"]

            for row in pooled

            if row["model"] == model

            and row["group"] == "all_scored_months"
        )

        difference = abs(

            current - expected
        )

        passed = difference <= 0.0001

        output.append({

            "model": model,

            "previous_wape_pct": expected,

            "integrated_wape_pct": current,

            "absolute_difference_pp":
                difference,

            "status":

                "PASS" if passed else "FAIL",
        })

    base.write_csv(

        REPORT_DIR /

        "member_result_reconciliation.csv",

        output
    )

    print("\n--- MEMBER METRIC RECONCILIATION ---")

    print(

        pd.DataFrame(output)

        .to_string(index=False)
    )

    assert all(

        row["status"] == "PASS"

        for row in output

    ), "Member metrics differ from saved results"


# ============================================================
# B8 RECONCILIATION
# ============================================================

def reconcile_b8(records, pooled):

    frozen = next(

        row

        for row in base.read_csv(

            FROZEN_B8_REPORT
        )

        if row["model"] == "B8"
    )

    candidate = next(

        row

        for row in pooled

        if row["group"] == "all_scored_months"

        and row["model"] == "b8_candidate"
    )

    comparisons = [

        (
            "rows",

            float(frozen["rows"]),

            candidate["scored_rows"]
        ),

        (
            "actual_sum",

            float(frozen["actual_sum"]),

            candidate["actual_sum"]
        ),

        (
            "pred_sum",

            float(frozen["pred_sum"]),

            candidate["pred_sum"]
        ),

        (
            "absolute_error",

            float(frozen["abs_error"]),

            candidate["abs_error"]
        ),

        (
            "squared_error",

            float(frozen["sq_error"]),

            candidate["sq_error"]
        ),

        (
            "pooled_wape_pct",

            float(frozen["corrected_wape_pct"]),

            candidate["wape_pct"]
        ),
    ]

    audit = []

    for metric, expected, actual in comparisons:

        passed = math.isclose(

            expected,

            actual,

            rel_tol=1e-7,

            abs_tol=0.0001
        )

        audit.append({

            "metric": metric,

            "frozen_reference": expected,

            "historical_prediction_result":
                actual,

            "difference": actual - expected,

            "status":

                "PASS" if passed else "MISMATCH",
        })

    for month in SCORED:

        actual = next(

            row["wape_pct"]

            for row in records

            if row["month"] == month

            and row["model"] == "b8_candidate"
        )

        expected = base.B8_MONTHLY[month]

        passed = abs(

            actual - expected

        ) <= 0.0001

        audit.append({

            "metric": f"{month}_wape_pct",

            "frozen_reference": expected,

            "historical_prediction_result":
                actual,

            "difference": actual - expected,

            "status":

                "PASS" if passed else "MISMATCH",
        })

    base.write_csv(

        REPORT_DIR /

        "B8_reference_reconciliation.csv",

        audit
    )

    print("\n--- B8 RECONCILIATION ---")

    print(

        pd.DataFrame(audit)

        .to_string(index=False)
    )

    reconciled = all(

        row["status"] == "PASS"

        for row in audit
    )

    if reconciled:

        print(

            "B8 historical predictions reconcile "

            "with frozen corrected metrics."
        )

    else:

        print(

            "WARNING: Historical B8 prediction "

            "artifacts differ from frozen corrected metrics."
        )

        print(

            "Frozen corrected B8 remains the benchmark. "

            "Unreconciled prediction artifacts will "

            "not be used for model selection."
        )

    return reconciled


# ============================================================
# MODEL SHORTLIST
# ============================================================

def build_shortlist(
    pooled,
    b8_reconciled
):

    development = [

        row for row in pooled

        if row["group"] == "development"

        and (

            row["model"] in MEMBER_MODELS

            or (

                b8_reconciled

                and row["model"] == "b8_candidate"
            )
        )
    ]

    development.sort(

        key=lambda row: row["wape_pct"]
    )

    ranking = []

    for rank, row in enumerate(

        development,

        start=1
    ):

        name = row["model"]

        validation = next(

            result

            for result in pooled

            if result["group"] == "validation"

            and result["model"] == name
        )

        full = next(

            result

            for result in pooled

            if result["group"] == "all_scored_months"

            and result["model"] == name
        )

        ranking.append({

            "development_rank": rank,

            "model": name,

            "family": row["family"],

            "development_wape_pct":
                row["wape_pct"],

            "validation_wape_pct":
                validation["wape_pct"],

            "pooled_wape_pct":
                full["wape_pct"],

            "pooled_mae":
                full["mae"],

            "pooled_bias_pct":
                full["bias_pct"],

            "improvement_vs_B8_pp":

                full["improvement_vs_frozen_B8_pp"],

            "selection_status":

                "shortlisted"

                if rank <= 3

                else "comparison_candidate",
        })

    base.write_csv(

        REPORT_DIR /

        "joint_development_ranking.csv",

        ranking
    )

    shortlist = ranking[:3]

    # Preserve the conservative anchor even if
    # it is not among the development top three.

    if "selected_anchor" not in {

        row["model"]

        for row in shortlist
    }:

        anchor = next(

            row for row in ranking

            if row["model"] == "selected_anchor"
        ).copy()

        anchor["selection_status"] = (

            "conservative_reference"
        )

        shortlist.append(anchor)

    base.write_csv(

        REPORT_DIR /

        "joint_model_shortlist.csv",

        shortlist
    )

    base.write_csv(

        REPORT_DIR /

        "joint_baseline_register.csv",

        [

            {

                "reference": "Frozen_B8",

                "wape_pct":

                    base.B8_POOLED["all_scored_months"],

                "status":
                    "internal_corrected_benchmark",

                "historical_predictions_reconciled":
                    b8_reconciled,
            },

            {

                "reference": "Weekly_origin_proxy",

                "wape_pct":

                    next(

                        row["wape_pct"]

                        for row in pooled

                        if row["model"]

                            == "weekly_origin_proxy"

                        and row["group"]

                            == "all_scored_months"
                    ),

                "status":

                    "local_full_horizon_weekly_proxy",

                "historical_predictions_reconciled":
                    True,
            },
        ]
    )

    print("\n--- JOINT DEVELOPMENT RANKING ---")

    print(

        pd.DataFrame(ranking)

        .to_string(index=False)
    )

    print("\n--- SHORTLIST ---")

    print(

        pd.DataFrame(shortlist)[[

            "model",

            "development_wape_pct",

            "validation_wape_pct",

            "pooled_wape_pct",

            "selection_status"

        ]].to_string(index=False)
    )


# ============================================================
# CONSOLIDATED RESULTS
# ============================================================

def consolidate():

    records = []

    audits = []

    weekly = []

    for month in FOLDS:

        records.extend(

            numeric_records(

                REPORT_DIR /

                f"{month}_joint_monthly_metrics.csv"
            )
        )

        audit = base.read_csv(

            REPORT_DIR /

            f"{month}_integration_audit.csv"
        )[0]

        assert audit["status"] == "PASS"

        audits.append(audit)

        weekly.append(

            pd.read_csv(

                REPORT_DIR /

                f"{month}_weekly_baseline_coverage.csv"
            )
        )

    pooled = []

    for group, months in {

        "development": DEVELOPMENT,

        "validation": VALIDATION,

        "all_scored_months": SCORED,

    }.items():

        pooled.extend(

            pool(

                records,

                group,

                months
            )
        )

    base.write_csv(

        REPORT_DIR /

        "joint_monthly_metrics.csv",

        records
    )

    base.write_csv(

        REPORT_DIR /

        "joint_pooled_metrics.csv",

        pooled
    )

    base.write_csv(

        REPORT_DIR /

        "joint_integration_validation.csv",

        audits
    )

    pd.concat(

        weekly,

        ignore_index=True

    ).to_csv(

        REPORT_DIR /

        "weekly_baseline_coverage.csv",

        index=False
    )

    reconcile_member_metrics(pooled)

    b8_reconciled = reconcile_b8(

        records,

        pooled
    )

    build_shortlist(

        pooled,

        b8_reconciled
    )

    summary = pd.DataFrame(pooled)

    print("\n--- FINAL POOLED COMPARISON ---")

    print(

        summary[

            summary["group"]

            == "all_scored_months"

        ][[

            "model",

            "wape_pct",

            "mae",

            "bias_pct",

            "improvement_vs_frozen_B8_pp"

        ]].sort_values(

            "wape_pct"

        ).to_string(index=False)
    )

    print(

        "\nNote: b8_candidate is an artifact audit "

        "result unless reconciliation passes."
    )

    manifest = []

    for month in FOLDS:

        for model in ALL_MODELS:

            manifest.append({

                "month": month,

                "model": model,

                "family": FAMILIES[model],

                "prediction_file":

                    integrated_file(month).as_posix(),

                "prediction_column": model,

                "forecast_rows":

                    base.EXPECTED_ROWS[month],

                "status":

                    "UNSCORED"

                    if month == "2026-10"

                    else "backtest",
            })

    base.write_csv(

        REPORT_DIR /

        "joint_forecast_manifest.csv",

        manifest
    )

    print("\n--- FINAL JOINT VALIDATION ---")

    print("Technical member candidates: 4")

    print("Non-technical member candidates: 5")

    print("Baseline candidates: 2")

    print("Integrated forecasting months: 6")

    print("Common scored observations: 17,125,212")

    print("October forecast keys: 3,771,493")

    print("October remains UNSCORED")

    print("Member result reconciliation: PASS")

    print("Development shortlist: GENERATED")

    print("Final production selection: PENDING")

    print("\n--- JOINT BATCH 1 COMPLETE ---")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--month",

        choices=FOLDS + ["all"],

        default="all"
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

    for path in [

        JOINT_DIR,

        PRED_DIR,

        REPORT_DIR
    ]:

        path.mkdir(

            parents=True,

            exist_ok=True
        )

    print("--- STAGE 2 JOINT BATCH 1 ---")

    print("Candidate integration")

    print("Common-key benchmarking")

    print("Development model shortlisting")

    print("Existing models reused; no retraining")

    if args.consolidate:

        consolidate()

        return

    months = (

        FOLDS

        if args.month == "all"

        else [args.month]
    )

    for month in months:

        audit_path = (

            REPORT_DIR /

            f"{month}_integration_audit.csv"
        )

        metrics_path = (

            REPORT_DIR /

            f"{month}_joint_monthly_metrics.csv"
        )

        if (

            not args.force

            and integrated_file(month).exists()

            and audit_path.exists()

            and metrics_path.exists()

            and (

                REPORT_DIR /

                f"{month}_weekly_baseline_coverage.csv"

            ).exists()
        ):

            audit = base.read_csv(

                audit_path
            )[0]

            if audit["status"] == "PASS":

                print(

                    f"{month}: completed; skipping"
                )

                continue

        integrate_month(month)

        evaluate_month(month)

    if args.month == "all":

        consolidate()


if __name__ == "__main__":

    main()
