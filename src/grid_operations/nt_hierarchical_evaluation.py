import argparse
import calendar
import math
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

STAGE2 = ROOT / "outputs/stage2/nontechnical"

FEATURE_DIR = (
    ROOT / "data/processed/stage2/nontechnical/features"
)

SOURCE_DIR = STAGE2 / "task_2_5"
OUTPUT_DIR = STAGE2 / "task_2_8"
FIGURE_DIR = OUTPUT_DIR / "figures"
TEMP_DIR = OUTPUT_DIR / "_duckdb_temp"

for directory in [OUTPUT_DIR, FIGURE_DIR, TEMP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MEMORY_LIMIT = "2GB"
THREADS = 1
MIN_COVERAGE = 0.90

FOLDS = [
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
]

DEVELOPMENT = FOLDS[:3]
SCORED_MONTHS = FOLDS[:5]

EXPECTED_ROWS = {
    "2026-05": 3678110,
    "2026-06": 3540233,
    "2026-07": 3650381,
    "2026-08": 3679329,
    "2026-09": 2577159,
    "2026-10": 3771493,
}

MODELS = {
    "HistoricalFallback": "fallback_prediction",
    "CatBoost": "catboost_prediction",
    "XGBoost": "xgboost_prediction",
    "CatBoostHybrid": "catboost_hybrid",
    "XGBoostHybrid": "xgboost_hybrid",
}

LEVELS = {
    "feeder": [
        "circle",
        "division",
        "substation",
        "meter",
    ],
    "substation": [
        "circle",
        "division",
        "substation",
    ],
    "division": [
        "circle",
        "division",
    ],
    "circle": [
        "circle",
    ],
    "system": [
        "system_id",
    ],
}

ALIASES = {
    model: f"p{i}"
    for i, model in enumerate(MODELS)
}


# ============================================================
# UTILITIES
# ============================================================

def sql_path(path):
    return str(path).replace("\\", "/").replace("'", "''")


def connect():
    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{MEMORY_LIMIT}'"
    )

    con.execute(
        f"SET threads = {THREADS}"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    con.execute(
        f"SET temp_directory = '{sql_path(TEMP_DIR)}'"
    )

    return con


def prediction_path(month):
    filename = f"{month}_cold_start.parquet"

    preferred = SOURCE_DIR / "predictions" / filename

    if preferred.exists():
        return preferred

    matches = list(SOURCE_DIR.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Cannot uniquely locate {filename}: {matches}"
        )

    return matches[0]


def feature_path(month):
    path = FEATURE_DIR / f"{month}_features.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def save_csv(df, filename):
    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    print(f"Saved: {filename}")


def safe_divide(numerator, denominator):
    if pd.isna(numerator) or pd.isna(denominator):
        return np.nan

    if denominator == 0:
        return np.nan

    return numerator / denominator


def metric_values(n, actual, pred, abs_error, sq_error):
    if n == 0:
        return {
            "wape_pct": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "bias_pct": np.nan,
        }

    return {
        "wape_pct": 100 * safe_divide(
            abs_error, actual
        ),

        "mae": safe_divide(
            abs_error, n
        ),

        "rmse": math.sqrt(
            safe_divide(sq_error, n)
        ),

        "bias_pct": 100 * safe_divide(
            pred - actual, actual
        ),
    }


# ============================================================
# INPUT VALIDATION AND KEY ALIGNMENT
# ============================================================

def prepare_inputs(con, month):

    predictions = prediction_path(month)
    features = feature_path(month)

    print(f"Predictions: {predictions.name}")
    print(f"Features   : {features.name}")

    prediction_columns = ", ".join(
        f'CAST("{column}" AS DOUBLE) AS {ALIASES[model]}'
        for model, column in MODELS.items()
    )

    con.execute(f"""
        CREATE TEMP VIEW predictions AS

        SELECT
            CAST(METER_CODE AS VARCHAR) AS meter,
            CAST(INTERVAL_END_TIME AS TIMESTAMP) AS ts,

            CASE
                WHEN isfinite(
                    CAST(actual_target AS DOUBLE)
                )
                THEN CAST(actual_target AS DOUBLE)
                ELSE NULL
            END AS y,

            {prediction_columns}

        FROM read_parquet('{sql_path(predictions)}')
    """)

    con.execute(f"""
        CREATE TEMP VIEW feature_keys AS

        SELECT
            CAST(METER_CODE AS VARCHAR) AS meter,
            CAST(INTERVAL_END_TIME AS TIMESTAMP) AS ts,
            CAST(circle AS VARCHAR) AS circle,
            CAST(division AS VARCHAR) AS division,
            CAST(substation AS VARCHAR) AS substation

        FROM read_parquet('{sql_path(features)}')
    """)

    pred_rows, pred_unique = con.execute("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT (meter, ts))
        FROM predictions
    """).fetchone()

    feature_rows, feature_unique = con.execute("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT (meter, ts))
        FROM feature_keys
    """).fetchone()

    missing_features = con.execute("""
        SELECT COUNT(*)
        FROM predictions p

        ANTI JOIN feature_keys f
        ON p.meter = f.meter
        AND p.ts = f.ts
    """).fetchone()[0]

    missing_predictions = con.execute("""
        SELECT COUNT(*)
        FROM feature_keys f

        ANTI JOIN predictions p
        ON p.meter = f.meter
        AND p.ts = f.ts
    """).fetchone()[0]

    print("\n--- KEY VALIDATION ---")

    print(f"Prediction rows       : {pred_rows:,}")
    print(f"Unique prediction keys: {pred_unique:,}")
    print(f"Feature rows          : {feature_rows:,}")
    print(f"Unique feature keys   : {feature_unique:,}")
    print(f"Missing feature keys  : {missing_features:,}")
    print(f"Missing predictions   : {missing_predictions:,}")

    assert pred_rows == EXPECTED_ROWS[month]
    assert pred_rows == pred_unique

    assert feature_rows == feature_unique
    assert feature_rows == pred_rows

    assert missing_features == 0
    assert missing_predictions == 0

    con.execute("""
        CREATE TEMP TABLE base AS

        SELECT
            p.*,
            f.circle,
            f.division,
            f.substation,
            'SYSTEM' AS system_id

        FROM predictions p

        INNER JOIN feature_keys f
        ON p.meter = f.meter
        AND p.ts = f.ts
    """)

    metadata_missing = con.execute("""
        SELECT COUNT(*)

        FROM base

        WHERE circle IS NULL
           OR division IS NULL
           OR substation IS NULL
           OR TRIM(circle) = ''
           OR TRIM(division) = ''
           OR TRIM(substation) = ''
    """).fetchone()[0]

    invalid_conditions = " OR ".join(
        f"""
        {alias} IS NULL
        OR NOT isfinite({alias})
        OR {alias} < 0
        """
        for alias in ALIASES.values()
    )

    invalid_predictions = con.execute(f"""
        SELECT COUNT(*)
        FROM base
        WHERE {invalid_conditions}
    """).fetchone()[0]

    rows, meters, actual_count, negative_targets = (
        con.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT meter),
                COUNT(y),
                COUNT(*) FILTER (WHERE y < 0)

            FROM base
        """).fetchone()
    )

    assert rows == pred_rows
    assert metadata_missing == 0
    assert invalid_predictions == 0
    assert negative_targets == 0

    if month == "2026-10":
        assert actual_count == 0
        assert meters == 1387
    else:
        assert actual_count == rows

    # Each meter must belong to one hierarchy path.
    invalid_hierarchy = con.execute("""
        SELECT COUNT(*)

        FROM (
            SELECT meter

            FROM base

            GROUP BY meter

            HAVING COUNT(
                DISTINCT (
                    circle,
                    division,
                    substation
                )
            ) > 1
        )
    """).fetchone()[0]

    assert invalid_hierarchy == 0

    print(f"Unique meters         : {meters:,}")
    print(f"Missing metadata      : {metadata_missing:,}")
    print(f"Invalid predictions   : {invalid_predictions:,}")
    print(f"Invalid hierarchy     : {invalid_hierarchy:,}")
    print(f"Available labels      : {actual_count:,}")

    print("Input validation      : PASS")

    return {
        "month": month,
        "rows": rows,
        "meters": meters,
        "available_labels": actual_count,
        "missing_features": missing_features,
        "missing_predictions": missing_predictions,
        "missing_metadata": metadata_missing,
        "invalid_predictions": invalid_predictions,
        "invalid_hierarchy": invalid_hierarchy,
        "status": "PASS",
    }


# ============================================================
# HIERARCHICAL AGGREGATION
# ============================================================

def create_hierarchy(con, level):

    keys = LEVELS[level]
    group_keys = ", ".join(keys)

    con.execute("DROP TABLE IF EXISTS expected")
    con.execute("DROP TABLE IF EXISTS aggregated")

    # Reporting denominator:
    # distinct meters represented in each monthly key set.
    con.execute(f"""
        CREATE TEMP TABLE expected AS

        SELECT
            {group_keys},
            COUNT(DISTINCT meter) AS expected_meters

        FROM base

        GROUP BY {group_keys}
    """)

    prediction_sums = ", ".join(
        f"SUM({alias}) AS {alias}"
        for alias in ALIASES.values()
    )

    # Aggregate forecasts and actuals BEFORE calculating error.
    con.execute(f"""
        CREATE TEMP TABLE aggregated AS

        WITH totals AS (

            SELECT
                ts,
                {group_keys},
                COUNT(*) AS reporting_meters,
                SUM(y) AS y,
                {prediction_sums}

            FROM base

            GROUP BY ts, {group_keys}
        )

        SELECT
            t.*,
            e.expected_meters,

            CAST(t.reporting_meters AS DOUBLE)
                / e.expected_meters AS coverage

        FROM totals t

        JOIN expected e
        USING ({group_keys})
    """)

    invalid_coverage = con.execute("""
        SELECT COUNT(*)

        FROM aggregated

        WHERE coverage IS NULL
           OR coverage <= 0
           OR coverage > 1
    """).fetchone()[0]

    assert invalid_coverage == 0


def get_summary_sql(group_keys=None, where="TRUE"):

    fields = []

    if group_keys:
        fields.extend(group_keys)

    fields.extend([
        "COUNT(*) AS observations",
        "COUNT(y) AS scored_observations",
        "SUM(reporting_meters) AS feeder_rows",
        "AVG(coverage) AS mean_coverage",
        "SUM(y) AS actual_sum",
    ])

    for alias in ALIASES.values():

        fields.extend([
            f"SUM({alias}) AS {alias}_forecast_sum",

            f"""
            SUM(
                CASE
                    WHEN y IS NOT NULL
                    THEN {alias}
                END
            ) AS {alias}_pred_sum
            """,

            f"""
            SUM(
                ABS({alias} - y)
            ) AS {alias}_abs_error
            """,

            f"""
            SUM(
                POWER({alias} - y, 2)
            ) AS {alias}_sq_error
            """,
        ])

    query = f"""
        SELECT
            {", ".join(fields)}

        FROM aggregated

        WHERE {where}
    """

    if group_keys:
        query += (
            " GROUP BY " + ", ".join(group_keys)
        )

    return query


def convert_metrics(row, month, level, scope):

    results = []

    for model, alias in ALIASES.items():

        n = int(row["scored_observations"])

        actual_sum = row["actual_sum"]
        pred_sum = row[f"{alias}_pred_sum"]
        abs_error = row[f"{alias}_abs_error"]
        sq_error = row[f"{alias}_sq_error"]

        record = {
            "month": month,
            "level": level,
            "scope": scope,
            "model": model,

            "observations": int(
                row["observations"]
            ),

            "scored_observations": n,

            "feeder_rows": (
                int(row["feeder_rows"])
                if pd.notna(row["feeder_rows"])
                else 0
            ),

            "mean_coverage_pct":
                row["mean_coverage"] * 100,

            "actual_sum": actual_sum,
            "pred_sum": pred_sum,

            "forecast_sum":
                row[f"{alias}_forecast_sum"],

            "abs_error": abs_error,
            "sq_error": sq_error,
        }

        record.update(
            metric_values(
                n,
                actual_sum,
                pred_sum,
                abs_error,
                sq_error
            )
        )

        results.append(record)

    return results


# ============================================================
# COVERAGE EVALUATION
# ============================================================

def evaluate_coverage(con, month, level):

    year, month_number = map(
        int, month.split("-")
    )

    days = calendar.monthrange(
        year, month_number
    )[1]

    intervals_per_group = days * 96

    groups = con.execute("""
        SELECT COUNT(*)
        FROM expected
    """).fetchone()[0]

    (
        observations,
        qualified,
        mean_coverage,
        min_coverage,
        feeder_rows
    ) = con.execute(f"""
        SELECT
            COUNT(*),

            COUNT(*) FILTER (
                WHERE coverage >= {MIN_COVERAGE}
            ),

            AVG(coverage),
            MIN(coverage),
            SUM(reporting_meters)

        FROM aggregated
    """).fetchone()

    potential = groups * intervals_per_group

    assert observations <= potential

    return {
        "month": month,
        "level": level,
        "groups": groups,

        "potential_group_intervals": potential,

        "observed_group_intervals":
            observations,

        "absent_group_intervals":
            potential - observations,

        "qualified_group_intervals":
            qualified,

        "observed_interval_pct":
            100 * safe_divide(
                observations, potential
            ),

        "qualified_observed_pct":
            100 * safe_divide(
                qualified, observations
            ),

        "qualified_potential_pct":
            100 * safe_divide(
                qualified, potential
            ),

        "mean_reporting_coverage_pct":
            mean_coverage * 100,

        "minimum_reporting_coverage_pct":
            min_coverage * 100,

        "contributing_feeder_rows":
            int(feeder_rows),
    }


# ============================================================
# MONTHLY EVALUATION
# ============================================================

def evaluate_month(month):

    print("\n" + "=" * 60)
    print(f"HIERARCHICAL EVALUATION: {month}")
    print("=" * 60)

    con = connect()

    monthly_results = []
    coverage_results = []
    group_results = []

    reference_actual = None
    reference_predictions = None

    try:

        input_audit = prepare_inputs(
            con, month
        )

        for level, keys in LEVELS.items():

            print(f"\n--- LEVEL: {level.upper()} ---")

            create_hierarchy(con, level)

            coverage = evaluate_coverage(
                con, month, level
            )

            coverage_results.append(coverage)

            print(
                f"Hierarchy groups: "
                f"{coverage['groups']:,}"
            )

            print(
                f"Observed intervals: "
                f"{coverage['observed_group_intervals']:,}"
            )

            print(
                f"Qualified intervals: "
                f"{coverage['qualified_group_intervals']:,}"
            )

            print(
                f"Mean reporting coverage: "
                f"{coverage['mean_reporting_coverage_pct']:.2f}%"
            )

            scopes = {
                "all_available": "TRUE",

                "coverage_90":
                    f"coverage >= {MIN_COVERAGE}",
            }

            for scope, condition in scopes.items():

                summary = con.execute(
                    get_summary_sql(
                        where=condition
                    )
                ).df().iloc[0]

                results = convert_metrics(
                    summary,
                    month,
                    level,
                    scope
                )

                monthly_results.extend(results)

                # Aggregation must preserve total available
                # actual demand and total forecasts.
                if scope == "all_available":

                    assert int(
                        summary["feeder_rows"]
                    ) == EXPECTED_ROWS[month]

                    current_predictions = {
                        model: float(
                            summary[
                                f"{alias}_forecast_sum"
                            ]
                        )

                        for model, alias
                        in ALIASES.items()
                    }

                    if level == "feeder":

                        reference_actual = (
                            summary["actual_sum"]
                        )

                        reference_predictions = (
                            current_predictions
                        )

                    else:

                        if month != "2026-10":

                            assert math.isclose(
                                summary["actual_sum"],
                                reference_actual,
                                rel_tol=1e-8,
                                abs_tol=0.01
                            )

                        for model in MODELS:

                            assert math.isclose(
                                current_predictions[model],
                                reference_predictions[model],
                                rel_tol=1e-8,
                                abs_tol=0.01
                            )

                if month != "2026-10":

                    display = pd.DataFrame(
                        results
                    )

                    print(f"\nScope: {scope}")

                    print(
                        display[
                            [
                                "model",
                                "scored_observations",
                                "wape_pct",
                                "mae",
                                "bias_pct"
                            ]
                        ]
                        .sort_values("wape_pct")
                        .to_string(index=False)
                    )

                else:

                    print(
                        f"Scope: {scope} "
                        "- October UNSCORED"
                    )

            # Save individual feeder/substation/division/
            # circle/system performance summaries.
            group_summary = con.execute(
                get_summary_sql(
                    group_keys=keys
                )
            ).df()

            for _, row in group_summary.iterrows():

                results = convert_metrics(
                    row,
                    month,
                    level,
                    "all_available"
                )

                for record in results:

                    for key in keys:
                        record[key] = row[key]

                    group_results.append(record)

            print("Aggregation reconciliation: PASS")

            con.execute("DROP TABLE aggregated")
            con.execute("DROP TABLE expected")

        metrics = pd.DataFrame(
            monthly_results
        )

        coverage_df = pd.DataFrame(
            coverage_results
        )

        groups_df = pd.DataFrame(
            group_results
        )

        save_csv(
            metrics,
            f"{month}_hierarchy_metrics.csv"
        )

        save_csv(
            coverage_df,
            f"{month}_hierarchy_coverage.csv"
        )

        save_csv(
            groups_df,
            f"{month}_hierarchy_group_metrics.csv"
        )

        save_csv(
            pd.DataFrame([input_audit]),
            f"{month}_hierarchy_audit.csv"
        )

        print("\nMonthly hierarchical evaluation: PASS")

    finally:
        con.close()


# ============================================================
# POOLED METRICS
# ============================================================

def calculate_pooled(monthly):

    output = []

    periods = {
        "development": DEVELOPMENT,

        "inspected_validation": [
            "2026-08",
            "2026-09"
        ],

        "all_scored_months": SCORED_MONTHS,
    }

    for period, months in periods.items():

        subset = monthly[
            monthly["month"].isin(months)
        ]

        grouped = subset.groupby(
            ["level", "scope", "model"],
            sort=False
        )

        for (level, scope, model), group in grouped:

            n = int(
                group["scored_observations"].sum()
            )

            actual = group["actual_sum"].sum(
                min_count=1
            )

            pred = group["pred_sum"].sum(
                min_count=1
            )

            abs_error = group["abs_error"].sum(
                min_count=1
            )

            sq_error = group["sq_error"].sum(
                min_count=1
            )

            record = {
                "period": period,
                "level": level,
                "scope": scope,
                "model": model,
                "scored_observations": n,

                "feeder_rows": int(
                    group["feeder_rows"].sum()
                ),

                "actual_sum": actual,
                "pred_sum": pred,
                "abs_error": abs_error,
                "sq_error": sq_error,
            }

            record.update(
                metric_values(
                    n,
                    actual,
                    pred,
                    abs_error,
                    sq_error
                )
            )

            output.append(record)

    return pd.DataFrame(output)


# ============================================================
# ERROR CANCELLATION
# ============================================================

def calculate_error_cancellation(pooled):

    # Only use identical reporting keys:
    # the all_available scope at every hierarchy level.

    subset = pooled[
        pooled["scope"] == "all_available"
    ].copy()

    references = subset[
        subset["level"] == "feeder"
    ][
        ["period", "model", "wape_pct", "abs_error"]
    ].rename(columns={
        "wape_pct": "feeder_wape_pct",
        "abs_error": "feeder_abs_error",
    })

    result = subset.merge(
        references,
        on=["period", "model"],
        how="left",
        validate="many_to_one"
    )

    result["wape_reduction_pp"] = (
        result["feeder_wape_pct"]
        - result["wape_pct"]
    )

    result["error_cancellation_pct"] = (
        100 * (
            1 - result["abs_error"]
            / result["feeder_abs_error"].replace(
                0, np.nan
            )
        )
    )

    # Aggregation cannot increase total absolute error
    # when all underlying observations are identical.
    assert (
        result["wape_reduction_pp"] >= -1e-7
    ).all()

    return result


# ============================================================
# FIGURES
# ============================================================

def generate_figures(pooled, coverage):

    subset = pooled[
        (pooled["period"] == "all_scored_months")
        & (pooled["scope"] == "all_available")
    ]

    levels = list(LEVELS)

    pivot = subset.pivot(
        index="level",
        columns="model",
        values="wape_pct"
    ).reindex(levels)

    ax = pivot.plot(
        kind="bar",
        figsize=(13, 7),
        width=0.8
    )

    ax.set_title(
        "Forecast Accuracy Across Distribution Hierarchy"
    )

    ax.set_xlabel("Aggregation level")
    ax.set_ylabel("Pooled WAPE (%)")

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.xticks(rotation=0)
    plt.legend(fontsize=9)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "01_hierarchy_wape.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(11, 6))

    for model in MODELS:

        model_data = subset[
            subset["model"] == model
        ].set_index("level").reindex(levels)

        plt.plot(
            levels,
            model_data["wape_pct"],
            marker="o",
            linewidth=2,
            label=model
        )

    plt.title(
        "Error Reduction Through Hierarchical Aggregation"
    )

    plt.xlabel("Hierarchy level")
    plt.ylabel("WAPE (%)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "02_aggregation_error_reduction.png",
        dpi=200
    )

    plt.close()

    coverage_pivot = coverage.pivot(
        index="month",
        columns="level",
        values="qualified_potential_pct"
    ).reindex(columns=levels)

    ax = coverage_pivot.plot(
        kind="bar",
        figsize=(13, 7)
    )

    ax.set_title(
        "Qualified Reporting Coverage by Month"
    )

    ax.set_ylabel(
        "Qualified potential group intervals (%)"
    )

    ax.set_xlabel("Forecast month")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "03_hierarchy_reporting_coverage.png",
        dpi=200
    )

    plt.close()

    print("Three hierarchy figures generated.")


# ============================================================
# CONSOLIDATION
# ============================================================

def consolidate():

    monthly_parts = []
    coverage_parts = []
    group_parts = []
    audit_parts = []

    for month in FOLDS:

        monthly_parts.append(
            pd.read_csv(
                OUTPUT_DIR
                / f"{month}_hierarchy_metrics.csv"
            )
        )

        coverage_parts.append(
            pd.read_csv(
                OUTPUT_DIR
                / f"{month}_hierarchy_coverage.csv"
            )
        )

        group_parts.append(
            pd.read_csv(
                OUTPUT_DIR
                / f"{month}_hierarchy_group_metrics.csv"
            )
        )

        audit_parts.append(
            pd.read_csv(
                OUTPUT_DIR
                / f"{month}_hierarchy_audit.csv"
            )
        )

    monthly = pd.concat(
        monthly_parts,
        ignore_index=True
    )

    coverage = pd.concat(
        coverage_parts,
        ignore_index=True
    )

    group_metrics = pd.concat(
        group_parts,
        ignore_index=True
    )

    audit = pd.concat(
        audit_parts,
        ignore_index=True
    )

    assert len(monthly) == 300
    assert len(coverage) == 30

    assert (audit["status"] == "PASS").all()

    october = monthly[
        monthly["month"] == "2026-10"
    ]

    assert (
        october["scored_observations"] == 0
    ).all()

    assert october["wape_pct"].isna().all()

    pooled = calculate_pooled(monthly)

    cancellation = calculate_error_cancellation(
        pooled
    )

    save_csv(
        monthly,
        "hierarchy_monthly_metrics.csv"
    )

    save_csv(
        pooled,
        "hierarchy_pooled_metrics.csv"
    )

    save_csv(
        coverage,
        "hierarchy_coverage.csv"
    )

    save_csv(
        group_metrics,
        "hierarchy_group_metrics.csv"
    )

    save_csv(
        cancellation,
        "hierarchy_error_cancellation.csv"
    )

    save_csv(
        audit,
        "hierarchy_validation.csv"
    )

    # Identify best models separately for each level,
    # period and reporting scope.

    valid = pooled.dropna(
        subset=["wape_pct"]
    )

    best_indices = valid.groupby(
        ["period", "level", "scope"]
    )["wape_pct"].idxmin()

    best_models = valid.loc[
        best_indices
    ].reset_index(drop=True)

    save_csv(
        best_models,
        "hierarchy_best_models.csv"
    )

    # Preserve the official corrected baseline reference
    # separately rather than treating legacy predictions
    # as corrected B8 forecasts.

    baseline_reference = (
        ROOT
        / "outputs/operational_analysis/statistics"
        / "baseline_hierarchical_comparison.csv"
    )

    if baseline_reference.exists():

        shutil.copy2(
            baseline_reference,
            OUTPUT_DIR
            / "stage1_hierarchy_reference.csv"
        )

        print(
            "Stage 1 hierarchy reference copied."
        )

    # Compare the feeder-level models with frozen B8
    # only on the common scored evaluation keys.

    benchmark_values = {
        "development": 26.465108502142595,
        "all_scored_months": 24.884812103971484,
    }

    baseline_comparison = pooled[
        (pooled["level"] == "feeder")
        & (pooled["scope"] == "all_available")
        & (
            pooled["period"].isin(
                benchmark_values
            )
        )
    ].copy()

    baseline_comparison["B8_wape_pct"] = (
        baseline_comparison["period"].map(
            benchmark_values
        )
    )

    baseline_comparison["improvement_vs_B8_pp"] = (
        baseline_comparison["B8_wape_pct"]
        - baseline_comparison["wape_pct"]
    )

    save_csv(
        baseline_comparison,
        "hierarchy_feeder_baseline_comparison.csv"
    )

    generate_figures(
        pooled, coverage
    )

    print("\n--- POOLED HIERARCHICAL WAPE ---")

    display = pooled[
        (pooled["period"] == "all_scored_months")
        & (pooled["scope"] == "all_available")
    ].pivot(
        index="level",
        columns="model",
        values="wape_pct"
    ).reindex(list(LEVELS))

    print(display.round(4).to_string())

    print("\n--- BEST MODELS BY HIERARCHY ---")

    display_best = best_models[
        (
            best_models["period"]
            == "all_scored_months"
        )
        & (
            best_models["scope"]
            == "all_available"
        )
    ]

    print(
        display_best[
            [
                "level",
                "model",
                "wape_pct",
                "mae",
                "bias_pct"
            ]
        ].to_string(index=False)
    )

    print("\n--- OCTOBER HIERARCHY COVERAGE ---")

    print(
        coverage[
            coverage["month"] == "2026-10"
        ][
            [
                "level",
                "groups",
                "observed_group_intervals",
                "qualified_group_intervals",
                "mean_reporting_coverage_pct"
            ]
        ].to_string(index=False)
    )

    print("\nOctober remains UNSCORED.")
    print("All hierarchy validation checks: PASS")
    print("Hierarchical consolidation complete.")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--month",
        choices=FOLDS + ["all"],
        default=None
    )

    parser.add_argument(
        "--consolidate",
        action="store_true"
    )

    args = parser.parse_args()

    print(
        "--- STAGE 2 NON-TECHNICAL TASK 2.8 ---"
    )

    print("Hierarchical forecasting evaluation")

    print(f"Memory limit: {MEMORY_LIMIT}")
    print(f"Threads: {THREADS}")

    print(
        f"Minimum reporting coverage: "
        f"{MIN_COVERAGE * 100:.0f}%"
    )

    print(f"Hierarchy levels: {len(LEVELS)}")
    print(f"Forecast models: {len(MODELS)}")

    if args.month == "all":

        for month in FOLDS:
            evaluate_month(month)

        consolidate()

    elif args.month:

        evaluate_month(args.month)

    elif args.consolidate:

        consolidate()

    else:

        parser.error(
            "Specify --month or --consolidate"
        )

    print(
        "\n--- HIERARCHICAL EXPERIMENT COMPLETE ---"
    )


if __name__ == "__main__":
    main()