
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Allow imports from src/forecasting.

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "forecasting"
    )
)

import stage2_lightgbm as base  # type: ignore[import-not-found]
import stage2_objective_ablation as ablation  # type: ignore[import-not-found]
import stage2_seasonal_tuning as seasonal  # type: ignore[import-not-found]


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/processed/stage2")

INTERVAL_DIR = ROOT / "forecast_uncertainty"

REPORT_UNCERTAINTY = Path(
    "outputs/stage2/technical/task_1_9"
)

REPORT_FINAL = Path(
    "outputs/stage2/technical/task_1_10"
)

FIGURE_DIR = REPORT_UNCERTAINTY / "figures"

TECHNICAL_ROOT = Path(
    "outputs/stage2/technical"
)

CANDIDATES = [
    "selected_anchor",
    "core_history",
    "blend_25",
    "blend_50",
]

SCORED = base.DEVELOPMENT + base.VALIDATION

FOLDS = SCORED + ["2026-10"]

MIN_CALIBRATION_ROWS = 2000

EXPLANATION_SAMPLE = 2048

CHECKS = []


# ============================================================
# UTILITIES
# ============================================================

def record_check(name, passed, detail=""):

    status = "PASS" if passed else "FAIL"

    CHECKS.append({

        "check": name,

        "status": status,

        "detail": detail,
    })

    print(f"[{status}] {name}: {detail}")

    if not passed:

        raise RuntimeError(

            f"Validation failed: {name}"
        )


def seasonal_files(months):

    paths = [

        base.literal(

            seasonal.seasonal_file(m)

            .resolve().as_posix()
        )

        for m in months
    ]

    return (

        "read_parquet(["

        + ", ".join(paths)

        + "])"
    )


def save_table(path, frame):

    frame.to_csv(

        path,

        index=False
    )


# ============================================================
# TASK 1.9(A): HISTORICAL UNCERTAINTY CALIBRATION
# ============================================================

def calibrate(month, candidate):

    # Only completed months strictly before the
    # forecast origin are eligible.

    months = [

        m for m in SCORED

        if m < month
    ]

    assert months

    for m in months:

        assert m < month

    con = base.connect()

    try:

        relation = seasonal_files(months)

        column = base.quote(candidate)

        result = con.execute(f"""

            WITH errors AS (

                SELECT

                    history_category,

                    ABS(

                        actual_target - {column}

                    ) / (1.0 + {column})

                        AS normalized_error

                FROM {relation}

                WHERE actual_target IS NOT NULL

                AND isfinite(actual_target)

                AND isfinite({column})

                AND actual_target >= 0

                AND {column} >= 0
            )

            SELECT

                COALESCE(

                    history_category,

                    '__GLOBAL__'

                ) AS history_category,

                COUNT(*) AS calibration_rows,

                quantile_disc(

                    normalized_error,

                    0.80

                ) AS q80,

                quantile_disc(

                    normalized_error,

                    0.95

                ) AS q95

            FROM errors

            GROUP BY GROUPING SETS (

                (history_category),

                ()
            )

        """).fetchdf()

    finally:

        con.close()

    assert len(result) > 0

    global_row = result[

        result["history_category"] == "__GLOBAL__"
    ]

    assert len(global_row) == 1

    assert int(

        global_row.iloc[0]["calibration_rows"]

    ) == sum(

        base.EXPECTED_ROWS[m]

        for m in months
    )

    assert np.isfinite(

        result[["q80", "q95"]].to_numpy()

    ).all()

    assert (

        result["q95"] >= result["q80"]

    ).all()

    assert (

        result["q80"] >= 0

    ).all()

    result.insert(0, "forecast_month", month)

    result.insert(1, "candidate", candidate)

    result["calibration_months"] = ";".join(months)

    result["calibration_method"] = (

        "empirical_normalized_absolute_error"
    )

    return result


# ============================================================
# GENERATE FORECAST INTERVAL QUERY
# ============================================================

def interval_query(
    month,
    candidate,
    calibration
):

    relation = base.parquet(

        seasonal.seasonal_file(month)
    )

    source = base.quote(candidate)

    global_row = calibration[

        calibration["history_category"]

        == "__GLOBAL__"

    ].iloc[0]

    global_80 = float(global_row["q80"])

    global_95 = float(global_row["q95"])

    global_n = int(

        global_row["calibration_rows"]
    )

    local = calibration[

        calibration["history_category"]

        != "__GLOBAL__"
    ]

    cases_80 = []
    cases_95 = []
    cases_n = []
    available = []

    for _, row in local.iterrows():

        category = row["history_category"]

        n = int(row["calibration_rows"])

        if n < MIN_CALIBRATION_ROWS:

            continue

        literal = base.literal(category)

        cases_80.append(

            f"WHEN history_category = {literal} "

            f"THEN {float(row['q80'])}"
        )

        cases_95.append(

            f"WHEN history_category = {literal} "

            f"THEN {float(row['q95'])}"
        )

        cases_n.append(

            f"WHEN history_category = {literal} "

            f"THEN {n}"
        )

        available.append(literal)

    def make_case(conditions, default):

        if not conditions:

            return str(default)

        return (

            "CASE "

            + " ".join(conditions)

            + f" ELSE {default} END"
        )

    q80_sql = make_case(

        cases_80,

        global_80
    )

    q95_sql = make_case(

        cases_95,

        global_95
    )

    n_sql = make_case(

        cases_n,

        global_n
    )

    source_sql = (

        "CASE WHEN history_category IN ("

        + ", ".join(available)

        + ") THEN 'history_category' "

        + "ELSE 'global' END"

        if available

        else "'global'"
    )

    return f"""

        WITH points AS (

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                actual_target,

                history_category,

                {base.literal(candidate)}

                    AS forecast_candidate,

                CAST({source} AS DOUBLE)

                    AS prediction,

                {q80_sql} AS q80,

                {q95_sql} AS q95,

                {n_sql} AS calibration_rows,

                {source_sql}

                    AS calibration_source

            FROM {relation}
        )

        SELECT

            METER_CODE,

            INTERVAL_END_TIME,

            actual_target,

            history_category,

            forecast_candidate,

            prediction,

            GREATEST(

                0.0,

                prediction

                - q80 * (1.0 + prediction)

            ) AS lower_80,

            prediction

                + q80 * (1.0 + prediction)

                AS upper_80,

            GREATEST(

                0.0,

                prediction

                - q95 * (1.0 + prediction)

            ) AS lower_95,

            prediction

                + q95 * (1.0 + prediction)

                AS upper_95,

            calibration_rows,

            calibration_source

        FROM points
    """


# ============================================================
# CHRONOLOGICAL INTERVAL COVERAGE EVALUATION
# ============================================================

def interval_coverage(
    month,
    candidate,
    query
):

    con = base.connect()

    try:

        frame = con.execute(f"""

            SELECT

                COALESCE(

                    history_category,

                    '__ALL__'

                ) AS history_category,

                COUNT(*) AS scored_rows,

                100.0 * AVG(

                    CAST(

                        actual_target

                        BETWEEN lower_80

                        AND upper_80

                        AS DOUBLE
                    )

                ) AS coverage_80_pct,

                100.0 * AVG(

                    CAST(

                        actual_target

                        BETWEEN lower_95

                        AND upper_95

                        AS DOUBLE
                    )

                ) AS coverage_95_pct,

                AVG(

                    upper_80 - lower_80

                ) AS mean_width_80,

                AVG(

                    upper_95 - lower_95

                ) AS mean_width_95,

                100.0 * AVG(

                    CAST(

                        actual_target < lower_95

                        AS DOUBLE
                    )

                ) AS below_lower_95_pct,

                100.0 * AVG(

                    CAST(

                        actual_target > upper_95

                        AS DOUBLE
                    )

                ) AS above_upper_95_pct

            FROM ({query})

            WHERE actual_target IS NOT NULL

            GROUP BY GROUPING SETS (

                (history_category),

                ()
            )

        """).fetchdf()

    finally:

        con.close()

    frame.insert(0, "month", month)

    frame.insert(1, "candidate", candidate)

    frame["nominal_80_pct"] = 80.0

    frame["nominal_95_pct"] = 95.0

    frame["coverage_gap_80_pp"] = (

        frame["coverage_80_pct"] - 80.0
    )

    frame["coverage_gap_95_pp"] = (

        frame["coverage_95_pct"] - 95.0
    )

    overall = frame[

        frame["history_category"] == "__ALL__"

    ].iloc[0]

    assert int(

        overall["scored_rows"]

    ) == base.EXPECTED_ROWS[month]

    print(

        f"{month} | {candidate:18} | "

        f"80% coverage={overall['coverage_80_pct']:.2f}% | "

        f"95% coverage={overall['coverage_95_pct']:.2f}%"
    )

    return frame


# ============================================================
# OCTOBER INTERVAL EXPORT
# ============================================================

def export_october(candidate, query):

    output = (

        INTERVAL_DIR /

        f"2026-10_{candidate}_intervals.parquet"
    )

    temporary = output.with_suffix(
        ".tmp.parquet"
    )

    temporary.unlink(missing_ok=True)

    con = base.connect()

    try:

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

        relation = base.parquet(
            temporary
        )

        rows, keys, labels, meters, invalid = (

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

                        WHERE prediction IS NULL

                        OR lower_80 IS NULL

                        OR upper_80 IS NULL

                        OR lower_95 IS NULL

                        OR upper_95 IS NULL

                        OR NOT isfinite(prediction)

                        OR NOT isfinite(lower_80)

                        OR NOT isfinite(upper_80)

                        OR NOT isfinite(lower_95)

                        OR NOT isfinite(upper_95)

                        OR lower_95 < 0

                        OR lower_80 < lower_95

                        OR prediction < lower_80

                        OR upper_80 < prediction

                        OR upper_95 < upper_80

                    )

                FROM {relation}

            """).fetchone()
        )

        assert rows == 3771493

        assert keys == rows

        assert labels == 0

        assert meters == 1387

        assert invalid == 0

        missing = con.execute(f"""

            SELECT COUNT(*)

            FROM (

                SELECT

                    METER_CODE,

                    INTERVAL_END_TIME

                FROM {base.parquet(
                    base.feature_file("2026-10")
                )}

                EXCEPT

                SELECT

                    METER_CODE,

                    INTERVAL_END_TIME

                FROM {relation}
            )

        """).fetchone()[0]

        assert missing == 0

        summary = con.execute(f"""

            SELECT

                history_category,

                COUNT(*) AS forecast_rows,

                AVG(prediction) AS mean_prediction,

                AVG(

                    upper_80 - lower_80

                ) AS mean_width_80,

                AVG(

                    upper_95 - lower_95

                ) AS mean_width_95,

                COUNT(*) FILTER (

                    WHERE calibration_source = 'global'

                ) AS global_fallback_rows

            FROM {relation}

            GROUP BY history_category

        """).fetchdf()

        summary.insert(0, "candidate", candidate)

    finally:

        con.close()

    temporary.replace(output)

    audit = {

        "candidate": candidate,

        "forecast_rows": rows,

        "unique_keys": keys,

        "meters": meters,

        "target_labels": labels,

        "missing_keys": missing,

        "invalid_intervals": invalid,

        "prediction_file": output.as_posix(),

        "status": "PASS",
    }

    print(

        f"October: {candidate} | "

        f"{rows:,} valid intervals saved"
    )

    return audit, summary


# ============================================================
# UNCERTAINTY EXPERIMENT
# ============================================================

def uncertainty_experiment():

    calibration_records = []

    coverage_records = []

    october_audits = []

    october_summaries = []

    availability = []

    for month in FOLDS:

        eligible = [

            m for m in SCORED

            if m < month
        ]

        for candidate in CANDIDATES:

            if not eligible:

                availability.append({

                    "month": month,

                    "candidate": candidate,

                    "calibration_months": "",

                    "status":
                        "no_prior_backtest_available",
                })

                continue

            print("\n" + "-" * 60)

            print(

                f"CALIBRATION: {month} | {candidate}"
            )

            calibration = calibrate(

                month,

                candidate
            )

            calibration_records.append(
                calibration
            )

            availability.append({

                "month": month,

                "candidate": candidate,

                "calibration_months":
                    ";".join(eligible),

                "status": "calibrated",
            })

            query = interval_query(

                month,

                candidate,

                calibration
            )

            if month == "2026-10":

                audit, summary = export_october(

                    candidate,

                    query
                )

                october_audits.append(audit)

                october_summaries.append(
                    summary
                )

            else:

                coverage = interval_coverage(

                    month,

                    candidate,

                    query
                )

                coverage_records.append(
                    coverage
                )

    calibration_all = pd.concat(

        calibration_records,

        ignore_index=True
    )

    coverage_all = pd.concat(

        coverage_records,

        ignore_index=True
    )

    october_all = pd.concat(

        october_summaries,

        ignore_index=True
    )

    save_table(

        REPORT_UNCERTAINTY /

        "uncertainty_calibration.csv",

        calibration_all
    )

    save_table(

        REPORT_UNCERTAINTY /

        "chronological_interval_coverage.csv",

        coverage_all
    )

    save_table(

        REPORT_UNCERTAINTY /

        "october_interval_summary.csv",

        october_all
    )

    base.write_csv(

        REPORT_UNCERTAINTY /

        "october_interval_validation.csv",

        october_audits
    )

    base.write_csv(

        REPORT_UNCERTAINTY /

        "calibration_availability.csv",

        availability
    )

    # Pool coverage using observation counts.
    # Do not average monthly coverage percentages.

    pooled = []

    for candidate in CANDIDATES:

        for group, months in {

            "development_calibrated": [

                "2026-06",

                "2026-07"
            ],

            "validation": base.VALIDATION,

            "all_calibrated_months": [

                "2026-06",

                "2026-07",

                "2026-08",

                "2026-09"
            ],

        }.items():

            subset = coverage_all[

                (
                    coverage_all["candidate"]
                    == candidate
                )

                & (
                    coverage_all["history_category"]
                    == "__ALL__"
                )

                & (
                    coverage_all["month"].isin(months)
                )
            ]

            weights = subset["scored_rows"]

            total = int(weights.sum())

            assert total > 0

            pooled.append({

                "candidate": candidate,

                "group": group,

                "scored_rows": total,

                "coverage_80_pct": np.average(

                    subset["coverage_80_pct"],

                    weights=weights
                ),

                "coverage_95_pct": np.average(

                    subset["coverage_95_pct"],

                    weights=weights
                ),

                "mean_width_80": np.average(

                    subset["mean_width_80"],

                    weights=weights
                ),

                "mean_width_95": np.average(

                    subset["mean_width_95"],

                    weights=weights
                ),
            })

    base.write_csv(

        REPORT_UNCERTAINTY /

        "pooled_interval_coverage.csv",

        pooled
    )

    print("\n--- POOLED INTERVAL COVERAGE ---")

    print(

        pd.DataFrame(pooled)

        .to_string(index=False)
    )

    record_check(

        "Chronological uncertainty calibration",

        True,

        "Only previous scored months used"
    )

    record_check(

        "October uncertainty deliverables",

        len(october_audits) == len(CANDIDATES),

        "Four complete candidate interval files"
    )

    return coverage_all, pd.DataFrame(pooled)


# ============================================================
# TASK 1.9(B): LIGHTGBM EXPLAINABILITY
# ============================================================

def explain_core_model():

    month = "2026-10"

    model_path = (

        ablation.MODEL_DIR /

        f"{month}_core_history.txt"
    )

    model = lgb.Booster(

        model_file=str(model_path)
    )

    features, categories, policy, groups = (

        ablation.configuration()
    )

    columns = ablation.experiment_features(

        "core_history",

        features,

        groups
    )

    categories = [

        c for c in categories

        if c in columns
    ]

    assert model.feature_name() == columns

    anchor = policy[month]["selected_anchor"]

    projection = base.select_features(

        columns,

        anchor
    )

    con = base.connect()

    try:

        sample = con.execute(f"""

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                {projection}

            FROM {base.parquet(

                base.feature_file(month)

            )}

            ORDER BY hash(

                METER_CODE,

                INTERVAL_END_TIME,

                42
            )

            LIMIT {EXPLANATION_SAMPLE}

        """).fetchdf()

    finally:

        con.close()

    assert len(sample) == EXPLANATION_SAMPLE

    X = base.prepare_features(

        sample,

        columns,

        categories
    )

    contributions = model.predict(

        X,

        pred_contrib=True,

        num_threads=2
    )

    if hasattr(contributions, "toarray"):

        contributions = contributions.toarray()

    contributions = np.asarray(contributions)

    raw = model.predict(

        X,

        raw_score=True,

        num_threads=2
    )

    assert contributions.shape == (

        EXPLANATION_SAMPLE,

        len(columns) + 1
    )

    reconstructed = contributions.sum(axis=1)

    assert np.allclose(

        reconstructed,

        raw,

        atol=1e-6,

        rtol=1e-6
    )

    feature_contributions = (

        contributions[:, :-1]
    )

    gains = model.feature_importance(

        importance_type="gain"
    )

    splits = model.feature_importance(

        importance_type="split"
    )

    explanation = pd.DataFrame({

        "feature": columns,

        "group": [

            groups[c] for c in columns
        ],

        "importance_gain": gains,

        "importance_split": splits,

        "mean_abs_contribution":

            np.abs(

                feature_contributions

            ).mean(axis=0),

        "mean_signed_contribution":

            feature_contributions.mean(axis=0),
    })

    explanation["gain_pct"] = (

        100

        * explanation["importance_gain"]

        / max(

            explanation["importance_gain"].sum(),

            1e-12
        )
    )

    explanation = explanation.sort_values(

        "mean_abs_contribution",

        ascending=False
    )

    save_table(

        REPORT_UNCERTAINTY /

        "core_model_explainability.csv",

        explanation
    )

    grouped = explanation.groupby(

        "group",

        as_index=False

    ).agg({

        "importance_gain": "sum",

        "importance_split": "sum",

        "mean_abs_contribution": "sum",

        "gain_pct": "sum",
    })

    grouped = grouped.sort_values(

        "mean_abs_contribution",

        ascending=False
    )

    save_table(

        REPORT_UNCERTAINTY /

        "feature_group_importance.csv",

        grouped
    )

    sample_summary = pd.DataFrame({

        "METER_CODE":
            sample["METER_CODE"],

        "INTERVAL_END_TIME":
            sample["INTERVAL_END_TIME"],

        "active_anchor":
            sample["active_anchor"],

        "predicted_log_correction":
            raw,

        "reconstructed_log_correction":
            reconstructed,

        "contribution_base_value":
            contributions[:, -1],
    })

    sample_summary.to_parquet(

        REPORT_UNCERTAINTY /

        "explanation_sample.parquet",

        index=False
    )

    print("\n--- TOP 15 FEATURE CONTRIBUTIONS ---")

    print(

        explanation[[

            "feature",

            "mean_abs_contribution",

            "gain_pct"

        ]].head(15).to_string(index=False)
    )

    record_check(

        "LightGBM contribution reconstruction",

        True,

        f"{EXPLANATION_SAMPLE:,} October samples"
    )

    return explanation, grouped


# ============================================================
# EXPLAIN THE BLENDS
# ============================================================

def explain_blends():

    records = []

    con = base.connect()

    try:

        for month in FOLDS:

            relation = base.parquet(

                seasonal.seasonal_file(month)
            )

            for name, weight in [

                ("blend_25", 0.25),

                ("blend_50", 0.50)
            ]:

                frame = con.execute(f"""

                    SELECT

                        history_category,

                        COUNT(*) AS forecast_rows,

                        AVG(selected_anchor)

                            AS mean_anchor,

                        AVG(core_history)

                            AS mean_core,

                        AVG({base.quote(name)})

                            AS mean_blend,

                        AVG(

                            {weight} * (

                                core_history

                                - selected_anchor
                            )

                        ) AS mean_model_adjustment,

                        AVG(ABS(

                            {weight} * (

                                core_history

                                - selected_anchor
                            )

                        )) AS mean_abs_adjustment,

                        MAX(ABS(

                            {base.quote(name)}

                            - (

                                (1 - {weight})

                                * selected_anchor

                                + {weight} * core_history
                            )

                        )) AS reconstruction_error

                    FROM {relation}

                    GROUP BY history_category

                """).fetchdf()

                assert (

                    frame["reconstruction_error"]

                    < 1e-8

                ).all()

                frame.insert(0, "month", month)

                frame.insert(1, "model", name)

                frame["core_weight"] = weight

                records.append(frame)

    finally:

        con.close()

    output = pd.concat(

        records,

        ignore_index=True
    )

    save_table(

        REPORT_UNCERTAINTY /

        "blend_explanation.csv",

        output
    )

    record_check(

        "Blend arithmetic reconstruction",

        True,

        "Both blends reconciled across six months"
    )


# ============================================================
# GENERATE FIGURES
# ============================================================

def generate_figures(
    coverage,
    explanation,
    grouped
):

    plt.style.use("default")

    # Feature contributions.

    top = explanation.head(15).sort_values(

        "mean_abs_contribution"
    )

    fig, ax = plt.subplots(

        figsize=(10, 7)
    )

    ax.barh(

        top["feature"],

        top["mean_abs_contribution"],

        color="#2563eb"
    )

    ax.set_xlabel(

        "Mean absolute contribution in log-ratio space"
    )

    ax.set_title(

        "Core-History LightGBM Feature Contributions"
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        "01_feature_contributions.png",

        dpi=200
    )

    plt.close(fig)

    # Feature-group contributions.

    fig, ax = plt.subplots(

        figsize=(9, 5)
    )

    ax.barh(

        grouped["group"],

        grouped["mean_abs_contribution"],

        color="#0f766e"
    )

    ax.set_xlabel(

        "Sum of mean absolute feature contributions"
    )

    ax.set_title(

        "Core-History Feature Group Contributions"
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        "02_feature_group_importance.png",

        dpi=200
    )

    plt.close(fig)

    # Chronological forecast interval coverage.

    overall = coverage[

        coverage["history_category"] == "__ALL__"
    ]

    for level in [80, 95]:

        fig, ax = plt.subplots(

            figsize=(10, 5)
        )

        for candidate in CANDIDATES:

            frame = overall[

                overall["candidate"] == candidate

            ].sort_values("month")

            ax.plot(

                frame["month"],

                frame[f"coverage_{level}_pct"],

                marker="o",

                label=candidate
            )

        ax.axhline(

            level,

            color="black",

            linestyle="--",

            label=f"Nominal {level}%"
        )

        ax.set_ylabel("Empirical coverage (%)")

        ax.set_title(

            f"Chronological {level}% Interval Coverage"
        )

        ax.set_ylim(0, 105)

        ax.legend()

        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(

            FIGURE_DIR /

            f"coverage_{level}.png",

            dpi=200
        )

        plt.close(fig)

    # Final candidate comparison.

    comparison = pd.read_csv(

        TECHNICAL_ROOT /

        "task_1_7/seasonal_pooled_metrics.csv"
    )

    comparison = comparison[

        comparison["group"]

        == "all_scored_months"
    ].sort_values("wape_pct")

    fig, ax = plt.subplots(

        figsize=(10, 5)
    )

    ax.barh(

        comparison["model"],

        comparison["wape_pct"],

        color="#2563eb"
    )

    ax.axvline(

        base.B8_POOLED["all_scored_months"],

        color="#dc2626",

        linestyle="--",

        label="Frozen B8"
    )

    ax.set_xlabel("Pooled WAPE (%)")

    ax.set_title(

        "May–September Forecast Comparison"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        "05_final_candidate_comparison.png",

        dpi=200
    )

    plt.close(fig)

    record_check(

        "Explainability and uncertainty figures",

        len(list(FIGURE_DIR.glob("*.png"))) >= 5,

        "Five figures generated"
    )


# ============================================================
# TASK 1.10: IMPLEMENTATION AUDIT
# ============================================================

def audit_previous_deliverables():

    required = {

        "1.1":

            "model_feature_consolidated_audit.csv",

        "1.2":

            "anchor_forecast_validation.csv",

        "1.3":

            "lightgbm_direct_pooled_metrics.csv",

        "1.4":

            "lightgbm_pooled_metrics.csv",

        "1.5":

            "objective_pooled_metrics.csv",

        "1.6":

            "ablation_pooled_metrics.csv",

        "1.7":

            "seasonal_pooled_metrics.csv",

        "1.8":

            "tuning_pooled_metrics.csv",

        "1.9":

            "pooled_interval_coverage.csv",
    }

    inventory = []

    for task, filename in required.items():

        directory = (

            TECHNICAL_ROOT /

            f"task_{task.replace('.', '_')}"
        )

        path = directory / filename

        record_check(

            f"Task {task} deliverable",

            path.exists()

            and path.stat().st_size > 0,

            filename
        )

        files = [

            p for p in directory.rglob("*")

            if p.is_file()
        ]

        inventory.append({

            "task": task,

            "files": len(files),

            "nonempty_files": sum(

                p.stat().st_size > 0

                for p in files
            ),

            "size_mb": sum(

                p.stat().st_size

                for p in files

            ) / 1024 ** 2,

            "status": "PASS",
        })

    base.write_csv(

        REPORT_FINAL /

        "technical_deliverable_inventory.csv",

        inventory
    )

    # Reconcile all model-ready datasets.

    features = pd.read_csv(

        TECHNICAL_ROOT /

        "task_1_1/model_feature_consolidated_audit.csv"
    )

    record_check(

        "Model-ready monthly datasets",

        len(features) == 12

        and features["forecast_rows"].sum()

            == 41655364

        and (features["status"] == "PASS").all(),

        "41,655,364 feature rows"
    )

    expected_months = set(base.MONTHS)

    record_check(

        "Model-ready month coverage",

        set(features["month"]) == expected_months,

        "November 2025 through October 2026"
    )

    # Ensure every LightGBM fold has passed.

    for month in FOLDS:

        path = (

            TECHNICAL_ROOT /

            "task_1_4" /

            f"{month}_fold_validation.csv"
        )

        frame = pd.read_csv(path)

        record_check(

            f"LightGBM fold {month}",

            (frame["status"] == "PASS").all()

            and int(

                frame.iloc[0]["forecast_rows"]

            ) == base.EXPECTED_ROWS[month],

            "Forecast rows and validation reconciled"
        )


# ============================================================
# GIT CONFIDENTIALITY AUDIT
# ============================================================

def confidentiality_audit():

    tracked_result = subprocess.run(

        ["git", "ls-files", "-z"],

        capture_output=True,

        check=True
    )

    untracked_result = subprocess.run(

        [

            "git",

            "ls-files",

            "--others",

            "--exclude-standard",

            "-z"
        ],

        capture_output=True,

        check=True
    )

    tracked = tracked_result.stdout.decode(

        "utf-8",

        errors="replace"

    ).split("\0")

    untracked = untracked_result.stdout.decode(

        "utf-8",

        errors="replace"

    ).split("\0")

    allowed = {

        "data/README.md",

        "outputs/README.md",

        "models/README.md",
    }

    risks = []

    for state, files in [

        ("tracked", tracked),

        ("untracked_not_ignored", untracked)
    ]:

        for filename in files:

            if not filename:

                continue

            path = filename.replace("\\", "/")

            if path in allowed:

                continue

            if path.startswith((

                "data/",

                "outputs/",

                "models/"
            )):

                if Path(path).name == ".gitkeep":

                    continue

                risks.append({

                    "file": path,

                    "git_state": state,

                    "reason":

                        "Generated or private artifact"
                })

    if risks:

        base.write_csv(

            REPORT_FINAL /

            "git_confidentiality_audit.csv",

            risks
        )

        print(

            f"[WARNING] Git confidentiality risks: "

            f"{len(risks)}"
        )

    else:

        base.write_csv(

            REPORT_FINAL /

            "git_confidentiality_audit.csv",

            [{

                "file": "",

                "git_state": "PASS",

                "reason":
                    "No exposed files in protected directories"
            }]
        )

        print("Git confidentiality audit: PASS")

    CHECKS.append({

        "check": "Git confidentiality",

        "status": (

            "WARNING" if risks else "PASS"
        ),

        "detail": (

            f"{len(risks)} files requiring review"
        ),
    })

    return risks


# ============================================================
# FINAL CANDIDATE HANDOVER
# ============================================================

def final_handover():

    results = pd.read_csv(

        TECHNICAL_ROOT /

        "task_1_7/seasonal_pooled_metrics.csv"
    )

    records = []

    selection_roles = {

        "selected_anchor":
            "conservative_reference",

        "core_history":
            "selected_machine_learning_candidate",

        "blend_25":
            "retrospective_exploratory_candidate",

        "blend_50":
            "development_selected_seasonal_candidate",
    }

    for candidate in CANDIDATES:

        development = results[

            (results["model"] == candidate)

            & (results["group"] == "development")

        ].iloc[0]

        validation = results[

            (results["model"] == candidate)

            & (results["group"] == "validation")

        ].iloc[0]

        pooled = results[

            (results["model"] == candidate)

            & (

                results["group"]

                == "all_scored_months"
            )

        ].iloc[0]

        point_file = seasonal.seasonal_file(

            "2026-10"
        )

        interval_file = (

            INTERVAL_DIR /

            f"2026-10_{candidate}_intervals.parquet"
        )

        assert point_file.exists()

        assert interval_file.exists()

        records.append({

            "candidate": candidate,

            "role": selection_roles[candidate],

            "development_wape_pct":
                development["wape_pct"],

            "validation_wape_pct":
                validation["wape_pct"],

            "pooled_wape_pct":
                pooled["wape_pct"],

            "B8_wape_pct":
                base.B8_POOLED["all_scored_months"],

            "improvement_vs_B8_pp":

                base.B8_POOLED["all_scored_months"]

                - pooled["wape_pct"],

            "october_point_file":
                point_file.as_posix(),

            "prediction_column":
                candidate,

            "october_interval_file":
                interval_file.as_posix(),

            "october_forecast_rows":
                3771493,

            "october_status":
                "UNSCORED",
        })

    base.write_csv(

        REPORT_FINAL /

        "technical_candidate_handover.csv",

        records
    )

    print("\n--- TECHNICAL CANDIDATE HANDOVER ---")

    table = pd.DataFrame(records)

    print(

        table[[

            "candidate",

            "development_wape_pct",

            "validation_wape_pct",

            "pooled_wape_pct",

            "improvement_vs_B8_pp"

        ]].to_string(index=False)
    )

    register = [

        {

            "component": "Forecast target",

            "handover": "Int-kWh-I",

            "restriction":
                "Use recorded target units"
        },

        {

            "component": "Forecast resolution",

            "handover": "15 minutes",

            "restriction":
                "Preserve interval-end timestamps"
        },

        {

            "component": "Forecast origin",

            "handover": "2026-10-01 00:00 IST",

            "restriction":
                "No future actual telemetry"
        },

        {

            "component": "October scope",

            "handover": "3,771,493 keys; 1,387 meters",

            "restriction":
                "No additional prediction rows"
        },

        {

            "component": "Primary benchmark",

            "handover": "B8: 24.884812% pooled WAPE",

            "restriction":
                "Preserve original frozen benchmark"
        },

        {

            "component": "Technical candidates",

            "handover":
                "Anchor, CoreHistory, Blend25, Blend50",

            "restriction":
                "Final model selection is a joint task"
        },

        {

            "component": "Development-selected blend",

            "handover": "Blend50",

            "restriction":
                "Do not mislabel retrospective selection"
        },

        {

            "component": "Exploratory pooled winner",

            "handover": "Blend25",

            "restriction":

                "Retrospective improvement is not "

                "independent validation evidence"
        },

        {

            "component": "Forecast uncertainty",

            "handover":
                "Empirical 80% and 95% intervals",

            "restriction":

                "No guaranteed coverage under regime shift"
        },

        {

            "component": "Explainability",

            "handover":

                "LightGBM gain and prediction contributions",

            "restriction":

                "Contributions explain the log-ratio "

                "correction, not causal effects"
        },

        {

            "component": "Multiplying factor",

            "handover": "Physical scale unconfirmed",

            "restriction":
                "Do not automatically apply MF"
        },

        {

            "component": "Data confidentiality",

            "handover":
                "Private artifacts remain local",

            "restriction":
                "Public repository must be code-only"
        },
    ]

    base.write_csv(

        REPORT_FINAL /

        "stage2_technical_handover_register.csv",

        register
    )

    record_check(

        "Technical candidate handover",

        len(records) == 4,

        "Four complete forecasting candidates"
    )

    return records


# ============================================================
# FINAL TECHNICAL REPORT
# ============================================================

def write_final_report(
    candidate_records,
    git_risks
):

    lines = [

        "# Stage 2 — Technical Member Final Report",

        "",

        "## Completed Tasks",

        "",

        "1.1 — Production-ready feature engineering",

        "1.2 — Support-aware forecasting anchors",

        "1.3 — Direct LightGBM",

        "1.4 — Residual and log-ratio learning",

        "1.5 — Objective-function experiments",

        "1.6 — Feature ablation",

        "1.7 — Seasonal regime-shift correction",

        "1.8 — Hyperparameter optimisation",

        "1.9 — Uncertainty and explainability",

        "1.10 — Technical finalisation",

        "",

        "## Data Scope",

        "",

        "- Model-ready feature rows: 41,655,364",

        "- Scored forecasting observations: 17,125,212",

        "- October prediction keys: 3,771,493",

        "- October meters: 1,387",

        "- October status: UNSCORED",

        "",

        "## Forecast Comparison",

        "",

        "| Candidate | Development WAPE | Validation WAPE | Pooled WAPE |",

        "|---|---:|---:|---:|",
    ]

    for row in candidate_records:

        lines.append(

            f"| {row['candidate']} | "

            f"{row['development_wape_pct']:.4f}% | "

            f"{row['validation_wape_pct']:.4f}% | "

            f"{row['pooled_wape_pct']:.4f}% |"
        )

    lines.extend([

        "",

        "Frozen B8 pooled WAPE: 24.884812%.",

        "",

        "Blend25's pooled improvement is retrospective.",

        "Blend50 was selected using May-July development scores.",

        "August-September results have been inspected.",

        "No independent October accuracy is available.",

        "",

        "## Uncertainty",

        "",

        "Intervals use empirical normalized absolute",

        "errors from earlier monthly backtests.",

        "May has no previously scored backtest for",

        "calibration and is therefore excluded from",

        "interval coverage evaluation.",

        "October calibration uses May-September only.",

        "Nominal coverage is not guaranteed.",

        "",

        "## Explainability",

        "",

        "Feature contributions explain the LightGBM",

        "log-ratio correction on a deterministic October",

        "sample. They do not establish causality.",

        "",

        "## Confidentiality",

        "",

        f"Git confidentiality risks: {len(git_risks)}.",

        "",

        "## Handover",

        "",

        "Technical implementation is complete.",

        "Final candidate integration remains a joint task.",

        "Private prediction and model files remain local.",
    ])

    (

        REPORT_FINAL /

        "technical_final_report.md"

    ).write_text(

        "\n".join(lines),

        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    for path in [

        INTERVAL_DIR,

        REPORT_UNCERTAINTY,

        REPORT_FINAL,

        FIGURE_DIR
    ]:

        path.mkdir(

            parents=True,

            exist_ok=True
        )

    print("--- STAGE 2 TECHNICAL BATCH 5 ---")

    print("Task 1.9: Uncertainty and explainability")

    print("Task 1.10: Technical finalisation")

    print("\n--- UNCERTAINTY EXPERIMENT ---")

    coverage, pooled = uncertainty_experiment()

    print("\n--- MODEL EXPLAINABILITY ---")

    explanation, grouped = explain_core_model()

    explain_blends()

    generate_figures(

        coverage,

        explanation,

        grouped
    )

    print("\nTASK 1.9: COMPLETE")

    print("\n--- TECHNICAL FINAL VALIDATION ---")

    audit_previous_deliverables()

    candidates = final_handover()

    git_risks = confidentiality_audit()

    write_final_report(

        candidates,

        git_risks
    )

    base.write_csv(

        REPORT_FINAL /

        "technical_final_validation.csv",

        CHECKS
    )

    passed = sum(

        r["status"] == "PASS"

        for r in CHECKS
    )

    warnings = sum(

        r["status"] == "WARNING"

        for r in CHECKS
    )

    failed = sum(

        r["status"] == "FAIL"

        for r in CHECKS
    )

    print("\n--- FINAL TECHNICAL SUMMARY ---")

    print(f"Validation checks passed: {passed}")

    print(f"Warnings: {warnings}")

    print(f"Failures: {failed}")

    print("Completed technical tasks: 10/10")

    print("October candidate forecasts: 4")

    print("October keys per candidate: 3,771,493")

    print("October remains UNSCORED")

    if git_risks:

        print(

            "WARNING: Review Git confidentiality "

            "before committing or pushing."

        )

    print("\nTASK 1.10: COMPLETE")

    print("--- STAGE 2 TECHNICAL MEMBER COMPLETE ---")


if __name__ == "__main__":
    main()
