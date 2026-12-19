from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

STAGE2 = ROOT / "outputs/stage2"
JOINT = STAGE2 / "joint"
TECH = STAGE2 / "technical"
NT = STAGE2 / "nontechnical"

OUT = STAGE2 / "supplementary" / "batch_1"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

CHECKS = []
DISCLOSURES = []

PERIOD = "all_scored_months"

EXPECTED_SCORED_ROWS = 17_125_212
EXPECTED_OCTOBER_ROWS = 3_771_493
EXPECTED_METERS = 1_387

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.15,
    "axes.axisbelow": True
})


# ============================================================
# UTILITIES
# ============================================================

def read_csv(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Empty report: {path}")

    return df


def save_csv(filename, records):

    df = (
        records.copy()
        if isinstance(records, pd.DataFrame)
        else pd.DataFrame(records)
    )

    df.to_csv(OUT / filename, index=False)


def check(task, name, result, detail=""):

    status = "PASS" if bool(result) else "FAIL"

    CHECKS.append({
        "task": task,
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {task} | {name} | {detail}")


def disclose(topic, finding, restriction, source):

    DISCLOSURES.append({
        "topic": topic,
        "finding": finding,
        "interpretation_restriction": restriction,
        "source": source
    })


def one_row(df, **conditions):

    result = df.copy()

    for column, value in conditions.items():

        if column not in result.columns:
            raise KeyError(f"Missing column: {column}")

        result = result.loc[result[column] == value]

    if len(result) != 1:
        raise ValueError(
            f"Expected one matching row for {conditions}; "
            f"found {len(result)}"
        )

    return result.iloc[0]


def close(a, b, tolerance=1e-5):

    return bool(
        np.isclose(
            float(a),
            float(b),
            rtol=0,
            atol=tolerance
        )
    )


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIG / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


# ============================================================
# S2.1 - BENCHMARK RECONCILIATION
# ============================================================

def benchmark_audit():

    print("\n" + "=" * 65)
    print("S2.1 - BENCHMARK AND IMPROVEMENT RECONCILIATION")
    print("=" * 65)

    baseline = read_csv(
        ROOT
        / "outputs/operational_analysis/statistics"
        / "baseline_corrected_pooled_metrics.csv"
    )

    ranking = read_csv(
        JOINT / "task_3_3/final_model_ranking.csv"
    )

    reconciliation = read_csv(
        JOINT / "task_3_1_3_2/B8_reference_reconciliation.csv"
    )

    economics = read_csv(
        JOINT / "task_3_5/final_economic_scenarios.csv"
    )

    release = read_csv(
        JOINT / "task_3_5/release_validation.csv"
    )

    b8 = one_row(baseline, model="B8")

    final = one_row(
        ranking,
        model="cross_blend_50"
    )

    runner_up = one_row(
        ranking,
        model="cross_blend_25"
    )

    weekly = one_row(
        economics,
        reference="local_weekly_origin_proxy",
        scenario="moderate"
    )

    b8_economics = one_row(
        economics,
        reference="frozen_B8",
        scenario="moderate"
    )

    b8_wape = float(b8["corrected_wape_pct"])

    final_wape = float(final["wape_pct"])

    weekly_wape = float(
        weekly["reference_wape_pct"]
    )

    recalculated_b8 = (
        100 * float(b8["abs_error"])
        / float(b8["actual_sum"])
    )

    check(
        "S2.1",
        "Corrected B8 WAPE arithmetic",
        close(recalculated_b8, b8_wape),
        f"{recalculated_b8:.8f}%"
    )

    check(
        "S2.1",
        "Scored baseline observations",
        int(b8["rows"]) == EXPECTED_SCORED_ROWS,
        int(b8["rows"])
    )

    check(
        "S2.1",
        "B8 reference consistency",
        close(
            b8_wape,
            b8_economics["reference_wape_pct"]
        )
    )

    check(
        "S2.1",
        "Final model consistency",
        np.allclose(
            economics["candidate_wape_pct"],
            final_wape,
            rtol=0,
            atol=1e-5
        )
    )

    check(
        "S2.1",
        "October release keys",
        len(release) == 2
        and set(release["format"]) == {"csv", "parquet"}
        and (
            release["unique_keys"]
            == EXPECTED_OCTOBER_ROWS
        ).all()
        and (
            release["meters"]
            == EXPECTED_METERS
        ).all()
        and (
            release["missing_test_keys"] == 0
        ).all()
        and (
            release["invalid_predictions"] == 0
        ).all()
        and (
            release["status"] == "PASS"
        ).all()
    )

    comparisons = []

    for name, reference_wape in [
        ("Frozen corrected B8", b8_wape),
        ("Local weekly-origin proxy", weekly_wape)
    ]:

        improvement = reference_wape - final_wape

        relative = (
            100 * improvement / reference_wape
        )

        comparisons.append({
            "reference": name,
            "reference_wape_pct": reference_wape,
            "candidate": "CrossBlend50",
            "candidate_wape_pct": final_wape,
            "improvement_pp": improvement,
            "relative_error_reduction_pct": relative,
            "evaluation_period": "May-September 2026",
            "selection_scope": "Retrospective",
            "october_accuracy": "UNSCORED"
        })

    comparison_df = pd.DataFrame(comparisons)

    save_csv(
        "benchmark_improvement_reconciliation.csv",
        comparison_df
    )

    wape_row = one_row(
        reconciliation,
        metric="pooled_wape_pct"
    )

    error_row = one_row(
        reconciliation,
        metric="absolute_error"
    )

    artifact_wape = float(
        wape_row["historical_prediction_result"]
    )

    mismatch = b8_wape - artifact_wape

    mismatch_records = [{
        "frozen_corrected_B8_wape_pct": b8_wape,
        "legacy_artifact_wape_pct": artifact_wape,
        "wape_difference_pp": mismatch,
        "absolute_error_difference": float(
            error_row["difference"]
        ),
        "artifact_status": "UNRECONCILED",
        "used_for_selection": False,
        "root_cause": "NOT_CONCLUSIVELY_ESTABLISHED",
        "decision": "Preserve frozen corrected benchmark"
    }]

    save_csv(
        "B8_discrepancy_disclosure.csv",
        mismatch_records
    )

    check(
        "S2.1",
        "B8 discrepancy explicitly retained",
        close(
            wape_row["frozen_reference"],
            b8_wape
        )
        and abs(mismatch) > 1e-6,
        f"{mismatch:.6f} pp"
    )

    near_tie = (
        float(runner_up["wape_pct"]) - final_wape
    )

    save_csv(
        "final_model_near_tie.csv",
        [{
            "selected_model": "CrossBlend50",
            "alternative_model": "CrossBlend25",
            "selected_wape_pct": final_wape,
            "alternative_wape_pct": float(
                runner_up["wape_pct"]
            ),
            "difference_pp": near_tie,
            "statistical_significance": "NOT_ESTABLISHED"
        }]
    )

    check(
        "S2.1",
        "Near-tie numerical reconciliation",
        near_tie >= 0,
        f"{near_tie:.8f} pp"
    )

    disclose(
        "October accuracy",
        f"{EXPECTED_OCTOBER_ROWS:,} validated prediction keys",
        "October actuals withheld; no official score available",
        "task_3_5/release_validation.csv"
    )

    disclose(
        "B8 benchmark discrepancy",
        (
            f"Frozen B8={b8_wape:.4f}%; "
            f"legacy artifact={artifact_wape:.4f}%"
        ),
        (
            "Legacy artifact excluded from model selection; "
            "root cause not conclusively established"
        ),
        "task_3_1_2/B8_reference_reconciliation.csv"
    )

    disclose(
        "Weekly benchmark",
        f"Local weekly-origin proxy WAPE={weekly_wape:.4f}%",
        "Not confirmed as the official hidden-test baseline score",
        "task_3_5/final_economic_scenarios.csv"
    )

    disclose(
        "Retrospective selection",
        "CrossBlend50 selected using May-September",
        "Inspected validation months are not an independent test",
        "task_3_3/final_model_selection.csv"
    )

    disclose(
        "Model near-tie",
        f"CrossBlend50 advantage={near_tie:.8f} pp",
        "No statistically significant superiority established",
        "task_3_3/final_model_ranking.csv"
    )

    print("\n--- BENCHMARK IMPROVEMENTS ---")

    print(
        comparison_df[
            [
                "reference",
                "reference_wape_pct",
                "candidate_wape_pct",
                "improvement_pp",
                "relative_error_reduction_pct"
            ]
        ].round(6).to_string(index=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    labels = [
        "Local weekly-origin proxy",
        "Frozen corrected B8",
        "CrossBlend50"
    ]

    values = [
        weekly_wape,
        b8_wape,
        final_wape
    ]

    bars = ax.barh(
        labels,
        values,
        color=["#9CA3AF", "#64748B", "#0F766E"]
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        labels=[f"{v:.4f}%" for v in values],
        padding=5
    )

    ax.set_xlim(0, max(values) * 1.22)
    ax.set_xlabel("Pooled WAPE (%) - lower is better")
    ax.set_title("Final forecast benchmark comparison")

    ax.text(
        0,
        -0.18,
        "May-Sep 2026 retrospective evaluation; October unscored.",
        transform=ax.transAxes,
        fontsize=9
    )

    save_figure(fig, "01_final_benchmark_comparison.png")

    return {
        "final_wape": final_wape,
        "b8_wape": b8_wape,
        "weekly_wape": weekly_wape,
        "near_tie_pp": near_tie
    }


# ============================================================
# S2.2 - FINAL MODEL INTERPRETATION
# ============================================================

def model_interpretation(context):

    print("\n" + "=" * 65)
    print("S2.2 - FINAL MODEL INTERPRETATION")
    print("=" * 65)

    ranking = read_csv(
        JOINT / "task_3_3/final_model_ranking.csv"
    )

    baseline_models = read_csv(
        NT / "task_2_5/cold_start_pooled_metrics.csv"
    )

    lgbm = read_csv(
        TECH / "task_1_4/lightgbm_pooled_metrics.csv"
    )

    experiments = read_csv(
        TECH / "task_1_5/all_experiment_pooled_metrics.csv"
    )

    b8 = context["b8_wape"]

    records = []

    def add_model(name, family, wape, role):

        records.append({
            "model": name,
            "family": family,
            "wape_pct": float(wape),
            "improvement_vs_B8_pp": b8 - float(wape),
            "role": role
        })

    add_model(
        "Frozen corrected B8",
        "Statistical",
        b8,
        "Reference baseline"
    )

    for model in [
        "CatBoost",
        "XGBoost",
        "CatBoostHybrid",
        "XGBoostHybrid",
        "HistoricalFallback"
    ]:

        row = one_row(
            baseline_models,
            period=PERIOD,
            model=model,
            history_category="ALL"
        )

        add_model(
            model,
            "Nontechnical",
            row["wape_pct"],
            "Existing independent experiment"
        )

    for model in [
        "LightGBMDirect",
        "LightGBMResidual",
        "LightGBMLogRatio"
    ]:

        row = one_row(
            lgbm,
            group=PERIOD,
            model=model
        )

        add_model(
            model,
            "Technical",
            row["wape_pct"],
            "Standalone model experiment"
        )

    for _, row in ranking.iterrows():

        family = (
            "Joint ensemble"
            if str(row["model"]).startswith("cross_")
            else "Historical / technical candidate"
        )

        add_model(
            row["model"],
            family,
            row["wape_pct"],
            (
                "Selected final model"
                if row["model"] == "cross_blend_50"
                else "Comparison candidate"
            )
        )

    results = pd.DataFrame(records)

    results = results.drop_duplicates(
        subset=["model"]
    ).sort_values("wape_pct")

    save_csv(
        "comprehensive_model_comparison.csv",
        results
    )

    standalone = results.loc[
        results["model"].isin([
            "CatBoost",
            "XGBoost",
            "LightGBMDirect",
            "LightGBMResidual",
            "LightGBMLogRatio",
            "core_history"
        ])
    ]

    check(
        "S2.2",
        "Standalone model comparison coverage",
        len(standalone) == 6
    )

    check(
        "S2.2",
        "Standalone ML underperformance finding",
        len(standalone) == 6
        and (
            standalone["wape_pct"] > b8
        ).all(),
        f"{len(standalone)} standalone candidates"
    )

    development = experiments.loc[
        experiments["group"] == "development"
    ].copy()

    reference = one_row(
        development,
        experiment="reference_logratio"
    )

    reference_wape = float(
        reference["wape_pct"]
    )

    development["improvement_vs_reference_pp"] = (
        reference_wape - development["wape_pct"]
    )

    save_csv(
        "development_ablation_objective_summary.csv",
        development
    )

    core = one_row(
        development,
        experiment="core_history"
    )

    ablation = development.loc[
        development["experiment"].isin([
            "core_history",
            "no_electrical",
            "no_external"
        ])
    ]

    check(
        "S2.2",
        "Core-history ablation selection",
        len(ablation) == 3
        and close(
            core["wape_pct"],
            ablation["wape_pct"].min()
        )
    )

    weights = pd.DataFrame([
        {
            "component": "Selected historical anchor",
            "weight": 0.375,
            "weight_pct": 37.5
        },
        {
            "component": "Core-history LightGBM",
            "weight": 0.125,
            "weight_pct": 12.5
        },
        {
            "component": "HistoricalFallback",
            "weight": 0.500,
            "weight_pct": 50.0
        }
    ])

    check(
        "S2.2",
        "Final ensemble weight arithmetic",
        close(weights["weight"].sum(), 1.0)
        and close(0.50 * 0.75, 0.375)
        and close(0.50 * 0.25, 0.125)
    )

    save_csv(
        "final_ensemble_architecture.csv",
        weights
    )

    disclose(
        "Standalone ML performance",
        "Standalone tree models underperform frozen B8",
        (
            "Weaker observed generalisation is demonstrated; "
            "overfitting is a plausible hypothesis, not proven"
        ),
        "Independent model metrics and final model ranking"
    )

    disclose(
        "Feature ablation",
        "Core-history configuration selected on development",
        (
            "No claim that electrical or weather variables "
            "are intrinsically irrelevant"
        ),
        "task_1_5/all_experiment_pooled_metrics.csv"
    )

    print("\n--- MODEL COMPARISON ---")

    print(
        results[
            [
                "model",
                "wape_pct",
                "improvement_vs_B8_pp"
            ]
        ].round(6).to_string(index=False)
    )

    display_name = [
        "Frozen corrected B8",
        "CatBoost",
        "XGBoost",
        "LightGBMDirect",
        "LightGBMResidual",
        "LightGBMLogRatio",
        "core_history",
        "selected_anchor",
        "HistoricalFallback",
        "cross_blend_50"
    ]

    plot_df = results.loc[
        results["model"].isin(display_name)
    ].sort_values("wape_pct")

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [
        "#0F766E"
        if name == "cross_blend_50"
        else "#D97706"
        if name == "Frozen corrected B8"
        else "#94A3B8"
        for name in plot_df["model"]
    ]

    bars = ax.barh(
        plot_df["model"],
        plot_df["wape_pct"],
        color=colors
    )

    ax.invert_yaxis()

    ax.axvline(
        b8,
        color="#D97706",
        linestyle="--",
        linewidth=1.3,
        label="Frozen B8"
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.3f}%"
            for value in plot_df["wape_pct"]
        ],
        padding=4
    )

    ax.set_xlim(
        0,
        plot_df["wape_pct"].max() * 1.18
    )

    ax.set_xlabel("Pooled WAPE (%)")
    ax.set_title("Standalone models versus historical ensembles")
    ax.legend()

    save_figure(fig, "02_comprehensive_model_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 5))

    _, _, labels = ax.pie(
        weights["weight_pct"],
        labels=None,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#0F766E", "#F59E0B", "#3B82F6"],
        wedgeprops={
            "width": 0.42,
            "edgecolor": "white"
        }
    )

    ax.legend(
        weights["component"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.18)
    )

    ax.text(
        0,
        0,
        "CrossBlend50",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_title("Final ensemble composition")

    save_figure(fig, "03_final_ensemble_composition.png")


# ============================================================
# S2.3 - ROBUSTNESS AND OPERATIONAL LIMITATIONS
# ============================================================

def operational_audit():

    print("\n" + "=" * 65)
    print("S2.3 - ROBUSTNESS AND OPERATIONAL LIMITATIONS")
    print("=" * 65)

    stress = read_csv(
        NT / "task_2_6/stress_pooled_metrics.csv"
    )

    stress = stress.loc[
        stress["period"] == PERIOD
    ].copy()

    cold = read_csv(
        NT / "task_2_5/cold_start_pooled_metrics.csv"
    )

    october = read_csv(
        NT / "task_2_5/2026-10_history_categories.csv"
    )

    expected_scenarios = {
        "control",
        "random_25",
        "slot_block_25"
    }

    check(
        "S2.3",
        "Stress scenario coverage",
        set(stress["scenario"]) == expected_scenarios
        and len(stress) == 12
        and not stress.duplicated(
            ["model", "scenario"]
        ).any()
    )

    check(
        "S2.3",
        "Stress common observation count",
        (
            stress["scored_rows"]
            == EXPECTED_SCORED_ROWS
        ).all()
    )

    recalculated = (
        100 * stress["abs_error"] / stress["actual_sum"]
    )

    check(
        "S2.3",
        "Stress WAPE arithmetic",
        np.allclose(
            recalculated,
            stress["wape_pct"],
            rtol=0,
            atol=1e-5
        )
    )

    control = (
        stress.loc[
            stress["scenario"] == "control",
            ["model", "wape_pct"]
        ]
        .rename(columns={
            "wape_pct": "recalculated_control_wape"
        })
    )

    comparison = stress.merge(
        control,
        on="model",
        validate="many_to_one"
    )

    comparison["recalculated_degradation_pp"] = (
        comparison["wape_pct"]
        - comparison["recalculated_control_wape"]
    )

    check(
        "S2.3",
        "Stress degradation reconciliation",
        np.allclose(
            comparison["degradation_pp"],
            comparison["recalculated_degradation_pp"],
            rtol=0,
            atol=1e-5
        )
    )

    save_csv(
        "robustness_reconciled_metrics.csv",
        comparison
    )

    protections = []

    for scenario in [
        "random_25",
        "slot_block_25"
    ]:

        reference = one_row(
            comparison,
            model="XGBoost",
            scenario=scenario
        )

        for candidate in [
            "XGBoostGuarded",
            "StressHistoricalFallback"
        ]:

            row = one_row(
                comparison,
                model=candidate,
                scenario=scenario
            )

            protections.append({
                "scenario": scenario,
                "reference_model": "XGBoost",
                "candidate_model": candidate,
                "reference_wape_pct": float(
                    reference["wape_pct"]
                ),
                "candidate_wape_pct": float(
                    row["wape_pct"]
                ),
                "protection_pp": (
                    float(reference["wape_pct"])
                    - float(row["wape_pct"])
                ),
                "scope": "Component stress experiment"
            })

    protection_df = pd.DataFrame(protections)

    save_csv(
        "missing_data_protection_comparison.csv",
        protection_df
    )

    historical_cold = one_row(
        cold,
        period=PERIOD,
        model="HistoricalFallback",
        history_category="true_cold"
    )

    october_cold = one_row(
        october,
        history_category="true_cold"
    )

    check(
        "S2.3",
        "October history category row reconciliation",
        int(october["rows"].sum())
        == EXPECTED_OCTOBER_ROWS
    )

    october_cold_share = (
        100 * float(october_cold["rows"])
        / EXPECTED_OCTOBER_ROWS
    )

    check(
        "S2.3",
        "October true-cold percentage arithmetic",
        close(
            october_cold_share,
            october_cold["percentage_rows"]
        )
    )

    check(
        "S2.3",
        "Historical true-cold WAPE arithmetic",
        close(
            100 * historical_cold["abs_error"]
            / historical_cold["actual_sum"],
            historical_cold["wape_pct"]
        )
    )

    save_csv(
        "cold_start_period_disclosure.csv",
        [
            {
                "period": "May-September 2026",
                "category": "true_cold",
                "rows": int(historical_cold["scored_rows"]),
                "meters": np.nan,
                "wape_pct": float(
                    historical_cold["wape_pct"]
                ),
                "model": "HistoricalFallback",
                "accuracy_status": "SCORED"
            },
            {
                "period": "October 2026",
                "category": "true_cold",
                "rows": int(october_cold["rows"]),
                "meters": int(october_cold["feeders"]),
                "wape_pct": np.nan,
                "model": "Not scored",
                "accuracy_status": "UNSCORED"
            }
        ]
    )

    operational_files = {
        "hierarchy":
            "hierarchy_pooled_metrics.csv",
        "daily_peak":
            "daily_peak_pooled_metrics.csv",
        "system_ramp":
            "system_ramp_pooled_metrics.csv",
        "interval_coverage":
            "final_interval_pooled_coverage.csv"
    }

    for name, filename in operational_files.items():

        df = read_csv(
            JOINT / "task_3_4" / filename
        )

        save_csv(
            f"final_{name}_evidence.csv",
            df
        )

        check(
            "S2.3",
            f"Final {name} evidence available",
            not df.empty,
            f"{len(df)} records"
        )

    disclose(
        "Structured missing-data resilience",
        (
            "Historical fallback and guarded XGBoost "
            "reduce degradation under slot-block dropout"
        ),
        (
            "Component-level stress evidence; "
            "not an end-to-end CrossBlend50 stress score"
        ),
        "task_2_6/stress_pooled_metrics.csv"
    )

    disclose(
        "True-cold historical error",
        (
            f"HistoricalFallback WAPE="
            f"{historical_cold['wape_pct']:.4f}% "
            f"on {int(historical_cold['scored_rows']):,} "
            "May-September true-cold rows"
        ),
        "Cannot be attributed to October's seven true-cold meters",
        "task_2_5/cold_start_pooled_metrics.csv"
    )

    disclose(
        "October true-cold coverage",
        (
            f"{int(october_cold['feeders'])} meters; "
            f"{int(october_cold['rows']):,} rows; "
            f"{october_cold_share:.4f}%"
        ),
        "October error is unknown",
        "task_2_5/2026-10_history_categories.csv"
    )

    disclose(
        "Peak accuracy",
        (
            "Final feeder daily peak WAPE=18.3946%; "
            "peak timing MAE=340.79 minutes"
        ),
        (
            "Both measures are worse than selected anchor; "
            "peak-specific optimisation remains future work"
        ),
        "task_3_4/daily_peak_pooled_metrics.csv"
    )

    disclose(
        "Forecast uncertainty",
        (
            "Historical coverage: "
            "83.7388% for nominal 80% and "
            "95.6988% for nominal 95%"
        ),
        (
            "Chronologically calibrated empirical intervals; "
            "future coverage is not guaranteed"
        ),
        "task_3_4/final_interval_pooled_coverage.csv"
    )

    print("\n--- DROPOUT PROTECTION ---")

    print(
        protection_df.round(6).to_string(index=False)
    )

    print("\n--- TRUE-COLD FINDINGS ---")

    print(
        f"Historical true-cold WAPE: "
        f"{historical_cold['wape_pct']:.4f}%"
    )

    print(
        f"October true-cold meters: "
        f"{int(october_cold['feeders'])}"
    )

    print(
        f"October true-cold share: "
        f"{october_cold_share:.4f}%"
    )

    print("October true-cold accuracy: UNSCORED")

    pivot = comparison.pivot(
        index="model",
        columns="scenario",
        values="wape_pct"
    )

    pivot = pivot.reindex(columns=[
        "control",
        "random_25",
        "slot_block_25"
    ])

    fig, ax = plt.subplots(figsize=(11, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        color=[
            "#94A3B8",
            "#38BDF8",
            "#F59E0B"
        ],
        width=0.72
    )

    ax.set_title("Forecast resilience under missing telemetry")
    ax.set_ylabel("Pooled WAPE (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8)

    ax.legend(
        [
            "Control",
            "Random dropout 25%",
            "Slot-block dropout 25%"
        ],
        loc="upper left"
    )

    ax.set_ylim(
        0,
        pivot.to_numpy().max() * 1.20
    )

    save_figure(fig, "04_missing_data_robustness.png")

    block = comparison.loc[
        comparison["scenario"] == "slot_block_25"
    ].sort_values("recalculated_degradation_pp")

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(
        block["model"],
        block["recalculated_degradation_pp"],
        color=[
            "#0F766E",
            "#14B8A6",
            "#F59E0B",
            "#DC2626"
        ]
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        labels=[
            f"+{v:.2f} pp"
            for v in block["recalculated_degradation_pp"]
        ],
        padding=4
    )

    ax.set_xlabel("WAPE degradation (percentage points)")
    ax.set_title("Sensitivity to structured slot-block dropout")

    ax.set_xlim(
        0,
        block["recalculated_degradation_pp"].max() * 1.23
    )

    save_figure(fig, "05_structured_dropout_degradation.png")


# ============================================================
# S2.4 - ECONOMIC CLAIM VALIDATION
# ============================================================

def economic_audit(context):

    print("\n" + "=" * 65)
    print("S2.4 - ECONOMIC AND COMMERCIAL CLAIM VALIDATION")
    print("=" * 65)

    df = read_csv(
        JOINT / "task_3_5/final_economic_scenarios.csv"
    )

    provider = read_csv(
        JOINT / "task_3_5/provider_economic_summary.csv"
    )

    HORIZON = 5
    CUSTOMER_SETUP = 200_000
    DISCOUNT_RATE = 0.10

    check(
        "S2.4",
        "Economic scenario coverage",
        len(df) == 6
        and set(df["reference"]) == {
            "frozen_B8",
            "local_weekly_origin_proxy"
        }
        and set(df["scenario"]) == {
            "conservative",
            "moderate",
            "optimistic"
        }
        and not df.duplicated(
            ["reference", "scenario"]
        ).any()
    )

    df["recalculated_improvement_pp"] = (
        df["reference_wape_pct"]
        - df["candidate_wape_pct"]
    )

    df["recalculated_annual_benefit_inr"] = (
        12
        * df["assumed_monthly_energy_kwh"]
        * df["recalculated_improvement_pp"]
        / 100
        * df["assumed_unit_error_cost_inr"]
        * df["realization_fraction"]
    )

    df["recalculated_annual_net_benefit_inr"] = (
        df["recalculated_annual_benefit_inr"]
        - df["annual_service_fee_inr"]
    )

    df["recalculated_five_year_roi_pct"] = (
        100
        * (
            HORIZON
            * df["recalculated_annual_benefit_inr"]
            - HORIZON
            * df["annual_service_fee_inr"]
            - CUSTOMER_SETUP
        )
        / (
            CUSTOMER_SETUP
            + HORIZON
            * df["annual_service_fee_inr"]
        )
    )

    annuity_factor = sum(
        1 / (1 + DISCOUNT_RATE)**year
        for year in range(1, HORIZON + 1)
    )

    df["recalculated_npv_inr"] = (
        -CUSTOMER_SETUP
        + df["recalculated_annual_net_benefit_inr"]
        * annuity_factor
    )

    mappings = [
        (
            "improvement_pp",
            "recalculated_improvement_pp",
            1e-5
        ),
        (
            "illustrative_annual_benefit_inr",
            "recalculated_annual_benefit_inr",
            0.05
        ),
        (
            "annual_net_benefit_inr",
            "recalculated_annual_net_benefit_inr",
            0.05
        ),
        (
            "five_year_roi_pct",
            "recalculated_five_year_roi_pct",
            1e-4
        ),
        (
            "npv_inr",
            "recalculated_npv_inr",
            0.10
        )
    ]

    for original, calculated, tolerance in mappings:

        check(
            "S2.4",
            f"Economic arithmetic: {original}",
            np.allclose(
                df[original],
                df[calculated],
                rtol=0,
                atol=tolerance
            )
        )

    check(
        "S2.4",
        "Corrected B8 scenario reference",
        np.allclose(
            df.loc[
                df["reference"] == "frozen_B8",
                "reference_wape_pct"
            ],
            context["b8_wape"],
            rtol=0,
            atol=1e-5
        )
    )

    check(
        "S2.4",
        "Weekly proxy scenario reference",
        np.allclose(
            df.loc[
                df["reference"] == "local_weekly_origin_proxy",
                "reference_wape_pct"
            ],
            context["weekly_wape"],
            rtol=0,
            atol=1e-5
        )
    )

    check(
        "S2.4",
        "All economic results illustrative",
        (
            df["result_type"]
            == "illustrative_not_realized"
        ).all()
        and (
            provider["result_type"]
            == "illustrative_not_realized"
        ).all()
    )

    b8_cases = df.loc[
        df["reference"] == "frozen_B8"
    ]

    check(
        "S2.4",
        "Negative B8 commercial outcomes retained",
        len(b8_cases) == 3
        and (
            b8_cases["five_year_roi_pct"] < 0
        ).all()
    )

    df["economically_positive_under_assumptions"] = (
        df["npv_inr"] > 0
    )

    df["break_even_annual_benefit_inr"] = (
        df["annual_service_fee_inr"]
        + CUSTOMER_SETUP / annuity_factor
    )

    df["break_even_improvement_pp"] = (
        100
        * df["break_even_annual_benefit_inr"]
        / (
            12
            * df["assumed_monthly_energy_kwh"]
            * df["assumed_unit_error_cost_inr"]
            * df["realization_fraction"]
        )
    )

    save_csv(
        "final_economic_reconciliation.csv",
        df
    )

    provider["recalculated_net_benefit_inr"] = (
        provider["five_year_revenue_inr"]
        - provider["five_year_cost_inr"]
    )

    provider["recalculated_roi_pct"] = (
        100
        * provider["recalculated_net_benefit_inr"]
        / provider["five_year_cost_inr"]
    )

    check(
        "S2.4",
        "Provider net benefit reconciliation",
        np.allclose(
            provider["five_year_net_benefit_inr"],
            provider["recalculated_net_benefit_inr"]
        )
    )

    check(
        "S2.4",
        "Provider ROI reconciliation",
        np.allclose(
            provider["roi_pct"],
            provider["recalculated_roi_pct"]
        )
    )

    save_csv(
        "provider_economic_reconciliation.csv",
        provider
    )

    assumptions = [
        {
            "assumption": "Projection horizon",
            "value": HORIZON,
            "unit": "years",
            "status": "ILLUSTRATIVE"
        },
        {
            "assumption": "Customer setup cost",
            "value": CUSTOMER_SETUP,
            "unit": "INR",
            "status": "ASSUMED"
        },
        {
            "assumption": "Discount rate",
            "value": 100 * DISCOUNT_RATE,
            "unit": "%",
            "status": "ASSUMED"
        },
        {
            "assumption": "Monthly physical energy",
            "value": 10_000_000,
            "unit": "kWh",
            "status": "ASSUMED"
        },
        {
            "assumption": "Annual service fee",
            "value": 900_000,
            "unit": "INR",
            "status": "ASSUMED"
        },
        {
            "assumption": "Physical telemetry scaling",
            "value": "UNCONFIRMED",
            "unit": "",
            "status": "LIMITATION"
        },
        {
            "assumption": "Realized savings",
            "value": "NOT_MEASURED",
            "unit": "",
            "status": "LIMITATION"
        }
    ]

    save_csv(
        "commercial_assumptions_register.csv",
        assumptions
    )

    disclose(
        "Physical energy scaling",
        "Recorded demand units retained",
        (
            "Multiplying factor and true physical energy scale "
            "not independently confirmed"
        ),
        "Stage 1 handover and economic assumptions"
    )

    disclose(
        "Commercial viability versus B8",
        "Negative customer ROI across all B8 scenarios",
        (
            "The model does not establish commercial superiority "
            "over the strong B8 baseline at the assumed fee"
        ),
        "task_3_5/final_economic_scenarios.csv"
    )

    disclose(
        "Commercial viability versus weekly proxy",
        "Positive moderate and optimistic scenarios",
        (
            "Illustrative assumptions only; proxy reference, "
            "not official baseline performance or actual savings"
        ),
        "task_3_5/final_economic_scenarios.csv"
    )

    print("\n--- ECONOMIC COMPARISON ---")

    print(
        df[
            [
                "reference",
                "scenario",
                "improvement_pp",
                "illustrative_annual_benefit_inr",
                "five_year_roi_pct",
                "npv_inr"
            ]
        ].round(4).to_string(index=False)
    )

    pivot = df.pivot(
        index="scenario",
        columns="reference",
        values="five_year_roi_pct"
    )

    pivot = pivot.reindex([
        "conservative",
        "moderate",
        "optimistic"
    ])

    pivot = pivot.reindex(columns=[
        "frozen_B8",
        "local_weekly_origin_proxy"
    ])

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        color=["#DC2626", "#0F766E"],
        width=0.65
    )

    ax.axhline(
        0,
        color="#334155",
        linewidth=1
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.1f%%",
            fontsize=9
        )

    ax.set_title(
        "Illustrative five-year customer ROI by benchmark"
    )

    ax.set_xlabel("")
    ax.set_ylabel("Five-year ROI (%)")
    ax.tick_params(axis="x", rotation=0)

    ax.legend([
        "Frozen corrected B8",
        "Local weekly-origin proxy"
    ])

    ax.text(
        0,
        -0.13,
        "Scenario assumptions only. No realized savings.",
        transform=ax.transAxes,
        fontsize=9
    )

    save_figure(fig, "06_illustrative_customer_roi.png")


# ============================================================
# FINAL DISCLOSURE REGISTER
# ============================================================

def generate_disclosure_report():

    print("\n--- GENERATING DISCLOSURE REGISTER ---")

    save_csv(
        "final_disclosure_register.csv",
        DISCLOSURES
    )

    lines = [
        "# Stage 2 Supplementary Batch 1",
        "",
        "## Scope",
        "",
        "Existing results reconciled without retraining.",
        "Repository audit and dashboard tests remain deferred.",
        "",
        "## Submission disclosures",
        ""
    ]

    for index, item in enumerate(DISCLOSURES, 1):

        lines.extend([
            f"### {index}. {item['topic']}",
            "",
            f"Finding: {item['finding']}",
            "",
            (
                "Interpretation restriction: "
                f"{item['interpretation_restriction']}"
            ),
            "",
            f"Evidence: {item['source']}",
            ""
        ])

    lines.extend([
        "## Future work",
        "",
        "- Peak-timing-specific optimisation.",
        "- Improved true-cold shrinkage and calibration.",
        "- End-to-end final-model stress testing.",
        "- Fresh-environment reproducibility test.",
        "- Scheduled refresh and retraining.",
        "- Full-data training on suitable hardware.",
        "",
        "No future-work experiments are required in this batch."
    ])

    (OUT / "supplementary_batch_1_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    check(
        "S2.4",
        "Consolidated disclosure register",
        len(DISCLOSURES) >= 10,
        f"{len(DISCLOSURES)} disclosure entries"
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("--- STAGE 2 SUPPLEMENTARY BATCH 1 ---")
    print("S2.1-S2.4")
    print("Existing results only")
    print("No model retraining")
    print("No Git operations")

    context = None

    try:
        context = benchmark_audit()

    except Exception as exc:
        check("S2.1", "Benchmark audit", False, str(exc))

    if context is not None:

        try:
            model_interpretation(context)

        except Exception as exc:
            check("S2.2", "Model interpretation", False, str(exc))

    else:

        check(
            "S2.2",
            "Benchmark prerequisites",
            False,
            "S2.1 did not complete"
        )

    try:
        operational_audit()

    except Exception as exc:
        check("S2.3", "Operational audit", False, str(exc))

    if context is not None:

        try:
            economic_audit(context)

        except Exception as exc:
            check("S2.4", "Economic audit", False, str(exc))

    else:

        check(
            "S2.4",
            "Benchmark prerequisites",
            False,
            "S2.1 did not complete"
        )

    generate_disclosure_report()

    validation = pd.DataFrame(CHECKS)

    save_csv(
        "supplementary_batch_1_validation.csv",
        validation
    )

    statuses = []

    for task in [
        "S2.1",
        "S2.2",
        "S2.3",
        "S2.4"
    ]:

        subset = validation.loc[
            validation["task"] == task
        ]

        passed = int(
            (subset["status"] == "PASS").sum()
        )

        failed = int(
            (subset["status"] == "FAIL").sum()
        )

        statuses.append({
            "task": task,
            "checks": len(subset),
            "passed": passed,
            "failed": failed,
            "status": (
                "COMPLETE"
                if len(subset) > 0 and failed == 0
                else "REVIEW_REQUIRED"
            )
        })

    status_df = pd.DataFrame(statuses)

    save_csv(
        "supplementary_task_status.csv",
        status_df
    )

    total_passed = int(
        (validation["status"] == "PASS").sum()
    )

    total_failed = int(
        (validation["status"] == "FAIL").sum()
    )

    completed = int(
        (status_df["status"] == "COMPLETE").sum()
    )

    summary = [{
        "batch": 1,
        "planned_tasks": 4,
        "completed_tasks": completed,
        "validation_checks": len(validation),
        "passed": total_passed,
        "failed": total_failed,
        "disclosures": len(DISCLOSURES),
        "figures": len(list(FIG.glob("*.png"))),
        "model_retraining": False,
        "october_accuracy": "UNSCORED",
        "economic_results": "ILLUSTRATIVE",
        "status": (
            "COMPLETE"
            if completed == 4 and total_failed == 0
            else "REVIEW_REQUIRED"
        )
    }]

    save_csv(
        "supplementary_batch_1_summary.csv",
        summary
    )

    print("\n--- SUPPLEMENTARY TASK STATUS ---")

    print(status_df.to_string(index=False))

    print("\n--- FINAL VALIDATION SUMMARY ---")

    print(f"Completed tasks: {completed}/4")
    print(f"Checks passed  : {total_passed}")
    print(f"Checks failed  : {total_failed}")
    print(f"Disclosures    : {len(DISCLOSURES)}")
    print(f"Figures        : {len(list(FIG.glob('*.png')))}")

    print("\nSaved outputs:")
    print(OUT)

    print("\nOctober remains UNSCORED.")
    print("Economic results remain ILLUSTRATIVE.")

    if total_failed:
        raise SystemExit(1)

    print("\nSUPPLEMENTARY BATCH 1: COMPLETE")


if __name__ == "__main__":
    main()