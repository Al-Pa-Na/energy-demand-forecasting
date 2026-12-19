from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIGURES_DIR = Path("outputs/operational_analysis/figures")

STATS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# Illustrative physical energy consumption.
# NOT derived from recorded feeder dataset.
MONTHLY_ENERGY_KWH = 10_000_000

# Hypothetical forecasting performance.
# Replace with validated backtest results in Stage 2.
BASELINE_WAPE = 18.0

# Hypothetical marginal imbalance costs.
# These are NOT official DSM rates.
COST_ASSUMPTIONS = [0.5, 1.0, 1.5, 2.0, 3.0]

SCENARIOS = {
    "downside": {
        "model_wape": 20.0,
        "cost_per_kwh": 1.0,
        "realization_factor": 0.50,
    },
    "conservative": {
        "model_wape": 15.0,
        "cost_per_kwh": 0.5,
        "realization_factor": 0.50,
    },
    "moderate": {
        "model_wape": 12.0,
        "cost_per_kwh": 1.5,
        "realization_factor": 0.75,
    },
    "optimistic": {
        "model_wape": 9.0,
        "cost_per_kwh": 2.0,
        "realization_factor": 1.00,
    },
}


print("\n--- CONFIGURATION ---")

print(f"Monthly physical energy assumption: "
      f"{MONTHLY_ENERGY_KWH:,} kWh")

print(f"Hypothetical baseline WAPE: {BASELINE_WAPE}%")

print("Economic analysis type: scenario-based")

print("Actual DSM charges calculated: NO")

print("Measured forecasting results used: NO")

print("Recorded dataset energy converted to INR: NO")


# ============================================================
# ECONOMIC IMPACT FUNCTION
# ============================================================

def calculate_economic_impact(
    energy_kwh,
    baseline_wape,
    model_wape,
    cost_per_kwh,
    realization_factor=1.0,
):
    values = [
        energy_kwh,
        baseline_wape,
        model_wape,
        cost_per_kwh,
        realization_factor,
    ]

    if not np.isfinite(values).all():
        raise ValueError("Non-finite assumption detected.")

    if energy_kwh <= 0:
        raise ValueError("Energy must be positive.")

    if baseline_wape <= 0 or model_wape < 0:
        raise ValueError("Invalid WAPE assumption.")

    if cost_per_kwh < 0:
        raise ValueError("Cost must be non-negative.")

    if not 0 <= realization_factor <= 1:
        raise ValueError("Invalid realization factor.")

    baseline_error_energy = (
        energy_kwh * baseline_wape / 100
    )

    model_error_energy = (
        energy_kwh * model_wape / 100
    )

    avoided_error_energy = (
        baseline_error_energy - model_error_energy
    )

    improvement_pp = (
        baseline_wape - model_wape
    )

    relative_improvement = (
        improvement_pp / baseline_wape * 100
    )

    gross_monthly_benefit = (
        avoided_error_energy * cost_per_kwh
    )

    # Realization factor discounts positive estimated benefits.
    # Negative outcomes are not discounted.
    adjusted_monthly_benefit = (
        gross_monthly_benefit * realization_factor
        if gross_monthly_benefit >= 0
        else gross_monthly_benefit
    )

    return {
        "monthly_energy_kwh": energy_kwh,
        "baseline_wape": baseline_wape,
        "model_wape": model_wape,
        "wape_improvement_pp": improvement_pp,
        "relative_error_reduction_pct": relative_improvement,
        "baseline_error_energy_kwh": baseline_error_energy,
        "model_error_energy_kwh": model_error_energy,
        "avoided_error_energy_kwh": avoided_error_energy,
        "assumed_cost_inr_per_kwh": cost_per_kwh,
        "realization_factor": realization_factor,
        "gross_monthly_benefit_inr": gross_monthly_benefit,
        "adjusted_monthly_benefit_inr": (
            adjusted_monthly_benefit
        ),
        "annualized_gross_benefit_inr": (
            gross_monthly_benefit * 12
        ),
        "annualized_adjusted_benefit_inr": (
            adjusted_monthly_benefit * 12
        ),
        "result_type": "illustrative_scenario",
    }


# ============================================================
# SCENARIO ANALYSIS
# ============================================================

print("\n--- ECONOMIC SCENARIO ANALYSIS ---")

scenario_records = []

for scenario, config in SCENARIOS.items():

    result = calculate_economic_impact(
        energy_kwh=MONTHLY_ENERGY_KWH,
        baseline_wape=BASELINE_WAPE,
        model_wape=config["model_wape"],
        cost_per_kwh=config["cost_per_kwh"],
        realization_factor=config["realization_factor"],
    )

    result["scenario"] = scenario

    scenario_records.append(result)

scenario_df = pd.DataFrame(scenario_records)

scenario_df.to_csv(
    STATS_DIR / "economic_impact_scenarios.csv",
    index=False,
)

display_columns = [
    "scenario",
    "baseline_wape",
    "model_wape",
    "wape_improvement_pp",
    "avoided_error_energy_kwh",
    "gross_monthly_benefit_inr",
    "adjusted_monthly_benefit_inr",
    "annualized_adjusted_benefit_inr",
]

print(
    scenario_df[display_columns]
    .round(2)
    .to_string(index=False)
)


# ============================================================
# SENSITIVITY ANALYSIS
# ============================================================

print("\n--- ECONOMIC SENSITIVITY ANALYSIS ---")

sensitivity_records = []

model_wape_values = np.arange(6, 23, 2)

for model_wape in model_wape_values:

    for cost in COST_ASSUMPTIONS:

        result = calculate_economic_impact(
            energy_kwh=MONTHLY_ENERGY_KWH,
            baseline_wape=BASELINE_WAPE,
            model_wape=float(model_wape),
            cost_per_kwh=cost,
        )

        sensitivity_records.append(result)

sensitivity_df = pd.DataFrame(sensitivity_records)

sensitivity_df.to_csv(
    STATS_DIR / "economic_cost_sensitivity.csv",
    index=False,
)

print(
    f"Sensitivity combinations: "
    f"{len(sensitivity_df):,}"
)

sensitivity_pivot = sensitivity_df.pivot(
    index="model_wape",
    columns="assumed_cost_inr_per_kwh",
    values="gross_monthly_benefit_inr",
) / 100_000

print("\nMonthly gross benefit in INR lakh:")

print(sensitivity_pivot.round(2).to_string())


# ============================================================
# ENERGY-SCALE SENSITIVITY
# ============================================================

print("\n--- ENERGY SCALE SENSITIVITY ---")

energy_records = []

energy_assumptions = [
    1_000_000,
    5_000_000,
    10_000_000,
    25_000_000,
    50_000_000,
]

for energy in energy_assumptions:

    result = calculate_economic_impact(
        energy_kwh=energy,
        baseline_wape=BASELINE_WAPE,
        model_wape=12.0,
        cost_per_kwh=1.5,
        realization_factor=0.75,
    )

    energy_records.append(result)

energy_df = pd.DataFrame(energy_records)

energy_df.to_csv(
    STATS_DIR / "economic_energy_scale_sensitivity.csv",
    index=False,
)

print(
    energy_df[
        [
            "monthly_energy_kwh",
            "avoided_error_energy_kwh",
            "adjusted_monthly_benefit_inr",
            "annualized_adjusted_benefit_inr",
        ]
    ].round(2).to_string(index=False)
)


# ============================================================
# FEEDER VS SYSTEM ERROR DEMONSTRATION
# ============================================================

print("\n--- HIERARCHICAL ERROR DEMONSTRATION ---")

# Synthetic data for explaining error cancellation.
# NOT actual feeder readings.

example_df = pd.DataFrame(
    {
        "interval": [
            "10:00", "10:00",
            "10:15", "10:15",
        ],
        "feeder": ["A", "B", "A", "B"],
        "actual_kwh": [100, 100, 110, 90],
        "baseline_prediction_kwh": [
            130, 70, 125, 75
        ],
        "model_prediction_kwh": [
            110, 95, 115, 88
        ],
    }
)

for model in ["baseline", "model"]:

    prediction_col = f"{model}_prediction_kwh"

    example_df[f"{model}_signed_error_kwh"] = (
        example_df[prediction_col]
        - example_df["actual_kwh"]
    )

    example_df[f"{model}_absolute_error_kwh"] = (
        example_df[f"{model}_signed_error_kwh"].abs()
    )

system_df = (
    example_df.groupby("interval", as_index=False)
    [
        [
            "actual_kwh",
            "baseline_prediction_kwh",
            "model_prediction_kwh",
        ]
    ]
    .sum()
)

hierarchy_records = []

for model in ["baseline", "model"]:

    prediction_col = f"{model}_prediction_kwh"

    feeder_error = (
        example_df[
            f"{model}_absolute_error_kwh"
        ].sum()
    )

    system_error = (
        system_df[prediction_col]
        - system_df["actual_kwh"]
    ).abs().sum()

    actual_energy = example_df["actual_kwh"].sum()

    hierarchy_records.append(
        {
            "forecast": model,
            "feeder_absolute_error_kwh": feeder_error,
            "system_absolute_error_kwh": system_error,
            "feeder_wape_pct": (
                feeder_error / actual_energy * 100
            ),
            "system_wape_pct": (
                system_error / actual_energy * 100
            ),
            "error_cancellation_kwh": (
                feeder_error - system_error
            ),
            "result_type": "synthetic_example",
        }
    )

hierarchy_df = pd.DataFrame(hierarchy_records)

example_df.to_csv(
    STATS_DIR / "synthetic_feeder_error_example.csv",
    index=False,
)

hierarchy_df.to_csv(
    STATS_DIR / "hierarchical_error_demonstration.csv",
    index=False,
)

print(hierarchy_df.round(4).to_string(index=False))


# ============================================================
# ACTUAL ECONOMIC ESTIMATION REQUIREMENTS
# ============================================================

print("\n--- ECONOMIC FEASIBILITY REQUIREMENTS ---")

requirements = [
    {
        "requirement": "Validated baseline predictions",
        "status": "PENDING_INTEGRATION",
        "purpose": "Measure existing forecast error",
    },
    {
        "requirement": "Validated proposed-model predictions",
        "status": "PENDING_STAGE_2",
        "purpose": "Measure improved forecast error",
    },
    {
        "requirement": "Identical evaluation keys and horizons",
        "status": "REQUIRED",
        "purpose": "Ensure fair model comparison",
    },
    {
        "requirement": "Confirmed physical energy scaling",
        "status": "REQUIRES_CONFIRMATION",
        "purpose": "Convert recorded energy into physical kWh",
    },
    {
        "requirement": "Scheduled utility drawal",
        "status": "NOT_AVAILABLE_TO_THIS_ANALYSIS",
        "purpose": "Calculate actual schedule deviations",
    },
    {
        "requirement": "Actual applicable settlement charges",
        "status": "NOT_AVAILABLE_TO_THIS_ANALYSIS",
        "purpose": "Determine financial settlement impact",
    },
    {
        "requirement": "Overdrawal and underdrawal costs",
        "status": "NOT_AVAILABLE_TO_THIS_ANALYSIS",
        "purpose": "Model asymmetric deviation costs",
    },
    {
        "requirement": "Settlement boundary and network losses",
        "status": "REQUIRES_CONFIRMATION",
        "purpose": "Reconcile feeder and utility-level energy",
    },
    {
        "requirement": "Operational adoption and project costs",
        "status": "PENDING_BUSINESS_CASE",
        "purpose": "Estimate net benefit and ROI",
    },
]

requirements_df = pd.DataFrame(requirements)

requirements_df.to_csv(
    STATS_DIR / "economic_feasibility_requirements.csv",
    index=False,
)

print(
    requirements_df[
        ["requirement", "status"]
    ].to_string(index=False)
)


# ============================================================
# ASSUMPTIONS REGISTER
# ============================================================

assumptions_df = pd.DataFrame(
    [
        {
            "assumption": "Monthly physical energy",
            "value": MONTHLY_ENERGY_KWH,
            "unit": "kWh",
            "source_type": "hypothetical",
        },
        {
            "assumption": "Baseline WAPE",
            "value": BASELINE_WAPE,
            "unit": "%",
            "source_type": "hypothetical",
        },
        {
            "assumption": "Moderate model WAPE",
            "value": 12,
            "unit": "%",
            "source_type": "hypothetical",
        },
        {
            "assumption": "Moderate marginal cost",
            "value": 1.5,
            "unit": "INR/kWh",
            "source_type": "hypothetical",
        },
        {
            "assumption": "Moderate realization factor",
            "value": 0.75,
            "unit": "fraction",
            "source_type": "hypothetical",
        },
        {
            "assumption": "Annualization multiplier",
            "value": 12,
            "unit": "months",
            "source_type": "constant monthly scenario",
        },
    ]
)

assumptions_df.to_csv(
    STATS_DIR / "economic_assumptions_register.csv",
    index=False,
)


# ============================================================
# VISUALIZATIONS
# ============================================================

print("\nGenerating visualizations...")


# 40. Scenario comparison

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(scenario_df))

gross = (
    scenario_df["gross_monthly_benefit_inr"]
    / 100_000
)

adjusted = (
    scenario_df["adjusted_monthly_benefit_inr"]
    / 100_000
)

ax.bar(
    x - 0.18,
    gross,
    width=0.36,
    label="Gross benefit",
    color="#2563eb",
)

ax.bar(
    x + 0.18,
    adjusted,
    width=0.36,
    label="Realization-adjusted benefit",
    color="#10b981",
)

ax.set_xticks(x)

ax.set_xticklabels(
    scenario_df["scenario"].str.title()
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_ylabel("Monthly benefit (INR lakh)")

ax.set_title(
    "Illustrative Economic Impact Scenarios"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "40_economic_impact_scenarios.png",
    dpi=200,
)

plt.close(fig)


# 41. Cost sensitivity heatmap

fig, ax = plt.subplots(figsize=(10, 7))

sns.heatmap(
    sensitivity_pivot,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn",
    center=0,
    linewidths=0.5,
    ax=ax,
    cbar_kws={
        "label": "Monthly gross benefit (INR lakh)"
    },
)

ax.set_xlabel(
    "Assumed marginal imbalance cost (INR/kWh)"
)

ax.set_ylabel("Proposed model WAPE (%)")

ax.set_title(
    "Economic Sensitivity to Forecast Accuracy and Cost"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "41_economic_cost_sensitivity.png",
    dpi=200,
)

plt.close(fig)


# 42. Error reduction by scenario

fig, ax = plt.subplots(figsize=(10, 6))

colors = [
    "#dc2626" if value < 0 else "#16a34a"
    for value in scenario_df["avoided_error_energy_kwh"]
]

ax.bar(
    scenario_df["scenario"].str.title(),
    scenario_df["avoided_error_energy_kwh"] / 100_000,
    color=colors,
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_ylabel("Avoided error energy (lakh kWh)")

ax.set_title("Illustrative Forecast Error Reduction")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "42_avoided_forecast_error_energy.png",
    dpi=200,
)

plt.close(fig)


# 43. Energy-scale sensitivity

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    energy_df["monthly_energy_kwh"] / 1_000_000,
    energy_df["annualized_adjusted_benefit_inr"]
    / 100_000,
    marker="o",
    linewidth=2,
    color="#2563eb",
)

ax.set_xlabel("Monthly physical energy (million kWh)")

ax.set_ylabel("Annualized adjusted benefit (INR lakh)")

ax.set_title(
    "Illustrative Economic Benefit by Utility Energy Scale"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "43_economic_energy_scale.png",
    dpi=200,
)

plt.close(fig)


# 44. Feeder vs system error

fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(len(hierarchy_df))

ax.bar(
    x - 0.18,
    hierarchy_df["feeder_absolute_error_kwh"],
    width=0.36,
    label="Sum of feeder-level absolute errors",
    color="#2563eb",
)

ax.bar(
    x + 0.18,
    hierarchy_df["system_absolute_error_kwh"],
    width=0.36,
    label="System-level absolute error",
    color="#f59e0b",
)

ax.set_xticks(x)

ax.set_xticklabels(
    hierarchy_df["forecast"].str.title()
)

ax.set_ylabel("Absolute error (kWh)")

ax.set_title(
    "Feeder and System Error: Synthetic Example"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "44_hierarchical_error_comparison.png",
    dpi=200,
)

plt.close(fig)


# ============================================================
# ECONOMIC FRAMEWORK DOCUMENTATION
# ============================================================

report = """
# Economic Impact Framework

## Objective

Estimate the illustrative economic opportunity associated
with reducing electricity demand forecasting errors.

## Methodology

1. Define an assumed physical energy volume.
2. Define baseline and proposed-model WAPE.
3. Calculate absolute forecast error energy.
4. Calculate the reduction in forecast error energy.
5. Apply an assumed marginal imbalance cost.
6. Apply a benefit realization factor.
7. Compare conservative, moderate, optimistic,
   and downside scenarios.

All numerical inputs in the economic scenario model
are hypothetical.

## Important limitations

- The model does not calculate actual DSM settlements.
- Cost assumptions are not official electricity tariffs.
- Recorded feeder energy has not been converted into
  verified physical grid energy.
- Multiplying factor has not been reapplied.
- Forecast error is not necessarily a schedule deviation.
- Feeder errors can cancel at higher aggregation levels.
- System-level accuracy must be evaluated independently.
- Annualization assumes constant monthly conditions.
- Deployment and maintenance costs are not yet deducted.
- Actual economic benefit requires validated predictions,
  utility schedules, settlement rules, applicable charges,
  physical energy scaling and operational adoption.

## Stage 2 integration

Compare baseline and proposed-model predictions using
identical evaluation keys, horizons, preprocessing rules
and aggregation levels.

Report both feeder-level and system-level WAPE.

Keep physical energy conversion and actual financial
settlement estimation separate from model evaluation.

## Regulatory reference

Odisha Electricity Regulatory Commission
(Deviation Settlement Mechanism and Related Matters)
Regulations, 2025.

Notification dated 18 December 2025.
Published in the Odisha Gazette on 12 February 2026.

https://www.orierc.org/CuteSoft_Client/writereaddata/upload/Deviation_Settlement_2025.pdf

The notification specifies commencement through a
separate notification. No assumption about current
implementation status or applicable settlement rates
is made in this framework.
"""

(
    STATS_DIR / "economic_impact_framework.md"
).write_text(
    report.strip(),
    encoding="utf-8",
)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n--- ECONOMIC FRAMEWORK VALIDATION ---")

equal_error_test = calculate_economic_impact(
    1_000_000, 10, 10, 1.5
)

improved_error_test = calculate_economic_impact(
    1_000_000, 10, 5, 1.5
)

worse_error_test = calculate_economic_impact(
    1_000_000, 10, 15, 1.5
)

zero_cost_test = calculate_economic_impact(
    1_000_000, 10, 5, 0
)

checks = {
    "Equal forecast errors produce zero benefit": (
        np.isclose(
            equal_error_test["gross_monthly_benefit_inr"],
            0,
        )
    ),
    "Improved forecast produces positive benefit": (
        improved_error_test[
            "gross_monthly_benefit_inr"
        ] > 0
    ),
    "Worse forecast produces negative benefit": (
        worse_error_test[
            "gross_monthly_benefit_inr"
        ] < 0
    ),
    "Zero assumed cost produces zero benefit": (
        np.isclose(
            zero_cost_test["gross_monthly_benefit_inr"],
            0,
        )
    ),
    "Annualization formula reconciles": (
        np.allclose(
            scenario_df[
                "annualized_adjusted_benefit_inr"
            ],
            scenario_df[
                "adjusted_monthly_benefit_inr"
            ] * 12,
        )
    ),
    "Hierarchical error inequality holds": (
        (
            hierarchy_df["system_absolute_error_kwh"]
            <= hierarchy_df["feeder_absolute_error_kwh"]
        ).all()
    ),
    "All scenarios explicitly hypothetical": (
        scenario_df["result_type"]
        .eq("illustrative_scenario")
        .all()
    ),
}

validation_df = pd.DataFrame(
    [
        {
            "check": name,
            "status": "PASS" if passed else "FAIL",
        }
        for name, passed in checks.items()
    ]
)

validation_df.to_csv(
    STATS_DIR / "economic_framework_validation.csv",
    index=False,
)

print(validation_df.to_string(index=False))

if not all(checks.values()):
    raise RuntimeError(
        "Economic framework validation failed."
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n--- ECONOMIC IMPACT SUMMARY ---")

print(f"Economic scenarios: {len(scenario_df)}")

print(
    f"Cost sensitivity combinations: "
    f"{len(sensitivity_df)}"
)

print(
    f"Energy-scale combinations: "
    f"{len(energy_df)}"
)

print(
    f"Validation checks passed: "
    f"{sum(checks.values())}/{len(checks)}"
)

print("Actual financial savings established: NO")

print("Ready for forecasting result integration: YES")

print(f"Statistics: {STATS_DIR}")

print(f"Figures: {FIGURES_DIR}")

print("\nECONOMIC IMPACT ANALYSIS COMPLETED.")