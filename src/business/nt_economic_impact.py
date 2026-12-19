import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

STAGE2 = ROOT / "outputs/stage2/nontechnical"

OUTPUT_DIR = STAGE2 / "task_2_9"
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PERIOD = "all_scored_months"

# Retain the hypothetical economic assumptions from Stage 1.
# These are NOT actual utility energy volumes or tariffs.

MONTHLY_ENERGY_KWH = 10_000_000

PROJECTION_YEARS = 5
DISCOUNT_RATE = 0.10

SCENARIOS = {
    "conservative": {
        "cost": 0.50,
        "realization": 0.50,
    },
    "moderate": {
        "cost": 1.50,
        "realization": 0.75,
    },
    "optimistic": {
        "cost": 2.00,
        "realization": 1.00,
    },
}

# Hypothetical share of energy exposed to each
# missing-data stress condition.
STRESS_EXPOSURE = 0.10

# Stage 1 business assumptions.

IMPLEMENTATION_FEE = 500_000
ANNUAL_SUBSCRIPTION = 800_000

CUSTOMER_ONBOARDING = 200_000
CUSTOMER_ANNUAL_OPERATIONS = 100_000

PROVIDER_DEVELOPMENT = 1_000_000
PROVIDER_ANNUAL_OPERATIONS = 540_000

PAYING_CUSTOMERS = 1

ADOPTION = {
    1: 0.60,
    2: 0.85,
    3: 1.00,
    4: 1.00,
    5: 1.00,
}

FROZEN_B8_WAPE = 24.884812103971484

EXPECTED_SCORED_ROWS = 17_125_212

RESULT_TYPE = "illustrative_not_realized"


# ============================================================
# UTILITIES
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required input not found: {path}"
        )

    return pd.read_csv(path)


def save_csv(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    print(f"Saved: {filename}")


def single_row(df):

    if len(df) != 1:
        raise ValueError(
            f"Expected one metric row, found {len(df)}"
        )

    return df.iloc[0]


def close(a, b):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=1e-8,
        abs_tol=1e-6
    )


def npv(cashflows, rate):

    return sum(
        cash / (1 + rate) ** year
        for year, cash in enumerate(cashflows)
    )


def roi(total_benefit, total_cost):

    if total_cost <= 0:
        return np.nan

    return (
        100
        * (total_benefit - total_cost)
        / total_cost
    )


def payback(cashflows):

    cumulative = cashflows[0]

    if cumulative >= 0:
        return 0.0

    for year in range(1, len(cashflows)):

        previous = cumulative
        cumulative += cashflows[year]

        if (
            cumulative >= 0
            and cashflows[year] > 0
        ):

            return (
                year - 1
                + abs(previous)
                / cashflows[year]
            )

    return np.nan


def benefit_status(value):

    if value > 1e-8:
        return "positive_illustrative_benefit"

    if value < -1e-8:
        return "negative_illustrative_benefit"

    return "no_estimated_change"


# ============================================================
# LOAD EXISTING STAGE 2 RESULTS
# ============================================================

def load_inputs():

    hierarchy = load_csv(
        STAGE2
        / "task_2_8"
        / "hierarchy_pooled_metrics.csv"
    )

    feeder_benchmark = load_csv(
        STAGE2
        / "task_2_8"
        / "hierarchy_feeder_baseline_comparison.csv"
    )

    robustness = load_csv(
        STAGE2
        / "task_2_6"
        / "stress_pooled_metrics.csv"
    )

    peak = load_csv(
        STAGE2
        / "task_2_7"
        / "peak_pooled_metrics.csv"
    )

    print("\n--- INPUT DELIVERABLES ---")

    print(f"Hierarchy records : {len(hierarchy)}")

    print(
        f"Baseline records  : {len(feeder_benchmark)}"
    )

    print(
        f"Robustness records: {len(robustness)}"
    )

    print(f"Peak records      : {len(peak)}")

    return (
        hierarchy,
        feeder_benchmark,
        robustness,
        peak
    )


# ============================================================
# VALIDATED FORECAST ERROR COMPARISONS
# ============================================================

def comparison_record(
    context,
    level,
    reference,
    candidate,
    reference_wape,
    candidate_wape,
    actual_sum,
    scored_observations,
    exposure,
    scope,
    scenario="normal"
):

    improvement = (
        reference_wape - candidate_wape
    )

    reference_error = (
        actual_sum
        * reference_wape
        / 100
    )

    candidate_error = (
        actual_sum
        * candidate_wape
        / 100
    )

    return {
        "context": context,
        "level": level,
        "scope": scope,
        "stress_scenario": scenario,

        "reference_model": reference,
        "candidate_model": candidate,

        "reference_wape_pct":
            reference_wape,

        "candidate_wape_pct":
            candidate_wape,

        "improvement_pp":
            improvement,

        "relative_error_reduction_pct": (
            100 * improvement / reference_wape
            if reference_wape > 0
            else np.nan
        ),

        "scored_observations":
            int(scored_observations),

        "actual_sum_recorded_units":
            actual_sum,

        "reference_abs_error_recorded":
            reference_error,

        "candidate_abs_error_recorded":
            candidate_error,

        "avoided_abs_error_recorded": (
            reference_error
            - candidate_error
        ),

        "assumed_exposure_fraction":
            exposure,

        "result_type":
            "measured_backtest_comparison"
    }


def build_comparisons(
    hierarchy,
    feeder_benchmark,
    robustness,
    peak
):

    results = []

    # --------------------------------------------------------
    # A. Corrected B8 feeder benchmarking.
    # --------------------------------------------------------

    feeder = feeder_benchmark[
        (feeder_benchmark["period"] == PERIOD)
        & (
            feeder_benchmark["scope"]
            == "all_available"
        )
    ]

    assert len(feeder) == 5

    for _, row in feeder.iterrows():

        assert close(
            row["B8_wape_pct"],
            FROZEN_B8_WAPE
        )

        assert int(
            row["scored_observations"]
        ) == EXPECTED_SCORED_ROWS

        results.append(
            comparison_record(
                context="frozen_B8_benchmark",
                level="feeder",
                reference="B8",
                candidate=row["model"],

                reference_wape=float(
                    row["B8_wape_pct"]
                ),

                candidate_wape=float(
                    row["wape_pct"]
                ),

                actual_sum=float(
                    row["actual_sum"]
                ),

                scored_observations=int(
                    row["scored_observations"]
                ),

                exposure=1.0,
                scope="all_available",
            )
        )

    # --------------------------------------------------------
    # B. System-level model replacement comparisons.
    #
    # These do NOT constitute improvements over corrected B8.
    # --------------------------------------------------------

    system = hierarchy[
        (hierarchy["period"] == PERIOD)
        & (hierarchy["level"] == "system")
        & (
            hierarchy["scope"]
            == "all_available"
        )
    ]

    assert len(system) == 5

    fallback = single_row(
        system[
            system["model"]
            == "HistoricalFallback"
        ]
    )

    for _, reference in system.iterrows():

        if (
            reference["model"]
            == "HistoricalFallback"
        ):
            continue

        assert close(
            reference["actual_sum"],
            fallback["actual_sum"]
        )

        assert int(
            reference["scored_observations"]
        ) == int(
            fallback["scored_observations"]
        )

        results.append(
            comparison_record(
                context="system_model_replacement",
                level="system",

                reference=reference["model"],
                candidate="HistoricalFallback",

                reference_wape=float(
                    reference["wape_pct"]
                ),

                candidate_wape=float(
                    fallback["wape_pct"]
                ),

                actual_sum=float(
                    fallback["actual_sum"]
                ),

                scored_observations=int(
                    fallback["scored_observations"]
                ),

                exposure=1.0,
                scope="all_available",
            )
        )

    # --------------------------------------------------------
    # C. Missing-data robustness.
    # --------------------------------------------------------

    stress = robustness[
        robustness["period"] == PERIOD
    ]

    for scenario in [
        "control",
        "random_25",
        "slot_block_25"
    ]:

        subset = stress[
            stress["scenario"] == scenario
        ]

        reference = single_row(
            subset[
                subset["model"] == "XGBoost"
            ]
        )

        for candidate_name in [
            "XGBoostGuarded",
            "StressHistoricalFallback"
        ]:

            candidate = single_row(
                subset[
                    subset["model"]
                    == candidate_name
                ]
            )

            assert close(
                reference["actual_sum"],
                candidate["actual_sum"]
            )

            assert int(
                reference["scored_rows"]
            ) == int(
                candidate["scored_rows"]
            )

            results.append(
                comparison_record(
                    context="missing_data_protection",
                    level="feeder",
                    reference="XGBoost",
                    candidate=candidate_name,

                    reference_wape=float(
                        reference["wape_pct"]
                    ),

                    candidate_wape=float(
                        candidate["wape_pct"]
                    ),

                    actual_sum=float(
                        candidate["actual_sum"]
                    ),

                    scored_observations=int(
                        candidate["scored_rows"]
                    ),

                    exposure=(
                        1.0
                        if scenario == "control"
                        else STRESS_EXPOSURE
                    ),

                    scope="matched_stress_keys",
                    scenario=scenario,
                )
            )

    # --------------------------------------------------------
    # D. Peak demand error comparison.
    #
    # Preserve measured operational improvements.
    # No direct monetary conversion of peak-only errors.
    # --------------------------------------------------------

    peak_records = []

    for scope in [
        "all_qualified",
        "empirical_peak",
        "evening"
    ]:

        subset = peak[
            peak["scope"] == scope
        ]

        reference = single_row(
            subset[
                subset["model"] == "XGBoost"
            ]
        )

        candidate = single_row(
            subset[
                subset["model"]
                == "HistoricalFallback"
            ]
        )

        assert close(
            reference["actual_sum"],
            candidate["actual_sum"]
        )

        assert int(
            reference["scored_intervals"]
        ) == int(
            candidate["scored_intervals"]
        )

        peak_records.append(
            comparison_record(
                context="peak_operational_comparison",
                level="system",
                reference="XGBoost",
                candidate="HistoricalFallback",

                reference_wape=float(
                    reference["wape_pct"]
                ),

                candidate_wape=float(
                    candidate["wape_pct"]
                ),

                actual_sum=float(
                    candidate["actual_sum"]
                ),

                scored_observations=int(
                    candidate["scored_intervals"]
                ),

                exposure=np.nan,
                scope=scope,
            )
        )

    comparisons = pd.DataFrame(results)

    peak_comparisons = pd.DataFrame(
        peak_records
    )

    return comparisons, peak_comparisons


# ============================================================
# ECONOMIC SCENARIOS
# ============================================================

def generate_economic_scenarios(comparisons):

    records = []

    for comparison_id, row in comparisons.iterrows():

        for scenario, assumptions in SCENARIOS.items():

            cost = assumptions["cost"]

            realization = (
                assumptions["realization"]
            )

            exposure = float(
                row["assumed_exposure_fraction"]
            )

            physical_energy = (
                MONTHLY_ENERGY_KWH
                * exposure
            )

            avoided_error_kwh = (
                physical_energy
                * row["improvement_pp"]
                / 100
            )

            gross_monthly = (
                avoided_error_kwh
                * cost
            )

            # Reduce positive benefits by the realization
            # factor, but retain the complete downside.

            adjusted_monthly = (
                gross_monthly * realization
                if gross_monthly > 0
                else gross_monthly
            )

            record = row.to_dict()

            record.update({
                "comparison_id":
                    comparison_id,

                "economic_scenario":
                    scenario,

                "hypothetical_monthly_energy_kwh":
                    MONTHLY_ENERGY_KWH,

                "hypothetical_exposed_energy_kwh":
                    physical_energy,

                "hypothetical_avoided_error_kwh":
                    avoided_error_kwh,

                "assumed_cost_inr_per_kwh":
                    cost,

                "assumed_realization_factor":
                    realization,

                "gross_monthly_benefit_inr":
                    gross_monthly,

                "adjusted_monthly_benefit_inr":
                    adjusted_monthly,

                "annualized_adjusted_benefit_inr":
                    adjusted_monthly * 12,

                "economic_status":
                    benefit_status(adjusted_monthly),

                "result_type":
                    RESULT_TYPE,
            })

            records.append(record)

    return pd.DataFrame(records)


# ============================================================
# CUSTOMER FINANCIAL PROJECTION
# ============================================================

def customer_financial_projection(scenarios):

    projection = []
    summaries = []

    upfront_cost = (
        IMPLEMENTATION_FEE
        + CUSTOMER_ONBOARDING
    )

    annual_cost = (
        ANNUAL_SUBSCRIPTION
        + CUSTOMER_ANNUAL_OPERATIONS
    )

    for _, row in scenarios.iterrows():

        scenario_name = (
            row["economic_scenario"]
        )

        annual_benefit = float(
            row["annualized_adjusted_benefit_inr"]
        )

        identifier = (
            f"{int(row['comparison_id'])}_"
            f"{scenario_name}"
        )

        cashflows = [-upfront_cost]

        total_benefit = 0.0
        cumulative = -upfront_cost

        projection.append({
            "project_id": identifier,
            "context": row["context"],
            "reference_model": row["reference_model"],
            "candidate_model": row["candidate_model"],
            "stress_scenario": row["stress_scenario"],
            "economic_scenario": scenario_name,
            "year": 0,
            "adoption": 0.0,
            "benefit_inr": 0.0,
            "cost_inr": upfront_cost,
            "net_cashflow_inr": -upfront_cost,
            "cumulative_cashflow_inr": cumulative,
            "discounted_cashflow_inr": -upfront_cost,
            "result_type": RESULT_TYPE,
        })

        for year in range(
            1, PROJECTION_YEARS + 1
        ):

            adoption = ADOPTION[year]

            benefit = (
                annual_benefit * adoption
            )

            cash = benefit - annual_cost

            cashflows.append(cash)

            cumulative += cash
            total_benefit += benefit

            projection.append({
                "project_id": identifier,
                "context": row["context"],
                "reference_model": row["reference_model"],
                "candidate_model": row["candidate_model"],
                "stress_scenario": row["stress_scenario"],
                "economic_scenario": scenario_name,
                "year": year,
                "adoption": adoption,
                "benefit_inr": benefit,
                "cost_inr": annual_cost,
                "net_cashflow_inr": cash,

                "cumulative_cashflow_inr":
                    cumulative,

                "discounted_cashflow_inr":
                    cash / (
                        (1 + DISCOUNT_RATE)
                        ** year
                    ),

                "result_type": RESULT_TYPE,
            })

        total_cost = (
            upfront_cost
            + annual_cost * PROJECTION_YEARS
        )

        payback_year = payback(cashflows)

        summaries.append({
            "project_id": identifier,
            "context": row["context"],
            "reference_model": row["reference_model"],
            "candidate_model": row["candidate_model"],
            "stress_scenario": row["stress_scenario"],
            "economic_scenario": scenario_name,

            "improvement_pp":
                row["improvement_pp"],

            "total_benefit_inr":
                total_benefit,

            "total_cost_inr":
                total_cost,

            "net_benefit_inr":
                total_benefit - total_cost,

            "roi_pct":
                roi(total_benefit, total_cost),

            "npv_inr":
                npv(cashflows, DISCOUNT_RATE),

            "payback_years":
                payback_year,

            "payback_within_projection":
                pd.notna(payback_year),

            "result_type":
                RESULT_TYPE,
        })

    return (
        pd.DataFrame(projection),
        pd.DataFrame(summaries)
    )


# ============================================================
# BREAK-EVEN FORECAST ACCURACY IMPROVEMENT
# ============================================================

def calculate_break_even():

    rows = []

    upfront = (
        IMPLEMENTATION_FEE
        + CUSTOMER_ONBOARDING
    )

    annual_cost = (
        ANNUAL_SUBSCRIPTION
        + CUSTOMER_ANNUAL_OPERATIONS
    )

    discounted_cost = (
        upfront
        + sum(
            annual_cost
            / (1 + DISCOUNT_RATE) ** year

            for year in range(
                1, PROJECTION_YEARS + 1
            )
        )
    )

    for scenario, assumptions in SCENARIOS.items():

        for energy in [
            5_000_000,
            10_000_000,
            20_000_000
        ]:

            for exposure in [
                0.10,
                0.25,
                1.00
            ]:

                annual_value_per_pp = (
                    energy
                    * exposure
                    * 0.01
                    * assumptions["cost"]
                    * assumptions["realization"]
                    * 12
                )

                present_value_per_pp = sum(
                    (
                        annual_value_per_pp
                        * ADOPTION[year]
                    )
                    / (
                        (1 + DISCOUNT_RATE)
                        ** year
                    )

                    for year in range(
                        1, PROJECTION_YEARS + 1
                    )
                )

                required_pp = (
                    discounted_cost
                    / present_value_per_pp
                )

                rows.append({
                    "economic_scenario": scenario,

                    "hypothetical_monthly_energy_kwh":
                        energy,

                    "exposure_fraction":
                        exposure,

                    "assumed_cost_inr_per_kwh":
                        assumptions["cost"],

                    "realization_factor":
                        assumptions["realization"],

                    "required_improvement_pp":
                        required_pp,

                    "illustrative_B8_break_even_wape_pct":
                        FROZEN_B8_WAPE - required_pp,

                    "B8_target_mathematically_feasible":
                        required_pp <= FROZEN_B8_WAPE,

                    "result_type":
                        RESULT_TYPE,
                })

    return pd.DataFrame(rows)


# ============================================================
# PROVIDER FINANCIAL PROJECTION
# ============================================================

def provider_financial_projection():

    records = []

    initial_revenue = (
        IMPLEMENTATION_FEE
        * PAYING_CUSTOMERS
    )

    initial_cash = (
        initial_revenue
        - PROVIDER_DEVELOPMENT
    )

    cashflows = [initial_cash]

    cumulative = initial_cash

    total_revenue = initial_revenue
    total_cost = PROVIDER_DEVELOPMENT

    records.append({
        "year": 0,
        "revenue_inr": initial_revenue,
        "cost_inr": PROVIDER_DEVELOPMENT,
        "net_cashflow_inr": initial_cash,
        "cumulative_cashflow_inr": cumulative,
        "result_type": RESULT_TYPE,
    })

    for year in range(
        1, PROJECTION_YEARS + 1
    ):

        revenue = (
            ANNUAL_SUBSCRIPTION
            * PAYING_CUSTOMERS
        )

        cost = PROVIDER_ANNUAL_OPERATIONS

        cash = revenue - cost

        cashflows.append(cash)

        cumulative += cash
        total_revenue += revenue
        total_cost += cost

        records.append({
            "year": year,
            "revenue_inr": revenue,
            "cost_inr": cost,
            "net_cashflow_inr": cash,
            "cumulative_cashflow_inr": cumulative,
            "result_type": RESULT_TYPE,
        })

    payback_year = payback(cashflows)

    summary = {
        "paying_customers": PAYING_CUSTOMERS,
        "total_revenue_inr": total_revenue,
        "total_cost_inr": total_cost,

        "net_benefit_inr":
            total_revenue - total_cost,

        "roi_pct":
            roi(total_revenue, total_cost),

        "npv_inr":
            npv(cashflows, DISCOUNT_RATE),

        "payback_years":
            payback_year,

        "payback_within_projection":
            pd.notna(payback_year),

        "result_type":
            RESULT_TYPE,
    }

    return (
        pd.DataFrame(records),
        pd.DataFrame([summary])
    )


# ============================================================
# ECONOMIC SENSITIVITY ANALYSIS
# ============================================================

def sensitivity_analysis(comparisons):

    rows = []

    selection = comparisons[
        (
            comparisons["context"]
            == "frozen_B8_benchmark"
        )
        | (
            comparisons["context"]
            == "system_model_replacement"
        )
        | (
            (
                comparisons["context"]
                == "missing_data_protection"
            )
            & (
                comparisons["stress_scenario"]
                == "slot_block_25"
            )
        )
    ]

    for _, row in selection.iterrows():

        for energy in [
            5_000_000,
            10_000_000,
            20_000_000
        ]:

            for cost in [
                0.50,
                1.00,
                1.50,
                2.00
            ]:

                for realization in [
                    0.50,
                    0.75,
                    1.00
                ]:

                    avoided = (
                        energy
                        * row[
                            "assumed_exposure_fraction"
                        ]
                        * row["improvement_pp"]
                        / 100
                    )

                    gross = avoided * cost

                    adjusted = (
                        gross * realization
                        if gross > 0
                        else gross
                    )

                    rows.append({
                        "context": row["context"],

                        "reference_model":
                            row["reference_model"],

                        "candidate_model":
                            row["candidate_model"],

                        "stress_scenario":
                            row["stress_scenario"],

                        "improvement_pp":
                            row["improvement_pp"],

                        "hypothetical_monthly_energy_kwh":
                            energy,

                        "assumed_cost_inr_per_kwh":
                            cost,

                        "realization_factor":
                            realization,

                        "exposure_fraction":
                            row[
                                "assumed_exposure_fraction"
                            ],

                        "monthly_benefit_inr":
                            adjusted,

                        "annualized_benefit_inr":
                            adjusted * 12,

                        "result_type":
                            RESULT_TYPE,
                    })

    return pd.DataFrame(rows)


# ============================================================
# ASSUMPTIONS REGISTER
# ============================================================

def assumptions_register():

    records = [
        (
            "monthly_physical_energy",
            MONTHLY_ENERGY_KWH,
            "kWh"
        ),

        (
            "projection_years",
            PROJECTION_YEARS,
            "years"
        ),

        (
            "discount_rate",
            DISCOUNT_RATE,
            "fraction"
        ),

        (
            "stress_exposure",
            STRESS_EXPOSURE,
            "fraction"
        ),

        (
            "implementation_fee",
            IMPLEMENTATION_FEE,
            "INR"
        ),

        (
            "annual_subscription",
            ANNUAL_SUBSCRIPTION,
            "INR/year"
        ),

        (
            "customer_onboarding",
            CUSTOMER_ONBOARDING,
            "INR"
        ),

        (
            "customer_annual_operations",
            CUSTOMER_ANNUAL_OPERATIONS,
            "INR/year"
        ),

        (
            "provider_development",
            PROVIDER_DEVELOPMENT,
            "INR"
        ),

        (
            "provider_annual_operations",
            PROVIDER_ANNUAL_OPERATIONS,
            "INR/year"
        ),

        (
            "paying_customers",
            PAYING_CUSTOMERS,
            "customers"
        ),
    ]

    for year, adoption in ADOPTION.items():

        records.append((
            f"year_{year}_adoption",
            adoption,
            "fraction"
        ))

    for scenario, assumptions in SCENARIOS.items():

        records.extend([
            (
                f"{scenario}_marginal_cost",
                assumptions["cost"],
                "INR/kWh"
            ),

            (
                f"{scenario}_realization",
                assumptions["realization"],
                "fraction"
            ),
        ])

    df = pd.DataFrame(
        records,
        columns=[
            "assumption",
            "value",
            "unit"
        ]
    )

    df["source_type"] = "hypothetical"

    return df


# ============================================================
# FIGURES
# ============================================================

def generate_figures(
    comparisons,
    scenarios,
    summaries,
    break_even,
    provider
):

    # Figure 1: Actual forecast improvement over B8.

    feeder = comparisons[
        comparisons["context"]
        == "frozen_B8_benchmark"
    ].sort_values("improvement_pp")

    colors = [
        "seagreen" if value >= 0
        else "indianred"

        for value in feeder["improvement_pp"]
    ]

    plt.figure(figsize=(11, 6))

    plt.barh(
        feeder["candidate_model"],
        feeder["improvement_pp"],
        color=colors
    )

    plt.axvline(
        0,
        color="black",
        linewidth=1
    )

    plt.title(
        "Measured Forecast Improvement Against B8"
    )

    plt.xlabel(
        "WAPE improvement (percentage points)"
    )

    plt.grid(
        axis="x",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "01_measured_B8_improvement.png",
        dpi=200
    )

    plt.close()

    # Figure 2: Hypothetical system replacement benefits.

    system = scenarios[
        scenarios["context"]
        == "system_model_replacement"
    ]

    pivot = system.pivot(
        index="reference_model",
        columns="economic_scenario",
        values="annualized_adjusted_benefit_inr"
    ) / 100_000

    ax = pivot[
        [
            "conservative",
            "moderate",
            "optimistic"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 7)
    )

    ax.set_title(
        "Illustrative Benefits of Switching "
        "to Historical Fallback"
    )

    ax.set_ylabel(
        "Annualized benefit (INR lakh)"
    )

    ax.set_xlabel(
        "Reference system model"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "02_system_economic_scenarios.png",
        dpi=200
    )

    plt.close()

    # Figure 3: Missing-data protection.

    stress = scenarios[
        (
            scenarios["context"]
            == "missing_data_protection"
        )
        & (
            scenarios["economic_scenario"]
            == "moderate"
        )
        & (
            scenarios["stress_scenario"]
            != "control"
        )
    ]

    pivot = stress.pivot(
        index="stress_scenario",
        columns="candidate_model",
        values="annualized_adjusted_benefit_inr"
    ) / 100_000

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "Illustrative Missing-Data Protection Benefit"
    )

    ax.set_ylabel(
        "Annualized benefit (INR lakh)"
    )

    ax.set_xlabel(
        "Simulated missing-data scenario"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "03_missing_data_economic_benefit.png",
        dpi=200
    )

    plt.close()

    # Figure 4: B8-based customer NPV.

    financial = summaries[
        (
            summaries["context"]
            == "frozen_B8_benchmark"
        )
        & (
            summaries["economic_scenario"]
            == "moderate"
        )
    ]

    plt.figure(figsize=(11, 6))

    plt.barh(
        financial["candidate_model"],
        financial["npv_inr"] / 100_000,
        color="indianred"
    )

    plt.axvline(
        0,
        color="black"
    )

    plt.title(
        "Illustrative Five-Year NPV vs Corrected B8"
    )

    plt.xlabel("NPV (INR lakh)")

    plt.grid(
        axis="x",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "04_customer_npv_vs_B8.png",
        dpi=200
    )

    plt.close()

    # Figure 5: Break-even accuracy.

    subset = break_even[
        break_even["exposure_fraction"] == 1.0
    ]

    plt.figure(figsize=(10, 6))

    for scenario in SCENARIOS:

        group = subset[
            subset["economic_scenario"]
            == scenario
        ].sort_values(
            "hypothetical_monthly_energy_kwh"
        )

        plt.plot(
            group[
                "hypothetical_monthly_energy_kwh"
            ] / 1_000_000,

            group["required_improvement_pp"],

            marker="o",
            label=scenario
        )

    plt.title(
        "Illustrative Break-Even Forecast Improvement"
    )

    plt.xlabel(
        "Hypothetical monthly energy (million kWh)"
    )

    plt.ylabel(
        "Required WAPE improvement (pp)"
    )

    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "05_break_even_accuracy.png",
        dpi=200
    )

    plt.close()

    # Figure 6: Provider cash flow.

    plt.figure(figsize=(10, 6))

    plt.plot(
        provider["year"],
        provider["cumulative_cashflow_inr"]
        / 100_000,

        marker="o",
        linewidth=2
    )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.title(
        "Illustrative Provider Cumulative Cash Flow"
    )

    plt.xlabel("Year")
    plt.ylabel("Cumulative cash flow (INR lakh)")

    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "06_provider_cashflow.png",
        dpi=200
    )

    plt.close()

    print("\nSix economic figures generated.")


# ============================================================
# VALIDATION
# ============================================================

def validate(
    comparisons,
    scenarios,
    summaries,
    break_even,
    provider_summary
):

    results = []

    def check(name, condition):

        passed = bool(condition)

        results.append({
            "check": name,
            "status": (
                "PASS" if passed else "FAIL"
            )
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

        assert passed, name

    check(
        "15 matched forecasting comparisons",
        len(comparisons) == 15
    )

    check(
        "WAPE differences reconciled",
        np.allclose(
            comparisons["improvement_pp"],
            comparisons["reference_wape_pct"]
            - comparisons["candidate_wape_pct"]
        )
    )

    check(
        "Recorded error differences reconciled",
        np.allclose(
            comparisons[
                "avoided_abs_error_recorded"
            ],
            comparisons[
                "reference_abs_error_recorded"
            ]
            - comparisons[
                "candidate_abs_error_recorded"
            ]
        )
    )

    check(
        "All measured WAPEs finite",
        np.isfinite(
            comparisons[
                [
                    "reference_wape_pct",
                    "candidate_wape_pct"
                ]
            ].to_numpy()
        ).all()
    )

    check(
        "45 economic scenario results",
        len(scenarios) == 45
    )

    check(
        "No false positive benefits",
        (
            scenarios.loc[
                scenarios["improvement_pp"] <= 0,
                "adjusted_monthly_benefit_inr"
            ] <= 0
        ).all()
    )

    check(
        "Downside estimates retained",
        (
            scenarios["adjusted_monthly_benefit_inr"]
            < 0
        ).any()
    )

    check(
        "Realization factors applied correctly",
        np.allclose(
            scenarios["adjusted_monthly_benefit_inr"],

            np.where(
                scenarios[
                    "gross_monthly_benefit_inr"
                ] > 0,

                scenarios[
                    "gross_monthly_benefit_inr"
                ]
                * scenarios[
                    "assumed_realization_factor"
                ],

                scenarios[
                    "gross_monthly_benefit_inr"
                ]
            )
        )
    )

    check(
        "All commercial projections labelled illustrative",
        (
            summaries["result_type"]
            == RESULT_TYPE
        ).all()
    )

    check(
        "Customer ROI reconciled",
        np.allclose(
            summaries["roi_pct"],

            100
            * summaries["net_benefit_inr"]
            / summaries["total_cost_inr"]
        )
    )

    check(
        "Break-even thresholds positive",
        (
            break_even["required_improvement_pp"]
            > 0
        ).all()
    )

    check(
        "Provider cash-flow reconciliation",
        close(
            provider_summary.iloc[0][
                "net_benefit_inr"
            ],

            provider_summary.iloc[0][
                "total_revenue_inr"
            ]
            - provider_summary.iloc[0][
                "total_cost_inr"
            ]
        )
    )

    check(
        "No October measured economic claims",
        (
            "2026-10"
            not in comparisons.to_string(index=False)
        )
    )

    return pd.DataFrame(results)


# ============================================================
# ECONOMIC REPORT
# ============================================================

def write_report(
    comparisons,
    scenarios,
    break_even
):

    feeder = comparisons[
        comparisons["context"]
        == "frozen_B8_benchmark"
    ].sort_values(
        "candidate_wape_pct"
    )

    best_feeder = feeder.iloc[0]

    stress = comparisons[
        (
            comparisons["context"]
            == "missing_data_protection"
        )
        & (
            comparisons["stress_scenario"]
            == "slot_block_25"
        )
        & (
            comparisons["candidate_model"]
            == "XGBoostGuarded"
        )
    ].iloc[0]

    system = comparisons[
        comparisons["context"]
        == "system_model_replacement"
    ].sort_values(
        "improvement_pp",
        ascending=False
    )

    best_system = system.iloc[0]

    moderate_break_even = break_even[
        (
            break_even["economic_scenario"]
            == "moderate"
        )
        & (
            break_even[
                "hypothetical_monthly_energy_kwh"
            ] == MONTHLY_ENERGY_KWH
        )
        & (
            break_even["exposure_fraction"]
            == 1.0
        )
    ].iloc[0]

    report = f"""# Stage 2 - Economic Impact Assessment

## Evaluation basis

- Historical scored period: May-September 2026.
- Corrected B8 feeder benchmark: {FROZEN_B8_WAPE:.4f}%.
- Evaluation keys: {EXPECTED_SCORED_ROWS:,}.
- October remains unscored.

## Feeder-level benchmark

Best Stage 2 candidate: {best_feeder['candidate_model']}

Candidate WAPE: {best_feeder['candidate_wape_pct']:.4f}%

Improvement over B8:
{best_feeder['improvement_pp']:.4f} percentage points.

Negative improvement means additional forecast error.

## System-level operational opportunity

Reference: {best_system['reference_model']}

Candidate: {best_system['candidate_model']}

Measured system WAPE reduction:
{best_system['improvement_pp']:.4f} percentage points.

This is a within-Stage-2 model comparison.
It is not evidence of improvement over corrected B8.

## Missing-data protection

For the simulated slot-block dropout scenario,
the XGBoost guarded model reduces WAPE by
{stress['improvement_pp']:.4f} percentage points
relative to standalone XGBoost.

The financial impact depends on actual outage frequency,
economic exposure and the effectiveness of operational adoption.

## Illustrative business break-even

Under the moderate assumed cost scenario, a monthly
physical energy volume of {MONTHLY_ENERGY_KWH:,} kWh,
and the assumed customer deployment costs:

Required WAPE improvement:
{moderate_break_even['required_improvement_pp']:.4f}
percentage points.

This is a hypothetical break-even threshold,
not a guaranteed model performance target.

## Restrictions

- All monetary results are illustrative scenarios.
- Physical energy scaling remains unconfirmed.
- No multiplying factor is automatically applied.
- Marginal costs are assumptions, not official tariffs.
- Forecast error does not equal settlement deviation.
- Model-switching benefits are not B8 improvements.
- Stress exposures are hypothetical.
- Economic comparison scenarios are alternatives,
  not additive revenue or savings streams.
- Peak-only errors are not monetized directly.
- No actual utility procurement or settlement savings
  have been demonstrated.
- Financial projections exclude taxation, financing,
  inflation and other unverified commercial expenses.
- August and September were previously inspected.
- September reporting is incomplete.
- No confirmed October accuracy or benefit is claimed.

## Conclusion

Preserve corrected B8 as the feeder-level reference.

Use historical and guarded forecasting results as
evidence for further system-level and reliability research.

Commercial feasibility must be reassessed after
confirming physical energy scaling, marginal costs,
deployment expenses and actual operational impact.
"""

    path = OUTPUT_DIR / "economic_impact_report.md"

    path.write_text(
        report,
        encoding="utf-8"
    )

    print(
        "Saved: economic_impact_report.md"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "--- STAGE 2 NON-TECHNICAL TASK 2.9 ---"
    )

    print("Economic impact assessment")

    print(
        "Economic result type: "
        "ILLUSTRATIVE ONLY"
    )

    print(
        f"Assumed monthly physical energy: "
        f"{MONTHLY_ENERGY_KWH:,} kWh"
    )

    print(
        f"Projection horizon: "
        f"{PROJECTION_YEARS} years"
    )

    print(
        f"Discount rate: "
        f"{DISCOUNT_RATE * 100:.1f}%"
    )

    (
        hierarchy,
        feeder_benchmark,
        robustness,
        peak
    ) = load_inputs()

    comparisons, peak_comparisons = (
        build_comparisons(
            hierarchy,
            feeder_benchmark,
            robustness,
            peak
        )
    )

    scenarios = generate_economic_scenarios(
        comparisons
    )

    projection, summaries = (
        customer_financial_projection(
            scenarios
        )
    )

    break_even = calculate_break_even()

    provider, provider_summary = (
        provider_financial_projection()
    )

    sensitivity = sensitivity_analysis(
        comparisons
    )

    assumptions = assumptions_register()

    print("\n--- ECONOMIC VALIDATION ---")

    validation = validate(
        comparisons,
        scenarios,
        summaries,
        break_even,
        provider_summary
    )

    deliverables = {
        "measured_forecast_comparisons.csv":
            comparisons,

        "peak_operational_comparisons.csv":
            peak_comparisons,

        "economic_scenarios.csv":
            scenarios,

        "customer_financial_projection.csv":
            projection,

        "customer_financial_summary.csv":
            summaries,

        "break_even_accuracy.csv":
            break_even,

        "provider_financial_projection.csv":
            provider,

        "provider_financial_summary.csv":
            provider_summary,

        "economic_sensitivity.csv":
            sensitivity,

        "economic_assumptions_register.csv":
            assumptions,

        "economic_validation.csv":
            validation,
    }

    for filename, df in deliverables.items():

        save_csv(df, filename)

    generate_figures(
        comparisons,
        scenarios,
        summaries,
        break_even,
        provider
    )

    write_report(
        comparisons,
        scenarios,
        break_even
    )

    print(
        "\n--- MEASURED FEEDER IMPROVEMENT VS B8 ---"
    )

    print(
        comparisons[
            comparisons["context"]
            == "frozen_B8_benchmark"
        ][
            [
                "candidate_model",
                "reference_wape_pct",
                "candidate_wape_pct",
                "improvement_pp"
            ]
        ].to_string(index=False)
    )

    print(
        "\n--- SYSTEM MODEL REPLACEMENT ---"
    )

    print(
        comparisons[
            comparisons["context"]
            == "system_model_replacement"
        ][
            [
                "reference_model",
                "candidate_model",
                "reference_wape_pct",
                "candidate_wape_pct",
                "improvement_pp"
            ]
        ].to_string(index=False)
    )

    print(
        "\n--- MISSING-DATA PROTECTION ---"
    )

    print(
        comparisons[
            (
                comparisons["context"]
                == "missing_data_protection"
            )
            & (
                comparisons["stress_scenario"]
                != "control"
            )
        ][
            [
                "stress_scenario",
                "candidate_model",
                "reference_wape_pct",
                "candidate_wape_pct",
                "improvement_pp"
            ]
        ].to_string(index=False)
    )

    print(
        "\n--- MODERATE ECONOMIC SCENARIOS ---"
    )

    moderate = scenarios[
        scenarios["economic_scenario"]
        == "moderate"
    ]

    print(
        moderate[
            [
                "context",
                "stress_scenario",
                "reference_model",
                "candidate_model",
                "improvement_pp",
                "annualized_adjusted_benefit_inr"
            ]
        ].round(4).to_string(index=False)
    )

    print(
        "\n--- BREAK-EVEN ACCURACY ---"
    )

    print(
        break_even[
            (
                break_even[
                    "hypothetical_monthly_energy_kwh"
                ] == MONTHLY_ENERGY_KWH
            )
            & (
                break_even["exposure_fraction"]
                == 1.0
            )
        ][
            [
                "economic_scenario",
                "required_improvement_pp",
                "illustrative_B8_break_even_wape_pct"
            ]
        ].round(4).to_string(index=False)
    )

    print(
        "\n--- PROVIDER FINANCIAL SUMMARY ---"
    )

    print(
        provider_summary.round(4).to_string(
            index=False
        )
    )

    print(
        f"\nForecast comparisons: "
        f"{len(comparisons)}"
    )

    print(
        f"Economic scenarios: "
        f"{len(scenarios)}"
    )

    print(
        f"Financial projections: "
        f"{len(projection)}"
    )

    print(
        f"Sensitivity scenarios: "
        f"{len(sensitivity)}"
    )

    print(
        f"Validation checks: "
        f"{len(validation)}"
    )

    print("\nOctober remains UNSCORED.")

    print(
        "All economic results remain illustrative."
    )

    print("Economic impact validation: PASS")

    print(
        "\n--- ECONOMIC IMPACT EXPERIMENT COMPLETE ---"
    )


if __name__ == "__main__":
    main()