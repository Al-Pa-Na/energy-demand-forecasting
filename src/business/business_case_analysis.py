from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


# ============================================================
# CONFIGURATION
# ============================================================

STATS_DIR = Path("outputs/operational_analysis/statistics")
FIGURES_DIR = Path("outputs/operational_analysis/figures")
BUSINESS_DIR = Path("outputs/operational_analysis/business")

for directory in [
    STATS_DIR,
    FIGURES_DIR,
    BUSINESS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

PROJECT_YEARS = 5
DISCOUNT_RATE = 0.10

ADOPTION_FACTORS = {
    1: 0.60,
    2: 0.85,
    3: 1.00,
    4: 1.00,
    5: 1.00,
}

# Hypothetical solution-provider expenditure

DEVELOPMENT_COSTS = {
    "data_engineering_and_model": 400_000,
    "dashboard_development": 250_000,
    "testing_and_validation": 150_000,
    "deployment_and_integration": 200_000,
}

ANNUAL_OPERATING_COSTS = {
    "cloud_infrastructure": 180_000,
    "maintenance_and_retraining": 240_000,
    "technical_support": 120_000,
}

# Hypothetical commercial pricing

IMPLEMENTATION_FEE = 500_000
ANNUAL_SUBSCRIPTION = 800_000

# DISCOM internal expenditure

CUSTOMER_ONBOARDING_COST = 200_000
CUSTOMER_ANNUAL_INTERNAL_COST = 100_000

TOTAL_DEVELOPMENT_COST = sum(
    DEVELOPMENT_COSTS.values()
)

TOTAL_ANNUAL_OPERATING_COST = sum(
    ANNUAL_OPERATING_COSTS.values()
)

CUSTOMER_INITIAL_COST = (
    IMPLEMENTATION_FEE
    + CUSTOMER_ONBOARDING_COST
)

CUSTOMER_ANNUAL_COST = (
    ANNUAL_SUBSCRIPTION
    + CUSTOMER_ANNUAL_INTERNAL_COST
)


print("\n--- CONFIGURATION ---")

print(f"Financial projection: {PROJECT_YEARS} years")

print(f"Discount rate: {DISCOUNT_RATE * 100}%")

print(
    f"Provider development cost: "
    f"INR {TOTAL_DEVELOPMENT_COST:,}"
)

print(
    f"Provider annual operating cost: "
    f"INR {TOTAL_ANNUAL_OPERATING_COST:,}"
)

print(
    f"Implementation fee: "
    f"INR {IMPLEMENTATION_FEE:,}"
)

print(
    f"Annual subscription: "
    f"INR {ANNUAL_SUBSCRIPTION:,}"
)

print("Number of paying customers assumed: 1")

print("All financial inputs are hypothetical.")


# ============================================================
# LOAD ECONOMIC IMPACT SCENARIOS
# ============================================================

print("\n--- LOADING ECONOMIC IMPACT SCENARIOS ---")

scenario_path = (
    STATS_DIR / "economic_impact_scenarios.csv"
)

if not scenario_path.exists():
    raise FileNotFoundError(
        "Run economic_impact_analysis.py first."
    )

economic_df = pd.read_csv(scenario_path)

required_columns = {
    "scenario",
    "baseline_wape",
    "model_wape",
    "annualized_adjusted_benefit_inr",
    "result_type",
}

missing_columns = (
    required_columns - set(economic_df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing economic columns: {missing_columns}"
    )

if economic_df["scenario"].duplicated().any():
    raise ValueError("Duplicate economic scenarios.")

if not economic_df["result_type"].eq(
    "illustrative_scenario"
).all():
    raise ValueError(
        "Unexpected economic scenario result type."
    )

expected_scenarios = {
    "downside",
    "conservative",
    "moderate",
    "optimistic",
}

if set(economic_df["scenario"]) != expected_scenarios:
    raise ValueError("Unexpected economic scenarios.")

if not np.isfinite(
    economic_df["annualized_adjusted_benefit_inr"]
).all():
    raise ValueError("Invalid benefit assumptions.")

print(
    economic_df[
        [
            "scenario",
            "baseline_wape",
            "model_wape",
            "annualized_adjusted_benefit_inr",
        ]
    ].to_string(index=False)
)


# ============================================================
# FINANCIAL UTILITY FUNCTIONS
# ============================================================

def calculate_npv(cashflows, discount_rate):

    cashflows = np.asarray(
        cashflows,
        dtype=float,
    )

    years = np.arange(len(cashflows))

    return float(
        np.sum(
            cashflows
            / (1 + discount_rate) ** years
        )
    )


def calculate_irr(cashflows):

    cashflows = np.asarray(
        cashflows,
        dtype=float,
    )

    # Accept conventional cash flows with
    # one sign change only.

    nonzero_signs = np.sign(
        cashflows[cashflows != 0]
    )

    sign_changes = np.sum(
        nonzero_signs[1:] != nonzero_signs[:-1]
    )

    if (
        cashflows[0] >= 0
        or sign_changes != 1
        or not np.any(cashflows > 0)
    ):
        return np.nan

    lower = -0.999
    upper = 1.0

    while (
        calculate_npv(cashflows, upper) > 0
        and upper < 1_000_000
    ):
        upper *= 2

    if (
        calculate_npv(cashflows, lower)
        * calculate_npv(cashflows, upper)
        > 0
    ):
        return np.nan

    # Bisection root-finding

    for _ in range(200):

        middle = (lower + upper) / 2

        value = calculate_npv(
            cashflows,
            middle,
        )

        if abs(value) < 1e-5:
            return middle

        if value > 0:
            lower = middle
        else:
            upper = middle

    return (lower + upper) / 2


def calculate_payback(cashflows):

    cashflows = np.asarray(
        cashflows,
        dtype=float,
    )

    cumulative = np.cumsum(cashflows)

    if cumulative[0] >= 0:
        return 0.0

    for year in range(1, len(cumulative)):

        if cumulative[year] >= 0:

            previous_shortfall = abs(
                cumulative[year - 1]
            )

            if cashflows[year] <= 0:
                return np.nan

            fraction = (
                previous_shortfall
                / cashflows[year]
            )

            return year - 1 + fraction

    return np.nan


def financial_summary(
    cashflows,
    total_inflows,
    total_costs,
):

    net_cashflow = float(
        np.sum(cashflows)
    )

    roi = (
        net_cashflow / total_costs * 100
        if total_costs > 0
        else np.nan
    )

    npv = calculate_npv(
        cashflows,
        DISCOUNT_RATE,
    )

    irr = calculate_irr(cashflows)

    payback = calculate_payback(cashflows)

    return {
        "total_inflows_inr": total_inflows,
        "total_costs_inr": total_costs,
        "net_benefit_inr": net_cashflow,
        "roi_percentage": roi,
        "npv_inr": npv,
        "irr_percentage": (
            irr * 100
            if pd.notna(irr)
            else np.nan
        ),
        "payback_years": payback,
        "payback_months": (
            payback * 12
            if pd.notna(payback)
            else np.nan
        ),
        "payback_within_projection": (
            pd.notna(payback)
        ),
        "result_type": "illustrative_scenario",
    }


# ============================================================
# CUSTOMER FINANCIAL ANALYSIS
# ============================================================

print("\n--- DISCOM FINANCIAL PROJECTION ---")

customer_records = []
customer_summary_records = []

for scenario in economic_df.to_dict("records"):

    scenario_name = scenario["scenario"]

    annual_benefit = float(
        scenario[
            "annualized_adjusted_benefit_inr"
        ]
    )

    records = [
        {
            "scenario": scenario_name,
            "year": 0,
            "adoption_factor": 0.0,
            "economic_benefit_inr": 0.0,
            "implementation_fee_inr": (
                IMPLEMENTATION_FEE
            ),
            "internal_onboarding_cost_inr": (
                CUSTOMER_ONBOARDING_COST
            ),
            "subscription_cost_inr": 0.0,
            "internal_annual_cost_inr": 0.0,
            "total_cost_inr": CUSTOMER_INITIAL_COST,
            "net_cashflow_inr": -CUSTOMER_INITIAL_COST,
        }
    ]

    for year in range(1, PROJECT_YEARS + 1):

        adoption = ADOPTION_FACTORS[year]

        # Reduce positive benefit during
        # deployment ramp-up.
        # Do not reduce negative outcomes.

        realized_benefit = (
            annual_benefit * adoption
            if annual_benefit >= 0
            else annual_benefit
        )

        net_cashflow = (
            realized_benefit
            - CUSTOMER_ANNUAL_COST
        )

        records.append(
            {
                "scenario": scenario_name,
                "year": year,
                "adoption_factor": adoption,
                "economic_benefit_inr": (
                    realized_benefit
                ),
                "implementation_fee_inr": 0.0,
                "internal_onboarding_cost_inr": 0.0,
                "subscription_cost_inr": (
                    ANNUAL_SUBSCRIPTION
                ),
                "internal_annual_cost_inr": (
                    CUSTOMER_ANNUAL_INTERNAL_COST
                ),
                "total_cost_inr": (
                    CUSTOMER_ANNUAL_COST
                ),
                "net_cashflow_inr": net_cashflow,
            }
        )

    scenario_df = pd.DataFrame(records)

    scenario_df["cumulative_cashflow_inr"] = (
        scenario_df["net_cashflow_inr"].cumsum()
    )

    scenario_df["discounted_cashflow_inr"] = (
        scenario_df["net_cashflow_inr"]
        / (
            (1 + DISCOUNT_RATE)
            ** scenario_df["year"]
        )
    )

    result = financial_summary(
        cashflows=(
            scenario_df["net_cashflow_inr"].values
        ),
        total_inflows=(
            scenario_df["economic_benefit_inr"].sum()
        ),
        total_costs=(
            scenario_df["total_cost_inr"].sum()
        ),
    )

    result["scenario"] = scenario_name

    result["baseline_wape"] = (
        scenario["baseline_wape"]
    )

    result["model_wape"] = (
        scenario["model_wape"]
    )

    customer_summary_records.append(result)

    customer_records.extend(
        scenario_df.to_dict("records")
    )

customer_df = pd.DataFrame(customer_records)

customer_summary_df = pd.DataFrame(
    customer_summary_records
)

customer_df.to_csv(
    STATS_DIR / "discom_financial_projection.csv",
    index=False,
)

customer_summary_df.to_csv(
    STATS_DIR / "discom_financial_summary.csv",
    index=False,
)

print(
    customer_summary_df[
        [
            "scenario",
            "total_inflows_inr",
            "total_costs_inr",
            "net_benefit_inr",
            "roi_percentage",
            "npv_inr",
            "irr_percentage",
            "payback_years",
        ]
    ].round(2).to_string(index=False)
)


# ============================================================
# SOLUTION PROVIDER FINANCIAL ANALYSIS
# ============================================================

print("\n--- SOLUTION PROVIDER FINANCIAL PROJECTION ---")

provider_records = [
    {
        "year": 0,
        "implementation_revenue_inr": (
            IMPLEMENTATION_FEE
        ),
        "subscription_revenue_inr": 0.0,
        "total_revenue_inr": IMPLEMENTATION_FEE,
        "development_cost_inr": (
            TOTAL_DEVELOPMENT_COST
        ),
        "operating_cost_inr": 0.0,
        "total_cost_inr": (
            TOTAL_DEVELOPMENT_COST
        ),
        "net_cashflow_inr": (
            IMPLEMENTATION_FEE
            - TOTAL_DEVELOPMENT_COST
        ),
    }
]

for year in range(1, PROJECT_YEARS + 1):

    net_cashflow = (
        ANNUAL_SUBSCRIPTION
        - TOTAL_ANNUAL_OPERATING_COST
    )

    provider_records.append(
        {
            "year": year,
            "implementation_revenue_inr": 0.0,
            "subscription_revenue_inr": (
                ANNUAL_SUBSCRIPTION
            ),
            "total_revenue_inr": (
                ANNUAL_SUBSCRIPTION
            ),
            "development_cost_inr": 0.0,
            "operating_cost_inr": (
                TOTAL_ANNUAL_OPERATING_COST
            ),
            "total_cost_inr": (
                TOTAL_ANNUAL_OPERATING_COST
            ),
            "net_cashflow_inr": net_cashflow,
        }
    )

provider_df = pd.DataFrame(provider_records)

provider_df["cumulative_cashflow_inr"] = (
    provider_df["net_cashflow_inr"].cumsum()
)

provider_df["discounted_cashflow_inr"] = (
    provider_df["net_cashflow_inr"]
    / (
        (1 + DISCOUNT_RATE)
        ** provider_df["year"]
    )
)

provider_summary = financial_summary(
    cashflows=provider_df["net_cashflow_inr"].values,
    total_inflows=provider_df["total_revenue_inr"].sum(),
    total_costs=provider_df["total_cost_inr"].sum(),
)

provider_summary_df = pd.DataFrame(
    [provider_summary]
)

provider_df.to_csv(
    STATS_DIR / "provider_financial_projection.csv",
    index=False,
)

provider_summary_df.to_csv(
    STATS_DIR / "provider_financial_summary.csv",
    index=False,
)

print(provider_df.round(2).to_string(index=False))

print("\nProvider financial summary:")

for key, value in provider_summary.items():

    if isinstance(value, (int, float, np.number)):
        print(f"{key}: {value:,.2f}")
    else:
        print(f"{key}: {value}")


# ============================================================
# PRICING SENSITIVITY
# ============================================================

print("\n--- PRICING SENSITIVITY ---")

pricing_records = []

moderate_annual_benefit = float(
    economic_df.loc[
        economic_df["scenario"] == "moderate",
        "annualized_adjusted_benefit_inr",
    ].iloc[0]
)

for subscription in np.arange(
    400_000,
    1_600_001,
    200_000,
):

    provider_cashflows = [
        IMPLEMENTATION_FEE
        - TOTAL_DEVELOPMENT_COST
    ] + [
        subscription
        - TOTAL_ANNUAL_OPERATING_COST
    ] * PROJECT_YEARS

    customer_cashflows = [
        -CUSTOMER_INITIAL_COST
    ]

    for year in range(1, PROJECT_YEARS + 1):

        benefit = (
            moderate_annual_benefit
            * ADOPTION_FACTORS[year]
            if moderate_annual_benefit >= 0
            else moderate_annual_benefit
        )

        customer_cashflows.append(
            benefit
            - subscription
            - CUSTOMER_ANNUAL_INTERNAL_COST
        )

    provider_npv = calculate_npv(
        provider_cashflows,
        DISCOUNT_RATE,
    )

    customer_npv = calculate_npv(
        customer_cashflows,
        DISCOUNT_RATE,
    )

    pricing_records.append(
        {
            "annual_subscription_inr": subscription,
            "provider_npv_inr": provider_npv,
            "customer_moderate_npv_inr": customer_npv,
            "provider_payback_years": (
                calculate_payback(provider_cashflows)
            ),
            "customer_payback_years": (
                calculate_payback(customer_cashflows)
            ),
            "both_npv_positive": (
                provider_npv > 0
                and customer_npv > 0
            ),
        }
    )

pricing_df = pd.DataFrame(pricing_records)

pricing_df.to_csv(
    STATS_DIR / "business_pricing_sensitivity.csv",
    index=False,
)

print(pricing_df.round(2).to_string(index=False))


# ============================================================
# BREAK-EVEN SUBSCRIPTION
# ============================================================

print("\n--- PROVIDER BREAK-EVEN ANALYSIS ---")

undiscounted_break_even_subscription = (
    TOTAL_ANNUAL_OPERATING_COST
    + (
        TOTAL_DEVELOPMENT_COST
        - IMPLEMENTATION_FEE
    ) / PROJECT_YEARS
)

discount_factor = sum(
    1 / (1 + DISCOUNT_RATE) ** year
    for year in range(1, PROJECT_YEARS + 1)
)

discounted_break_even_subscription = (
    TOTAL_ANNUAL_OPERATING_COST
    + (
        TOTAL_DEVELOPMENT_COST
        - IMPLEMENTATION_FEE
    ) / discount_factor
)

break_even_df = pd.DataFrame(
    [
        {
            "annual_operating_break_even_inr": (
                TOTAL_ANNUAL_OPERATING_COST
            ),
            "five_year_undiscounted_break_even_inr": (
                undiscounted_break_even_subscription
            ),
            "five_year_discounted_break_even_inr": (
                discounted_break_even_subscription
            ),
            "assumed_annual_subscription_inr": (
                ANNUAL_SUBSCRIPTION
            ),
        }
    ]
)

break_even_df.to_csv(
    STATS_DIR / "provider_break_even_analysis.csv",
    index=False,
)

print(break_even_df.round(2).to_string(index=False))


# ============================================================
# BUSINESS ASSUMPTIONS REGISTER
# ============================================================

assumption_records = []

for component, value in DEVELOPMENT_COSTS.items():

    assumption_records.append(
        {
            "category": "provider_capex",
            "component": component,
            "value": value,
            "unit": "INR",
            "frequency": "one_time",
            "source": "hypothetical",
        }
    )

for component, value in ANNUAL_OPERATING_COSTS.items():

    assumption_records.append(
        {
            "category": "provider_opex",
            "component": component,
            "value": value,
            "unit": "INR",
            "frequency": "annual",
            "source": "hypothetical",
        }
    )

additional_assumptions = [
    (
        "pricing",
        "implementation_fee",
        IMPLEMENTATION_FEE,
        "INR",
        "one_time",
    ),
    (
        "pricing",
        "annual_subscription",
        ANNUAL_SUBSCRIPTION,
        "INR",
        "annual",
    ),
    (
        "customer_cost",
        "internal_onboarding",
        CUSTOMER_ONBOARDING_COST,
        "INR",
        "one_time",
    ),
    (
        "customer_cost",
        "annual_internal_operations",
        CUSTOMER_ANNUAL_INTERNAL_COST,
        "INR",
        "annual",
    ),
    (
        "financial",
        "discount_rate",
        DISCOUNT_RATE * 100,
        "%",
        "annual",
    ),
    (
        "financial",
        "projection_horizon",
        PROJECT_YEARS,
        "years",
        "one_time",
    ),
    (
        "commercial",
        "paying_customers",
        1,
        "customers",
        "constant",
    ),
]

for category, component, value, unit, frequency in (
    additional_assumptions
):

    assumption_records.append(
        {
            "category": category,
            "component": component,
            "value": value,
            "unit": unit,
            "frequency": frequency,
            "source": "hypothetical",
        }
    )

for year, factor in ADOPTION_FACTORS.items():

    assumption_records.append(
        {
            "category": "adoption",
            "component": f"year_{year}_adoption",
            "value": factor * 100,
            "unit": "%",
            "frequency": f"year_{year}",
            "source": "hypothetical",
        }
    )

assumptions_df = pd.DataFrame(
    assumption_records
)

assumptions_df.to_csv(
    STATS_DIR / "business_assumptions_register.csv",
    index=False,
)


# ============================================================
# VISUALIZATIONS
# ============================================================

print("\nGenerating visualizations...")


# 45. DISCOM cumulative cashflow

fig, ax = plt.subplots(figsize=(11, 6))

for scenario, group in customer_df.groupby(
    "scenario",
    sort=False,
):

    ax.plot(
        group["year"],
        group["cumulative_cashflow_inr"] / 100_000,
        marker="o",
        linewidth=2,
        label=scenario.title(),
    )

ax.axhline(0, color="black", linewidth=1)

ax.set_xlabel("Year")

ax.set_ylabel(
    "Cumulative cash flow (INR lakh)"
)

ax.set_title(
    "Illustrative DISCOM Five-Year Cash Flow"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "45_discom_cumulative_cashflow.png",
    dpi=200,
)

plt.close(fig)


# 46. Provider cumulative cashflow

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    provider_df["year"],
    provider_df["cumulative_cashflow_inr"] / 100_000,
    marker="o",
    color="#2563eb",
    linewidth=2.5,
)

ax.axhline(
    0,
    color="black",
    linestyle="--",
)

ax.set_xlabel("Year")

ax.set_ylabel(
    "Cumulative cash flow (INR lakh)"
)

ax.set_title(
    "Illustrative Solution Provider Cash Flow"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "46_provider_cumulative_cashflow.png",
    dpi=200,
)

plt.close(fig)


# 47. Development cost breakdown

fig, ax = plt.subplots(figsize=(10, 6))

labels = [
    name.replace("_", " ").title()
    for name in DEVELOPMENT_COSTS
]

costs = [
    value / 100_000
    for value in DEVELOPMENT_COSTS.values()
]

ax.barh(
    labels,
    costs,
    color="#2563eb",
)

ax.set_xlabel("Cost (INR lakh)")

ax.set_title(
    "Assumed Solution Development Cost"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "47_development_cost_breakdown.png",
    dpi=200,
)

plt.close(fig)


# 48. Customer return on investment

fig, ax = plt.subplots(figsize=(10, 6))

colors = [
    "#16a34a" if value >= 0 else "#dc2626"
    for value in customer_summary_df["roi_percentage"]
]

ax.bar(
    customer_summary_df["scenario"].str.title(),
    customer_summary_df["roi_percentage"],
    color=colors,
)

ax.axhline(0, color="black", linewidth=1)

ax.set_ylabel("Five-year ROI (%)")

ax.set_title(
    "Illustrative DISCOM Return on Investment"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "48_discom_roi_scenarios.png",
    dpi=200,
)

plt.close(fig)


# 49. Pricing sensitivity

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    pricing_df["annual_subscription_inr"] / 100_000,
    pricing_df["provider_npv_inr"] / 100_000,
    marker="o",
    color="#2563eb",
)

ax.axhline(0, color="black", linestyle="--")

ax.axvline(
    discounted_break_even_subscription / 100_000,
    color="#dc2626",
    linestyle="--",
    label="Discounted break-even",
)

ax.set_xlabel(
    "Annual subscription (INR lakh)"
)

ax.set_ylabel(
    "Provider five-year NPV (INR lakh)"
)

ax.set_title("Illustrative Pricing Sensitivity")

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "49_provider_pricing_sensitivity.png",
    dpi=200,
)

plt.close(fig)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n--- FINANCIAL MODEL VALIDATION ---")

expected_customer_rows = (
    len(economic_df) * (PROJECT_YEARS + 1)
)

provider_revenue_reconciliation = []

for scenario, group in customer_df.groupby("scenario"):

    customer_payment = (
        group["implementation_fee_inr"].sum()
        + group["subscription_cost_inr"].sum()
    )

    provider_revenue_reconciliation.append(
        np.isclose(
            customer_payment,
            provider_df["total_revenue_inr"].sum(),
        )
    )

customer_npv_checks = []

for scenario, group in customer_df.groupby("scenario"):

    reported_npv = customer_summary_df.loc[
        customer_summary_df["scenario"] == scenario,
        "npv_inr",
    ].iloc[0]

    customer_npv_checks.append(
        np.isclose(
            group["discounted_cashflow_inr"].sum(),
            reported_npv,
        )
    )

checks = {
    "Complete customer financial projection": (
        len(customer_df) == expected_customer_rows
    ),
    "Complete provider financial projection": (
        len(provider_df) == PROJECT_YEARS + 1
    ),
    "Customer cashflow reconciliation": (
        np.allclose(
            customer_df["net_cashflow_inr"],
            customer_df["economic_benefit_inr"]
            - customer_df["total_cost_inr"],
        )
    ),
    "Provider cashflow reconciliation": (
        np.allclose(
            provider_df["net_cashflow_inr"],
            provider_df["total_revenue_inr"]
            - provider_df["total_cost_inr"],
        )
    ),
    "Customer payments reconcile to provider revenue": (
        all(provider_revenue_reconciliation)
    ),
    "Valid adoption factors": (
        all(
            0 <= factor <= 1
            for factor in ADOPTION_FACTORS.values()
        )
    ),
    "Customer NPV reconciliation": (
        all(customer_npv_checks)
    ),
    "Provider NPV reconciliation": (
        np.isclose(
            provider_df["discounted_cashflow_inr"].sum(),
            provider_summary["npv_inr"],
        )
    ),
    "Provider IRR validation": (
        np.isfinite(provider_summary["irr_percentage"])
        and abs(
            calculate_npv(
                provider_df["net_cashflow_inr"].values,
                provider_summary["irr_percentage"] / 100,
            )
        ) < 0.01
    ),
    "Provider break-even NPV validation": (
        abs(
            calculate_npv(
                [
                    IMPLEMENTATION_FEE
                    - TOTAL_DEVELOPMENT_COST
                ]
                + [
                    discounted_break_even_subscription
                    - TOTAL_ANNUAL_OPERATING_COST
                ] * PROJECT_YEARS,
                DISCOUNT_RATE,
            )
        ) < 0.01
    ),
    "All assumptions explicitly hypothetical": (
        assumptions_df["source"]
        .eq("hypothetical")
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
    STATS_DIR / "business_case_validation.csv",
    index=False,
)

print(validation_df.to_string(index=False))

if not all(checks.values()):

    raise RuntimeError(
        "Business case validation failed."
    )


# ============================================================
# CONSOLIDATED EXCEL FINANCIAL MODEL
# ============================================================

print("\n--- GENERATING EXCEL FINANCIAL MODEL ---")

readme_df = pd.DataFrame(
    {
        "topic": [
            "Purpose",
            "Scenario status",
            "Economic benefit",
            "Customer retention",
            "ROI definition",
            "NPV convention",
            "Payback convention",
            "IRR",
            "Missing IRR or payback",
            "Excluded expenses",
            "Workbook type",
            "Actual financial savings",
        ],
        "description": [
            "Illustrative five-year business case",
            "All input assumptions are hypothetical",
            "Imported from Task 4.6 scenarios",
            "One customer retained for five years",
            "Net cash flow divided by total expenditure",
            "Year 0 undiscounted; subsequent year-end flows discounted",
            "Linear interpolation within recovery year",
            "Calculated for conventional cash flows",
            "Not established within the applicable method or horizon",
            "Taxes, financing, inflation and contingency",
            "Calculated output; edit Python assumptions and rerun",
            "Not established",
        ],
    }
)

workbook_path = (
    BUSINESS_DIR / "economic_impact_model.xlsx"
)

sheets = {
    "Read Me": readme_df,
    "Economic Scenarios": economic_df,
    "Assumptions": assumptions_df,
    "DISCOM Cashflow": customer_df,
    "DISCOM Summary": customer_summary_df,
    "Provider Cashflow": provider_df,
    "Provider Summary": provider_summary_df,
    "Cost Sensitivity": pd.read_csv(
        STATS_DIR / "economic_cost_sensitivity.csv"
    ),
    "Pricing Sensitivity": pricing_df,
    "Break Even": break_even_df,
    "Validation": validation_df,
}

with pd.ExcelWriter(
    workbook_path,
    engine="openpyxl",
) as writer:

    for sheet_name, dataframe in sheets.items():

        dataframe.to_excel(
            writer,
            sheet_name=sheet_name,
            index=False,
        )

        worksheet = writer.sheets[sheet_name]

        worksheet.freeze_panes = "A2"

        worksheet.auto_filter.ref = (
            worksheet.dimensions
        )

        for cell in worksheet[1]:

            cell.font = Font(
                bold=True,
                color="FFFFFF",
            )

            cell.fill = PatternFill(
                fill_type="solid",
                fgColor="1F4E78",
            )

        for col_index, column in enumerate(
            dataframe.columns,
            start=1,
        ):

            max_length = max(
                len(str(column)),
                dataframe[column]
                .astype(str)
                .map(lambda x: len(str(x)) if pd.notna(x) else 0)
                .max()
                if len(dataframe)
                else 0,
            )

            worksheet.column_dimensions[
                get_column_letter(col_index)
            ].width = min(max_length + 3, 65)

            if column.endswith("_inr"):

                for row_index in range(
                    2,
                    len(dataframe) + 2,
                ):

                    worksheet.cell(
                        row=row_index,
                        column=col_index,
                    ).number_format = "#,##0.00"

print(f"Excel workbook saved: {workbook_path}")


# ============================================================
# BUSINESS CASE DOCUMENTATION
# ============================================================

report = """
# Energy Demand Forecasting - Business Case

## Target customers

Electricity distribution companies, power procurement
teams, control-room operators and network planners.

## Proposed solution

A hierarchical forecasting platform providing
feeder-level demand predictions, aggregated forecasts,
peak-demand analytics, calendar and weather features,
and operator decision support.

## Proposed commercial model

One-time implementation fee plus annual subscription.

## Economic evaluation

The financial model compares the DISCOM's potential
economic benefit and expenditure with the solution
provider's revenue and development expenditure.

## Financial metrics

- Five-year cash flow
- Cumulative cash flow
- ROI
- NPV
- IRR
- Payback period
- Subscription pricing sensitivity
- Provider break-even subscription

## Assumptions and limitations

- All pricing and expenditure values are hypothetical.
- Economic benefits are illustrative, not realized savings.
- Actual regulatory settlement charges are not calculated.
- One paying customer is assumed to remain for five years.
- Annual subscription and operating costs remain constant.
- No additional sales or customer acquisition costs.
- No taxation, financing, inflation or contingency costs.
- No residual asset value.
- Cash flows are evaluated at year-end for NPV.
- Fractional payback assumes uniform within-year cash flow.
- Adoption factors represent additional deployment maturity.
- Feeder-level benefits must not be treated as actual
  utility-level settlement savings.

## Stage 2 integration

Replace assumed forecasting improvements with validated
baseline and proposed-model backtest results.

Obtain confirmed physical energy scaling, applicable
utility procurement and settlement costs, operational
requirements, and deployment quotations.

Recalculate the financial model using verified inputs
before presenting any commercial investment case.
"""

(
    BUSINESS_DIR / "business_case_report.md"
).write_text(
    report.strip(),
    encoding="utf-8",
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n--- BUSINESS CASE SUMMARY ---")

print(f"Financial horizon: {PROJECT_YEARS} years")

print(
    f"Customer scenarios: "
    f"{len(customer_summary_df)}"
)

print(
    f"Customer projection records: "
    f"{len(customer_df)}"
)

print(
    f"Provider projection records: "
    f"{len(provider_df)}"
)

print(
    f"Pricing sensitivity combinations: "
    f"{len(pricing_df)}"
)

print(
    f"Provider ROI: "
    f"{provider_summary['roi_percentage']:.2f}%"
)

print(
    f"Provider NPV: INR "
    f"{provider_summary['npv_inr']:,.2f}"
)

print(
    f"Provider payback: "
    f"{provider_summary['payback_months']:.2f} months"
)

print(
    f"Validation checks passed: "
    f"{sum(checks.values())}/{len(checks)}"
)

print(f"Statistics: {STATS_DIR}")

print(f"Figures: {FIGURES_DIR}")

print(f"Business deliverables: {BUSINESS_DIR}")

print("\nBUSINESS CASE ANALYSIS COMPLETED.")