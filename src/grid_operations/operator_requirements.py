from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

STATS_DIR = Path("outputs/operational_analysis/statistics")
OPERATIONS_DIR = Path("outputs/operational_analysis/operations")

STATS_DIR.mkdir(parents=True, exist_ok=True)
OPERATIONS_DIR.mkdir(parents=True, exist_ok=True)

TEST_PATH = (
    "data/processed/load_survey/test/"
    "feeder_load_survey/*.parquet"
)

TARGET = "Int-kWh-I"

EXPECTED_TEST_RECORDS = 3_771_493
EXPECTED_TEST_FEEDERS = 1387

INTERVAL_MINUTES = 15
INTERVALS_PER_DAY = 96

MEMORY_LIMIT = "2GB"
THREADS = 1

FORECAST_START = "2026-10-01 00:00:00"
FORECAST_END = "2026-11-01 00:00:00"

# Illustrative prototype alert thresholds.
# NOT verified operational or equipment safety limits.

MINIMUM_DATA_COVERAGE = 90.0
HIGH_DEMAND_PERCENTAGE = 110.0
RAMP_WARNING_PERCENTAGE = 25.0


print("\n--- CONFIGURATION ---")

print(f"Forecast target: {TARGET}")

print(f"Forecast resolution: {INTERVAL_MINUTES} minutes")

print(f"Intervals per day: {INTERVALS_PER_DAY}")

print(f"Memory limit: {MEMORY_LIMIT}")

print(f"Threads: {THREADS}")

print("System type: decision support")

print("Automatic grid control: DISABLED")

print("Alert thresholds: illustrative")


# ============================================================
# FUNCTIONAL REQUIREMENTS
# ============================================================

print("\n--- FUNCTIONAL REQUIREMENTS ---")

functional_requirements = [
    (
        "FR01",
        "Generate 15-minute feeder-level forecasts",
        "Must",
        "Forecasting model",
        "Exactly one prediction per supplied test key",
        "PENDING_STAGE_2",
    ),
    (
        "FR02",
        "Forecast entire hidden October horizon",
        "Must",
        "Forecast generation",
        "No October actual demand available to model",
        "PENDING_STAGE_2",
    ),
    (
        "FR03",
        "Aggregate forecasts by hierarchy",
        "Must",
        "Hierarchical aggregation",
        "Feeder sums reconcile with higher levels",
        "DESIGNED",
    ),
    (
        "FR04",
        "Identify daily feeder peak and peak time",
        "High",
        "Peak analysis",
        "Report predicted peak magnitude and timestamp",
        "DESIGNED",
    ),
    (
        "FR05",
        "Identify unusual demand patterns",
        "High",
        "Alert engine",
        "Prototype alert logic passes synthetic tests",
        "PROTOTYPE_TEST",
    ),
    (
        "FR06",
        "Display forecast uncertainty",
        "High",
        "Prediction intervals",
        "Validate empirical coverage and interval width",
        "PENDING_STAGE_2",
    ),
    (
        "FR07",
        "Provide forecast explanations",
        "High",
        "Explainability",
        "Show relevant model features and reason codes",
        "PENDING_STAGE_2",
    ),
    (
        "FR08",
        "Support fallback forecasting",
        "Must",
        "Reliability",
        "Validated fallback or explicit unavailable status",
        "PROTOTYPE_TEST",
    ),
    (
        "FR09",
        "Identify missing or unreliable input data",
        "Must",
        "Data quality",
        "Flag unreliable input without silently using zero",
        "PROTOTYPE_TEST",
    ),
    (
        "FR10",
        "Support forecast review by operators",
        "High",
        "Dashboard",
        "Display forecast version and review status",
        "DESIGNED",
    ),
    (
        "FR11",
        "Calculate model performance metrics",
        "Must",
        "Model evaluation",
        "Compare WAPE and MAE against baseline",
        "PENDING_STAGE_2",
    ),
    (
        "FR12",
        "Export forecast results",
        "Must",
        "Integration",
        "Preserve required submission keys and target",
        "DESIGNED",
    ),
    (
        "FR13",
        "Show economic impact scenarios",
        "High",
        "Business analytics",
        "Keep assumed and measured results separate",
        "FRAMEWORK_COMPLETED",
    ),
    (
        "FR14",
        "Support audited human review",
        "Must",
        "Operational governance",
        "No forecast automatically executes grid control",
        "DESIGNED",
    ),
]

requirement_columns = [
    "requirement_id",
    "requirement",
    "priority",
    "component",
    "acceptance_criteria",
    "implementation_status",
]

functional_df = pd.DataFrame(
    functional_requirements,
    columns=requirement_columns,
)

functional_df.to_csv(
    OPERATIONS_DIR / "functional_requirements.csv",
    index=False,
)

print(
    functional_df[
        [
            "requirement_id",
            "requirement",
            "priority",
            "implementation_status",
        ]
    ].to_string(index=False)
)


# ============================================================
# NON-FUNCTIONAL REQUIREMENTS
# ============================================================

print("\n--- NON-FUNCTIONAL REQUIREMENTS ---")

nonfunctional_requirements = [
    (
        "NFR01",
        "Scalability",
        "Support full supplied October workload",
        "3,771,493 supplied prediction keys",
    ),
    (
        "NFR02",
        "Memory efficiency",
        "Out-of-core processing where possible",
        "Proposed 2GB DuckDB working-memory setting",
    ),
    (
        "NFR03",
        "Performance",
        "Record end-to-end inference runtime",
        "Proposed batch target: 60 minutes",
    ),
    (
        "NFR04",
        "Reproducibility",
        "Version code, model and configuration",
        "Repeatable documented execution",
    ),
    (
        "NFR05",
        "Reliability",
        "Support missing data and fallback methods",
        "No silent substitution of missing forecasts",
    ),
    (
        "NFR06",
        "Security",
        "Restrict sensitive data access",
        "Role-based access and protected storage",
    ),
    (
        "NFR07",
        "Explainability",
        "Expose feature contributions and limitations",
        "Operator-readable explanations",
    ),
    (
        "NFR08",
        "Maintainability",
        "Separate data, model and application modules",
        "Independent testing and model updates",
    ),
    (
        "NFR09",
        "Auditability",
        "Record model version and forecast issue time",
        "Traceable prediction provenance",
    ),
    (
        "NFR10",
        "Human oversight",
        "Prevent autonomous operational decisions",
        "Human approval before operational use",
    ),
]

nonfunctional_df = pd.DataFrame(
    nonfunctional_requirements,
    columns=[
        "requirement_id",
        "category",
        "description",
        "acceptance_criteria",
    ],
)

nonfunctional_df["status"] = "PROPOSED_REQUIREMENT"

nonfunctional_df.to_csv(
    OPERATIONS_DIR / "nonfunctional_requirements.csv",
    index=False,
)

print(nonfunctional_df.to_string(index=False))


# ============================================================
# TEST WORKLOAD FEASIBILITY
# ============================================================

print("\n--- OCTOBER FORECAST WORKLOAD AUDIT ---")

con = duckdb.connect()

con.execute(
    f"SET memory_limit = '{MEMORY_LIMIT}'"
)

con.execute(
    f"SET threads = {THREADS}"
)

start_time = perf_counter()

# Derive month membership from interval start.
# The official submission key uses interval end.

workload_query = f"""
SELECT
    COUNT(*) AS total_records,

    COUNT(DISTINCT METER_CODE)
        AS unique_feeders,

    COUNT(
        DISTINCT (
            METER_CODE,
            INTERVAL_END_TIME
        )
    ) AS unique_prediction_keys,

    MIN(
        INTERVAL_END_TIME - INTERVAL 15 MINUTE
    ) AS first_interval_start,

    MAX(
        INTERVAL_END_TIME - INTERVAL 15 MINUTE
    ) AS last_interval_start,

    COUNT(*) FILTER (
        WHERE METER_CODE IS NULL
           OR INTERVAL_END_TIME IS NULL
    ) AS invalid_keys,

    COUNT(*) FILTER (
        WHERE
            INTERVAL_END_TIME - INTERVAL 15 MINUTE
                < TIMESTAMP '{FORECAST_START}'
        OR
            INTERVAL_END_TIME - INTERVAL 15 MINUTE
                >= TIMESTAMP '{FORECAST_END}'
    ) AS out_of_month_records,

    COUNT(*) FILTER (
        WHERE
            epoch(INTERVAL_END_TIME) % 900 <> 0
    ) AS misaligned_intervals

FROM read_parquet('{TEST_PATH}')
"""

workload_df = con.execute(
    workload_query
).df()

con.close()

elapsed_seconds = (
    perf_counter() - start_time
)

workload_df["duplicate_keys"] = (
    workload_df["total_records"]
    - workload_df["unique_prediction_keys"]
)

workload_df["audit_runtime_seconds"] = (
    elapsed_seconds
)

workload_df["expected_records"] = (
    EXPECTED_TEST_RECORDS
)

workload_df["expected_feeders"] = (
    EXPECTED_TEST_FEEDERS
)

workload_df["status"] = np.where(
    (
        workload_df["total_records"]
        == EXPECTED_TEST_RECORDS
    )
    & (
        workload_df["unique_feeders"]
        == EXPECTED_TEST_FEEDERS
    )
    & (workload_df["duplicate_keys"] == 0)
    & (workload_df["invalid_keys"] == 0)
    & (workload_df["out_of_month_records"] == 0)
    & (workload_df["misaligned_intervals"] == 0),
    "PASS",
    "FAIL",
)

workload_df.to_csv(
    STATS_DIR / "operator_workload_audit.csv",
    index=False,
)

print(workload_df.to_string(index=False))

if not workload_df["status"].eq("PASS").all():
    raise RuntimeError("October workload audit failed.")

print(
    "\nImportant: audit runtime is not "
    "forecast inference runtime."
)


# ============================================================
# FORECAST OUTPUT CONTRACT
# ============================================================

print("\n--- FORECAST OUTPUT CONTRACT ---")

forecast_contract = [
    (
        "METER_CODE",
        "string",
        "Required",
        "Masked meter identifier",
    ),
    (
        "INTERVAL_END_TIME",
        "timestamp",
        "Required",
        "End of the 15-minute interval in naive IST",
    ),
    (
        "Int-kWh-I",
        "float",
        "Required",
        "Predicted interval energy in recorded convention",
    ),
    (
        "forecast_origin",
        "timestamp",
        "Operational",
        "Latest permitted information cutoff",
    ),
    (
        "forecast_generated_at",
        "timestamp",
        "Operational",
        "Actual forecast execution timestamp",
    ),
    (
        "model_version",
        "string",
        "Operational",
        "Version of forecasting model",
    ),
    (
        "prediction_lower",
        "float",
        "Optional",
        "Validated lower prediction bound",
    ),
    (
        "prediction_upper",
        "float",
        "Optional",
        "Validated upper prediction bound",
    ),
    (
        "forecast_status",
        "string",
        "Operational",
        "Model, fallback or unavailable",
    ),
    (
        "circle",
        "string",
        "Operational",
        "Circle metadata",
    ),
    (
        "division",
        "string",
        "Operational",
        "Division metadata",
    ),
    (
        "substation",
        "string",
        "Operational",
        "Substation metadata",
    ),
    (
        "reason_code",
        "string",
        "Operational",
        "Readable forecast or alert explanation",
    ),
]

forecast_contract_df = pd.DataFrame(
    forecast_contract,
    columns=[
        "field",
        "data_type",
        "usage",
        "description",
    ],
)

forecast_contract_df.to_csv(
    OPERATIONS_DIR / "forecast_output_contract.csv",
    index=False,
)

print(forecast_contract_df.to_string(index=False))

print(
    "\nOfficial submission must follow "
    "the supplied sample format."
)

print(
    "Operational metadata belongs in "
    "a separate forecast output."
)


# ============================================================
# FORECAST FALLBACK ENGINE
# ============================================================

def valid_prediction(value):

    return (
        value is not None
        and np.isfinite(value)
        and value >= 0
    )


def select_forecast(
    model_prediction,
    fallback_prediction,
    model_available_asof,
    fallback_available_asof,
):

    # The availability flags represent verified
    # data provenance in this synthetic prototype.

    if (
        model_available_asof
        and valid_prediction(model_prediction)
    ):

        return {
            "selected_prediction": model_prediction,
            "forecast_status": "MODEL",
        }

    if (
        fallback_available_asof
        and valid_prediction(fallback_prediction)
    ):

        return {
            "selected_prediction": fallback_prediction,
            "forecast_status": "FALLBACK",
        }

    return {
        "selected_prediction": np.nan,
        "forecast_status": "UNAVAILABLE",
    }


# ============================================================
# PROTOTYPE DEMAND ALERT ENGINE
# ============================================================

def generate_alerts(
    prediction,
    forecast_status,
    historical_reference_peak,
    previous_prediction,
    input_coverage,
):

    alerts = []

    if (
        not np.isfinite(input_coverage)
        or input_coverage < 0
        or input_coverage > 100
    ):

        alerts.append("INVALID_COVERAGE")

    elif input_coverage < MINIMUM_DATA_COVERAGE:

        alerts.append("LOW_INPUT_COVERAGE")

    if forecast_status == "FALLBACK":

        alerts.append("FALLBACK_USED")

    if forecast_status == "UNAVAILABLE":

        alerts.append("FORECAST_UNAVAILABLE")

        return alerts

    if not valid_prediction(prediction):

        alerts.append("INVALID_FORECAST")

        return alerts

    if (
        valid_prediction(historical_reference_peak)
        and historical_reference_peak > 0
    ):

        demand_percentage = (
            prediction
            / historical_reference_peak
            * 100
        )

        if demand_percentage >= HIGH_DEMAND_PERCENTAGE:

            alerts.append("HIGH_PREDICTED_DEMAND")

    else:

        alerts.append("REFERENCE_PEAK_UNAVAILABLE")

    if (
        valid_prediction(previous_prediction)
        and previous_prediction > 0
    ):

        ramp_percentage = (
            (
                prediction - previous_prediction
            )
            / previous_prediction
            * 100
        )

        if ramp_percentage >= RAMP_WARNING_PERCENTAGE:

            alerts.append("PREDICTED_RAMP_UP")

        elif ramp_percentage <= -RAMP_WARNING_PERCENTAGE:

            alerts.append("PREDICTED_RAMP_DOWN")

    if not alerts:

        alerts.append("NORMAL")

    return alerts


# ============================================================
# SYNTHETIC OPERATOR SCENARIOS
# ============================================================

print("\n--- PROTOTYPE OPERATOR SCENARIOS ---")

# All readings below are synthetic.
# They are not actual feeder readings.

scenarios = [
    {
        "scenario": "normal_prediction",
        "model_prediction": 100.0,
        "fallback_prediction": 95.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 98.0,
        "input_coverage": 98.0,
        "expected_status": "MODEL",
        "expected_alerts": ["NORMAL"],
    },
    {
        "scenario": "high_demand",
        "model_prediction": 140.0,
        "fallback_prediction": 100.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 135.0,
        "input_coverage": 98.0,
        "expected_status": "MODEL",
        "expected_alerts": [
            "HIGH_PREDICTED_DEMAND"
        ],
    },
    {
        "scenario": "rapid_ramp_up",
        "model_prediction": 130.0,
        "fallback_prediction": 100.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 150.0,
        "previous_prediction": 90.0,
        "input_coverage": 97.0,
        "expected_status": "MODEL",
        "expected_alerts": [
            "PREDICTED_RAMP_UP"
        ],
    },
    {
        "scenario": "rapid_ramp_down",
        "model_prediction": 65.0,
        "fallback_prediction": 80.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 100.0,
        "input_coverage": 97.0,
        "expected_status": "MODEL",
        "expected_alerts": [
            "PREDICTED_RAMP_DOWN"
        ],
    },
    {
        "scenario": "low_input_coverage",
        "model_prediction": 100.0,
        "fallback_prediction": 95.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 100.0,
        "input_coverage": 65.0,
        "expected_status": "MODEL",
        "expected_alerts": [
            "LOW_INPUT_COVERAGE"
        ],
    },
    {
        "scenario": "missing_model_prediction",
        "model_prediction": np.nan,
        "fallback_prediction": 95.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 100.0,
        "input_coverage": 96.0,
        "expected_status": "FALLBACK",
        "expected_alerts": [
            "FALLBACK_USED"
        ],
    },
    {
        "scenario": "negative_model_prediction",
        "model_prediction": -20.0,
        "fallback_prediction": 95.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 100.0,
        "input_coverage": 96.0,
        "expected_status": "FALLBACK",
        "expected_alerts": [
            "FALLBACK_USED"
        ],
    },
    {
        "scenario": "future_information_detected",
        "model_prediction": 100.0,
        "fallback_prediction": 95.0,
        "model_available_asof": False,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 100.0,
        "input_coverage": 96.0,
        "expected_status": "FALLBACK",
        "expected_alerts": [
            "FALLBACK_USED"
        ],
    },
    {
        "scenario": "all_forecasts_unavailable",
        "model_prediction": np.nan,
        "fallback_prediction": np.nan,
        "model_available_asof": False,
        "fallback_available_asof": False,
        "reference_peak": 120.0,
        "previous_prediction": 100.0,
        "input_coverage": 60.0,
        "expected_status": "UNAVAILABLE",
        "expected_alerts": [
            "LOW_INPUT_COVERAGE",
            "FORECAST_UNAVAILABLE",
        ],
    },
    {
        "scenario": "missing_reference_peak",
        "model_prediction": 100.0,
        "fallback_prediction": 95.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": np.nan,
        "previous_prediction": 100.0,
        "input_coverage": 98.0,
        "expected_status": "MODEL",
        "expected_alerts": [
            "REFERENCE_PEAK_UNAVAILABLE"
        ],
    },
    {
        "scenario": "invalid_coverage",
        "model_prediction": 100.0,
        "fallback_prediction": 95.0,
        "model_available_asof": True,
        "fallback_available_asof": True,
        "reference_peak": 120.0,
        "previous_prediction": 100.0,
        "input_coverage": 105.0,
        "expected_status": "MODEL",
        "expected_alerts": [
            "INVALID_COVERAGE"
        ],
    },
]

scenario_records = []

for scenario in scenarios:

    selected = select_forecast(
        model_prediction=(
            scenario["model_prediction"]
        ),
        fallback_prediction=(
            scenario["fallback_prediction"]
        ),
        model_available_asof=(
            scenario["model_available_asof"]
        ),
        fallback_available_asof=(
            scenario["fallback_available_asof"]
        ),
    )

    alerts = generate_alerts(
        prediction=selected[
            "selected_prediction"
        ],
        forecast_status=selected[
            "forecast_status"
        ],
        historical_reference_peak=(
            scenario["reference_peak"]
        ),
        previous_prediction=(
            scenario["previous_prediction"]
        ),
        input_coverage=(
            scenario["input_coverage"]
        ),
    )

    passed = (
        selected["forecast_status"]
        == scenario["expected_status"]
        and set(alerts)
        == set(scenario["expected_alerts"])
    )

    scenario_records.append(
        {
            "scenario": scenario["scenario"],
            "selected_prediction": selected[
                "selected_prediction"
            ],
            "forecast_status": selected[
                "forecast_status"
            ],
            "alert_codes": "; ".join(alerts),
            "expected_status": scenario[
                "expected_status"
            ],
            "expected_alerts": "; ".join(
                scenario["expected_alerts"]
            ),
            "operator_review_required": True,
            "automatic_control_authorized": False,
            "data_type": "synthetic",
            "status": "PASS" if passed else "FAIL",
        }
    )

operator_scenarios_df = pd.DataFrame(
    scenario_records
)

operator_scenarios_df.to_csv(
    OPERATIONS_DIR / "operator_scenario_tests.csv",
    index=False,
)

print(
    operator_scenarios_df[
        [
            "scenario",
            "selected_prediction",
            "forecast_status",
            "alert_codes",
            "status",
        ]
    ].to_string(index=False)
)


# ============================================================
# ALERT DEFINITIONS
# ============================================================

print("\n--- ALERT DEFINITIONS ---")

alerts_df = pd.DataFrame(
    [
        (
            "HIGH_PREDICTED_DEMAND",
            "Forecast at least 110% of reference peak",
            "Review predicted demand and supporting data",
        ),
        (
            "PREDICTED_RAMP_UP",
            "Predicted interval increase at least 25%",
            "Review adjacent forecast intervals",
        ),
        (
            "PREDICTED_RAMP_DOWN",
            "Predicted interval decrease at least 25%",
            "Check demand pattern and input reliability",
        ),
        (
            "LOW_INPUT_COVERAGE",
            "Historical input coverage below 90%",
            "Review data completeness",
        ),
        (
            "INVALID_COVERAGE",
            "Invalid input coverage percentage",
            "Inspect data quality calculations",
        ),
        (
            "FALLBACK_USED",
            "Primary forecast unavailable or invalid",
            "Review fallback provenance and performance",
        ),
        (
            "FORECAST_UNAVAILABLE",
            "No valid forecast available",
            "Escalate for manual review",
        ),
        (
            "REFERENCE_PEAK_UNAVAILABLE",
            "Valid historical reference peak unavailable",
            "High-demand check unavailable",
        ),
        (
            "INVALID_FORECAST",
            "Invalid selected forecast",
            "Do not publish as a valid prediction",
        ),
        (
            "NORMAL",
            "No configured advisory condition triggered",
            "Continue routine monitoring",
        ),
    ],
    columns=[
        "alert_code",
        "prototype_condition",
        "operator_review_action",
    ],
)

alerts_df["threshold_status"] = "PROPOSED_UNCALIBRATED"

alerts_df.to_csv(
    OPERATIONS_DIR / "operator_alert_definitions.csv",
    index=False,
)

print(alerts_df.to_string(index=False))


# ============================================================
# DEPLOYMENT MODES
# ============================================================

print("\n--- DEPLOYMENT MODE DESIGN ---")

deployment_df = pd.DataFrame(
    [
        {
            "mode": "hackathon_month_ahead",
            "forecast_origin": "2026-10-01 00:00 IST",
            "horizon": "Entire October 2026",
            "resolution_minutes": 15,
            "refresh_schedule": "Fixed-origin batch",
            "future_actuals_allowed": False,
            "model_status": "PENDING_STAGE_2",
        },
        {
            "mode": "proposed_day_ahead",
            "forecast_origin": "Previous day cutoff",
            "horizon": "Next calendar day",
            "resolution_minutes": 15,
            "refresh_schedule": "Daily",
            "future_actuals_allowed": False,
            "model_status": "PROPOSED_EXTENSION",
        },
    ]
)

deployment_df.to_csv(
    OPERATIONS_DIR / "deployment_modes.csv",
    index=False,
)

print(deployment_df.to_string(index=False))


# ============================================================
# MONITORING AND RETRAINING PLAN
# ============================================================

print("\n--- MONITORING AND RETRAINING PLAN ---")

monitoring_records = [
    (
        "Data completeness",
        "Each ingestion batch",
        "Monitor missing feeder intervals",
        "Review data-quality exceptions",
    ),
    (
        "Duplicate keys",
        "Each ingestion batch",
        "Check meter and interval uniqueness",
        "Reject invalid batch",
    ),
    (
        "Forecast completeness",
        "Each forecast run",
        "Compare predictions against expected keys",
        "Block incomplete official export",
    ),
    (
        "Forecast validity",
        "Each forecast run",
        "Check finite non-negative predictions",
        "Validated fallback or unavailable status",
    ),
    (
        "Hierarchy reconciliation",
        "Each forecast run",
        "Compare feeder sums and higher-level totals",
        "Investigate inconsistent aggregates",
    ),
    (
        "WAPE and MAE",
        "Daily after actuals arrive",
        "Measure model error on available actuals",
        "Investigate sustained degradation",
    ),
    (
        "Peak magnitude and timing error",
        "Daily after actuals arrive",
        "Compare forecast and observed daily peak",
        "Review large errors",
    ),
    (
        "Feature distribution drift",
        "Weekly",
        "Compare recent and training distributions",
        "Investigate material shifts",
    ),
    (
        "Prediction interval coverage",
        "Weekly after actuals arrive",
        "Evaluate empirical interval coverage",
        "Review uncertainty calibration",
    ),
    (
        "Model retraining",
        "Monthly candidate review",
        "Train new candidate using available history",
        "Promote only after backtesting and approval",
    ),
    (
        "Model version rollback",
        "When required",
        "Maintain approved previous model versions",
        "Controlled operator-approved rollback",
    ),
]

monitoring_df = pd.DataFrame(
    monitoring_records,
    columns=[
        "monitor",
        "proposed_frequency",
        "measurement",
        "response",
    ],
)

monitoring_df.to_csv(
    OPERATIONS_DIR / "monitoring_retraining_plan.csv",
    index=False,
)

print(monitoring_df.to_string(index=False))


# ============================================================
# OFFICIAL EVALUATION CRITERIA MAPPING
# ============================================================

print("\n--- EVALUATION CRITERIA MAPPING ---")

criteria_records = [
    (
        "Demand Forecast Accuracy",
        "WAPE and MAE",
        "Final model evaluation",
        "PENDING_STAGE_2",
    ),
    (
        "Improvement over Baseline",
        "Previous-week same-slot baseline",
        "Leakage-safe baseline comparison",
        "PENDING_INTEGRATION",
    ),
    (
        "Horizon and Granularity",
        "Full October at 15-minute resolution",
        "October key workload audit",
        "KEYS_VALIDATED",
    ),
    (
        "Robustness and Reliability",
        "Festival, weather, outage and missing-data slices",
        "Member 2, 3 and 4 EDA",
        "EDA_COMPLETED_MODEL_TEST_PENDING",
    ),
    (
        "Feature and Data Utilisation",
        "Forecast-safe features",
        "Calendar, weather and electrical studies",
        "FEASIBILITY_ESTABLISHED",
    ),
    (
        "Peak and Planning Usefulness",
        "Peak error, peak timing and hierarchy",
        "Hierarchical and peak-demand EDA",
        "EDA_COMPLETED_MODEL_TEST_PENDING",
    ),
    (
        "Scalability and Integration",
        "Full-scale runtime and output format",
        "Workload audit and deployment design",
        "INFERENCE_BENCHMARK_PENDING",
    ),
    (
        "Explainability and Decision Support",
        "Forecast explanations and uncertainty",
        "Operator advisory prototype",
        "MODEL_EXPLAINABILITY_PENDING",
    ),
    (
        "Economic and Operational Value",
        "Potential economic impact",
        "Economic framework and business case",
        "ILLUSTRATIVE_FRAMEWORK_COMPLETED",
    ),
]

criteria_df = pd.DataFrame(
    criteria_records,
    columns=[
        "official_criterion",
        "measurement",
        "project_evidence",
        "status",
    ],
)

criteria_df.to_csv(
    OPERATIONS_DIR / "evaluation_criteria_mapping.csv",
    index=False,
)

print(
    criteria_df[
        [
            "official_criterion",
            "status",
        ]
    ].to_string(index=False)
)


# ============================================================
# DEPLOYMENT RISK REGISTER
# ============================================================

risk_records = [
    (
        "Incomplete September history",
        "Missing source batches",
        "Coverage-aware evaluation and fallback",
    ),
    (
        "Cold-start feeders",
        "Insufficient historical observations",
        "Train-only hierarchical fallback profiles",
    ),
    (
        "Future information leakage",
        "Unavailable electrical or weather values",
        "Enforce forecast-origin data availability",
    ),
    (
        "Incorrect energy scaling",
        "Unconfirmed multiplying factor convention",
        "Preserve recorded convention until confirmed",
    ),
    (
        "Unexpected demand changes",
        "Weather, events or operational changes",
        "Uncertainty reporting and operator review",
    ),
    (
        "Data distribution drift",
        "Seasonal or network changes",
        "Monitor and validate retraining candidates",
    ),
    (
        "Incorrect anomaly interpretation",
        "Uncalibrated advisory thresholds",
        "Treat flags as review requests, not diagnoses",
    ),
    (
        "Model service failure",
        "Unavailable or invalid predictions",
        "Validated fallback and escalation",
    ),
    (
        "Sensitive utility data exposure",
        "Unauthorized storage or publication",
        "Private storage and challenge data-use compliance",
    ),
    (
        "Unsupported operational action",
        "Missing asset ratings and network constraints",
        "No automatic grid control",
    ),
]

risk_df = pd.DataFrame(
    risk_records,
    columns=[
        "risk",
        "cause",
        "proposed_mitigation",
    ],
)

risk_df.to_csv(
    OPERATIONS_DIR / "deployment_risk_register.csv",
    index=False,
)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n--- OPERATOR FRAMEWORK VALIDATION ---")

requirement_ids = pd.concat(
    [
        functional_df["requirement_id"],
        nonfunctional_df["requirement_id"],
    ],
    ignore_index=True,
)

published = operator_scenarios_df[
    operator_scenarios_df["forecast_status"]
    != "UNAVAILABLE"
]

unavailable = operator_scenarios_df[
    operator_scenarios_df["forecast_status"]
    == "UNAVAILABLE"
]

required_export_fields = {
    "METER_CODE",
    "INTERVAL_END_TIME",
    TARGET,
}

checks = {
    "October workload audit": (
        workload_df["status"].eq("PASS").all()
    ),
    "Unique requirement identifiers": (
        not requirement_ids.duplicated().any()
    ),
    "All synthetic operator scenarios passed": (
        operator_scenarios_df["status"]
        .eq("PASS")
        .all()
    ),
    "Published predictions are finite": (
        np.isfinite(
            published["selected_prediction"]
        ).all()
    ),
    "Published predictions are non-negative": (
        published["selected_prediction"]
        .ge(0)
        .all()
    ),
    "Unavailable predictions remain missing": (
        unavailable["selected_prediction"]
        .isna()
        .all()
    ),
    "Future information rejected": (
        operator_scenarios_df.loc[
            operator_scenarios_df["scenario"]
            == "future_information_detected",
            "forecast_status",
        ].eq("FALLBACK").all()
    ),
    "Human review preserved": (
        operator_scenarios_df[
            "operator_review_required"
        ].all()
    ),
    "No automatic grid control authorized": (
        not operator_scenarios_df[
            "automatic_control_authorized"
        ].any()
    ),
    "Official prediction fields documented": (
        required_export_fields.issubset(
            set(forecast_contract_df["field"])
        )
    ),
    "All official evaluation criteria mapped": (
        len(criteria_df) == 9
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
    STATS_DIR / "operator_framework_validation.csv",
    index=False,
)

print(validation_df.to_string(index=False))

if not all(checks.values()):
    raise RuntimeError(
        "Operator framework validation failed."
    )


# ============================================================
# GRID OPERATIONS REPORT
# ============================================================

report = """
# Grid Operations and Deployment Feasibility Report

## Objective

Provide a practical decision-support framework for
15-minute electricity demand forecasting at feeder level.

## Challenge requirements

Reference: Odisha Energy Innovation Hackathon 2027,
Applicant Guide, Problem 1, pages 6-8.

The core task is forecasting interval active import
energy for all supplied October 2026 prediction keys.

## Forecasting hierarchy

Feeder
-> Substation
-> Division
-> Circle
-> System

Higher-level predictions should reconcile with the
sum of predictions over the supplied feeder scope.

## Proposed operational workflow

1. Ingest feeder measurements and static metadata.
2. Validate timestamps, keys and input quality.
3. Generate features available at the forecast origin.
4. Generate forecasts.
5. Validate forecast completeness and numeric values.
6. Use a verified fallback where necessary.
7. Aggregate forecasts across the hierarchy.
8. Generate advisory demand and data-quality flags.
9. Present results for operator review.
10. Monitor actual forecast accuracy after data arrives.

## Forecasting modes

The official challenge uses a fixed-origin October
forecast without observations from the forecast month.

A future operational extension could provide daily
day-ahead forecasts using only information available
before each forecast origin.

## Reliability

Missing predictions must not be silently replaced
with zero. Fallback predictions require valid data
provenance and independent model validation.

Unavailable forecasts must be explicitly identified.
An incomplete submission must not be published.

## Prototype alert thresholds

Historical input coverage below 90 percent.

Predicted demand at least 110 percent of an approved
historical reference peak.

Predicted interval ramp magnitude at least 25 percent.

These are illustrative test thresholds only.
They are not verified equipment ratings, regulatory
limits or operational safety thresholds.

A historical peak is not a feeder capacity rating.

## Monitoring and model maintenance

Monitor data availability, forecast completeness,
WAPE, MAE, daily peak errors, prediction interval
coverage and distribution drift.

Review monthly retraining candidates.
Promote models only after leakage-safe evaluation
and authorized approval.

## Data protection

Keep raw and processed challenge data private.

Do not upload challenge data or data-bearing outputs
to public repositories or external public services.

## Limitations

No live SCADA or utility integration has been tested.

Actual feeder capacity ratings, network constraints,
real-time dispatch and settlement data are unavailable.

Physical energy scaling remains unconfirmed.

The operator scenarios use synthetic examples.

The workload audit is not an inference benchmark.

Production alert accuracy, fallback reliability,
model explainability and uncertainty calibration
require Stage 2 testing.

The platform is advisory only and must not execute
switching, load shedding, procurement or grid-control
actions automatically.

## Deployment recommendation

Begin with an offline prototype, followed by
shadow-mode evaluation using authorized utility data.

A real pilot would require utility approval,
validated model performance, calibrated thresholds,
security review and documented operating procedures.
"""

(
    OPERATIONS_DIR / "grid_operations_report.md"
).write_text(
    report.strip(),
    encoding="utf-8",
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n--- OPERATOR REQUIREMENTS SUMMARY ---")

print(
    f"Functional requirements: "
    f"{len(functional_df)}"
)

print(
    f"Non-functional requirements: "
    f"{len(nonfunctional_df)}"
)

print(
    f"October forecast records: "
    f"{workload_df['total_records'].iloc[0]:,}"
)

print(
    f"October forecast feeders: "
    f"{workload_df['unique_feeders'].iloc[0]:,}"
)

print(
    f"Forecast output fields documented: "
    f"{len(forecast_contract_df)}"
)

print(
    f"Synthetic operator scenarios: "
    f"{len(operator_scenarios_df)}"
)

print(f"Advisory alert definitions: {len(alerts_df)}")

print(
    f"Official evaluation criteria mapped: "
    f"{len(criteria_df)}"
)

print(
    f"Monitoring procedures: "
    f"{len(monitoring_df)}"
)

print(f"Deployment risks documented: {len(risk_df)}")

print(
    f"Validation checks passed: "
    f"{sum(checks.values())}/{len(checks)}"
)

print("Live utility integration tested: NO")

print("Automatic grid control: DISABLED")

print(f"Statistics: {STATS_DIR}")

print(f"Operational documents: {OPERATIONS_DIR}")

print("\nOPERATOR REQUIREMENTS ANALYSIS COMPLETED.")