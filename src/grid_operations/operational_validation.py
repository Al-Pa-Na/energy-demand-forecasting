from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from openpyxl import load_workbook


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("outputs/operational_analysis")

STATS_DIR = ROOT / "statistics"
FIGURES_DIR = ROOT / "figures"
BUSINESS_DIR = ROOT / "business"
OPERATIONS_DIR = ROOT / "operations"
FINAL_DIR = ROOT / "final"

PROCESSED_DIR = Path("data/processed/operational_features")

FINAL_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_TRAIN_RECORDS = 34_992_640
EXPECTED_VAL_RECORDS = 6_256_488

EXPECTED_TEST_RECORDS = 3_771_493
EXPECTED_TEST_FEEDERS = 1387

checks = []


print("\n--- MEMBER 4 FINAL CONFIGURATION ---")

print(f"Output directory: {ROOT}")

print(f"Processed data directory: {PROCESSED_DIR}")

print(
    "Validation mode: "
    "existing reports and processed deliverables"
)

print("Forecast model evaluation: PENDING")


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def add_check(task, check, passed, details=""):

    if isinstance(passed, str):
        status = passed
    else:
        status = "PASS" if passed else "FAIL"

    checks.append(
        {
            "task": task,
            "check": check,
            "status": status,
            "details": str(details),
        }
    )

    print(
        f"[{status}] {task}: {check}"
        f" | {details}"
    )


def read_csv_report(path):

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)

    except Exception as error:

        print(
            f"Unable to read {path.name}: {error}"
        )

        return None


def validate_status_file(task, filename, expected_rows):

    path = STATS_DIR / filename

    dataframe = read_csv_report(path)

    if dataframe is None:

        add_check(
            task,
            filename,
            False,
            "Missing or unreadable report",
        )

        return

    passed = (
        "status" in dataframe.columns
        and len(dataframe) == expected_rows
        and dataframe["status"]
        .astype(str)
        .str.upper()
        .eq("PASS")
        .all()
    )

    add_check(
        task,
        filename,
        passed,
        f"{len(dataframe)} validation rows",
    )


def check_file(task, path):

    passed = (
        path.is_file()
        and path.stat().st_size > 0
    )

    add_check(
        task,
        path.name,
        passed,
        str(path),
    )


# ============================================================
# DIRECTORY AND FILE INVENTORY
# ============================================================

print("\n--- DELIVERABLE INVENTORY ---")

inventory_records = []

directories = {
    "statistics": STATS_DIR,
    "figures": FIGURES_DIR,
    "business": BUSINESS_DIR,
    "operations": OPERATIONS_DIR,
    "processed": PROCESSED_DIR,
}

for category, directory in directories.items():

    files = (
        sorted(
            path
            for path in directory.rglob("*")
            if path.is_file()
        )
        if directory.exists()
        else []
    )

    print(
        f"{category.title():15s}: "
        f"{len(files):,} files"
    )

    add_check(
        "Inventory",
        f"{category} directory contains files",
        len(files) > 0,
        f"{len(files)} files",
    )

    for path in files:

        inventory_records.append(
            {
                "category": category,
                "file": path.name,
                "path": path.as_posix(),
                "size_bytes": path.stat().st_size,
                "size_mb": round(
                    path.stat().st_size
                    / (1024 * 1024),
                    4,
                ),
            }
        )

inventory_df = pd.DataFrame(
    inventory_records
)

inventory_df.to_csv(
    FINAL_DIR / "member4_deliverable_inventory.csv",
    index=False,
)


# ============================================================
# DISCOVER PREVIOUS VALIDATION REPORTS
# ============================================================

print("\n--- DISCOVERING VALIDATION REPORTS ---")

status_reports = []

for path in sorted(STATS_DIR.glob("*.csv")):

    try:

        header = pd.read_csv(
            path,
            nrows=0,
        )

        status_column = next(
            (
                column
                for column in header.columns
                if column.strip().lower() == "status"
            ),
            None,
        )

        if status_column is None:
            continue

        report = pd.read_csv(
            path,
            usecols=[status_column],
        )

        statuses = (
            report[status_column]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        status_reports.append(
            {
                "file": path.name,
                "rows": len(report),
                "pass_rows": int(
                    statuses.eq("PASS").sum()
                ),
                "fail_rows": int(
                    statuses.eq("FAIL").sum()
                ),
                "other_rows": int(
                    (
                        ~statuses.isin(
                            ["PASS", "FAIL"]
                        )
                    ).sum()
                ),
            }
        )

    except Exception as error:

        print(
            f"Could not inspect {path.name}: "
            f"{error}"
        )

status_df = pd.DataFrame(
    status_reports,
    columns=[
        "file",
        "rows",
        "pass_rows",
        "fail_rows",
        "other_rows",
    ],
)

status_df.to_csv(
    FINAL_DIR / "member4_status_report_inventory.csv",
    index=False,
)

print(
    f"Validation-status reports discovered: "
    f"{len(status_df)}"
)

print(status_df.to_string(index=False))


def validate_discovered_report(
    task,
    description,
    expected_rows,
    keywords,
):

    matching = status_df[
        status_df["file"]
        .str.lower()
        .apply(
            lambda name: any(
                keyword in name
                for keyword in keywords
            )
        )
        & status_df["rows"].eq(expected_rows)
    ]

    if matching.empty:

        add_check(
            task,
            description,
            "REVIEW",
            (
                "Matching saved report not identified. "
                "Inspect status report inventory."
            ),
        )

        return

    passed = (
        matching["pass_rows"]
        .eq(expected_rows)
        .all()
        and matching["fail_rows"].eq(0).all()
        and matching["other_rows"].eq(0).all()
    )

    add_check(
        task,
        description,
        passed,
        "; ".join(matching["file"].tolist()),
    )


# ============================================================
# TASK 4.1 - GRID OPERATIONS
# ============================================================

print("\n--- TASK 4.1: GRID OPERATIONS ---")

check_file(
    "4.1",
    OPERATIONS_DIR / "grid_operations_report.md",
)


# ============================================================
# TASK 4.2 - HIERARCHICAL LOAD ANALYSIS
# ============================================================

print("\n--- TASK 4.2: HIERARCHICAL LOAD ---")

validate_discovered_report(
    task="4.2",
    description="Monthly hierarchy reconciliation",
    expected_rows=48,
    keywords=[
        "hierarch",
        "reconcil",
        "aggregation",
    ],
)


# ============================================================
# TASK 4.3 - PEAK DEMAND ANALYSIS
# ============================================================

print("\n--- TASK 4.3: PEAK DEMAND ---")

validate_discovered_report(
    task="4.3",
    description="Coincident interval aggregation",
    expected_rows=4747,
    keywords=[
        "interval",
        "aggregat",
        "coincident",
        "demand",
    ],
)

validate_discovered_report(
    task="4.3",
    description="Daily peak contribution reconciliation",
    expected_rows=328,
    keywords=[
        "peak",
        "contribution",
        "reconcil",
    ],
)


# ============================================================
# TASK 4.4 - CALENDAR AND SEASONAL ANALYSIS
# ============================================================

print("\n--- TASK 4.4: CALENDAR AND SEASONAL ---")

calendar_dir = PROCESSED_DIR / "calendar"

expected_calendar_cutoffs = {
    "2026-04-30",
    "2026-05-31",
    "2026-06-30",
    "2026-07-31",
    "2026-08-31",
    "2026-09-30",
}

calendar_files = list(
    calendar_dir.rglob("calendar_asof_*.parquet")
)

actual_calendar_cutoffs = {
    path.stem.replace("calendar_asof_", "")
    for path in calendar_files
}

add_check(
    "4.4",
    "As-of backtest calendar availability",
    (
        expected_calendar_cutoffs
        == actual_calendar_cutoffs
        and len(calendar_files) == 6
    ),
    (
        f"{len(calendar_files)} files; "
        f"cutoffs: {sorted(actual_calendar_cutoffs)}"
    ),
)

check_file(
    "4.4",
    STATS_DIR / "seasonal_daily_statistics.csv",
)

validate_discovered_report(
    task="4.4",
    description="Daily reliability cross-check",
    expected_rows=365,
    keywords=[
        "daily",
        "season",
        "reliab",
        "cross",
    ],
)


# ============================================================
# DUCKDB PARQUET COUNT VALIDATION
# ============================================================

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")

con.execute("SET threads = 1")


def validate_parquet_count(
    task,
    filename,
    expected_rows,
):

    matching_files = list(
        PROCESSED_DIR.rglob(filename)
    )

    if len(matching_files) != 1:

        add_check(
            task,
            filename,
            False,
            (
                f"Expected one file, "
                f"found {len(matching_files)}"
            ),
        )

        return

    path = matching_files[0].as_posix()

    try:

        actual_rows = con.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            """,
            [path],
        ).fetchone()[0]

        add_check(
            task,
            filename,
            actual_rows == expected_rows,
            (
                f"{actual_rows:,} rows; "
                f"expected {expected_rows:,}"
            ),
        )

    except Exception as error:

        add_check(
            task,
            filename,
            False,
            str(error),
        )


# ============================================================
# TASK 4.5 - WEATHER FEASIBILITY
# ============================================================

print("\n--- TASK 4.5: WEATHER FEASIBILITY ---")

validate_parquet_count(
    "4.5",
    "reference_weather_2020_2024.parquet",
    175392,
)

validate_parquet_count(
    "4.5",
    "historical_weather_eda_only.parquet",
    35040,
)

validate_parquet_count(
    "4.5",
    "circle_hourly_weather_features.parquet",
    47520,
)

validate_parquet_count(
    "4.5",
    "october_2026_weather_features.parquet",
    3720,
)

weather_audit = read_csv_report(
    STATS_DIR / "test_weather_feature_join_audit.csv"
)

required_weather_columns = {
    "joined_records",
    "matched_weather_records",
    "unmatched_weather_records",
    "original_test_records",
    "additional_rows",
    "status",
}

weather_passed = False

if (
    weather_audit is not None
    and len(weather_audit) == 1
    and required_weather_columns.issubset(
        weather_audit.columns
    )
):

    weather_passed = (
        weather_audit["joined_records"]
        .eq(EXPECTED_TEST_RECORDS)
        .all()
        and weather_audit["matched_weather_records"]
        .eq(EXPECTED_TEST_RECORDS)
        .all()
        and weather_audit["original_test_records"]
        .eq(EXPECTED_TEST_RECORDS)
        .all()
        and weather_audit["unmatched_weather_records"]
        .eq(0)
        .all()
        and weather_audit["additional_rows"]
        .eq(0)
        .all()
        and weather_audit["status"]
        .eq("PASS")
        .all()
    )

add_check(
    "4.5",
    "Full October weather join reconciliation",
    weather_passed,
    "Expected 3,771,493 matched prediction keys",
)

weather_features = read_csv_report(
    STATS_DIR / "weather_feature_feasibility.csv"
)

feature_count = (
    len(weather_features)
    if weather_features is not None
    else 0
)

weather_feature_passed = False

if (
    weather_features is not None
    and {
        "available_for_full_october",
        "requires_actual_october_weather",
    }.issubset(weather_features.columns)
):

    available = (
        weather_features[
            "available_for_full_october"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    requires_actual = (
        weather_features[
            "requires_actual_october_weather"
        ]
        .astype(str)
        .str.lower()
        .eq("false")
    )

    weather_feature_passed = (
        feature_count == 12
        and available.all()
        and requires_actual.all()
    )

add_check(
    "4.5",
    "Forecast weather feature feasibility report",
    weather_feature_passed,
    f"{feature_count} candidate features",
)

check_file(
    "4.5",
    STATS_DIR / "external_data_feasibility.md",
)

con.close()


# ============================================================
# TASK 4.6 - ECONOMIC IMPACT
# ============================================================

print("\n--- TASK 4.6: ECONOMIC IMPACT ---")

validate_status_file(
    "4.6",
    "economic_framework_validation.csv",
    7,
)

economic_df = read_csv_report(
    STATS_DIR / "economic_impact_scenarios.csv"
)

expected_scenarios = {
    "downside",
    "conservative",
    "moderate",
    "optimistic",
}

economic_passed = (
    economic_df is not None
    and {
        "scenario",
        "result_type",
    }.issubset(economic_df.columns)
    and len(economic_df) == 4
    and set(economic_df["scenario"])
    == expected_scenarios
    and economic_df["result_type"]
    .eq("illustrative_scenario")
    .all()
)

add_check(
    "4.6",
    "Economic scenarios explicitly hypothetical",
    economic_passed,
    "Four illustrative scenarios expected",
)

economic_sensitivity = read_csv_report(
    STATS_DIR / "economic_cost_sensitivity.csv"
)

add_check(
    "4.6",
    "Economic sensitivity analysis",
    (
        economic_sensitivity is not None
        and len(economic_sensitivity) == 45
    ),
    "45 sensitivity combinations expected",
)

check_file(
    "4.6",
    STATS_DIR / "economic_impact_framework.md",
)


# ============================================================
# TASK 4.7 - BUSINESS CASE
# ============================================================

print("\n--- TASK 4.7: BUSINESS CASE ---")

validate_status_file(
    "4.7",
    "business_case_validation.csv",
    11,
)

provider_summary = read_csv_report(
    STATS_DIR / "provider_financial_summary.csv"
)

provider_columns = {
    "roi_percentage",
    "npv_inr",
    "payback_months",
    "result_type",
}

provider_passed = False

if (
    provider_summary is not None
    and len(provider_summary) == 1
    and provider_columns.issubset(
        provider_summary.columns
    )
):

    provider_passed = (
        np.isclose(
            provider_summary[
                "roi_percentage"
            ].iloc[0],
            21.62162162,
            atol=0.01,
        )
        and np.isclose(
            provider_summary["npv_inr"].iloc[0],
            485604.56,
            atol=1,
        )
        and np.isclose(
            provider_summary[
                "payback_months"
            ].iloc[0],
            23.076923,
            atol=0.01,
        )
        and provider_summary[
            "result_type"
        ].eq("illustrative_scenario").all()
    )

add_check(
    "4.7",
    "Provider financial scenario reconciliation",
    provider_passed,
    "Compare against previous validated scenario",
)

workbook_path = (
    BUSINESS_DIR / "economic_impact_model.xlsx"
)

required_sheets = {
    "Read Me",
    "Economic Scenarios",
    "Assumptions",
    "DISCOM Cashflow",
    "DISCOM Summary",
    "Provider Cashflow",
    "Provider Summary",
    "Cost Sensitivity",
    "Pricing Sensitivity",
    "Break Even",
    "Validation",
}

try:

    workbook = load_workbook(
        workbook_path,
        read_only=True,
        data_only=True,
    )

    sheet_names = set(workbook.sheetnames)

    missing_sheets = (
        required_sheets - sheet_names
    )

    add_check(
        "4.7",
        "Excel workbook integrity and worksheets",
        not missing_sheets,
        (
            f"{len(sheet_names)} sheets; "
            f"missing: {sorted(missing_sheets)}"
        ),
    )

    workbook.close()

except Exception as error:

    add_check(
        "4.7",
        "Excel workbook integrity",
        False,
        str(error),
    )

check_file(
    "4.7",
    BUSINESS_DIR / "business_case_report.md",
)


# ============================================================
# TASK 4.8 - OPERATOR REQUIREMENTS
# ============================================================

print("\n--- TASK 4.8: OPERATOR REQUIREMENTS ---")

validate_status_file(
    "4.8",
    "operator_framework_validation.csv",
    11,
)

expected_operational_reports = {
    "functional_requirements.csv": 14,
    "nonfunctional_requirements.csv": 10,
    "forecast_output_contract.csv": 13,
    "operator_scenario_tests.csv": 11,
    "operator_alert_definitions.csv": 10,
    "evaluation_criteria_mapping.csv": 9,
    "monitoring_retraining_plan.csv": 11,
    "deployment_risk_register.csv": 10,
    "deployment_modes.csv": 2,
}

for filename, expected_rows in (
    expected_operational_reports.items()
):

    report = read_csv_report(
        OPERATIONS_DIR / filename
    )

    add_check(
        "4.8",
        filename,
        (
            report is not None
            and len(report) == expected_rows
        ),
        f"Expected {expected_rows} rows",
    )

workload_df = read_csv_report(
    STATS_DIR / "operator_workload_audit.csv"
)

workload_columns = {
    "total_records",
    "unique_feeders",
    "duplicate_keys",
    "invalid_keys",
    "out_of_month_records",
    "misaligned_intervals",
    "status",
}

workload_passed = False

if (
    workload_df is not None
    and len(workload_df) == 1
    and workload_columns.issubset(
        workload_df.columns
    )
):

    row = workload_df.iloc[0]

    workload_passed = (
        row["total_records"]
        == EXPECTED_TEST_RECORDS
        and row["unique_feeders"]
        == EXPECTED_TEST_FEEDERS
        and row["duplicate_keys"] == 0
        and row["invalid_keys"] == 0
        and row["out_of_month_records"] == 0
        and row["misaligned_intervals"] == 0
        and row["status"] == "PASS"
    )

add_check(
    "4.8",
    "October forecasting workload",
    workload_passed,
    (
        f"{EXPECTED_TEST_RECORDS:,} records; "
        f"{EXPECTED_TEST_FEEDERS:,} feeders expected"
    ),
)


# ============================================================
# VISUALIZATION INVENTORY
# ============================================================

print("\n--- VISUALIZATION VALIDATION ---")

figure_files = sorted(
    FIGURES_DIR.glob("*.png")
)

figure_prefixes = {
    path.stem.split("_")[0]
    for path in figure_files
    if path.stat().st_size > 0
}

required_financial_figures = {
    str(number)
    for number in range(40, 50)
}

missing_figures = (
    required_financial_figures
    - figure_prefixes
)

add_check(
    "Figures",
    "Economic and business visualizations",
    not missing_figures,
    f"Missing figure prefixes: {sorted(missing_figures)}",
)

print(f"Total PNG figures: {len(figure_files)}")


# ============================================================
# STAGE 2 HANDOVER REGISTER
# ============================================================

print("\n--- STAGE 2 HANDOVER ---")

handover_records = [
    (
        "Forecast target",
        "Int-kWh-I",
        "Use recorded active import energy convention",
    ),
    (
        "Prediction resolution",
        "15 minutes",
        "Preserve original interval-end-time keys",
    ),
    (
        "October prediction scope",
        "3,771,493 keys; 1,387 meters",
        "Do not generate additional submission rows",
    ),
    (
        "Forecast origin",
        "2026-10-01 00:00 IST",
        "Use only origin-available information",
    ),
    (
        "Weather features",
        "12 candidate features",
        "Test incremental value using ablation",
    ),
    (
        "Festival calendar",
        "As-of calendars available",
        "Respect event announcement and revision dates",
    ),
    (
        "September coverage",
        "Incomplete",
        "Do not interpret missing readings as zero",
    ),
    (
        "Multiplying factor",
        "Physical scaling unconfirmed",
        "Do not automatically reapply MF",
    ),
    (
        "Peak hours",
        "22, 8, 18, 7 IST",
        "Use empirical training-only peak definition",
    ),
    (
        "Primary accuracy metric",
        "WAPE",
        "Compare using identical valid evaluation keys",
    ),
    (
        "Supporting accuracy metric",
        "MAE",
        "Report in recorded target units",
    ),
    (
        "Hierarchy evaluation",
        "Feeder to system",
        "Evaluate error independently at each level",
    ),
    (
        "Forecast uncertainty",
        "Pending model development",
        "Calibrate prediction intervals on backtests",
    ),
    (
        "Fallback forecasting",
        "Synthetic logic validated",
        "Train and evaluate actual fallback methods",
    ),
    (
        "Economic impact",
        "Illustrative only",
        "Replace assumptions with validated results",
    ),
    (
        "Operator alerts",
        "Synthetic tests passed",
        "Calibrate thresholds before operational use",
    ),
    (
        "Inference performance",
        "Pending",
        "Benchmark full-month forecasting runtime",
    ),
    (
        "Data confidentiality",
        "Private challenge data",
        "Public submission repository must be code-only",
    ),
]

handover_df = pd.DataFrame(
    handover_records,
    columns=[
        "component",
        "current_finding",
        "stage2_action",
    ],
)

handover_df.to_csv(
    FINAL_DIR / "stage2_handover_register.csv",
    index=False,
)

print(handover_df.to_string(index=False))


# ============================================================
# FINAL CONSOLIDATED VALIDATION
# ============================================================

validation_df = pd.DataFrame(checks)

validation_df.to_csv(
    FINAL_DIR / "member4_final_validation.csv",
    index=False,
)

task_summary = (
    validation_df.groupby(
        ["task", "status"]
    )
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for column in ["PASS", "FAIL", "REVIEW"]:

    if column not in task_summary.columns:
        task_summary[column] = 0

task_summary["task_status"] = np.select(
    [
        task_summary["FAIL"] > 0,
        task_summary["REVIEW"] > 0,
    ],
    [
        "FAIL",
        "REVIEW",
    ],
    default="PASS",
)

task_summary.to_csv(
    FINAL_DIR / "member4_task_summary.csv",
    index=False,
)

passed = int(
    validation_df["status"].eq("PASS").sum()
)

failed = int(
    validation_df["status"].eq("FAIL").sum()
)

review = int(
    validation_df["status"].eq("REVIEW").sum()
)

final_status = (
    "FAIL"
    if failed > 0
    else "REVIEW"
    if review > 0
    else "PASS"
)


# ============================================================
# CONSOLIDATED MEMBER 4 REPORT
# ============================================================

report = f"""
# Member 4 - Consolidated Research and Analysis Report

## Consolidated validation status

Final status: {final_status}

Total checks: {len(validation_df)}

Passed: {passed}

Failed: {failed}

Manual review required: {review}

## Scope

Member 4 completed domain research, hierarchical demand
analysis, peak-demand analysis, Odisha calendar and seasonal
analysis, external-data feasibility, economic scenarios,
business modelling and operator framework design.

## Dataset and workload

Historical training records: {EXPECTED_TRAIN_RECORDS:,}

Historical validation records: {EXPECTED_VAL_RECORDS:,}

October prediction keys: {EXPECTED_TEST_RECORDS:,}

October prediction meters: {EXPECTED_TEST_FEEDERS:,}

These are previously established processed dataset counts.
The October key audit is checked in this consolidation.

## Major historical findings

The following findings are transcribed from the earlier
validated Member 4 analysis outputs.

### Hierarchy

- 5 circles.
- 20 divisions.
- 381 historically observed substations.
- 1,428 historically observed feeder meter identifiers.
- 48 monthly hierarchy reconciliation checks passed.

### Peak and load-duration analysis

- 328 reliable daily system peak events.
- 1,407 feeders contributed across reliable peak events.
- Empirical training peak hours: 22, 8, 18 and 7 IST.
- Maximum observed system coincident peak:
  10,106.72 recorded kW-equivalent.
- Peak occurred during May 2026.
- 30,719 valid adjacent system ramp pairs.

### Seasonal demand

A fixed training cohort of 934 feeder meters was used.

Relative to winter normal-day mean recorded demand:

- Summer: approximately 75.49 percent higher.
- Monsoon: approximately 73.20 percent higher.
- Post-monsoon: approximately 22.76 percent higher.

These are historical associations, not causal estimates.

### September data quality

September monthly record coverage was approximately
66.19 percent.

Only one system interval satisfied the configured
90-percent reporting coverage threshold.

September demand and peak comparisons must therefore
be interpreted with caution.

### Calendar feasibility

- 396 calendar dates across historical and forecast periods.
- 7 listed event dates in October 2026.
- 6 as-of backtest calendars.

### Weather feasibility

- Four approximate city-proxy weather locations.
- Five utility circles mapped.
- 175,392 reference hourly weather observations.
- 35,040 historical EDA hourly weather observations.
- 12 candidate forecast-safe climatology features.
- Weather features matched all October prediction keys.

Median adjusted Pearson correlations across circles:

- Cooling proxy: 0.8770.
- Mean temperature: 0.7313.
- Apparent temperature: 0.6999.
- Solar radiation: 0.4430.

Actual October weather was excluded in the previous
validated weather acquisition and analysis.

Predictive improvements from climatology remain untested.

## Economic impact framework

Four hypothetical scenarios and 45 cost sensitivity
combinations were evaluated.

Actual monetary savings have not been established.

Forecast errors are not equivalent to actual electricity
schedule deviations or regulatory settlement charges.

## Business case

Five-year customer and provider financial projections
were developed under hypothetical commercial assumptions.

Illustrative provider metrics under those assumptions:

- ROI: 21.62 percent.
- NPV: INR 485,604.56.
- Payback period: 23.08 months.

These are scenario outputs, not investment guarantees.

## Operator framework

- 14 functional requirements.
- 10 non-functional requirements.
- 11 synthetic operator scenario tests.
- 10 advisory alert definitions.
- 9 problem-specific evaluation criteria mapped.
- 11 proposed monitoring procedures.
- 10 deployment risks documented.

No live utility deployment has been tested.

No automatic grid-control actions are authorized.

## Modelling handover

Stage 2 should integrate validated feature engineering,
leakage-safe baseline forecasting, final model training,
rolling-origin backtesting, uncertainty estimation,
hierarchical evaluation and full October prediction export.

## Limitations

- September 2026 is substantially incomplete.
- A recorded zero is different from a missing observation.
- Physical multiplying-factor convention remains unconfirmed.
- Weather locations are approximate regional proxies.
- Historical climatology is not actual future weather.
- Correlation does not establish causation or forecast value.
- Economic estimates rely on hypothetical physical energy
  volumes, WAPE improvements and marginal costs.
- Production alert thresholds remain uncalibrated.
- Actual model accuracy, end-to-end inference runtime and
  live integration are outside this research validation.

## Data-use requirements

Raw and processed challenge data must remain private.

Do not publish challenge datasets or data-bearing outputs
in the public submission repository.

## Conclusion

Member 4 research consolidation status: {final_status}.

Research completion must not be confused with completion
of forecasting model development or production deployment.
"""

(
    FINAL_DIR / "member4_final_report.md"
).write_text(
    report.strip(),
    encoding="utf-8",
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n--- TASK-WISE VALIDATION SUMMARY ---")

print(
    task_summary[
        [
            "task",
            "PASS",
            "FAIL",
            "REVIEW",
            "task_status",
        ]
    ].to_string(index=False)
)

print("\n--- MEMBER 4 FINAL SUMMARY ---")

print(
    f"Deliverables inventoried: "
    f"{len(inventory_df):,}"
)

print(
    f"Validation-status reports discovered: "
    f"{len(status_df)}"
)

print(
    f"PNG visualizations: "
    f"{len(figure_files)}"
)

print(
    f"Stage 2 handover items: "
    f"{len(handover_df)}"
)

print(f"Consolidated checks: {len(validation_df)}")

print(f"Passed: {passed}")

print(f"Failed: {failed}")

print(f"Manual review required: {review}")

print(f"Final status: {final_status}")

print(f"Final deliverables: {FINAL_DIR}")

if final_status == "PASS":

    print(
        "\nMEMBER 4 RESEARCH AND ANALYSIS "
        "SUCCESSFULLY COMPLETED."
    )

elif final_status == "REVIEW":

    print(
        "\nMEMBER 4 CONSOLIDATION REQUIRES "
        "MANUAL EVIDENCE REVIEW."
    )

else:

    raise RuntimeError(
        "Member 4 final validation failed. "
        "Inspect member4_final_validation.csv."
    )