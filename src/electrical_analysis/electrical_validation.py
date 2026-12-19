
"""
Task 3.10 — Final Electrical Validation and Recommendations

Consolidates previously generated electrical analysis reports.
Does not modify the processed datasets or read the full Parquet data.
"""

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_REPORTS = {
    "electrical": "electrical_parameter_statistics.csv",
    "voltage": "voltage_current_summary.csv",
    "mf": "mf_analysis.csv",
    "power": "power_consistency_summary.csv",
    "pf": "power_factor_summary.csv",
    "health": "electrical_health_summary.csv",
    "outage": "outage_summary.csv",
    "anomaly": "electrical_anomaly_summary.csv",
    "profile": "feeder_electrical_profile.csv",
    "train_profile": "train_feeder_electrical_profile.csv",
    "val_profile": "val_feeder_electrical_profile.csv",
    "coverage": "test_profile_coverage_summary.csv",
    "profile_change": "feeder_profile_change_summary.csv",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Final electrical validation and recommendations"
    )

    parser.add_argument(
        "--statistics-dir",
        default="outputs/electrical_analysis/statistics"
    )

    parser.add_argument(
        "--report-dir",
        default="outputs/electrical_analysis/reports"
    )

    return parser.parse_args()


def load_reports(directory):

    reports = {}
    missing = []

    print("\n--- LOADING ELECTRICAL REPORTS ---")

    for key, filename in REQUIRED_REPORTS.items():

        path = directory / filename

        if not path.exists():
            missing.append(filename)
            print(f"Missing: {filename}")
            continue

        reports[key] = pd.read_csv(path)

        print(
            f"Loaded {filename}: "
            f"{len(reports[key]):,} rows"
        )

    if missing:
        raise FileNotFoundError(
            "Required reports are missing:\n"
            + "\n".join(missing)
        )

    return reports


def get_value(df, split, column):

    if "dataset_split" not in df.columns:
        raise KeyError("dataset_split column missing")

    rows = df[
        df["dataset_split"].astype(str).str.lower() == split
    ]

    if len(rows) != 1:
        raise ValueError(
            f"Expected one row for {split}, "
            f"found {len(rows)}"
        )

    return float(rows.iloc[0][column])


def run_validation(reports):

    checks = []

    def check(name, expected, observed, split="all"):

        passed = abs(float(expected) - float(observed)) < 1e-6

        checks.append({
            "dataset_split": split,
            "validation_check": name,
            "expected": expected,
            "observed": observed,
            "status": "PASS" if passed else "FAIL"
        })

    for split in ["train", "val"]:

        voltage = reports["voltage"]
        power = reports["power"]
        outage = reports["outage"]
        anomaly = reports["anomaly"]

        total = get_value(power, split, "total_rows")

        # Cross-task row-count consistency
        for name, df in [
            ("Voltage/current", voltage),
            ("Outage", outage),
            ("Anomaly", anomaly),
        ]:
            check(
                f"{name} row-count agreement",
                total,
                get_value(df, split, "total_rows"),
                split
            )

        # Suspected outage agreement
        outage_count = get_value(
            outage, split, "suspected_outage_rows"
        )

        check(
            "Power consistency vs outage classification",
            outage_count,
            get_value(
                power,
                split,
                "all_energy_voltage_current_zero"
            ),
            split
        )

        check(
            "Anomaly vs outage classification",
            outage_count,
            get_value(
                anomaly, split, "suspected_outage"
            ),
            split
        )

        # Positive energy with zero current
        check(
            "Zero-current energy consistency",
            get_value(
                power, split,
                "positive_energy_zero_current"
            ),
            get_value(
                anomaly, split,
                "positive_energy_zero_current"
            ),
            split
        )

        # Positive energy with zero voltage
        check(
            "Zero-voltage energy consistency",
            get_value(
                power, split,
                "positive_energy_zero_voltage"
            ),
            get_value(
                anomaly, split,
                "positive_energy_zero_voltage"
            ),
            split
        )

        # Active energy must not exceed apparent energy
        check(
            "Material import energy exceedance",
            0,
            get_value(
                power, split,
                "material_import_exceedance"
            ),
            split
        )

        check(
            "Material export energy exceedance",
            0,
            get_value(
                power, split,
                "material_export_exceedance"
            ),
            split
        )

        # Target quality
        check(
            "Invalid forecasting target",
            0,
            get_value(
                anomaly, split, "invalid_target"
            ),
            split
        )

        # Review flag partition consistency
        flagged = get_value(
            anomaly, split,
            "rows_with_any_review_flag"
        )

        unflagged = get_value(
            anomaly, split,
            "rows_without_review_flags"
        )

        check(
            "Anomaly partition completeness",
            total,
            flagged + unflagged,
            split
        )

        # Feeder profile coverage
        profile_key = f"{split}_profile"

        check(
            "Feeder profile count",
            get_value(
                outage, split, "total_feeders"
            ),
            len(reports[profile_key]),
            split
        )

    # Combined profile consistency
    check(
        "Combined feeder profile count",
        len(reports["train_profile"])
        + len(reports["val_profile"]),
        len(reports["profile"])
    )

    result = pd.DataFrame(checks)

    print("\n--- CROSS-TASK VALIDATION ---")
    print(result.to_string(index=False))

    return result


def create_cleaning_rules():

    rules = [
        (
            "DQ01",
            "Negative or non-finite target",
            "Mark invalid and investigate before training",
            "Data quality"
        ),
        (
            "DQ02",
            "Missing electrical measurement",
            "Preserve target; handle affected feature separately",
            "Data quality"
        ),
        (
            "DQ03",
            "Active energy greater than apparent energy",
            "Flag physical inconsistency and investigate",
            "Consistency"
        ),
        (
            "DQ04",
            "Positive energy with all phase currents zero",
            "Retain target and flag for review",
            "Consistency"
        ),
        (
            "DQ05",
            "Positive energy with all phase voltages zero",
            "Retain target pending investigation",
            "Consistency"
        ),
        (
            "DQ06",
            "All energy, voltage and current values zero",
            "Mark suspected outage; preserve observed zero",
            "Outage"
        ),
        (
            "DQ07",
            "Absent timestamp or missing interval",
            "Represent as missing observation, not zero demand",
            "Missingness"
        ),
        (
            "DQ08",
            "Zero import energy with energized feeder",
            "Preserve as a potentially genuine operating condition",
            "Operating condition"
        ),
        (
            "DQ09",
            "High demand relative to historical feeder demand",
            "Preserve peak unless independently invalidated",
            "Peak demand"
        ),
        (
            "DQ10",
            "Apparent energy equal to zero",
            "Keep derived power factor undefined",
            "Feature quality"
        ),
        (
            "DQ11",
            "High THD or phase imbalance",
            "Flag for review; do not automatically delete",
            "Electrical health"
        ),
        (
            "DQ12",
            "Unusual THD values such as 254 or 255",
            "Flag possible reporting issue pending confirmation",
            "Meter reporting"
        ),
        (
            "DQ13",
            "CSQ equal to 99",
            "Flag possible special meter code; verify meaning",
            "Meter reporting"
        ),
        (
            "DQ14",
            "Zero terminal temperature",
            "Retain and evaluate together with outage indicators",
            "Meter reporting"
        ),
        (
            "DQ15",
            "Positive import and export in same interval",
            "Preserve both directional measurements",
            "Energy direction"
        ),
        (
            "DQ16",
            "Net export",
            "Retain as a contextual operating condition",
            "Energy direction"
        ),
        (
            "DQ17",
            "Unknown multiplying-factor interpretation",
            "Keep forecasting target on original recorded scale",
            "Scaling"
        ),
        (
            "DQ18",
            "Undefined historical feeder statistic",
            "Preserve missingness indicator and use suitable fallback",
            "Feature quality"
        )
    ]

    return pd.DataFrame(
        rules,
        columns=[
            "rule_id",
            "condition",
            "recommended_action",
            "category"
        ]
    )


def create_feature_recommendations():

    features = [
        (
            "Historical import energy lags",
            "Historical",
            "High",
            "Use observations available before prediction cutoff"
        ),
        (
            "Historical rolling mean demand",
            "Historical",
            "High",
            "Use past-only windows"
        ),
        (
            "Historical rolling maximum demand",
            "Historical",
            "High",
            "Preserve genuine demand peaks"
        ),
        (
            "Historical demand variability",
            "Historical",
            "High",
            "Calculate using past observations"
        ),
        (
            "Historical feeder mean demand",
            "Historical",
            "High",
            "Use expanding or cutoff-specific statistics"
        ),
        (
            "Historical feeder demand category",
            "Historical",
            "High",
            "Learn category thresholds from available training history"
        ),
        (
            "Historical missing interval rate",
            "Historical",
            "High",
            "Separate from observed zero readings"
        ),
        (
            "Historical suspected outage rate",
            "Historical",
            "High",
            "Use only past outage indicators"
        ),
        (
            "Historical zero-demand rate",
            "Historical",
            "High",
            "Use past observed target values"
        ),
        (
            "Historical mean import power factor",
            "Historical",
            "Medium",
            "Exclude undefined PF values"
        ),
        (
            "Historical energy-weighted power factor",
            "Historical",
            "Medium",
            "Use past active and apparent energy sums"
        ),
        (
            "Historical mean voltage",
            "Historical",
            "Medium",
            "Use past voltage observations only"
        ),
        (
            "Historical mean current",
            "Historical",
            "Medium",
            "Use past measurements; scaling remains uncertain"
        ),
        (
            "Historical phase imbalance",
            "Historical",
            "Medium",
            "Use past valid phase measurements"
        ),
        (
            "Historical electrical anomaly rate",
            "Historical",
            "Medium",
            "Use past review flags, not current interval flags"
        ),
        (
            "Historical terminal temperature",
            "Historical",
            "Low",
            "Treat outage-associated zeros separately"
        ),
        (
            "Historical THD statistics",
            "Historical",
            "Low",
            "High zero prevalence; evaluate usefulness experimentally"
        ),
        (
            "Historical CSQ statistics",
            "Historical",
            "Low",
            "Evaluate missingness and special reporting values"
        ),
        (
            "Historical export power factor",
            "Historical",
            "Low",
            "Very sparse availability across feeders"
        ),
        (
            "Multiplying factor",
            "Static metadata",
            "Candidate",
            "Test as feature, never automatically scale target"
        ),
        (
            "Circle",
            "Static metadata",
            "High",
            "Available for test feeders"
        ),
        (
            "Division",
            "Static metadata",
            "High",
            "Available for test feeders"
        ),
        (
            "Substation",
            "Static metadata",
            "High",
            "Useful for feeder grouping and cold-start fallback"
        ),
        (
            "Calendar features",
            "Known future",
            "High",
            "Derive from prediction timestamps"
        ),
        (
            "Same-interval voltage and current",
            "Unavailable",
            "Do not use",
            "Withheld from test dataset"
        ),
        (
            "Same-interval power factor",
            "Unavailable",
            "Do not use",
            "Requires withheld electrical measurements"
        ),
        (
            "Same-interval outage or anomaly flag",
            "Unavailable",
            "Do not use",
            "Requires measurements unavailable at forecast time"
        ),
        (
            "Same-interval apparent or reactive energy",
            "Unavailable",
            "Do not use",
            "Withheld from test dataset"
        ),
        (
            "Full-training feeder profile on earlier training rows",
            "Leakage risk",
            "Do not use",
            "Recalculate using information available at each cutoff"
        ),
    ]

    return pd.DataFrame(
        features,
        columns=[
            "feature",
            "availability",
            "priority",
            "implementation_note"
        ]
    )


def markdown_table(df):

    if df.empty:
        return "No available records."

    def format_value(value):

        if pd.isna(value):
            return "NA"

        if isinstance(value, float):
            return f"{value:.6g}"

        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(col) for col in df.columns]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |"
    ]

    for row in df.itertuples(index=False, name=None):

        lines.append(
            "| "
            + " | ".join(format_value(value) for value in row)
            + " |"
        )

    return "\n".join(lines)


def create_key_findings(reports):

    findings = []

    metrics = [
        ("power", "total_rows", "Total observations"),
        (
            "power",
            "mean_active_power_import",
            "Mean recorded import power (kW)"
        ),
        (
            "power",
            "positive_energy_zero_current_pct",
            "Positive energy with zero current (%)"
        ),
        (
            "voltage",
            "mean_voltage",
            "Mean voltage (V)"
        ),
        (
            "voltage",
            "mean_voltage_imbalance",
            "Mean voltage magnitude imbalance (%)"
        ),
        (
            "voltage",
            "mean_current_imbalance",
            "Mean current magnitude imbalance (%)"
        ),
        (
            "outage",
            "suspected_outage_pct",
            "Suspected outage observations (%)"
        ),
        (
            "outage",
            "suspected_outage_events",
            "Suspected outage events"
        ),
        (
            "outage",
            "median_event_minutes",
            "Median suspected outage duration (minutes)"
        ),
        (
            "outage",
            "internal_missing_pct",
            "Internal missing intervals (%)"
        ),
        (
            "anomaly",
            "review_flagged_pct",
            "Observations with review flags (%)"
        ),
        (
            "anomaly",
            "invalid_target",
            "Invalid target observations"
        ),
    ]

    for report, column, label in metrics:

        train = get_value(
            reports[report], "train", column
        )

        val = get_value(
            reports[report], "val", column
        )

        findings.append({
            "metric": label,
            "train": train,
            "validation": val,
            "validation_minus_train": val - train
        })

    return pd.DataFrame(findings)


def create_scaling_report(reports, report_dir):

    mf = reports["mf"]

    report = [
        "# Electrical Scaling Recommendation",
        "",
        "## Final forecasting scale",
        "",
        "The target variable is `Int-kWh-I`.",
        "",
        "Forecast the original recorded target values.",
        "Do not multiply or divide target values by the "
        "multiplying factor.",
        "",
        "This follows the supplied challenge Data Guide.",
        "",
        "## Recorded interval power",
        "",
        "The interval duration is 15 minutes or 0.25 hours.",
        "",
        "- Recorded average active power = kWh / 0.25.",
        "- Recorded average apparent power = kVAh / 0.25.",
        "- Import power factor = import kWh / import kVAh, "
        "when apparent energy is positive.",
        "",
        "These calculations do not independently establish "
        "the absolute primary-side feeder load.",
        "",
        "## Multiplying-factor analysis",
        "",
        "The following rows are reproduced from the existing "
        "multiplying-factor analysis summary.",
        "",
        f"Summary rows available: {len(mf)}.",
        "",
        markdown_table(mf.head(20)),
        "",
        "The complete multiplying-factor summary is retained "
        "in the statistics directory.",
        "",
        "## Interpretation limitations",
        "",
        "- Agreement between energy and voltage-current "
        "estimates does not prove absolute physical scaling.",
        "- Utility confirmation is required before converting "
        "recorded energy into primary-side feeder energy.",
        "- The multiplying factor may be evaluated as a static "
        "model feature without changing the target.",
        "- Any MF-specific physical interpretation must be "
        "reviewed against the underlying analysis results.",
    ]

    path = report_dir / "scaling_recommendation.md"

    path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    return path


def create_final_report(
    reports,
    validation,
    findings,
    cleaning,
    features,
    report_dir
):

    passed = int(
        (validation["status"] == "PASS").sum()
    )

    failed = int(
        (validation["status"] == "FAIL").sum()
    )

    total_rows = (
        get_value(reports["power"], "train", "total_rows")
        + get_value(reports["power"], "val", "total_rows")
    )

    profile_count = len(reports["profile"])
    profile_columns = len(reports["profile"].columns)

    status = (
        "All implemented cross-task checks passed."
        if failed == 0
        else "One or more cross-task checks require investigation."
    )

    sections = [
        "# Final Electrical Data Validation Report",
        "",
        "## 1. Objective",
        "",
        "Evaluate historical electrical measurements, identify "
        "physical inconsistencies and operating conditions, "
        "and prepare recommendations for demand forecasting.",
        "",
        "## 2. Scope",
        "",
        f"- Historical observations: {total_rows:,.0f}",
        f"- Combined feeder-split profiles: {profile_count:,}",
        f"- Consolidated profile columns: {profile_columns}",
        "- Train and validation electrical measurements analysed.",
        "- Test used only for historical feeder coverage.",
        "- No withheld test electrical measurements used.",
        "",
        "## 3. Cross-task validation",
        "",
        f"- Total checks: {len(validation)}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        "",
        status,
        "",
        markdown_table(validation),
        "",
        "## 4. Key electrical findings",
        "",
        markdown_table(findings),
        "",
        "## 5. Physical consistency",
        "",
        "Active and apparent energy comparisons are included "
        "in the cross-task validation.",
        "",
        "Positive energy with zero current or voltage is "
        "flagged for review rather than automatically deleted.",
        "",
        "Voltage magnitude and current magnitude imbalance "
        "are screening indicators, not formal sequence-component "
        "imbalance measurements.",
        "",
        "## 6. Energy scaling",
        "",
        "Retain Int-kWh-I on its original recorded scale.",
        "",
        "The multiplying factor must not be automatically "
        "applied to the forecasting target.",
        "",
        "See scaling_recommendation.md for details.",
        "",
        "## 7. Power factor",
        "",
        "Power factor is derived from recorded active and "
        "apparent energy.",
        "",
        "Zero apparent energy results in undefined PF, "
        "not automatically zero PF.",
        "",
        "Historical import PF is a candidate feature. "
        "Export PF is sparse and should have lower priority.",
        "",
        "## 8. Outages and missingness",
        "",
        "Suspected outages are identified from joint zero "
        "energy, voltage and current observations.",
        "",
        "A suspected outage is not a confirmed utility outage.",
        "",
        "Missing timestamps must be distinguished from "
        "observed zero demand.",
        "",
        "## 9. Electrical anomalies",
        "",
        "Electrical review flags do not imply corruption.",
        "",
        "Operating anomalies and genuine demand peaks should "
        "be retained unless independent evidence supports removal.",
        "",
        "## 10. Matched feeder changes",
        "",
        markdown_table(reports["profile_change"]),
        "",
        "## 11. Test feeder historical coverage",
        "",
        markdown_table(reports["coverage"]),
        "",
        "### Cold-start recommendation",
        "",
        "Use training history when available.",
        "",
        "Validation-period history may be used for the final "
        "October forecast only after validation evaluation and "
        "if permitted by the challenge.",
        "",
        "For feeders with no historical observations, use "
        "metadata-based fallback profiles, such as:",
        "",
        "- Substation-level historical demand patterns.",
        "- Division-level historical demand patterns.",
        "- Circle-level historical demand patterns.",
        "- Global historical demand patterns as the final fallback.",
        "",
        "## 12. Recommended cleaning policy",
        "",
        markdown_table(cleaning),
        "",
        "## 13. Forecasting feature recommendations",
        "",
        markdown_table(features),
        "",
        "## 14. Leakage prevention",
        "",
        "- Do not use same-interval withheld electrical readings.",
        "- Do not use future target values.",
        "- Calculate historical features relative to each "
        "forecast origin.",
        "- Learn thresholds from available past data only.",
        "- During multi-step forecasting, unavailable future "
        "lags must not be populated with actual future observations.",
        "",
        "## 15. Limitations",
        "",
        "- Screening thresholds are exploratory, not certified "
        "regulatory compliance limits.",
        "- Meter scaling and unusual reporting codes require "
        "utility confirmation.",
        "- Suspected outages are inferred from observations.",
        "- Cross-task agreement does not prove meter accuracy.",
        "- Feature priorities require confirmation through "
        "time-based modelling experiments.",
        "- This script recommends cleaning rules but does not "
        "modify the processed datasets.",
        "",
        "## 16. Conclusion",
        "",
        "Historical electrical analysis is consolidated into "
        "a reproducible feeder-level assessment.",
        "",
        "The forecasting pipeline should prioritize preservation "
        "of valid demand observations, temporal leakage prevention, "
        "historical feature availability and cold-start handling.",
    ]

    path = report_dir / "electrical_validation_report.md"

    path.write_text(
        "\n".join(sections),
        encoding="utf-8"
    )

    return path


def main():

    args = parse_args()

    statistics_dir = Path(args.statistics_dir)
    report_dir = Path(args.report_dir)

    report_dir.mkdir(parents=True, exist_ok=True)

    reports = load_reports(statistics_dir)

    validation = run_validation(reports)

    findings = create_key_findings(reports)

    cleaning = create_cleaning_rules()

    features = create_feature_recommendations()

    print("\n--- KEY ELECTRICAL FINDINGS ---")
    print(findings.to_string(index=False))

    validation_path = (
        report_dir / "electrical_validation_checks.csv"
    )

    findings_path = (
        report_dir / "electrical_key_findings.csv"
    )

    cleaning_path = (
        report_dir / "electrical_cleaning_rules.csv"
    )

    feature_path = (
        report_dir / "electrical_feature_recommendations.csv"
    )

    validation.to_csv(validation_path, index=False)
    findings.to_csv(findings_path, index=False)
    cleaning.to_csv(cleaning_path, index=False)
    features.to_csv(feature_path, index=False)

    scaling_path = create_scaling_report(
        reports, report_dir
    )

    report_path = create_final_report(
        reports,
        validation,
        findings,
        cleaning,
        features,
        report_dir
    )

    passed = int(
        (validation["status"] == "PASS").sum()
    )

    failed = int(
        (validation["status"] == "FAIL").sum()
    )

    print("\n--- FINAL VALIDATION SUMMARY ---")
    print(f"Reports loaded: {len(reports)}")
    print(f"Validation checks: {len(validation)}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {failed}")
    print(f"Cleaning rules: {len(cleaning)}")
    print(f"Feature recommendations: {len(features)}")

    print("\n--- OUTPUT FILES ---")

    for path in [
        validation_path,
        findings_path,
        cleaning_path,
        feature_path,
        scaling_path,
        report_path
    ]:
        print(path)

    if failed:
        print(
            "\nTask 3.10 generated reports, but "
            "validation failures require investigation."
        )
        raise SystemExit(1)

    print("\nTask 3.10 completed successfully.")


if __name__ == "__main__":
    main()
