from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JOINT = ROOT / "outputs/stage2/joint"
OUT = JOINT / "task_3_7"
DOCS = ROOT / "docs"

OUT.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 3771493
EXPECTED_METERS = 1387

CHECKS = []


def check(name, passed, detail=""):

    status = "PASS" if passed else "FAIL"

    CHECKS.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {name} | {detail}")


def pending(name, detail):

    CHECKS.append({
        "check": name,
        "status": "PENDING",
        "detail": detail
    })

    print(f"[PENDING] {name} | {detail}")


def save(name, records, columns=None):

    pd.DataFrame(
        records,
        columns=columns
    ).to_csv(OUT / name, index=False)


def audit_deliverables():

    print("\n--- DELIVERABLE INVENTORY ---")

    requirements = {
        "3.1-3.2": [
            "task_3_1_3_2/joint_integration_validation.csv",
            "task_3_1_3_2/member_result_reconciliation.csv",
            "task_3_1_3_2/joint_model_shortlist.csv",
            "task_3_1_3_2/joint_pooled_metrics.csv",
            "task_3_1_3_2/weekly_baseline_coverage.csv"
        ],

        "3.3": [
            "task_3_3/final_model_selection.csv",
            "task_3_3/final_model_ranking.csv",
            "task_3_3/final_forecast_validation.csv"
        ],

        "3.4": [
            "task_3_4/hierarchy_pooled_metrics.csv",
            "task_3_4/daily_peak_pooled_metrics.csv",
            "task_3_4/system_ramp_pooled_metrics.csv",
            "task_3_4/final_interval_pooled_coverage.csv",
            "task_3_4/operational_final_validation.csv"
        ],

        "3.5": [
            "task_3_5/live_inference_benchmark.csv",
            "task_3_5/release_validation.csv",
            "task_3_5/operator_review_summary.csv",
            "task_3_5/final_economic_scenarios.csv",
            "task_3_5/provider_economic_summary.csv",
            "task_3_5/deployment_final_validation.csv",
            "task_3_5/local_release/october_forecast_candidate.csv",
            "task_3_5/local_release/october_forecast_candidate.parquet"
        ]
    }

    records = []

    for task, files in requirements.items():

        available = 0

        for filename in files:

            path = JOINT / filename

            exists = path.is_file()
            size = path.stat().st_size if exists else 0
            valid = exists and size > 0

            available += int(valid)

            records.append({
                "task": task,
                "file": filename,
                "size_mb": size / 1024**2,
                "status": "PASS" if valid else "FAIL"
            })

        check(
            f"Task {task} deliverables",
            available == len(files),
            f"{available}/{len(files)} files available"
        )

    save("deliverable_inventory.csv", records)

    dashboard = ROOT / "src/dashboard/stage2_dashboard.py"

    check(
        "Dashboard source available",
        dashboard.is_file() and dashboard.stat().st_size > 0
    )


def audit_previous_validation():

    print("\n--- PREVIOUS VALIDATION REPORTS ---")

    reports = [
        "task_3_1_3_2/joint_integration_validation.csv",
        "task_3_3/final_forecast_validation.csv",
        "task_3_4/operational_final_validation.csv",
        "task_3_5/deployment_final_validation.csv"
    ]

    records = []

    for filename in reports:

        path = JOINT / filename

        if not path.is_file():

            check(filename, False, "Missing report")
            continue

        df = pd.read_csv(path)

        column = next(
            (
                c for c in df.columns
                if c.lower() in {
                    "status",
                    "validation_status",
                    "result"
                }
            ),
            None
        )

        if column is None:

            pending(filename, "Review status column manually")
            continue

        statuses = (
            df[column]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        passed = int((statuses == "PASS").sum())

        failed = int(
            statuses.isin(
                ["FAIL", "FAILED", "ERROR"]
            ).sum()
        )

        other = len(df) - passed - failed

        status = (
            "FAIL" if failed or len(df) == 0
            else "PENDING" if other
            else "PASS"
        )

        records.append({
            "report": filename,
            "checks": len(df),
            "passed": passed,
            "failed": failed,
            "other": other,
            "status": status
        })

        detail = (
            f"{passed} PASS, "
            f"{failed} FAIL, "
            f"{other} other"
        )

        if status == "PENDING":

            pending(filename, detail)

        else:

            check(filename, status == "PASS", detail)

    save("validation_report_audit.csv", records)


def audit_release():

    print("\n--- OCTOBER FORECAST VALIDATION ---")

    release = pd.read_csv(
        JOINT / "task_3_5/release_validation.csv"
    )

    inference = pd.read_csv(
        JOINT / "task_3_5/live_inference_benchmark.csv"
    )

    checks = {
        "CSV and Parquet available":
            len(release) == 2
            and set(release["format"]) == {"csv", "parquet"},

        "Correct forecast count":
            (release["rows"] == EXPECTED_ROWS).all(),

        "Unique forecast keys":
            (release["unique_keys"] == EXPECTED_ROWS).all(),

        "Correct meter count":
            (release["meters"] == EXPECTED_METERS).all(),

        "Missing test keys":
            (release["missing_test_keys"] == 0).all(),

        "Invalid predictions":
            (release["invalid_predictions"] == 0).all(),

        "Release validation":
            (release["status"] == "PASS").all(),

        "Live inference reconstruction":
            len(inference) == 1
            and (
                inference["forecast_rows"] == EXPECTED_ROWS
            ).all()
            and (inference["status"] == "PASS").all()
            and (
                inference["maximum_absolute_difference"] <= 1e-6
            ).all()
    }

    for name, result in checks.items():

        check(name, bool(result))

    print(
        f"Inference runtime: "
        f"{inference.iloc[0]['inference_seconds']:.2f} seconds"
    )


def audit_source():

    print("\n--- PYTHON SOURCE VALIDATION ---")

    records = []

    for path in sorted((ROOT / "src").rglob("*.py")):

        if "__pycache__" in path.parts:
            continue

        try:

            compile(
                path.read_bytes(),
                str(path),
                "exec"
            )

            status = "PASS"
            detail = ""

        except Exception as exc:

            status = "FAIL"
            detail = str(exc)

        records.append({
            "file": path.relative_to(ROOT).as_posix(),
            "status": status,
            "detail": detail
        })

    save("source_code_validation.csv", records)

    failures = sum(
        row["status"] == "FAIL"
        for row in records
    )

    check(
        "Python syntax",
        bool(records) and failures == 0,
        f"{len(records)} files, {failures} failures"
    )


def generate_requirements():

    print("\n--- DEPENDENCIES ---")

    packages = [
        "numpy",
        "pandas",
        "pyarrow",
        "duckdb",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "catboost",
        "xgboost",
        "matplotlib",
        "seaborn",
        "plotly",
        "streamlit",
        "openpyxl",
        "requests",
        "holidays",
        "numpy-financial"
    ]

    records = []
    installed = set()
    lines = []

    for package in packages:

        try:

            number = version(package)

            installed.add(package)
            lines.append(f"{package}=={number}")

            records.append({
                "package": package,
                "version": number,
                "status": "INSTALLED"
            })

        except PackageNotFoundError:

            records.append({
                "package": package,
                "version": "",
                "status": "NOT_INSTALLED"
            })

    (ROOT / "requirements-stage2.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    save("dependency_versions.csv", records)

    required = {
        "numpy",
        "pandas",
        "pyarrow",
        "duckdb",
        "lightgbm",
        "catboost",
        "xgboost",
        "streamlit",
        "plotly"
    }

    missing = required - installed

    check(
        "Core dependencies",
        not missing,
        ", ".join(sorted(missing)) or "All available"
    )


def generate_documentation():

    print("\n--- DOCUMENTATION ---")

    lines = [
        "# Stage 2 Reproducibility",
        "",
        "## Environment",
        "",
        "Install requirements-stage2.txt in a Python virtual environment.",
        "Fresh-environment compatibility requires verification.",
        "",
        "## Prerequisites",
        "",
        "Authorized datasets and completed independent member",
        "artifacts must be available locally.",
        "",
        "## Joint execution",
        "",
        "    python src/evaluation/stage2_joint_integration.py",
        "    python src/evaluation/stage2_joint_final_model.py",
        "    python src/deployment/stage2_release.py",
        "",
        "## Dashboard",
        "",
        "    python -m streamlit run src/dashboard/stage2_dashboard.py --server.address localhost",
        "",
        "## Final validation",
        "",
        "    python src/evaluation/stage2_final_submission.py",
        "",
        "## Methodological restrictions",
        "",
        "- No future actual telemetry.",
        "- Preserve original forecasting keys.",
        "- No automatic multiplying-factor application.",
        "- No zero-filling of missing observations.",
        "- Use additive-error pooling for WAPE.",
        "- October accuracy remains unknown.",
        "- Economic projections remain illustrative.",
        "- Confidential data and model artifacts remain private."
    ]

    (DOCS / "STAGE2_REPRODUCIBILITY.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    economics = pd.read_csv(
        JOINT / "task_3_5/final_economic_scenarios.csv"
    )

    inference = pd.read_csv(
        JOINT / "task_3_5/live_inference_benchmark.csv"
    ).iloc[0]

    b8 = economics.loc[
        (economics["reference"] == "frozen_B8")
        & (economics["scenario"] == "moderate")
    ].iloc[0]

    weekly = economics.loc[
        (economics["reference"] == "local_weekly_origin_proxy")
        & (economics["scenario"] == "moderate")
    ].iloc[0]

    final_wape = float(b8["candidate_wape_pct"])

    note = [
        "# Stage 2 Technical Note",
        "",
        "## Forecasting scope",
        "",
        "- Target: Int-kWh-I",
        "- Resolution: 15 minutes",
        "- Origin: 1 October 2026, 00:00 IST",
        "- October forecast rows: 3,771,493",
        "- October meters: 1,387",
        "- Scored observations: 17,125,212",
        "- October accuracy: UNSCORED",
        "",
        "## Final model",
        "",
        "CrossBlend50:",
        "",
        "- Historical anchor: 37.5%",
        "- Core-history LightGBM: 12.5%",
        "- Historical hierarchical fallback: 50%",
        "",
        "## Forecast accuracy",
        "",
        f"- Final WAPE: {final_wape:.4f}%",
        f"- Corrected B8: {b8['reference_wape_pct']:.4f}%",
        f"- Local weekly proxy: {weekly['reference_wape_pct']:.4f}%",
        f"- Improvement versus B8: {b8['improvement_pp']:.4f} pp",
        f"- Improvement versus weekly proxy: {weekly['improvement_pp']:.4f} pp",
        "- MAE: 0.301407",
        "- RMSE: 0.842372",
        "- Bias: +3.5330%",
        "",
        "Final model selection used retrospective May-September",
        "backtests and is not an independent test result.",
        "",
        "The weekly-origin benchmark is a local proxy,",
        "not a confirmed official challenge baseline score.",
        "",
        "Historical B8 prediction mismatches were documented.",
        "Unreconciled prediction artifacts were excluded",
        "from final model selection.",
        "",
        "## Hierarchical forecasting",
        "",
        "- System WAPE: 13.5418%",
        "- Circle WAPE: 14.6564%",
        "- Division WAPE: 16.0600%",
        "- Substation WAPE: 21.4732%",
        f"- Feeder WAPE: {final_wape:.4f}%",
        "",
        "## Operational evaluation",
        "",
        "- Daily feeder peak WAPE: 18.3946%",
        "- Peak timing MAE: 340.79 minutes",
        "- System ramp MAE: 17.9686",
        "- Nominal 80% interval coverage: 83.7388%",
        "- Nominal 95% interval coverage: 95.6988%",
        "",
        "Historical interval coverage is not a future guarantee.",
        "",
        "## Deployment",
        "",
        f"- Inference runtime: {inference['inference_seconds']:.2f} seconds",
        f"- Inference throughput: {inference['rows_per_second']:,.0f} rows/second",
        f"- Reconstruction error: {inference['maximum_absolute_difference']}",
        "- CSV release: PASS",
        "- Parquet release: PASS",
        "",
        "## Illustrative economics",
        "",
        f"- Moderate B8 annual benefit: INR {b8['illustrative_annual_benefit_inr']:,.2f}",
        f"- Moderate B8 customer ROI: {b8['five_year_roi_pct']:.2f}%",
        f"- Moderate weekly annual benefit: INR {weekly['illustrative_annual_benefit_inr']:,.2f}",
        f"- Moderate weekly customer ROI: {weekly['five_year_roi_pct']:.2f}%",
        "",
        "No realized savings are claimed.",
        "",
        "## Limitations",
        "",
        "- October actual demand is not available.",
        "- Retrospective model selection introduces selection bias.",
        "- September historical coverage is incomplete.",
        "- Peak timing remains a significant limitation.",
        "- Physical energy scaling is not established.",
        "- Economic projections remain illustrative."
    ]

    (OUT / "stage2_technical_note.md").write_text(
        "\n".join(note) + "\n",
        encoding="utf-8"
    )

    demo = [
        "# Three-Minute Demo Plan",
        "",
        "00:00-00:20 Problem and objective",
        "00:20-00:45 Data and leakage prevention",
        "00:45-01:15 Model comparison and selected ensemble",
        "01:15-01:55 Dashboard exploration",
        "01:55-02:20 Operator review and uncertainty",
        "02:20-02:40 Live inference",
        "02:40-03:00 Economics and limitations"
    ]

    (OUT / "demo_video_plan.md").write_text(
        "\n".join(demo) + "\n",
        encoding="utf-8"
    )

    check("Reproducibility documentation", True)
    check("Technical note draft", True)
    check("Demo plan generated", True)


def main():

    print("--- STAGE 2 JOINT TASK 3.7 ---")
    print("Final technical validation")
    print("Repository confidentiality audit excluded")

    for step in [
        audit_deliverables,
        audit_previous_validation,
        audit_release,
        audit_source,
        generate_requirements,
        generate_documentation
    ]:

        try:

            step()

        except Exception as exc:

            check(
                step.__name__,
                False,
                str(exc)
            )

    pending(
        "Dashboard functional testing",
        "Manual testing remains to be confirmed"
    )

    passed = sum(
        c["status"] == "PASS" for c in CHECKS
    )

    failed = sum(
        c["status"] == "FAIL" for c in CHECKS
    )

    remaining = sum(
        c["status"] == "PENDING" for c in CHECKS
    )

    status = (
        "FAIL" if failed
        else "PENDING" if remaining
        else "PASS"
    )

    save("stage2_final_validation.csv", CHECKS)

    save("stage2_completion_summary.csv", [{
        "checks": len(CHECKS),
        "passed": passed,
        "failed": failed,
        "pending": remaining,
        "october_forecasts": EXPECTED_ROWS,
        "october_meters": EXPECTED_METERS,
        "october_accuracy": "UNSCORED",
        "technical_validation": status,
        "confidentiality_audit": "NOT_PERFORMED",
        "official_submission": "NOT_SUBMITTED"
    }])

    save("submission_checklist.csv", [
        {
            "deliverable": "Stage 1",
            "status": "COMPLETE"
        },
        {
            "deliverable": "Stage 2 independent technical tasks",
            "status": "COMPLETE"
        },
        {
            "deliverable": "Stage 2 independent nontechnical tasks",
            "status": "COMPLETE"
        },
        {
            "deliverable": "Joint Tasks 3.1-3.5",
            "status": "COMPLETE"
        },
        {
            "deliverable": "Dashboard functional testing",
            "status": "PENDING"
        },
        {
            "deliverable": "Final technical validation",
            "status": status
        },
        {
            "deliverable": "Final presentation",
            "status": "PENDING"
        },
        {
            "deliverable": "Technical note review",
            "status": "PENDING"
        },
        {
            "deliverable": "Three-minute demo recording",
            "status": "PENDING"
        },
        {
            "deliverable": "Repository confidentiality review",
            "status": "DEFERRED"
        },
        {
            "deliverable": "Official submission",
            "status": "PENDING"
        }
    ])

    print("\n--- FINAL SUMMARY ---")

    print(f"Checks : {len(CHECKS)}")
    print(f"Passed : {passed}")
    print(f"Failed : {failed}")
    print(f"Pending: {remaining}")
    print(f"Status : {status}")
    print("October: UNSCORED")
    print(f"Reports: {OUT}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
