from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


ROOT = Path(__file__).resolve().parents[2]

STAGE2 = ROOT / "outputs/stage2"
BATCH1 = STAGE2 / "supplementary/batch_1"
JOINT = STAGE2 / "joint"

OUT = STAGE2 / "supplementary/batch_2"
OUT.mkdir(parents=True, exist_ok=True)

CHECKS = []

NAVY = colors.HexColor("#14283C")
TEAL = colors.HexColor("#0F766E")
SLATE = colors.HexColor("#526579")
LIGHT = colors.HexColor("#EDF5F5")
BORDER = colors.HexColor("#D7E1E8")

WIDTH = A4[0] - 96


# ============================================================
# UTILITIES
# ============================================================

def read_report(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Empty report: {path}")

    return df


def row_for(df, **conditions):

    result = df.copy()

    for column, value in conditions.items():

        result = result.loc[
            result[column] == value
        ]

    if len(result) != 1:

        raise ValueError(
            f"Expected one record, received {len(result)}: "
            f"{conditions}"
        )

    return result.iloc[0]


def check(name, result, detail=""):

    status = "PASS" if bool(result) else "FAIL"

    CHECKS.append({
        "task": "S2.5",
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {name} | {detail}")


def close(a, b, tolerance=1e-5):

    return np.isclose(
        float(a),
        float(b),
        atol=tolerance,
        rtol=0
    )


# ============================================================
# LOAD VALIDATED EVIDENCE
# ============================================================

def load_evidence():

    print("\n--- LOADING VALIDATED EVIDENCE ---")

    files = {
        "batch_summary":
            BATCH1 / "supplementary_batch_1_summary.csv",

        "benchmark":
            BATCH1 / "benchmark_improvement_reconciliation.csv",

        "ranking":
            JOINT / "task_3_3/final_model_ranking.csv",

        "discrepancy":
            BATCH1 / "B8_discrepancy_disclosure.csv",

        "near_tie":
            BATCH1 / "final_model_near_tie.csv",

        "weights":
            BATCH1 / "final_ensemble_architecture.csv",

        "cold":
            BATCH1 / "cold_start_period_disclosure.csv",

        "protection":
            BATCH1 / "missing_data_protection_comparison.csv",

        "economic":
            BATCH1 / "final_economic_reconciliation.csv",

        "provider":
            BATCH1 / "provider_economic_reconciliation.csv",

        "disclosures":
            BATCH1 / "final_disclosure_register.csv",

        "inference":
            JOINT / "task_3_5/live_inference_benchmark.csv",

        "release":
            JOINT / "task_3_5/release_validation.csv",

        "completion":
            JOINT / "task_3_7/stage2_completion_summary.csv"
    }

    evidence = {}

    for name, path in files.items():

        evidence[name] = read_report(path)

        check(
            f"Evidence: {name}",
            True,
            f"{len(evidence[name])} records"
        )

    return evidence


# ============================================================
# SOURCE VALIDATION
# ============================================================

def validate_evidence(e):

    print("\n--- SOURCE CONSISTENCY VALIDATION ---")

    summary = row_for(
        e["batch_summary"],
        batch=1
    )

    check(
        "Supplementary Batch 1 completed",
        summary["status"] == "COMPLETE"
        and int(summary["completed_tasks"]) == 4
        and int(summary["failed"]) == 0,
        f"{summary['passed']} checks passed"
    )

    final = row_for(
        e["ranking"],
        model="cross_blend_50"
    )

    b8 = row_for(
        e["benchmark"],
        reference="Frozen corrected B8"
    )

    weekly = row_for(
        e["benchmark"],
        reference="Local weekly-origin proxy"
    )

    check(
        "Selected model consistency",
        close(
            final["wape_pct"],
            b8["candidate_wape_pct"]
        )
        and close(
            final["wape_pct"],
            weekly["candidate_wape_pct"]
        )
    )

    check(
        "Baseline improvement arithmetic",
        close(
            b8["reference_wape_pct"]
            - b8["candidate_wape_pct"],
            b8["improvement_pp"]
        )
    )

    check(
        "Weekly improvement arithmetic",
        close(
            weekly["reference_wape_pct"]
            - weekly["candidate_wape_pct"],
            weekly["improvement_pp"]
        )
    )

    check(
        "Ensemble weights sum to one",
        close(e["weights"]["weight"].sum(), 1)
    )

    check(
        "B8 discrepancy remains disclosed",
        e["discrepancy"].iloc[0]["artifact_status"]
        == "UNRECONCILED"
    )

    check(
        "No statistical significance claim",
        e["near_tie"].iloc[0]["statistical_significance"]
        == "NOT_ESTABLISHED"
    )

    check(
        "October remains unscored",
        (
            e["benchmark"]["october_accuracy"]
            == "UNSCORED"
        ).all()
    )

    check(
        "Economic results illustrative",
        (
            e["economic"]["result_type"]
            == "illustrative_not_realized"
        ).all()
        and (
            e["provider"]["result_type"]
            == "illustrative_not_realized"
        ).all()
    )

    check(
        "Disclosure coverage",
        len(e["disclosures"]) >= 15,
        f"{len(e['disclosures'])} disclosures"
    )

    check(
        "October release validated",
        len(e["release"]) == 2
        and (
            e["release"]["unique_keys"] == 3_771_493
        ).all()
        and (
            e["release"]["meters"] == 1_387
        ).all()
        and (
            e["release"]["missing_test_keys"] == 0
        ).all()
        and (
            e["release"]["invalid_predictions"] == 0
        ).all()
        and (
            e["release"]["status"] == "PASS"
        ).all()
    )

    return final, b8, weekly


# ============================================================
# PDF DESIGN
# ============================================================

def create_styles():

    return {

        "title": ParagraphStyle(
            "Title",
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=30,
            textColor=NAVY,
            spaceAfter=12
        ),

        "subtitle": ParagraphStyle(
            "Subtitle",
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=SLATE,
            spaceAfter=12
        ),

        "heading": ParagraphStyle(
            "Heading",
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=TEAL,
            spaceBefore=10,
            spaceAfter=7
        ),

        "body": ParagraphStyle(
            "Body",
            fontName="Helvetica",
            fontSize=9.8,
            leading=13.5,
            textColor=NAVY,
            spaceAfter=7
        ),

        "small": ParagraphStyle(
            "Small",
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            textColor=NAVY
        ),

        "header": ParagraphStyle(
            "Header",
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.white
        )
    }


STYLES = create_styles()


def paragraph(text, style="body"):

    return Paragraph(text, STYLES[style])


def make_table(headers, rows, ratios):

    widths = [
        WIDTH * ratio
        for ratio in ratios
    ]

    data = [
        [
            paragraph(
                escape(str(text)),
                "header"
            )
            for text in headers
        ]
    ]

    for row in rows:

        data.append([
            paragraph(
                escape(str(text)),
                "small"
            )
            for text in row
        ])

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT"
    )

    table.setStyle(TableStyle([
        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            NAVY
        ),
        (
            "ROWBACKGROUNDS",
            (0, 1),
            (-1, -1),
            [colors.white, LIGHT]
        ),
        (
            "VALIGN",
            (0, 0),
            (-1, -1),
            "TOP"
        ),
        (
            "TOPPADDING",
            (0, 0),
            (-1, -1),
            5
        ),
        (
            "BOTTOMPADDING",
            (0, 0),
            (-1, -1),
            5
        ),
        (
            "LEFTPADDING",
            (0, 0),
            (-1, -1),
            6
        ),
        (
            "RIGHTPADDING",
            (0, 0),
            (-1, -1),
            6
        ),
        (
            "LINEBELOW",
            (0, -1),
            (-1, -1),
            0.5,
            BORDER
        )
    ]))

    return table


def footer(canvas, doc):

    canvas.saveState()

    page_width, _ = A4

    canvas.setStrokeColor(BORDER)

    canvas.line(
        48,
        40,
        page_width - 48,
        40
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)

    canvas.drawString(
        48,
        25,
        "GridSense | Stage 2 technical note"
    )

    canvas.drawRightString(
        page_width - 48,
        25,
        f"Page {doc.page}"
    )

    canvas.restoreState()


# ============================================================
# GENERATE FINAL TECHNICAL NOTE
# ============================================================

def generate_technical_note(e, final, b8, weekly):

    print("\n--- GENERATING TECHNICAL NOTE ---")

    final_wape = float(final["wape_pct"])

    b8_wape = float(b8["reference_wape_pct"])

    weekly_wape = float(
        weekly["reference_wape_pct"]
    )

    inference = e["inference"].iloc[0]

    discrepancy = e["discrepancy"].iloc[0]

    near_tie = e["near_tie"].iloc[0]

    historical_cold = row_for(
        e["cold"],
        period="May-September 2026"
    )

    october_cold = row_for(
        e["cold"],
        period="October 2026"
    )

    guarded = row_for(
        e["protection"],
        scenario="slot_block_25",
        candidate_model="XGBoostGuarded"
    )

    fallback = row_for(
        e["protection"],
        scenario="slot_block_25",
        candidate_model="StressHistoricalFallback"
    )

    provider = e["provider"].iloc[0]

    story = []

    # ========================================================
    # PAGE 1 - PROBLEM, DATA AND METHODOLOGY
    # ========================================================

    story.append(paragraph(
        "GridSense",
        "title"
    ))

    story.append(paragraph(
        "Feeder-level energy demand forecasting for grid balancing",
        "subtitle"
    ))

    story.append(paragraph(
        "<b>Stage 2 | Technical Note | Problem 1</b>"
    ))

    story.append(paragraph(
        "1. Problem and proposed solution",
        "heading"
    ))

    story.append(paragraph(
        "GridSense produces quarter-hour feeder demand forecasts "
        "using support-aware historical profiles, machine learning "
        "and hierarchical fallback. The system includes forecast "
        "uncertainty, operational review, benchmark comparison "
        "and a local decision-support dashboard."
    ))

    story.append(make_table(
        ["Forecasting specification", "Value"],
        [
            ["Target", "Int-kWh-I"],
            ["Frequency", "15 minutes"],
            ["Forecast origin", "1 October 2026, 00:00 IST"],
            ["October supplied keys", "3,771,493"],
            ["October meters", "1,387"],
            ["Development period", "May-July 2026"],
            ["Inspected validation", "August-September 2026"],
            ["Total scored observations", "17,125,212"],
            ["October ground truth", "Withheld and unscored"]
        ],
        [0.48, 0.52]
    ))

    story.append(paragraph(
        "2. Data and leakage prevention",
        "heading"
    ))

    story.append(paragraph(
        "Twelve cutoff-safe monthly feature datasets contain "
        "41,655,364 rows. Features include historical demand, "
        "calendar information, geographical profiles, historical "
        "electrical signals, climatology and support indicators. "
        "Forecasts use only origin-available information. "
        "Original interval-end keys are preserved; calendar "
        "slots are derived from interval start."
    ))

    story.append(paragraph(
        "Missing readings are not interpreted as zero. "
        "Future actual telemetry and actual future weather "
        "are excluded. The multiplying factor is not "
        "automatically reapplied."
    ))

    story.append(paragraph(
        "3. Experimental protocol",
        "heading"
    ))

    story.append(paragraph(
        "Chronological monthly forecasting folds compare "
        "statistical baselines, CatBoost, XGBoost and LightGBM. "
        "The experiments include residual targets, log-ratio "
        "targets, objective functions, feature ablation, "
        "seasonal correction and hyperparameter alternatives. "
        "Local training samples were capped at 400,000 or "
        "750,000 observations according to the experiment."
    ))

    story.append(PageBreak())

    # ========================================================
    # PAGE 2 - FINAL MODEL AND ACCURACY
    # ========================================================

    story.append(paragraph(
        "4. Final forecasting model",
        "heading"
    ))

    story.append(paragraph(
        "<b>CrossBlend50</b> combines the selected historical "
        "anchor, core-history LightGBM and independent "
        "hierarchical historical fallback."
    ))

    story.append(make_table(
        ["Component", "Weight"],
        [
            [
                row["component"],
                f"{row['weight_pct']:.1f}%"
            ]
            for _, row in e["weights"].iterrows()
        ],
        [0.72, 0.28]
    ))

    story.append(Spacer(1, 7))

    story.append(paragraph(
        "The core-history configuration uses 138 features, "
        "compared with 270 inputs in the full anchor-aware "
        "LightGBM model. Standalone tree regressors did not "
        "beat the corrected B8 baseline overall. Historical "
        "anchors and conservative blending provided stronger "
        "retrospective generalisation."
    ))

    story.append(paragraph(
        "5. Forecast accuracy",
        "heading"
    ))

    story.append(make_table(
        ["Model / benchmark", "Pooled WAPE"],
        [
            ["Local weekly-origin proxy",
             f"{weekly_wape:.4f}%"],

            ["Frozen corrected B8",
             f"{b8_wape:.4f}%"],

            ["CatBoost", "27.0373%"],

            ["XGBoost", "27.0482%"],

            ["Core-history LightGBM", "26.1014%"],

            ["CrossBlend50",
             f"{final_wape:.4f}%"]
        ],
        [0.72, 0.28]
    ))

    story.append(Spacer(1, 6))

    story.append(paragraph(
        f"CrossBlend50 improves over B8 by "
        f"<b>{b8['improvement_pp']:.4f} percentage points</b> "
        f"({b8['relative_error_reduction_pct']:.2f}% relative "
        f"error reduction), and the local weekly-origin proxy "
        f"by {weekly['improvement_pp']:.4f} percentage points "
        f"({weekly['relative_error_reduction_pct']:.2f}% relative)."
    ))

    story.append(paragraph(
        "WAPE is pooled from total absolute error divided "
        "by total actual demand, rather than averaging "
        "monthly percentage errors."
    ))

    story.append(make_table(
        ["Hierarchy / supporting metric", "Result"],
        [
            ["Feeder WAPE", f"{final_wape:.4f}%"],
            ["Substation WAPE", "21.4732%"],
            ["Division WAPE", "16.0600%"],
            ["Circle WAPE", "14.6564%"],
            ["System WAPE", "13.5418%"],
            ["Feeder MAE", f"{final['mae']:.6f}"],
            ["Feeder RMSE", "0.842372"],
            ["Signed bias", f"{final['bias_pct']:+.4f}%"]
        ],
        [0.68, 0.32]
    ))

    story.append(PageBreak())

    # ========================================================
    # PAGE 3 - OPERATIONS, ROBUSTNESS AND DEPLOYMENT
    # ========================================================

    story.append(paragraph(
        "6. Robustness and operational usefulness",
        "heading"
    ))

    story.append(paragraph(
        "Missing-data resilience was evaluated using "
        "25% random dropout and 25% structured slot-block "
        "dropout in historical telemetry. The evaluation "
        "keys and actual demand were preserved."
    ))

    story.append(make_table(
        ["Structured dropout candidate", "WAPE", "Improvement vs XGBoost"],
        [
            [
                "XGBoost",
                f"{guarded['reference_wape_pct']:.4f}%",
                "Reference"
            ],
            [
                "Guarded XGBoost",
                f"{guarded['candidate_wape_pct']:.4f}%",
                f"{guarded['protection_pp']:.4f} pp"
            ],
            [
                "Historical fallback",
                f"{fallback['candidate_wape_pct']:.4f}%",
                f"{fallback['protection_pp']:.4f} pp"
            ]
        ],
        [0.46, 0.22, 0.32]
    ))

    story.append(Spacer(1, 6))

    story.append(paragraph(
        "These results establish component-level resilience, "
        "not a complete CrossBlend50 stress-test score. "
        "Cold-start forecasting remains difficult: historical "
        f"fallback WAPE reached "
        f"{historical_cold['wape_pct']:.4f}% on "
        f"{int(historical_cold['rows']):,} true-cold scored rows."
    ))

    story.append(make_table(
        ["Operational measure", "Result"],
        [
            ["Daily feeder peak WAPE", "18.3946%"],
            ["Peak timing MAE", "340.79 minutes"],
            ["System ramp MAE", "17.968646"],
            ["Nominal 80% interval coverage", "83.7388%"],
            ["Nominal 95% interval coverage", "95.6988%"]
        ],
        [0.68, 0.32]
    ))

    story.append(Spacer(1, 6))

    story.append(paragraph(
        "The final forecast improves system ramp performance "
        "over both the selected anchor and weekly proxy. "
        "However, daily peak error and timing error are "
        "slightly worse than the selected anchor. "
        "Intervals were calibrated chronologically; "
        "future empirical coverage is not guaranteed."
    ))

    story.append(paragraph(
        "7. Deployment and operator workflow",
        "heading"
    ))

    story.append(make_table(
        ["Release validation", "Result"],
        [
            ["Forecast rows", "3,771,493"],
            ["Missing / invalid prediction keys", "0 / 0"],
            ["Reconstruction error",
             f"{inference['maximum_absolute_difference']:.6f}"],
            ["Full-month local inference",
             f"{inference['inference_seconds']:.2f} seconds"],
            ["Output formats", "CSV and Parquet"],
            ["Operator review priorities",
             "2 high / 422 recommended / 963 routine"]
        ],
        [0.59, 0.41]
    ))

    story.append(Spacer(1, 6))

    story.append(paragraph(
        "The local Streamlit dashboard provides forecast "
        "exploration, performance comparisons, operator review, "
        "economic scenarios and selected-feeder inference. "
        "Application startup is confirmed; full manual "
        "functional verification remains pending."
    ))

    story.append(PageBreak())

    # ========================================================
    # PAGE 4 - ECONOMICS AND DISCLOSURES
    # ========================================================

    story.append(paragraph(
        "8. Illustrative economic assessment",
        "heading"
    ))

    story.append(paragraph(
        "Assumptions: 10 million kWh monthly physical energy, "
        "five-year horizon, 10% discount rate, INR 200,000 "
        "customer setup cost and INR 900,000 annual service fee. "
        "Physical energy scale is assumed, not established "
        "from challenge telemetry."
    ))

    rows = []

    for _, row in e["economic"].iterrows():

        reference = (
            "B8"
            if row["reference"] == "frozen_B8"
            else "Weekly proxy"
        )

        rows.append([
            reference,
            row["scenario"].capitalize(),
            (
                f"{row['illustrative_annual_benefit_inr']:,.0f}"
            ),
            f"{row['five_year_roi_pct']:.2f}%"
        ])

    story.append(make_table(
        [
            "Reference",
            "Scenario",
            "Annual benefit (INR)",
            "5-year ROI"
        ],
        rows,
        [0.23, 0.23, 0.31, 0.23]
    ))

    story.append(Spacer(1, 6))

    story.append(paragraph(
        "Against the strong corrected B8 reference, the "
        "assumed customer fee produces negative ROI in all "
        "three scenarios. Moderate and optimistic weekly-proxy "
        "scenarios are positive only under stated assumptions. "
        f"The illustrative provider ROI is "
        f"{provider['roi_pct']:.2f}% for one customer. "
        "No realized commercial savings are claimed."
    ))

    story.append(paragraph(
        "9. Mandatory disclosures",
        "heading"
    ))

    disclosures = [

        [
            "October accuracy",
            "Actuals withheld; no official test score."
        ],

        [
            "B8 discrepancy",
            (
                f"Frozen {b8_wape:.4f}% vs legacy "
                f"{discrepancy['legacy_artifact_wape_pct']:.4f}%. "
                "Legacy artifact excluded; root cause unresolved."
            )
        ],

        [
            "Weekly proxy",
            "Local comparison, not confirmed official score."
        ],

        [
            "Retrospective selection",
            "May-September reused for final model selection."
        ],

        [
            "Near-tie",
            (
                f"CrossBlend25 differs by "
                f"{near_tie['difference_pp']:.8f} pp; "
                "no significance established."
            )
        ],

        [
            "True-cold accuracy",
            (
                f"Historical WAPE "
                f"{historical_cold['wape_pct']:.2f}%; October has "
                f"{int(october_cold['meters'])} true-cold meters, "
                "but unknown accuracy."
            )
        ],

        [
            "Physical scaling",
            "Multiplying factor unconfirmed; economics illustrative."
        ],

        [
            "Submission readiness",
            "Dashboard and repository confidentiality review deferred."
        ]
    ]

    story.append(make_table(
        ["Disclosure", "Required interpretation"],
        disclosures,
        [0.29, 0.71]
    ))

    story.append(Spacer(1, 7))

    story.append(paragraph(
        "<b>Conclusion:</b> GridSense provides validated local "
        "October forecasts and a modest retrospective "
        "improvement over corrected B8. Future work includes "
        "peak-specific optimisation, improved true-cold "
        "forecasting and operational refresh integration."
    ))

    pdf_path = OUT / "GridSense_Final_Technical_Note.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=48,
        rightMargin=48,
        topMargin=44,
        bottomMargin=52,
        title="GridSense Stage 2 Technical Note",
        author="GridSense Project"
    )

    doc.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer
    )

    check(
        "Technical note PDF generated",
        pdf_path.is_file()
        and pdf_path.stat().st_size > 0,
        pdf_path.name
    )

    return pdf_path


# ============================================================
# MAIN
# ============================================================

def main():

    print("--- STAGE 2 SUPPLEMENTARY TASK S2.5 ---")
    print("Final technical note generation")
    print("Existing validated results only")
    print("No retraining")
    print("No Git operations")

    evidence = load_evidence()

    final, b8, weekly = validate_evidence(evidence)

    if any(
        item["status"] == "FAIL"
        for item in CHECKS
    ):

        pd.DataFrame(CHECKS).to_csv(
            OUT / "technical_note_validation.csv",
            index=False
        )

        raise RuntimeError(
            "Evidence validation failed. "
            "Technical note not generated."
        )

    pdf_path = generate_technical_note(
        evidence,
        final,
        b8,
        weekly
    )

    validation = pd.DataFrame(CHECKS)

    validation.to_csv(
        OUT / "technical_note_validation.csv",
        index=False
    )

    evidence["disclosures"].to_csv(
        OUT / "technical_note_disclosures.csv",
        index=False
    )

    passed = int(
        (validation["status"] == "PASS").sum()
    )

    failed = int(
        (validation["status"] == "FAIL").sum()
    )

    summary = pd.DataFrame([{
        "task": "S2.5",
        "validation_checks": len(validation),
        "passed": passed,
        "failed": failed,
        "pdf_file": pdf_path.name,
        "pdf_size_kb": pdf_path.stat().st_size / 1024,
        "october_accuracy": "UNSCORED",
        "economic_results": "ILLUSTRATIVE",
        "visual_review": "PENDING",
        "status": (
            "GENERATED_PENDING_VISUAL_REVIEW"
            if failed == 0
            else "FAIL"
        )
    }])

    summary.to_csv(
        OUT / "supplementary_batch_2_summary.csv",
        index=False
    )

    print("\n--- FINAL TECHNICAL NOTE SUMMARY ---")
    print(f"Validation passed: {passed}")
    print(f"Validation failed: {failed}")
    print(f"PDF size: {pdf_path.stat().st_size / 1024:.2f} KB")
    print(f"Saved: {pdf_path}")

    print("\nOctober accuracy remains UNSCORED.")
    print("Economic projections remain ILLUSTRATIVE.")

    if failed:
        raise SystemExit(1)

    print("\nTASK S2.5: PDF GENERATED")
    print("Review PDF layout before submission.")


if __name__ == "__main__":
    main()