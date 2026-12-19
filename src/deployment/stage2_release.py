
import argparse
import math
import sys
import time
from pathlib import Path
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]

# Register the project root so modules can be resolved both as scripts and
# by static analysis tools (``src`` is a namespace package).
sys.path.insert(0, str(PROJECT))

from src.forecasting import stage2_lightgbm as base
from src.evaluation import stage2_objective_ablation as ablation
from src.forecasting import stage2_joint_integration as joint


# ============================================================
# CONFIGURATION
# ============================================================

MONTH = "2026-10"

EXPECTED_ROWS = 3771493

EXPECTED_METERS = 1387

ROOT = Path("data/processed/stage2")

FINAL_FILE = (

    ROOT /

    "joint/final_forecasts/2026-10_final_forecast.parquet"
)

RAW_TEST = Path(

    "data/raw/extracted/dataset/statement_1/"

    "test/feeder_load_survey/2026-10.parquet"
)

SELECTION_FILE = Path(

    "outputs/stage2/joint/task_3_3/"

    "final_model_selection.csv"
)

REPORT = Path(

    "outputs/stage2/joint/task_3_5"
)

RELEASE_DIR = REPORT / "local_release"

MODEL_NAME = "cross_blend_50"

THREADS = 2


# ============================================================
# FINAL MODEL CONFIGURATION
# ============================================================

def load_selection():

    selection = base.read_csv(

        SELECTION_FILE

    )[0]

    assert (

        selection["selected_model"]

        == MODEL_NAME

    ), "Final model configuration has changed"

    return selection


# ============================================================
# LIVE MODEL INFERENCE
# ============================================================

def verify_live(

    meter_code=None,

    start_date=None,

    end_date=None,

    collect=False
):

    load_selection()

    features, categories, policy, groups = (

        ablation.configuration()
    )

    features = ablation.experiment_features(

        "core_history",

        features,

        groups
    )

    categories = [

        c for c in categories

        if c in features
    ]

    anchor_name = policy[MONTH][

        "selected_anchor"
    ]

    projection = base.select_features(

        features,

        anchor_name
    )

    model_path = (

        ablation.MODEL_DIR /

        "2026-10_core_history.txt"
    )

    model = lgb.Booster(

        model_file=str(model_path)
    )

    assert model.feature_name() == features

    filters = []

    parameters = []

    if meter_code is not None:

        filters.append(

            "METER_CODE = ?"
        )

        parameters.append(

            str(meter_code)
        )

    if start_date is not None:

        filters.append(

            "INTERVAL_END_TIME > CAST(? AS TIMESTAMP)"
        )

        parameters.append(

            str(start_date)
        )

    if end_date is not None:

        next_day = (

            pd.Timestamp(end_date)

            + timedelta(days=1)
        )

        filters.append(

            "INTERVAL_END_TIME <= CAST(? AS TIMESTAMP)"
        )

        parameters.append(

            next_day.strftime("%Y-%m-%d")
        )

    where = (

        "WHERE " + " AND ".join(filters)

        if filters

        else ""
    )

    features_relation = base.parquet(

        base.feature_file(MONTH)
    )

    integrated_relation = base.parquet(

        joint.integrated_file(MONTH)
    )

    saved_relation = base.parquet(FINAL_FILE)

    query = f"""

        WITH f AS (

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                {projection}

            FROM {features_relation}

            {where}
        )

        SELECT

            f.*,

            j.historical_fallback,

            p.prediction AS saved_prediction

        FROM f

        INNER JOIN {integrated_relation} j

            ON f.METER_CODE = j.METER_CODE

            AND f.INTERVAL_END_TIME

                = j.INTERVAL_END_TIME

        INNER JOIN {saved_relation} p

            ON f.METER_CODE = p.METER_CODE

            AND f.INTERVAL_END_TIME

                = p.INTERVAL_END_TIME
    """

    con = base.connect()

    start = time.perf_counter()

    rows = 0

    abs_error = 0.0

    maximum_error = 0.0

    collected = []

    try:

        result = con.execute(

            query,

            parameters
        )

        while True:

            frame = result.fetch_df_chunk(

                vectors_per_chunk=16
            )

            if frame.empty:

                break

            X = base.prepare_features(

                frame,

                features,

                categories
            )

            a = frame["active_anchor"].to_numpy(

                dtype=np.float64
            )

            fallback = frame[

                "historical_fallback"

            ].to_numpy(dtype=np.float64)

            correction = model.predict(

                X,

                num_threads=THREADS
            )

            assert np.isfinite(correction).all()

            log_prediction = (

                np.log1p(a) + correction
            )

            assert (

                log_prediction < 700

            ).all()

            core = np.maximum(

                np.expm1(log_prediction),

                0.0
            )

            blend25 = (

                0.75 * a

                + 0.25 * core
            )

            prediction = (

                0.50 * blend25

                + 0.50 * fallback
            )

            saved = frame[

                "saved_prediction"

            ].to_numpy(dtype=np.float64)

            assert np.isfinite(prediction).all()

            assert (

                prediction >= 0

            ).all()

            difference = np.abs(

                prediction - saved
            )

            assert np.allclose(

                prediction,

                saved,

                rtol=1e-8,

                atol=1e-9

            ), "Live inference differs from saved forecast"

            maximum_error = max(

                maximum_error,

                float(difference.max())
            )

            abs_error += float(

                difference.sum()
            )

            if collect:

                collected.append(

                    pd.DataFrame({

                        "METER_CODE":

                            frame["METER_CODE"],

                        "INTERVAL_END_TIME":

                            frame["INTERVAL_END_TIME"],

                        "anchor": a,

                        "core_history": core,

                        "historical_fallback":

                            fallback,

                        "live_prediction":

                            prediction,

                        "saved_prediction":

                            saved,

                        "absolute_difference":

                            difference,
                    })
                )

            before = rows

            rows += len(frame)

            if rows // 500000 > before // 500000:

                print(

                    f"Live inference rows: {rows:,}"
                )

    finally:

        con.close()

    elapsed = time.perf_counter() - start

    assert rows > 0

    if (

        meter_code is None

        and start_date is None

        and end_date is None
    ):

        assert rows == EXPECTED_ROWS

    summary = {

        "model": MODEL_NAME,

        "forecast_rows": rows,

        "maximum_absolute_difference":

            maximum_error,

        "mean_absolute_difference":

            abs_error / rows,

        "inference_seconds": elapsed,

        "rows_per_second":

            rows / max(elapsed, 1e-9),

        "status": "PASS",
    }

    print("\n--- LIVE INFERENCE VALIDATION ---")

    for key, value in summary.items():

        print(f"{key:30}: {value}")

    live_data = (

        pd.concat(

            collected,

            ignore_index=True
        )

        if collected

        else None
    )

    return summary, live_data


# ============================================================
# LOCAL SUBMISSION CANDIDATE EXPORT
# ============================================================

def export_release():

    con = base.connect()

    parquet_path = (

        RELEASE_DIR /

        "october_forecast_candidate.parquet"
    )

    csv_path = (

        RELEASE_DIR /

        "october_forecast_candidate.csv"
    )

    query = f"""

        SELECT

            CAST(METER_CODE AS VARCHAR)

                AS METER_CODE,

            CAST(INTERVAL_END_TIME AS TIMESTAMP)

                AS INTERVAL_END_TIME,

            CAST(prediction AS DOUBLE)

                AS pred_kwh_import

        FROM {base.parquet(FINAL_FILE)}

        ORDER BY

            METER_CODE,

            INTERVAL_END_TIME
    """

    try:

        for path, options in [

            (

                parquet_path,

                "FORMAT PARQUET, COMPRESSION ZSTD"
            ),

            (

                csv_path,

                "FORMAT CSV, HEADER TRUE"
            )
        ]:

            temporary = path.with_name(

                path.stem

                + ".tmp"

                + path.suffix
            )

            temporary.unlink(missing_ok=True)

            con.execute(f"""

                COPY ({query})

                TO {base.literal(
                    temporary.resolve().as_posix()
                )}

                ({options})
            """)

            temporary.replace(path)

        raw = base.parquet(RAW_TEST)

        relations = [

            (

                "parquet",

                base.parquet(parquet_path)
            ),

            (

                "csv",

                f"read_csv_auto("

                f"{base.literal(csv_path.resolve().as_posix())},"

                f"header=true)"
            )
        ]

        checks = []

        source_sum = con.execute(f"""

            SELECT SUM(prediction)

            FROM {base.parquet(FINAL_FILE)}

        """).fetchone()[0]

        for name, relation in relations:

            rows, keys, meters, invalid, total = (

                con.execute(f"""

                    SELECT

                        COUNT(*),

                        COUNT(DISTINCT (

                            METER_CODE,

                            INTERVAL_END_TIME
                        )),

                        COUNT(DISTINCT METER_CODE),

                        COUNT(*) FILTER (

                            WHERE pred_kwh_import IS NULL

                            OR NOT isfinite(pred_kwh_import)

                            OR pred_kwh_import < 0
                        ),

                        SUM(pred_kwh_import)

                    FROM {relation}

                """).fetchone()
            )

            missing = con.execute(f"""

                SELECT COUNT(*)

                FROM (

                    SELECT

                        CAST(METER_CODE AS VARCHAR),

                        CAST(INTERVAL_END_TIME AS TIMESTAMP)

                    FROM {raw}

                    EXCEPT

                    SELECT

                        CAST(METER_CODE AS VARCHAR),

                        CAST(INTERVAL_END_TIME AS TIMESTAMP)

                    FROM {relation}
                )

            """).fetchone()[0]

            assert rows == EXPECTED_ROWS

            assert keys == rows

            assert meters == EXPECTED_METERS

            assert invalid == 0

            assert missing == 0

            assert math.isclose(

                total,

                source_sum,

                rel_tol=1e-10,

                abs_tol=0.01
            )

            checks.append({

                "format": name,

                "rows": rows,

                "unique_keys": keys,

                "meters": meters,

                "missing_test_keys": missing,

                "invalid_predictions": invalid,

                "prediction_sum": total,

                "status": "PASS",
            })

        base.write_csv(

            REPORT /

            "release_validation.csv",

            checks
        )

        print("\n--- RELEASE VALIDATION ---")

        print(

            pd.DataFrame(checks)

            .to_string(index=False)
        )

    finally:

        con.close()

    print(f"Saved: {parquet_path}")

    print(f"Saved: {csv_path}")


# ============================================================
# OPERATOR REVIEW REGISTER
# ============================================================

def generate_review_register():

    con = base.connect()

    try:

        output = con.execute(f"""

            WITH feeders AS (

                SELECT

                    METER_CODE,

                    circle,

                    division,

                    substation,

                    COUNT(*) AS supplied_keys,

                    SUM(prediction)

                        AS predicted_month_total,

                    MAX(prediction)

                        AS predicted_interval_peak,

                    AVG(support_coverage_28d)

                        AS mean_history_coverage,

                    100 * AVG(CAST(

                        COALESCE(
                            support_coverage_28d,
                            0
                        ) < 0.50

                        AS DOUBLE

                    )) AS low_support_rows_pct,

                    AVG(

                        (upper_95 - lower_95)

                        / (1.0 + prediction)

                    ) AS normalized_interval_width,

                    100 * AVG(CAST(

                        history_category != 'warm'

                        AS DOUBLE

                    )) AS missing_history_rows_pct

                FROM {base.parquet(FINAL_FILE)}

                GROUP BY

                    METER_CODE,

                    circle,

                    division,

                    substation
            )

            SELECT

                *,

                CASE

                    WHEN low_support_rows_pct >= 25

                        AND normalized_interval_width >= 1.50

                    THEN 'high_review_priority'

                    WHEN low_support_rows_pct >= 25

                        OR normalized_interval_width >= 1.50

                    THEN 'review_recommended'

                    ELSE 'routine_review'

                END AS review_priority,

                CASE

                    WHEN low_support_rows_pct >= 25

                    THEN 'insufficient_recent_history'

                    WHEN normalized_interval_width >= 1.50

                    THEN 'wide_forecast_interval'

                    ELSE 'normal_review'

                END AS review_reason

            FROM feeders

            ORDER BY

                low_support_rows_pct DESC,

                normalized_interval_width DESC

        """).fetchdf()

    finally:

        con.close()

    assert len(output) == EXPECTED_METERS

    output.to_csv(

        REPORT /

        "october_operator_review_register.csv",

        index=False
    )

    summary = output.groupby(

        "review_priority",

        as_index=False

    ).size()

    summary.to_csv(

        REPORT /

        "operator_review_summary.csv",

        index=False
    )

    print("\n--- OPERATOR REVIEW SUMMARY ---")

    print(summary.to_string(index=False))

    # These are review-priority heuristics.
    # They are not verified outage or fault alerts.


# ============================================================
# ECONOMIC ASSUMPTIONS
# ============================================================

HORIZON = 5

DISCOUNT = 0.10

MONTHLY_PHYSICAL_ENERGY = 10_000_000

CUSTOMER_SETUP = 200_000

ANNUAL_SERVICE_FEE = 900_000

PROVIDER_DEVELOPMENT = 1_000_000

PROVIDER_ANNUAL_COST = 540_000

SCENARIOS = {

    "conservative": {

        "unit_cost": 0.50,

        "realization": 0.10,
    },

    "moderate": {

        "unit_cost": 1.00,

        "realization": 0.25,
    },

    "optimistic": {

        "unit_cost": 2.00,

        "realization": 0.50,
    }
}


# ============================================================
# FINANCIAL CALCULATIONS
# ============================================================

def npv(rate, flows):

    return sum(

        value / (1.0 + rate) ** year

        for year, value in enumerate(flows)
    )


def irr(flows):

    if not (

        min(flows) < 0 < max(flows)
    ):

        return None

    lo = -0.999

    hi = 10.0

    if npv(lo, flows) * npv(hi, flows) > 0:

        return None

    for _ in range(150):

        mid = (lo + hi) / 2

        if npv(mid, flows) > 0:

            lo = mid

        else:

            hi = mid

    return 100 * (lo + hi) / 2


def payback(initial_cost, annual_net):

    if annual_net <= 0:

        return None

    return initial_cost / annual_net


# ============================================================
# FINAL ECONOMIC ASSESSMENT
# ============================================================

def economic_assessment():

    selection = load_selection()

    final_wape = float(

        selection["pooled_wape_pct"]
    )

    joint_metrics = pd.read_csv(

        "outputs/stage2/joint/task_3_1_3_2/"

        "joint_pooled_metrics.csv"
    )

    weekly_wape = float(

        joint_metrics[

            (

                joint_metrics["group"]

                == "all_scored_months"
            )

            & (

                joint_metrics["model"]

                == "weekly_origin_proxy"
            )

        ].iloc[0]["wape_pct"]
    )

    references = {

        "frozen_B8":

            base.B8_POOLED["all_scored_months"],

        "local_weekly_origin_proxy":

            weekly_wape,
    }

    assumptions = [

        ("monthly_assumed_physical_energy_kwh",

         MONTHLY_PHYSICAL_ENERGY),

        ("projection_years", HORIZON),

        ("discount_rate", DISCOUNT),

        ("customer_setup_inr", CUSTOMER_SETUP),

        ("annual_service_fee_inr", ANNUAL_SERVICE_FEE),

        ("provider_development_inr", PROVIDER_DEVELOPMENT),

        ("provider_annual_cost_inr", PROVIDER_ANNUAL_COST),
    ]

    base.write_csv(

        REPORT /

        "final_economic_assumptions.csv",

        [

            {

                "assumption": name,

                "value": value,

                "status": "illustrative_not_realized",
            }

            for name, value in assumptions
        ]
    )

    scenarios = []

    cashflows = []

    for reference, reference_wape in references.items():

        improvement = reference_wape - final_wape

        for name, config in SCENARIOS.items():

            avoided_error = (

                MONTHLY_PHYSICAL_ENERGY

                * improvement / 100
            )

            annual_benefit = (

                12

                * avoided_error

                * config["unit_cost"]

                * config["realization"]
            )

            annual_net = (

                annual_benefit

                - ANNUAL_SERVICE_FEE
            )

            flows = [

                -CUSTOMER_SETUP

            ] + [

                annual_net

            ] * HORIZON

            total_cost = (

                CUSTOMER_SETUP

                + HORIZON * ANNUAL_SERVICE_FEE
            )

            total_benefit = (

                HORIZON * annual_benefit
            )

            roi = (

                100

                * (total_benefit - total_cost)

                / total_cost
            )

            scenarios.append({

                "reference": reference,

                "scenario": name,

                "reference_wape_pct": reference_wape,

                "candidate_wape_pct": final_wape,

                "improvement_pp": improvement,

                "assumed_monthly_energy_kwh":

                    MONTHLY_PHYSICAL_ENERGY,

                "assumed_unit_error_cost_inr":

                    config["unit_cost"],

                "realization_fraction":

                    config["realization"],

                "illustrative_annual_benefit_inr":

                    annual_benefit,

                "annual_service_fee_inr":

                    ANNUAL_SERVICE_FEE,

                "annual_net_benefit_inr":

                    annual_net,

                "five_year_roi_pct": roi,

                "npv_inr":

                    npv(DISCOUNT, flows),

                "irr_pct":

                    irr(flows),

                "payback_years":

                    payback(

                        CUSTOMER_SETUP,

                        annual_net
                    ),

                "result_type":

                    "illustrative_not_realized",
            })

            for year, value in enumerate(flows):

                cashflows.append({

                    "reference": reference,

                    "scenario": name,

                    "year": year,

                    "net_cashflow_inr": value,
                })

    base.write_csv(

        REPORT /

        "final_economic_scenarios.csv",

        scenarios
    )

    base.write_csv(

        REPORT /

        "customer_cashflows.csv",

        cashflows
    )

    provider_net = (

        ANNUAL_SERVICE_FEE

        - PROVIDER_ANNUAL_COST
    )

    provider_flows = [

        -PROVIDER_DEVELOPMENT

    ] + [

        provider_net

    ] * HORIZON

    provider_cost = (

        PROVIDER_DEVELOPMENT

        + HORIZON * PROVIDER_ANNUAL_COST
    )

    provider_revenue = (

        HORIZON * ANNUAL_SERVICE_FEE
    )

    provider = {

        "assumed_paying_customers": 1,

        "five_year_revenue_inr":

            provider_revenue,

        "five_year_cost_inr":

            provider_cost,

        "five_year_net_benefit_inr":

            provider_revenue - provider_cost,

        "roi_pct":

            100 * (

                provider_revenue

                - provider_cost

            ) / provider_cost,

        "npv_inr":

            npv(DISCOUNT, provider_flows),

        "irr_pct":

            irr(provider_flows),

        "payback_years":

            payback(

                PROVIDER_DEVELOPMENT,

                provider_net
            ),

        "result_type":

            "illustrative_not_realized",
    }

    base.write_csv(

        REPORT /

        "provider_economic_summary.csv",

        [provider]
    )

    base.write_csv(

        REPORT /

        "provider_cashflows.csv",

        [

            {

                "year": year,

                "net_cashflow_inr": value
            }

            for year, value in enumerate(

                provider_flows
            )
        ]
    )

    print("\n--- FINAL ILLUSTRATIVE ECONOMICS ---")

    print(

        pd.DataFrame(scenarios)[[

            "reference",

            "scenario",

            "improvement_pp",

            "illustrative_annual_benefit_inr",

            "five_year_roi_pct",

            "npv_inr",

            "payback_years"

        ]].to_string(index=False)
    )

    print("\n--- PROVIDER SCENARIO ---")

    print(

        pd.DataFrame([provider])

        .to_string(index=False)
    )

    print("Economic assessment: ILLUSTRATIVE ONLY")


# ============================================================
# FINAL RELEASE REGISTER
# ============================================================

def release_register():

    limitations = """# Local release notes

Final model: CrossBlend50.

Formula:
37.5% selected historical anchor
12.5% trained CoreHistory LightGBM forecast
50% non-technical historical fallback.

October actual targets are unavailable.

The CSV and Parquet exports preserve the supplied
October meter and interval keys. The forecast column
uses the project's existing pred_kwh_import convention.
Confirm the official upload format before submission.

All predictions retain the recorded target scale.
No multiplying factor has been automatically applied.

Economic scenarios use assumed physical demand,
marginal error costs and realization fractions.
They are not realized savings, actual settlement
charges or commercial commitments.

Review-priority thresholds are illustrative operator
heuristics, not confirmed equipment-fault detection.

This release is local and private.
Do not publish data, predictions, trained models
or private reports in the public repository.
"""

    (

        REPORT /

        "release_notes.md"

    ).write_text(

        limitations,

        encoding="utf-8"
    )

    base.write_csv(

        REPORT /

        "deployment_final_validation.csv",

        [

            {

                "check":

                    "Live model forecast reconstruction",

                "status": "PASS"
            },

            {

                "check":

                    "Exact October submission candidate keys",

                "status": "PASS"
            },

            {

                "check":

                    "Finite nonnegative release predictions",

                "status": "PASS"
            },

            {

                "check":

                    "Operator review register",

                "status": "PASS"
            },

            {

                "check":

                    "Illustrative economic assessment",

                "status": "PASS"
            },

            {

                "check":

                    "October remains unscored",

                "status": "PASS"
            },
        ]
    )


# ============================================================
# MAIN
# ============================================================

def main():

    REPORT.mkdir(

        parents=True,

        exist_ok=True
    )

    RELEASE_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    print("--- STAGE 2 JOINT TASK 3.5 ---")

    print("Final deployment and economic assessment")

    summary, _ = verify_live()

    base.write_csv(

        REPORT /

        "live_inference_benchmark.csv",

        [summary]
    )

    export_release()

    generate_review_register()

    economic_assessment()

    release_register()

    print("\n--- FINAL RELEASE SUMMARY ---")

    print("Selected model: CrossBlend50")

    print("October forecast rows: 3,771,493")

    print("October remains UNSCORED")

    print("Live model inference: PASS")

    print("Local CSV and Parquet release: PASS")

    print("TASK 3.5: COMPLETE")


if __name__ == "__main__":

    main()
