
import math
from pathlib import Path

import pandas as pd

import stage2_joint_integration as joint

base = joint.base


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/processed/stage2/joint")

ENSEMBLE_DIR = ROOT / "ensemble_candidates"

FINAL_DIR = ROOT / "final_forecasts"

SELECTION_REPORT = Path(
    "outputs/stage2/joint/task_3_3"
)

OPERATIONS_REPORT = Path(
    "outputs/stage2/joint/task_3_4"
)

FOLDS = base.FOLDS

DEVELOPMENT = base.DEVELOPMENT

VALIDATION = base.VALIDATION

SCORED = DEVELOPMENT + VALIDATION

PEAK_HOURS = [7, 8, 18, 22]

MIN_CALIBRATION_ROWS = 2000

CANDIDATES = [

    "selected_anchor",

    "core_history",

    "blend_25",

    "blend_50",

    "historical_fallback",

    "cross_blend_25",

    "cross_blend_50",

    "cross_anchor",

    "cross_guarded",
]

REFERENCES = [

    "selected_anchor",

    "weekly_origin_proxy"
]


# ============================================================
# UTILITIES
# ============================================================

def ensemble_file(month):

    return (

        ENSEMBLE_DIR /

        f"{month}_ensemble_candidates.parquet"
    )


def final_file(month):

    return (

        FINAL_DIR /

        f"{month}_final_forecast.parquet"
    )


def export_parquet(con, query, output):

    temporary = output.with_suffix(

        ".tmp.parquet"
    )

    temporary.unlink(missing_ok=True)

    con.execute(f"""

        COPY ({query})

        TO {base.literal(
            temporary.resolve().as_posix()
        )}

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            ROW_GROUP_SIZE 65536
        )
    """)

    temporary.replace(output)


def validate_keys(con, path, month):

    relation = base.parquet(path)

    rows, unique_keys, labels, meters = (

        con.execute(f"""

            SELECT

                COUNT(*),

                COUNT(DISTINCT (

                    METER_CODE,

                    INTERVAL_END_TIME
                )),

                COUNT(actual_target),

                COUNT(DISTINCT METER_CODE)

            FROM {relation}

        """).fetchone()
    )

    assert rows == base.EXPECTED_ROWS[month]

    assert unique_keys == rows

    if month == "2026-10":

        assert labels == 0

        assert meters == 1387

    else:

        assert labels == rows

    missing = con.execute(f"""

        SELECT COUNT(*)

        FROM (

            SELECT

                METER_CODE,

                INTERVAL_END_TIME

            FROM {base.parquet(
                joint.integrated_file(month)
            )}

            EXCEPT

            SELECT

                METER_CODE,

                INTERVAL_END_TIME

            FROM {relation}
        )

    """).fetchone()[0]

    assert missing == 0

    return rows, meters, labels


# ============================================================
# TASK 3.3: CROSS-MEMBER ENSEMBLES
# ============================================================

def generate_candidates(month):

    output = ensemble_file(month)

    con = base.connect()

    try:

        source = base.parquet(

            joint.integrated_file(month)
        )

        query = f"""

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                forecast_origin,

                actual_target,

                hour,

                slot,

                weekday,

                circle_id,

                division_id,

                substation_id,

                circle,

                division,

                substation,

                history_category,

                nt_history_category,

                nt_fallback_level,

                seasonal_regime,

                recent_trend_ratio,

                support_coverage_28d,

                support_count_28d,

                selected_anchor,

                core_history,

                blend_25,

                blend_50,

                historical_fallback,

                weekly_origin_proxy,

                0.75 * blend_25

                    + 0.25 * historical_fallback

                    AS cross_blend_25,

                0.50 * blend_25

                    + 0.50 * historical_fallback

                    AS cross_blend_50,

                0.50 * selected_anchor

                    + 0.50 * historical_fallback

                    AS cross_anchor,

                CASE

                    WHEN history_category = 'warm'

                    THEN blend_25

                    ELSE

                        0.50 * selected_anchor

                        + 0.50 * historical_fallback

                END AS cross_guarded

            FROM {source}
        """

        export_parquet(

            con,

            query,

            output
        )

        rows, _, _ = validate_keys(

            con,

            output,

            month
        )

        invalid_sql = " OR ".join(

            f"{base.quote(name)} IS NULL "

            f"OR NOT isfinite({base.quote(name)}) "

            f"OR {base.quote(name)} < 0"

            for name in CANDIDATES
        )

        invalid = con.execute(f"""

            SELECT COUNT(*)

            FROM {base.parquet(output)}

            WHERE {invalid_sql}

        """).fetchone()[0]

        assert invalid == 0

        print(

            f"{month}: {rows:,} ensemble rows — PASS"
        )

    finally:

        con.close()


# ============================================================
# CANDIDATE SCORING
# ============================================================

def score_month(month):

    con = base.connect()

    records = []

    try:

        relation = base.parquet(

            ensemble_file(month)
        )

        for model in CANDIDATES:

            column = base.quote(model)

            n, actual, pred, ae, se = (

                con.execute(f"""

                    SELECT

                        COUNT(actual_target),

                        SUM(actual_target),

                        SUM({column}),

                        SUM(ABS(

                            {column} - actual_target
                        )),

                        SUM(POWER(

                            {column} - actual_target,

                            2
                        ))

                    FROM {relation}

                    WHERE actual_target IS NOT NULL

                """).fetchone()
            )

            assert n == base.EXPECTED_ROWS[month]

            assert actual > 0

            wape = 100 * ae / actual

            records.append({

                "month": month,

                "model": model,

                "scored_rows": n,

                "actual_sum": actual,

                "pred_sum": pred,

                "abs_error": ae,

                "sq_error": se,

                "wape_pct": wape,

                "mae": ae / n,

                "rmse": math.sqrt(se / n),

                "bias_pct":

                    100 * (pred - actual) / actual,
            })

            print(

                f"{month} | {model:22} "

                f"WAPE={wape:.4f}%"
            )

    finally:

        con.close()

    base.write_csv(

        SELECTION_REPORT /

        f"{month}_ensemble_metrics.csv",

        records
    )

    return records


def pool_candidates(records):

    results = []

    for group, months in {

        "development": DEVELOPMENT,

        "validation": VALIDATION,

        "all_scored_months": SCORED,

    }.items():

        for model in CANDIDATES:

            selected = [

                row for row in records

                if row["month"] in months

                and row["model"] == model
            ]

            assert len(selected) == len(months)

            n = sum(

                row["scored_rows"]

                for row in selected
            )

            actual = sum(

                row["actual_sum"]

                for row in selected
            )

            pred = sum(

                row["pred_sum"]

                for row in selected
            )

            ae = sum(

                row["abs_error"]

                for row in selected
            )

            se = sum(

                row["sq_error"]

                for row in selected
            )

            assert n == sum(

                base.EXPECTED_ROWS[m]

                for m in months
            )

            if group == "all_scored_months":

                assert math.isclose(

                    actual,

                    20906788.8,

                    rel_tol=1e-8,

                    abs_tol=0.01
                )

            wape = 100 * ae / actual

            reference = base.B8_POOLED.get(group)

            results.append({

                "group": group,

                "model": model,

                "scored_rows": n,

                "actual_sum": actual,

                "pred_sum": pred,

                "abs_error": ae,

                "sq_error": se,

                "wape_pct": wape,

                "mae": ae / n,

                "rmse": math.sqrt(se / n),

                "bias_pct":

                    100 * (pred - actual) / actual,

                "frozen_B8_wape_pct":
                    reference,

                "improvement_vs_B8_pp": (

                    reference - wape

                    if reference is not None

                    else None
                ),
            })

    return results


# ============================================================
# FINAL MODEL SELECTION
# ============================================================

def select_final_model():

    records = []

    for month in SCORED:

        generate_candidates(month)

        records.extend(

            score_month(month)
        )

    pooled = pool_candidates(records)

    base.write_csv(

        SELECTION_REPORT /

        "ensemble_monthly_metrics.csv",

        records
    )

    base.write_csv(

        SELECTION_REPORT /

        "ensemble_pooled_metrics.csv",

        pooled
    )

    development_winner = min(

        [

            row for row in pooled

            if row["group"] == "development"
        ],

        key=lambda row: row["wape_pct"]
    )

    # Final selection deliberately uses the complete
    # scored development and validation period.
    #
    # These results are selection-period results,
    # not independent estimates of final generalization.

    eligible = [

        row for row in pooled

        if row["group"] == "all_scored_months"
    ]

    ranking = sorted(

        eligible,

        key=lambda row: (

            row["wape_pct"],

            CANDIDATES.index(row["model"])
        )
    )

    winner = ranking[0]

    selected = winner["model"]

    for rank, row in enumerate(

        ranking,

        start=1
    ):

        row["rank"] = rank

        row["selection_status"] = (

            "selected"

            if rank == 1

            else "comparison"
        )

    base.write_csv(

        SELECTION_REPORT /

        "final_model_ranking.csv",

        ranking
    )

    selection = {

        "selected_model": selected,

        "selection_period":

            "May-September 2026",

        "selection_metric":

            "pooled_WAPE",

        "development_only_winner":

            development_winner["model"],

        "pooled_wape_pct":

            winner["wape_pct"],

        "pooled_mae":

            winner["mae"],

        "pooled_rmse":

            winner["rmse"],

        "bias_pct":

            winner["bias_pct"],

        "frozen_B8_wape_pct":

            base.B8_POOLED["all_scored_months"],

        "improvement_vs_B8_pp":

            winner["improvement_vs_B8_pp"],

        "independent_test_result":

            "UNAVAILABLE",

        "october_status":

            "UNSCORED",
    }

    base.write_csv(

        SELECTION_REPORT /

        "final_model_selection.csv",

        [selection]
    )

    print("\n--- FINAL MODEL RANKING ---")

    print(

        pd.DataFrame(ranking)[[

            "rank",

            "model",

            "wape_pct",

            "mae",

            "bias_pct",

            "improvement_vs_B8_pp"

        ]].to_string(index=False)
    )

    print("\n--- SELECTED MODEL ---")

    for key, value in selection.items():

        print(f"{key:27}: {value}")

    generate_candidates("2026-10")

    return selected


# ============================================================
# FINAL MODEL INTERVAL CALIBRATION
# ============================================================

def calibrate_final(month, selected):

    previous = [

        m for m in SCORED

        if m < month
    ]

    if not previous:

        return None

    paths = "[" + ", ".join(

        base.literal(

            ensemble_file(m)

            .resolve().as_posix()
        )

        for m in previous

    ) + "]"

    column = base.quote(selected)

    con = base.connect()

    try:

        calibration = con.execute(f"""

            WITH errors AS (

                SELECT

                    history_category,

                    ABS(

                        actual_target - {column}

                    ) / (1.0 + {column})

                        AS normalized_error

                FROM read_parquet({paths})

                WHERE actual_target IS NOT NULL
            )

            SELECT

                COALESCE(

                    history_category,

                    '__GLOBAL__'

                ) AS history_category,

                COUNT(*) AS calibration_rows,

                quantile_disc(

                    normalized_error,

                    0.80

                ) AS q80,

                quantile_disc(

                    normalized_error,

                    0.95

                ) AS q95

            FROM errors

            GROUP BY GROUPING SETS (

                (history_category),

                ()
            )

        """).fetchdf()

    finally:

        con.close()

    assert (

        calibration["q95"]

        >= calibration["q80"]

    ).all()

    assert (

        calibration["q80"] >= 0

    ).all()

    global_row = calibration[

        calibration["history_category"]

        == "__GLOBAL__"

    ].iloc[0]

    assert int(

        global_row["calibration_rows"]

    ) == sum(

        base.EXPECTED_ROWS[m]

        for m in previous
    )

    calibration.insert(

        0,

        "forecast_month",

        month
    )

    calibration["model"] = selected

    calibration["calibration_months"] = (

        ";".join(previous)
    )

    return calibration


def quantile_expression(calibration, field):

    global_value = float(

        calibration[

            calibration["history_category"]

            == "__GLOBAL__"

        ].iloc[0][field]
    )

    cases = []

    for _, row in calibration.iterrows():

        category = row["history_category"]

        if category == "__GLOBAL__":

            continue

        if row["calibration_rows"] < MIN_CALIBRATION_ROWS:

            continue

        value = float(row[field])

        cases.append(

            f"WHEN history_category "

            f"= {base.literal(category)} "

            f"THEN {value}"
        )

    if not cases:

        return str(global_value)

    return (

        "CASE "

        + " ".join(cases)

        + f" ELSE {global_value} END"
    )


# ============================================================
# FINAL FORECAST EXPORT
# ============================================================

def export_final_forecast(month, selected):

    source = base.parquet(

        ensemble_file(month)
    )

    calibration = calibrate_final(

        month,

        selected
    )

    if calibration is not None:

        calibration.to_csv(

            SELECTION_REPORT /

            f"{month}_final_calibration.csv",

            index=False
        )

        q80 = quantile_expression(

            calibration,

            "q80"
        )

        q95 = quantile_expression(

            calibration,

            "q95"
        )

        interval_status = (

            "'empirical_calibrated'"
        )

    else:

        q80 = "CAST(NULL AS DOUBLE)"

        q95 = "CAST(NULL AS DOUBLE)"

        interval_status = (

            "'no_previous_backtest'"
        )

    query = f"""

        WITH point AS (

            SELECT

                METER_CODE,

                INTERVAL_END_TIME,

                forecast_origin,

                actual_target,

                hour,

                slot,

                weekday,

                circle_id,

                division_id,

                substation_id,

                circle,

                division,

                substation,

                history_category,

                seasonal_regime,

                support_coverage_28d,

                selected_anchor,

                weekly_origin_proxy,

                {base.literal(selected)}

                    AS selected_model,

                CAST({base.quote(selected)} AS DOUBLE)

                    AS prediction,

                {q80} AS q80,

                {q95} AS q95

            FROM {source}
        )

        SELECT

            * EXCLUDE(q80, q95),

            CASE WHEN q80 IS NOT NULL

                THEN GREATEST(

                    0.0,

                    prediction

                    - q80 * (1.0 + prediction)
                )

                ELSE NULL

            END AS lower_80,

            prediction

                + q80 * (1.0 + prediction)

                AS upper_80,

            CASE WHEN q95 IS NOT NULL

                THEN GREATEST(

                    0.0,

                    prediction

                    - q95 * (1.0 + prediction)
                )

                ELSE NULL

            END AS lower_95,

            prediction

                + q95 * (1.0 + prediction)

                AS upper_95,

            {interval_status}

                AS interval_status

        FROM point
    """

    con = base.connect()

    output = final_file(month)

    try:

        export_parquet(

            con,

            query,

            output
        )

        rows, meters, labels = validate_keys(

            con,

            output,

            month
        )

        relation = base.parquet(output)

        invalid_points = con.execute(f"""

            SELECT COUNT(*)

            FROM {relation}

            WHERE prediction IS NULL

            OR NOT isfinite(prediction)

            OR prediction < 0

        """).fetchone()[0]

        assert invalid_points == 0

        if calibration is not None:

            invalid_intervals = con.execute(f"""

                SELECT COUNT(*)

                FROM {relation}

                WHERE lower_80 IS NULL

                OR upper_80 IS NULL

                OR lower_95 IS NULL

                OR upper_95 IS NULL

                OR NOT isfinite(lower_80)

                OR NOT isfinite(upper_80)

                OR NOT isfinite(lower_95)

                OR NOT isfinite(upper_95)

                OR lower_95 < 0

                OR lower_80 < lower_95

                OR prediction < lower_80

                OR upper_80 < prediction

                OR upper_95 < upper_80

            """).fetchone()[0]

            assert invalid_intervals == 0

        else:

            invalid_intervals = 0

            null_intervals = con.execute(f"""

                SELECT COUNT(*)

                FROM {relation}

                WHERE lower_80 IS NULL

                AND upper_80 IS NULL

                AND lower_95 IS NULL

                AND upper_95 IS NULL

            """).fetchone()[0]

            assert null_intervals == rows

        audit = {

            "month": month,

            "selected_model": selected,

            "forecast_rows": rows,

            "meters": meters,

            "target_labels": labels,

            "invalid_points": invalid_points,

            "invalid_intervals":
                invalid_intervals,

            "interval_calibration":

                "available"

                if calibration is not None

                else "unavailable",

            "status": "PASS",
        }

        print(

            f"{month}: {rows:,} final predictions — PASS"
        )

        return audit

    finally:

        con.close()


# ============================================================
# TASK 3.4: HIERARCHICAL OPERATIONAL EVALUATION
# ============================================================

def hierarchy_metrics(month):

    con = base.connect()

    results = []

    levels = {

        "feeder": "METER_CODE",

        "substation": "substation_id",

        "division": "division_id",

        "circle": "circle_id",

        "system": None,
    }

    models = [

        "prediction",

        "selected_anchor",

        "weekly_origin_proxy"
    ]

    try:

        relation = base.parquet(

            final_file(month)
        )

        for level, key in levels.items():

            for model in models:

                column = base.quote(model)

                if level == "feeder":

                    query = f"""

                        SELECT

                            actual_target AS y,

                            {column} AS p

                        FROM {relation}

                        WHERE actual_target IS NOT NULL
                    """

                else:

                    group_columns = (

                        "INTERVAL_END_TIME"

                        if key is None

                        else (

                            "INTERVAL_END_TIME, "

                            + base.quote(key)
                        )
                    )

                    query = f"""

                        SELECT

                            SUM(actual_target) AS y,

                            SUM({column}) AS p

                        FROM {relation}

                        WHERE actual_target IS NOT NULL

                        GROUP BY {group_columns}
                    """

                n, actual, pred, ae, se = (

                    con.execute(f"""

                        SELECT

                            COUNT(*),

                            SUM(y),

                            SUM(p),

                            SUM(ABS(p - y)),

                            SUM(POWER(p - y, 2))

                        FROM ({query})

                    """).fetchone()
                )

                assert actual > 0

                results.append({

                    "month": month,

                    "hierarchy": level,

                    "model": model,

                    "evaluated_points": n,

                    "actual_sum": actual,

                    "pred_sum": pred,

                    "abs_error": ae,

                    "sq_error": se,

                    "wape_pct":

                        100 * ae / actual,

                    "mae": ae / n,

                    "rmse":

                        math.sqrt(se / n),

                    "bias_pct":

                        100 * (pred - actual) / actual,

                    "coverage_scope":

                        "matched_reported_feeder_keys",
                })

        # Reconcile demand sums across hierarchy levels.

        reference = results[0]["actual_sum"]

        for row in results:

            assert math.isclose(

                row["actual_sum"],

                reference,

                rel_tol=1e-9,

                abs_tol=0.01
            )

    finally:

        con.close()

    return results


# ============================================================
# PEAK AND ROBUSTNESS SUBGROUPS
# ============================================================

def subgroup_metrics(month):

    con = base.connect()

    records = []

    scopes = {

        "peak_scope": """

            CASE

                WHEN hour IN (7, 8, 18, 22)

                THEN 'empirical_peak'

                ELSE 'non_peak'

            END
        """,

        "history_category":

            "history_category",

        "seasonal_regime":

            "seasonal_regime",

        "history_coverage": """

            CASE

                WHEN support_coverage_28d IS NULL

                    THEN 'unknown'

                WHEN support_coverage_28d < 0.25

                    THEN 'below_25_pct'

                WHEN support_coverage_28d < 0.50

                    THEN '25_to_50_pct'

                WHEN support_coverage_28d < 0.90

                    THEN '50_to_90_pct'

                ELSE 'at_least_90_pct'

            END
        """,
    }

    try:

        relation = base.parquet(

            final_file(month)
        )

        for scope, expression in scopes.items():

            for model in [

                "prediction",

                "selected_anchor",

                "weekly_origin_proxy"
            ]:

                column = base.quote(model)

                frame = con.execute(f"""

                    SELECT

                        {expression} AS subgroup,

                        COUNT(*) AS scored_rows,

                        SUM(actual_target)

                            AS actual_sum,

                        SUM({column})

                            AS pred_sum,

                        SUM(ABS(

                            {column} - actual_target

                        )) AS abs_error,

                        SUM(POWER(

                            {column} - actual_target,

                            2

                        )) AS sq_error

                    FROM {relation}

                    WHERE actual_target IS NOT NULL

                    GROUP BY subgroup

                """).fetchdf()

                for _, row in frame.iterrows():

                    actual = float(

                        row["actual_sum"]
                    )

                    n = int(

                        row["scored_rows"]
                    )

                    ae = float(

                        row["abs_error"]
                    )

                    records.append({

                        "month": month,

                        "scope": scope,

                        "subgroup": row["subgroup"],

                        "model": model,

                        "scored_rows": n,

                        "actual_sum": actual,

                        "pred_sum":

                            float(row["pred_sum"]),

                        "abs_error": ae,

                        "sq_error":

                            float(row["sq_error"]),

                        "wape_pct":

                            100 * ae / actual

                            if actual > 0

                            else None,

                        "mae": ae / n,
                    })

    finally:

        con.close()

    return records


# ============================================================
# DAILY FEEDER PEAK AND TIMING
# ============================================================

def daily_peak_metrics(month):

    con = base.connect()

    records = []

    try:

        relation = base.parquet(

            final_file(month)
        )

        for model in [

            "prediction",

            "selected_anchor",

            "weekly_origin_proxy"
        ]:

            column = base.quote(model)

            result = con.execute(f"""

                WITH daily AS (

                    SELECT

                        METER_CODE,

                        CAST(

                            INTERVAL_END_TIME

                            - INTERVAL '15 minutes'

                            AS DATE

                        ) AS day,

                        COUNT(*) AS slots,

                        MAX(actual_target)

                            AS actual_peak,

                        MAX({column})

                            AS predicted_peak,

                        arg_max(

                            INTERVAL_END_TIME,

                            actual_target

                            ORDER BY INTERVAL_END_TIME

                        ) AS actual_peak_time,

                        arg_max(

                            INTERVAL_END_TIME,

                            {column}

                            ORDER BY INTERVAL_END_TIME

                        ) AS predicted_peak_time

                    FROM {relation}

                    WHERE actual_target IS NOT NULL

                    GROUP BY METER_CODE, day

                    HAVING COUNT(*) = 96
                )

                SELECT

                    COUNT(*),

                    SUM(actual_peak),

                    SUM(predicted_peak),

                    SUM(ABS(

                        predicted_peak - actual_peak
                    )),

                    SUM(ABS(

                        date_diff(

                            'minute',

                            actual_peak_time,

                            predicted_peak_time
                        )
                    )),

                    COUNT(*) FILTER (

                        WHERE ABS(

                            date_diff(

                                'minute',

                                actual_peak_time,

                                predicted_peak_time
                            )

                        ) <= 60
                    )

                FROM daily

            """).fetchone()

            (

                days,

                actual,

                pred,

                ae,

                timing_error,

                within_60

            ) = result

            assert days > 0

            records.append({

                "month": month,

                "model": model,

                "complete_feeder_days": days,

                "actual_peak_sum": actual,

                "predicted_peak_sum": pred,

                "peak_abs_error": ae,

                "peak_wape_pct":

                    100 * ae / actual

                    if actual > 0

                    else None,

                "peak_mae": ae / days,

                "timing_error_minutes":

                    timing_error,

                "timing_mae_minutes":

                    timing_error / days,

                "within_60_count":

                    within_60,

                "within_60_minutes_pct":

                    100 * within_60 / days,
            })

    finally:

        con.close()

    return records


# ============================================================
# SYSTEM RAMP EVALUATION
# ============================================================

def ramp_metrics(month):

    con = base.connect()

    records = []

    try:

        relation = base.parquet(

            final_file(month)
        )

        meters = con.execute(f"""

            SELECT COUNT(DISTINCT METER_CODE)

            FROM {relation}

        """).fetchone()[0]

        minimum = math.ceil(

            0.90 * meters
        )

        for model in [

            "prediction",

            "selected_anchor",

            "weekly_origin_proxy"
        ]:

            column = base.quote(model)

            n, ae, se = con.execute(f"""

                WITH intervals AS (

                    SELECT

                        INTERVAL_END_TIME,

                        COUNT(*) AS feeder_count,

                        LIST(

                            METER_CODE

                            ORDER BY METER_CODE

                        ) AS feeder_set,

                        SUM(actual_target) AS y,

                        SUM({column}) AS p

                    FROM {relation}

                    WHERE actual_target IS NOT NULL

                    GROUP BY INTERVAL_END_TIME
                ),

                ramps AS (

                    SELECT

                        *,

                        LAG(INTERVAL_END_TIME)

                            OVER w AS previous_time,

                        LAG(feeder_count)

                            OVER w AS previous_count,

                        LAG(feeder_set)

                            OVER w AS previous_feeders,

                        y - LAG(y) OVER w

                            AS actual_ramp,

                        p - LAG(p) OVER w

                            AS predicted_ramp

                    FROM intervals

                    WINDOW w AS (

                        ORDER BY INTERVAL_END_TIME
                    )
                )

                SELECT

                    COUNT(*),

                    SUM(ABS(

                        predicted_ramp - actual_ramp
                    )),

                    SUM(POWER(

                        predicted_ramp - actual_ramp,

                        2
                    ))

                FROM ramps

                WHERE

                    date_diff(

                        'minute',

                        previous_time,

                        INTERVAL_END_TIME

                    ) = 15

                    AND feeder_count >= {minimum}

                    AND previous_count >= {minimum}

                    AND feeder_set = previous_feeders

            """).fetchone()

            records.append({

                "month": month,

                "model": model,

                "matched_qualified_pairs": n,

                "ramp_abs_error": ae,

                "ramp_sq_error": se,

                "ramp_mae":

                    ae / n if n else None,

                "ramp_rmse":

                    math.sqrt(se / n)

                    if n else None,

                "minimum_reporting_pct": 90,

                "same_reporting_feeders": True,
            })

    finally:

        con.close()

    return records


# ============================================================
# FINAL INTERVAL COVERAGE
# ============================================================

def evaluate_final_intervals(month):

    con = base.connect()

    try:

        result = con.execute(f"""

            SELECT

                COUNT(*) AS scored_rows,

                100 * AVG(CAST(

                    actual_target

                    BETWEEN lower_80 AND upper_80

                    AS DOUBLE

                )) AS coverage_80_pct,

                100 * AVG(CAST(

                    actual_target

                    BETWEEN lower_95 AND upper_95

                    AS DOUBLE

                )) AS coverage_95_pct,

                AVG(

                    upper_80 - lower_80

                ) AS mean_width_80,

                AVG(

                    upper_95 - lower_95

                ) AS mean_width_95

            FROM {base.parquet(final_file(month))}

            WHERE actual_target IS NOT NULL

            AND lower_80 IS NOT NULL

        """).fetchdf()

    finally:

        con.close()

    result.insert(0, "month", month)

    return result.iloc[0].to_dict()


# ============================================================
# ADDITIVE POOLED OPERATIONAL METRICS
# ============================================================

def pool_operational(
    records,
    grouping
):

    frame = pd.DataFrame(records)

    output = []

    for period, months in {

        "development": DEVELOPMENT,

        "validation": VALIDATION,

        "all_scored_months": SCORED,

    }.items():

        selected = frame[

            frame["month"].isin(months)
        ]

        for key, group in selected.groupby(

            grouping,

            dropna=False
        ):

            if not isinstance(key, tuple):

                key = (key,)

            actual = group["actual_sum"].sum()

            ae = group["abs_error"].sum()

            se = group["sq_error"].sum()

            pred = group["pred_sum"].sum()

            count_column = (

                "evaluated_points"

                if "evaluated_points" in group.columns

                else "scored_rows"
            )

            n = int(group[count_column].sum())

            output.append({

                "period": period,

                **dict(zip(grouping, key)),

                "evaluated_points": n,

                "actual_sum": actual,

                "pred_sum": pred,

                "abs_error": ae,

                "sq_error": se,

                "wape_pct":

                    100 * ae / actual

                    if actual > 0

                    else None,

                "mae": ae / n,

                "rmse": math.sqrt(se / n),

                "bias_pct":

                    100 * (pred - actual) / actual

                    if actual > 0

                    else None,
            })

    return output


def pool_peaks(records):

    frame = pd.DataFrame(records)

    output = []

    for model, group in frame.groupby("model"):

        days = int(

            group["complete_feeder_days"].sum()
        )

        actual = group["actual_peak_sum"].sum()

        ae = group["peak_abs_error"].sum()

        timing = group[

            "timing_error_minutes"

        ].sum()

        within = group["within_60_count"].sum()

        output.append({

            "model": model,

            "complete_feeder_days": days,

            "peak_wape_pct":

                100 * ae / actual,

            "peak_mae": ae / days,

            "timing_mae_minutes":

                timing / days,

            "within_60_minutes_pct":

                100 * within / days,
        })

    return output


def pool_ramps(records):

    frame = pd.DataFrame(records)

    output = []

    for model, group in frame.groupby("model"):

        n = int(

            group["matched_qualified_pairs"].sum()
        )

        ae = group["ramp_abs_error"].sum()

        se = group["ramp_sq_error"].sum()

        output.append({

            "model": model,

            "matched_qualified_pairs": n,

            "ramp_mae":

                ae / n if n else None,

            "ramp_rmse":

                math.sqrt(se / n)

                if n else None,
        })

    return output


# ============================================================
# OPERATIONAL EVALUATION
# ============================================================

def operational_evaluation(selected):

    hierarchy = []

    subgroups = []

    peaks = []

    ramps = []

    coverage = []

    audits = []

    for month in FOLDS:

        print("\n" + "=" * 65)

        print(f"FINAL MODEL EVALUATION: {month}")

        print("=" * 65)

        audits.append(

            export_final_forecast(

                month,

                selected
            )
        )

        if month == "2026-10":

            print("October remains UNSCORED")

            continue

        hierarchy.extend(

            hierarchy_metrics(month)
        )

        subgroups.extend(

            subgroup_metrics(month)
        )

        peaks.extend(

            daily_peak_metrics(month)
        )

        ramps.extend(

            ramp_metrics(month)
        )

        coverage.append(

            evaluate_final_intervals(month)
        )

        print("Operational evaluation: PASS")

    base.write_csv(

        SELECTION_REPORT /

        "final_forecast_validation.csv",

        audits
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "hierarchy_monthly_metrics.csv",

        hierarchy
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "subgroup_monthly_metrics.csv",

        subgroups
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "daily_peak_monthly_metrics.csv",

        peaks
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "system_ramp_monthly_metrics.csv",

        ramps
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "final_interval_coverage.csv",

        coverage
    )

    pooled_hierarchy = pool_operational(

        hierarchy,

        ["hierarchy", "model"]
    )

    pooled_subgroups = pool_operational(

        subgroups,

        ["scope", "subgroup", "model"]
    )

    pooled_peaks = pool_peaks(peaks)

    pooled_ramps = pool_ramps(ramps)

    base.write_csv(

        OPERATIONS_REPORT /

        "hierarchy_pooled_metrics.csv",

        pooled_hierarchy
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "subgroup_pooled_metrics.csv",

        pooled_subgroups
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "daily_peak_pooled_metrics.csv",

        pooled_peaks
    )

    base.write_csv(

        OPERATIONS_REPORT /

        "system_ramp_pooled_metrics.csv",

        pooled_ramps
    )

    coverage_frame = pd.DataFrame(coverage)

    coverage_frame = coverage_frame[

        coverage_frame["scored_rows"] > 0
    ]

    pooled_coverage = []

    for name, months in {

        "development_calibrated": [

            "2026-06",

            "2026-07"
        ],

        "validation": VALIDATION,

        "all_calibrated_months": [

            "2026-06",

            "2026-07",

            "2026-08",

            "2026-09"
        ],
    }.items():

        subset = coverage_frame[

            coverage_frame["month"].isin(months)
        ]

        n = subset["scored_rows"].sum()

        record = {

            "period": name,

            "model": selected,

            "scored_rows": int(n),
        }

        for field in [

            "coverage_80_pct",

            "coverage_95_pct",

            "mean_width_80",

            "mean_width_95"
        ]:

            record[field] = (

                subset[field]

                * subset["scored_rows"]

            ).sum() / n

        pooled_coverage.append(record)

    base.write_csv(

        OPERATIONS_REPORT /

        "final_interval_pooled_coverage.csv",

        pooled_coverage
    )

    frame = pd.DataFrame(pooled_hierarchy)

    print("\n--- FINAL HIERARCHY RESULTS ---")

    print(

        frame[

            frame["period"] == "all_scored_months"

        ][[

            "hierarchy",

            "model",

            "wape_pct",

            "mae"

        ]].to_string(index=False)
    )

    print("\n--- DAILY FEEDER PEAK RESULTS ---")

    print(

        pd.DataFrame(pooled_peaks)

        .to_string(index=False)
    )

    print("\n--- SYSTEM RAMP RESULTS ---")

    print(

        pd.DataFrame(pooled_ramps)

        .to_string(index=False)
    )

    print("\n--- INTERVAL COVERAGE ---")

    print(

        pd.DataFrame(pooled_coverage)

        .to_string(index=False)
    )

    # Reconcile final operational feeder accuracy
    # with the model-selection experiment.

    selection = base.read_csv(

        SELECTION_REPORT /

        "final_model_selection.csv"
    )[0]

    measured = next(

        row["wape_pct"]

        for row in pooled_hierarchy

        if row["period"] == "all_scored_months"

        and row["hierarchy"] == "feeder"

        and row["model"] == "prediction"
    )

    assert math.isclose(

        measured,

        float(selection["pooled_wape_pct"]),

        rel_tol=1e-9,

        abs_tol=0.000001
    )

    validation = [

        {

            "check":

                "Final model metric reconciliation",

            "status": "PASS"
        },

        {

            "check":

                "Hierarchical demand conservation",

            "status": "PASS"
        },

        {

            "check":

                "Complete-day feeder peak evaluation",

            "status": "PASS"
        },

        {

            "check":

                "Matched-reporting system ramp evaluation",

            "status": "PASS"
        },

        {

            "check":

                "Observed missing-history subgroup evaluation",

            "status": "PASS"
        },

        {

            "check":

                "Chronological interval calibration",

            "status": "PASS"
        },

        {

            "check":

                "October exact forecast keys",

            "status": "PASS"
        },
    ]

    base.write_csv(

        OPERATIONS_REPORT /

        "operational_final_validation.csv",

        validation
    )

    limitations = """# Operational evaluation limitations

- Final model selection uses May-September results.
- Reported accuracy is retrospective.
- October actuals are unavailable.
- Hierarchical scores use matched reported feeder keys.
- Missing readings are not interpreted as zero.
- Daily peaks require all 96 feeder intervals.
- System ramps require consecutive intervals with
  identical reporting feeder sets and 90% coverage.
- Uncertainty coverage is empirical, not guaranteed.
- Observed missing-history groups are evaluated.
- Earlier synthetic stress results belong to the
  non-technical candidate models, not the final ensemble.
- Recorded-unit forecasts are retained without
  automatic multiplying-factor application.
"""

    (

        OPERATIONS_REPORT /

        "operational_limitations.md"

    ).write_text(

        limitations,

        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    for path in [

        ENSEMBLE_DIR,

        FINAL_DIR,

        SELECTION_REPORT,

        OPERATIONS_REPORT
    ]:

        path.mkdir(

            parents=True,

            exist_ok=True
        )

    print("--- STAGE 2 JOINT BATCH 2 ---")

    print("Task 3.3: Final ensemble model")

    print("Task 3.4: Operational evaluation")

    print("No additional model training")

    selected = select_final_model()

    print("\nTASK 3.3: COMPLETE")

    operational_evaluation(selected)

    print("\n--- FINAL FORECAST SUMMARY ---")

    print(f"Selected model: {selected}")

    print("October forecast rows: 3,771,493")

    print("October remains UNSCORED")

    print("Forecast file:")

    print(final_file("2026-10"))

    print("TASK 3.4: COMPLETE")

    print("--- JOINT BATCH 2 COMPLETE ---")


if __name__ == "__main__":

    main()
