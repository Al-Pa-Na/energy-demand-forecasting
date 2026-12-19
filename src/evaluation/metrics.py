
"""Task 2.7: Forecast evaluation on matching observed keys.

WAPE, bias and relative improvement are percentages.
Energy errors retain the original recorded target units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


KEYS = ["METER_CODE", "INTERVAL_END_TIME"]
TARGET = "Int-kWh-I"
PREDICTION = "prediction"


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_arrays(actual, predicted):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)

    if a.ndim != 1 or p.ndim != 1 or a.shape != p.shape:
        raise ValueError(
            "Actual and predicted must be equally sized 1-D arrays."
        )

    if a.size == 0:
        raise ValueError("Cannot evaluate empty arrays.")

    if not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite actual or predicted values.")

    return a, p


# ============================================================
# PRIMARY AND SUPPORTING METRICS
# ============================================================

def wape(actual, predicted):
    a, p = validate_arrays(actual, predicted)

    denom = np.abs(a).sum()

    return (
        float(100 * np.abs(a - p).sum() / denom)
        if denom > 0
        else np.nan
    )


def mae(actual, predicted):
    a, p = validate_arrays(actual, predicted)

    return float(np.abs(a - p).mean())


def rmse(actual, predicted):
    a, p = validate_arrays(actual, predicted)

    return float(np.sqrt(np.mean((a - p) ** 2)))


def forecast_bias(actual, predicted):
    a, p = validate_arrays(actual, predicted)

    denom = np.abs(a).sum()

    return (
        float(100 * (p - a).sum() / denom)
        if denom > 0
        else np.nan
    )


def baseline_improvement(baseline_wape, model_wape):
    b = float(baseline_wape)
    m = float(model_wape)

    if (
        not np.isfinite(b)
        or not np.isfinite(m)
        or b < 0
        or m < 0
    ):
        return np.nan

    return 100 * (b - m) / b if b > 0 else np.nan


# ============================================================
# COMBINED METRIC EVALUATION
# ============================================================

def evaluate(actual, predicted):
    a, p = validate_arrays(actual, predicted)

    ae = np.abs(a - p)
    denom = np.abs(a).sum()

    return {
        "n": int(a.size),

        "wape": (
            float(100 * ae.sum() / denom)
            if denom > 0
            else np.nan
        ),

        "mae": float(ae.mean()),

        "rmse": float(
            np.sqrt(np.mean((a - p) ** 2))
        ),

        "bias": (
            float(100 * (p - a).sum() / denom)
            if denom > 0
            else np.nan
        ),

        "total_actual": float(a.sum()),

        "total_predicted": float(p.sum()),

        "total_actual_abs": float(denom),

        "total_absolute_error": float(ae.sum()),

        "total_squared_error": float(
            np.sum((a - p) ** 2)
        ),

        "zero_actual_count": int((a == 0).sum()),

        "negative_prediction_count": int((p < 0).sum()),
    }


# ============================================================
# PREDICTION ALIGNMENT AND KEY VALIDATION
# ============================================================

def align_predictions(
    actual_df,
    prediction_df,
    prediction_col=PREDICTION
):
    a = actual_df.copy()

    p = prediction_df[
        KEYS + [prediction_col]
    ].copy()

    for df in (a, p):

        df[KEYS[1]] = pd.to_datetime(
            df[KEYS[1]],
            errors="raise"
        )

        if (
            df[KEYS].isna().any().any()
            or df.duplicated(KEYS).any()
        ):
            raise ValueError(
                "Null or duplicate forecast keys."
            )

    if PREDICTION in a.columns:
        raise ValueError(
            "Actual frame already has a prediction column."
        )

    p = p.rename(
        columns={prediction_col: PREDICTION}
    )

    out = a.merge(
        p,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not out["_merge"].eq("both").all():
        raise ValueError(
            "Missing or extra prediction keys."
        )

    out = out.drop(columns="_merge")

    validate_arrays(
        out[TARGET],
        out[PREDICTION]
    )

    return out


# ============================================================
# GROUP-WISE AND FEEDER-WISE METRICS
# ============================================================

def group_metrics(df, group_cols):

    if isinstance(group_cols, str):
        group_cols = [group_cols]

    rows = []

    for key, g in df.groupby(
        group_cols,
        dropna=False,
        observed=True
    ):

        if len(group_cols) == 1:
            key = (
                (key,)
                if not isinstance(key, tuple)
                else key
            )

        row = dict(zip(group_cols, key))

        row.update(
            evaluate(
                g[TARGET],
                g[PREDICTION]
            )
        )

        rows.append(row)

    return pd.DataFrame(rows)


def feeder_metrics(df):
    return group_metrics(df, KEYS[0])


# ============================================================
# PEAK-HOUR EVALUATION
# ============================================================

def peak_hour_metrics(
    df,
    hours=(19, 20, 21, 22)
):

    t = (
        pd.to_datetime(df[KEYS[1]])
        - pd.Timedelta(minutes=15)
    )

    subset = df.loc[
        t.dt.hour.isin(hours)
    ]

    if subset.empty:
        raise ValueError(
            "No observations in selected peak hours."
        )

    return evaluate(
        subset[TARGET],
        subset[PREDICTION]
    )


# ============================================================
# DAILY PEAK MAGNITUDE AND TIMING
# ============================================================

def daily_peak_metrics(df):

    d = df.copy()

    d["start"] = (
        pd.to_datetime(d[KEYS[1]])
        - pd.Timedelta(minutes=15)
    )

    d["day"] = d["start"].dt.normalize()

    records = []

    # Only evaluate complete, unique 15-minute feeder-days.
    for (meter, day), g in d.groupby(
        [KEYS[0], "day"]
    ):

        g = g.sort_values("start")

        expected = pd.date_range(
            day,
            periods=96,
            freq="15min"
        )

        if len(g) != 96 or not np.array_equal(
            g["start"].to_numpy(dtype="datetime64[ns]"),
            expected.to_numpy(dtype="datetime64[ns]")
        ):
            continue

        a, p = validate_arrays(
            g[TARGET],
            g[PREDICTION]
        )

        im = int(a.argmax())
        ip = int(p.argmax())

        records.append({

            KEYS[0]: meter,

            "day": day,

            "actual_peak": float(a[im]),

            "predicted_peak": float(p[ip]),

            "timing_error_minutes": (
                abs(im - ip) * 15
                if a[im] > 0 and p[ip] > 0
                else np.nan
            ),
        })

    detail = pd.DataFrame(
        records,
        columns=[
            KEYS[0],
            "day",
            "actual_peak",
            "predicted_peak",
            "timing_error_minutes"
        ]
    )

    if detail.empty:
        return {
            "complete_feeder_days": 0,
            "peak_wape": np.nan,
            "peak_mae": np.nan,
            "mean_timing_error_minutes": np.nan
        }, detail

    summary = {

        "complete_feeder_days": len(detail),

        "peak_wape": wape(
            detail.actual_peak,
            detail.predicted_peak
        ),

        "peak_mae": mae(
            detail.actual_peak,
            detail.predicted_peak
        ),

        "mean_timing_error_minutes": float(
            detail.timing_error_minutes.mean()
        ),
    }

    return summary, detail


# ============================================================
# HIERARCHICAL EVALUATION
# ============================================================

def hierarchy_metrics(df):

    summaries = []
    details = {}

    for level, cols in [
        ("feeder", [KEYS[0]]),

        (
            "substation",
            ["circle", "division", "substation"]
        ),

        ("division", ["circle", "division"]),

        ("circle", ["circle"]),

        ("system", []),
    ]:

        if not all(c in df.columns for c in cols):
            raise ValueError(
                f"Missing metadata for {level} evaluation."
            )

        agg = (
            df.groupby(
                cols + [KEYS[1]],
                dropna=False,
                observed=True
            )[[TARGET, PREDICTION]]
            .sum()
            .reset_index()
        )

        summaries.append({
            "level": level,
            **evaluate(
                agg[TARGET],
                agg[PREDICTION]
            )
        })

        details[level] = (
            group_metrics(agg, cols)
            if cols
            else pd.DataFrame([summaries[-1]])
        )

    return pd.DataFrame(summaries), details


# ============================================================
# EVENT-SPECIFIC EVALUATION
# ============================================================

def event_metrics(df, event_col="event_type"):
    return group_metrics(df, event_col)
