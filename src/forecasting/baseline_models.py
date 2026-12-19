"""Task 2.6: fixed-origin monthly demand baselines.

Run from repository root: python src/baseline_models.py
Synthetic unit checks: python src/baseline_models.py --self-test
Requires pandas, numpy, matplotlib, duckdb. No raw data is uploaded.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = "METER_CODE"
END = "INTERVAL_END_TIME"
TARGET = "Int-kWh-I"
META = ["circle", "division", "substation"]
START = pd.Timestamp("2025-10-01")
OCT = pd.Timestamp("2026-10-01")
FOLDS = {
    "2026-08": (pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01")),
    "2026-09": (pd.Timestamp("2026-09-01"), OCT),
    "2026-10": (OCT, pd.Timestamp("2026-11-01")),
}
EXPECTED = {"2026-08": 3679329, "2026-09": 2577159, "2026-10": 3771493}
MODELS = {
    "B0": "Zero",
    "B1": "Global mean",
    "B2": "Feeder mean",
    "B3": "Daily seasonal naive",
    "B4": "Weekly seasonal naive",
    "B5": "28-day seasonal naive",
    "B6": "Historical slot mean",
    "B7": "Historical weekday-slot mean",
    "B8": "Recent 28-day slot mean",
    "B9": "Historical slot median",
}
PEAKS = {"empirical_system": [7, 8, 18, 22], "evening": [19, 20, 21, 22]}
PRED = list(MODELS)
ADDITIVE = ["rows", "actual_sum", "pred_sum", "actual_abs", "abs_error", "sq_error"]


def sqlstr(s):
    return "'" + str(s).replace("'", "''") + "'"


def parquet(paths):
    return "read_parquet([" + ",".join(sqlstr(Path(p).as_posix()) for p in paths) + "], union_by_name=true)"


def stamp(t):
    return f"TIMESTAMP {sqlstr(pd.Timestamp(t).strftime('%Y-%m-%d %H:%M:%S'))}"


def with_calendar(df):
    df = df.copy()
    df[END] = pd.to_datetime(df[END])
    t = df[END] - pd.Timedelta(minutes=15)
    df["start"] = t
    df["slot"] = (t.dt.hour * 4 + t.dt.minute // 15).astype("int16")
    df["weekday"] = t.dt.day_of_week.astype("int8")
    return df


def check_keys(df, name):
    if df[[KEY, END]].isna().any().any() or df.duplicated([KEY, END]).any():
        raise ValueError(f"{name}: null or duplicate keys")
    t = pd.to_datetime(df[END])
    if ((t.dt.minute % 15 != 0) | (t.dt.second != 0) | (t.dt.microsecond != 0)).any():
        raise ValueError(f"{name}: non-quarter-hour timestamp")


def check_target(df, name):
    y = df["actual"].to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError(f"{name}: invalid target. Investigate rather than silently delete.")


def lookup(series, df, cols):
    if len(cols) == 1:
        idx = pd.Index(df[cols[0]])
    else:
        idx = pd.MultiIndex.from_frame(df[cols])
    return series.reindex(idx).to_numpy(dtype=float)


def profile(hist, cols, how="mean"):
    return hist.groupby(cols, sort=False, observed=True)["actual"].agg(how)


def globals_from_leaf(leaf):
    """Pool historical observations, not averages of averages."""
    total = leaf["n"].sum()
    if total <= 0:
        raise ValueError("No usable historical observations")
    out = {"global": float(leaf["s"].sum() / total)}
    for name, cols in [
        ("substation", META + ["slot"]), ("division", META[:2] + ["slot"]),
        ("circle", META[:1] + ["slot"]), ("global_slot", ["slot"]),
    ]:
        x = leaf.groupby(cols, dropna=False, observed=True)[["s", "n"]].sum()
        out[name] = x["s"] / x["n"]
    return out


def predict_batch(hist, future, cutoff, global_profiles):
    """hist must contain only observations whose interval starts before cutoff."""
    if not hist.empty and hist["start"].max() >= cutoff:
        raise ValueError("Leakage: historical timestamp at or after cutoff")
    if (future["start"] < cutoff).any():
        raise ValueError("Forecast keys precede cutoff")
    n = len(future)
    fmean = lookup(profile(hist, [KEY]), future, [KEY])
    slot = lookup(profile(hist, [KEY, "slot"]), future, [KEY, "slot"])
    wslot = lookup(profile(hist, [KEY, "weekday", "slot"]), future, [KEY, "weekday", "slot"])
    median = lookup(profile(hist, [KEY, "slot"], "median"), future, [KEY, "slot"])
    recent = hist[hist["start"] >= cutoff - pd.Timedelta(days=28)]
    rslot = lookup(profile(recent, [KEY, "slot"]), future, [KEY, "slot"])
    g = np.full(n, global_profiles["global"], dtype=float)
    gf = [
        ("substation_slot", lookup(global_profiles["substation"], future, META + ["slot"])),
        ("division_slot", lookup(global_profiles["division"], future, META[:2] + ["slot"])),
        ("circle_slot", lookup(global_profiles["circle"], future, META[:1] + ["slot"])),
        ("global_slot", lookup(global_profiles["global_slot"], future, ["slot"])),
        ("global_mean", g),
    ]
    chain = [("feeder_weekday_slot", wslot), ("feeder_slot", slot), ("feeder_mean", fmean)] + gf

    # Map each future interval to the same phase of the last complete calendar
    # window before cutoff, without ever looking up a future actual.
    lag_table = hist.set_index([KEY, "start"])["actual"]
    def repeat(days):
        period = pd.Timedelta(days=days)
        shifted = cutoff - period + ((future["start"] - cutoff) % period)
        idx = pd.MultiIndex.from_arrays([future[KEY], shifted])
        return lag_table.reindex(idx).to_numpy(dtype=float)

    primary = {
        "B0": np.zeros(n), "B1": g, "B2": fmean,
        "B3": repeat(1), "B4": repeat(7), "B5": repeat(28),
        "B6": slot, "B7": wslot, "B8": rslot, "B9": median,
    }
    predictions, counts = {}, []
    for model, raw in primary.items():
        pred = raw.copy()
        counts.append((model, "primary", int(np.isfinite(pred).sum())))
        # For a missing feeder-wide mean there cannot be a slot history.
        # For a missing other predictor, the historical profile chain is
        # shared, providing an identical deterministic fallback policy.
        for source, values in chain:
            mask = ~np.isfinite(pred) & np.isfinite(values)
            if mask.any():
                pred[mask] = values[mask]
                counts.append((model, source, int(mask.sum())))
        if not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError(f"{model}: incomplete/negative predictions")
        predictions[model] = pred
    return predictions, counts


def metrics_rows(frame, month, group_cols=None):
    """Aggregate additive errors, so WAPE is never averaged across feeders."""
    rows = []
    for m in PRED:
        actual = frame["actual"].to_numpy(dtype=float)
        pred = frame[m].to_numpy(dtype=float)
        err = pred - actual
        df = pd.DataFrame({
            "rows": np.ones(len(frame), dtype="int64"), "actual_sum": actual,
            "pred_sum": pred, "actual_abs": np.abs(actual),
            "abs_error": np.abs(err), "sq_error": err ** 2,
        })
        if group_cols:
            for c in group_cols:
                df[c] = frame[c].to_numpy()
            out = df.groupby(group_cols, dropna=False, observed=True, sort=False)[ADDITIVE].sum().reset_index()
        else:
            out = df[ADDITIVE].sum().to_frame().T
        out["month"], out["model"] = month, m
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def finish_metrics(parts, group_cols):
    df = pd.concat(parts, ignore_index=True)
    keys = ["month", "model"] + group_cols
    df = df.groupby(keys, dropna=False, observed=True)[ADDITIVE].sum().reset_index()
    denom = df["actual_abs"].replace(0, np.nan)
    df["wape"] = df["abs_error"] / denom
    df["wape_pct"] = 100 * df["wape"]
    df["mae"] = df["abs_error"] / df["rows"]
    df["rmse"] = np.sqrt(df["sq_error"] / df["rows"])
    df["bias_pct"] = 100 * (df["pred_sum"] - df["actual_sum"]) / denom
    df["model_name"] = df["model"].map(MODELS)
    return df


def write_parquet(con, frame, path):
    con.register("_out", frame)
    try:
        con.execute(f"COPY _out TO {sqlstr(path.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)")
    finally:
        con.unregister("_out")


def load_globals(con, hist_sql, cutoff):
    t = "CAST(INTERVAL_END_TIME AS TIMESTAMP) - INTERVAL '15 minutes'"
    leaf = con.execute(f"""
         SELECT circle, division, substation,
           CAST(date_part('hour', {t})*4 + date_part('minute', {t})/15 AS INTEGER) AS slot,
           SUM(CAST("{TARGET}" AS DOUBLE)) AS s, COUNT(*) AS n
         FROM {hist_sql}
         WHERE {t} >= {stamp(START)} AND {t} < {stamp(cutoff)}
           AND "{TARGET}" >= 0 AND isfinite(CAST("{TARGET}" AS DOUBLE))
         GROUP BY 1,2,3,4
    """).fetchdf()
    # All metadata are available; normalize missing names to a stable key.
    leaf[META] = leaf[META].fillna("__UNKNOWN__")
    return globals_from_leaf(leaf)


def hierarchy_metrics(con, filename, month):
    """Evaluate coincident sums on identical observed validation keys.
    Aggregation is on the recorded scale, not confirmed primary-side energy.
    """
    source = parquet([filename])
    rows = []
    # Aggregate each level separately; unpivot after aggregating only.
    for level, keys in [("substation", META), ("division", META[:2]),
                        ("circle", META[:1]), ("system", [])]:
        groups = ", ".join([END] + keys)
        sums = ", ".join(f"SUM({m}) AS {m}" for m in PRED)
        exprs = []
        for m in PRED:
            exprs.extend([f"SUM({m}) AS {m}_pred", f"SUM(ABS({m}-a)) AS {m}_abs",
                          f"SUM(POW({m}-a,2)) AS {m}_sq"])
        row = con.execute(f"""
            WITH aggregate AS (
                SELECT {groups}, SUM(actual) AS a, {sums}
                FROM {source} GROUP BY {groups}
            )
            SELECT COUNT(*) AS n, SUM(a) AS a, SUM(ABS(a)) AS aa,
               {', '.join(exprs)} FROM aggregate
        """).fetchdf().iloc[0]
        for m in PRED:
            rows.append(dict(month=month, model=m, level=level, rows=row["n"],
                actual_sum=row["a"], pred_sum=row[f"{m}_pred"], actual_abs=row["aa"],
                abs_error=row[f"{m}_abs"], sq_error=row[f"{m}_sq"]))
    return pd.DataFrame(rows)


def save_figures(monthly, peaks, feeders, fallback, selected, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bars(data, field, name, ylabel, title):
        p = data.pivot(index="model", columns="month", values=field).reindex(PRED)
        ax = p.plot.bar(figsize=(12, 5), color=["#2869a7", "#e28a31"])
        ax.set_ylabel(ylabel); ax.set_title(title); ax.set_xlabel("Baseline ID")
        ax.tick_params(axis="x", rotation=0); ax.grid(axis="y", alpha=.2)
        ax.figure.tight_layout(); ax.figure.savefig(fig_dir / name, dpi=160)
        plt.close(ax.figure)

    bars(monthly, "wape_pct", "baseline_wape_comparison.png", "WAPE (%)", "Monthly fixed-origin baseline WAPE")
    bars(monthly, "mae", "baseline_mae_comparison.png", "MAE (recorded kWh)", "Monthly baseline MAE")
    bars(peaks[peaks["peak_definition"] == "empirical_system"], "wape_pct",
         "baseline_peak_hour_performance.png", "WAPE (%)", "System empirical peak-hour error")
    p = monthly.pivot(index="month", columns="model", values="wape_pct")
    ax = p.plot(marker="o", figsize=(12, 5))
    ax.set_ylabel("WAPE (%)"); ax.set_title("Baseline performance across validation months")
    ax.grid(alpha=.2); ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "baseline_monthly_performance.png", dpi=160); plt.close(ax.figure)
    data = feeders[feeders["model"] == selected]
    values = [data.loc[data["month"] == m, "wape_pct"].dropna().to_numpy() for m in FOLDS if m != "2026-10"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(values, showfliers=False); ax.set_xticks([1, 2], ["August", "September"])
    ax.set_ylabel("Feeder WAPE (%)"); ax.set_title(f"{selected} feeder error distribution (zero denominators excluded)")
    fig.tight_layout(); fig.savefig(fig_dir / "baseline_feeder_error_distribution.png", dpi=160); plt.close(fig)
    p = fallback[fallback["month"] == "2026-10"].pivot(index="model", columns="source", values="percentage").fillna(0)
    ax = p.reindex(PRED).plot.bar(stacked=True, figsize=(12, 5), colormap="tab20")
    ax.set_ylabel("October prediction rows (%)"); ax.set_title("Primary predictions and fallback usage")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5)); ax.tick_params(axis="x", rotation=0)
    ax.figure.tight_layout(); ax.figure.savefig(fig_dir / "baseline_fallback_coverage.png", dpi=160); plt.close(ax.figure)


def main(batches):
    import duckdb
    root = ROOT
    data = root / "data" / "processed" / "load_survey"
    stats = root / "outputs" / "analysis_reports" / "statistics"
    figs = root / "outputs" / "analysis_reports" / "figures"
    output = root / "outputs" / "forecasting" / "baselines"
    for p in (stats, figs, output):
        p.mkdir(parents=True, exist_ok=True)
    files = {s: sorted((data / s / "feeder_load_survey").glob("*.parquet"))
             for s in ("train", "val", "test")}
    for split, paths in files.items():
        if not paths:
            raise FileNotFoundError(f"No processed {split} Parquet files at {data / split / 'feeder_load_survey'}")
    hist_sql = parquet(files["train"] + files["val"])
    test_sql = parquet(files["test"])
    begin = time.monotonic()
    print("\n--- TASK 2.6 CONFIGURATION ---")
    print(f"Data: {data}\nModels: {len(MODELS)}\nBatches: {batches}\nMemory: 2GB\nThreads: 1")
    print("Forecast horizon: full month, fixed origin. No future actual values as features.")
    print("WAPE: ratio and percentage. Target unchanged. Peak hours: 7, 8, 18, 22 and evening 19–22.")
    # Unique temporary filesystem directory; no unrelated user output is deleted.
    with tempfile.TemporaryDirectory(prefix="baseline_work_", dir=output) as td:
        work = Path(td)
        con = duckdb.connect()
        try:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={sqlstr((work / 'spill').as_posix())}")
            # Metadata is static, not target-derived. Validate uniqueness across all splits.
            mcols = ", ".join([KEY] + META)
            metadata = con.execute(f"""
                SELECT DISTINCT {mcols} FROM (
                    SELECT {mcols} FROM {hist_sql}
                    UNION ALL SELECT {mcols} FROM {test_sql}
                ) q
            """).fetchdf()
            metadata[META] = metadata[META].fillna("__UNKNOWN__")
            metadata = metadata.drop_duplicates()
            if metadata[KEY].isna().any() or metadata[KEY].duplicated().any():
                raise ValueError("Static metadata is not one-to-one by METER_CODE")
            print(f"Metadata mapping: {len(metadata):,} feeders; PASS")
            gps = {}
            for month, (cutoff, _) in FOLDS.items():
                print(f"Building cutoff-safe pooled fallback profiles for {month}...", flush=True)
                gps[month] = load_globals(con, hist_sql, cutoff)

            monthly_parts, feeder_parts, peak_parts, fallback_rows, audit = [], [], [], [], []
            file_parts = {m: [] for m in FOLDS}
            totals = {m: 0 for m in FOLDS}
            total_hist = 0
            t = "CAST(INTERVAL_END_TIME AS TIMESTAMP) - INTERVAL '15 minutes'"
            for b in range(batches):
                print(f"\nProcessing feeder batch {b+1}/{batches}", flush=True)
                where = f"hash({KEY}) % {batches} = {b}"
                hist = con.execute(f"""
                    SELECT {KEY}, CAST({END} AS TIMESTAMP) AS {END}, CAST("{TARGET}" AS DOUBLE) AS actual
                    FROM {hist_sql} WHERE {where}
                    AND {t} >= {stamp(START)} AND {t} < {stamp(OCT)}
                """).fetchdf()
                hist = with_calendar(hist)
                check_keys(hist, "Historical"); check_target(hist, "Historical")
                total_hist += len(hist)
                test = con.execute(f"""
                    SELECT {KEY}, CAST({END} AS TIMESTAMP) AS {END}
                    FROM {test_sql} WHERE {where}
                """).fetchdf()
                test = with_calendar(test)
                check_keys(test, "October")
                for month, (cutoff, stop) in FOLDS.items():
                    h = hist[hist["start"] < cutoff]
                    if month == "2026-10":
                        future = test
                    else:
                        future = hist[(hist["start"] >= cutoff) & (hist["start"] < stop)]
                    if future.empty:
                        continue
                    if ((future["start"] < cutoff) | (future["start"] >= stop)).any():
                        raise ValueError(f"{month}: forecast key outside month")
                    future = future.merge(metadata, on=KEY, how="left", validate="many_to_one")
                    if future[META].isna().any().any():
                        raise ValueError(f"{month}: missing static metadata")
                    preds, usage = predict_batch(h, future, cutoff, gps[month])
                    frame = future[[KEY, END] + META].copy()
                    if month != "2026-10":
                        frame["actual"] = future["actual"].to_numpy()
                    for m, p in preds.items():
                        frame[m] = p
                    if len(frame) != len(future) or not frame[[KEY, END]].equals(future[[KEY, END]]):
                        raise ValueError("Prediction keys changed")
                    check_keys(frame, month)
                    totals[month] += len(frame)
                    known = future[KEY].isin(h[KEY].unique())
                    audit.append(dict(month=month, batch=b, history_rows=len(h),
                                      forecast_rows=len(frame), cold_start_rows=int((~known).sum()),
                                      latest_history_start=str(h["start"].max()),
                                      forecast_origin=str(cutoff), key_validation="PASS",
                                      no_future_history="PASS"))
                    fallback_rows.extend(dict(month=month, model=m, source=s, rows=n) for m,s,n in usage)
                    for model in PRED:
                        if sum(n for m,s,n in usage if m == model) != len(frame):
                            raise ValueError(f"{month}: fallback count mismatch")
                    if month != "2026-10":
                        monthly_parts.append(metrics_rows(frame, month))
                        feeder_parts.append(metrics_rows(frame, month, [KEY]))
                        hour = future["start"].dt.hour
                        for name, hours in PEAKS.items():
                            mask = hour.isin(hours).to_numpy()
                            if mask.any():
                                p = metrics_rows(frame.loc[mask], month)
                                p["peak_definition"] = name
                                peak_parts.append(p)
                    part = work / f"{month}_{b:03d}.parquet"
                    write_parquet(con, frame, part)
                    file_parts[month].append(part)
                    print(f"  {month}: {len(frame):,} predictions; keys/leakage PASS", flush=True)
                    del frame, future, preds
                del hist, test
            if total_hist != 34992640 + 6256488:
                raise ValueError(f"Unexpected historical row count: {total_hist:,}")
            if totals != EXPECTED:
                raise ValueError(f"Unexpected monthly key counts: {totals}; expected {EXPECTED}")
            monthly = finish_metrics(monthly_parts, [])
            feeders = finish_metrics(feeder_parts, [KEY])
            peaks = finish_metrics(peak_parts, ["peak_definition"])
            fallback = pd.DataFrame(fallback_rows).groupby(
                ["month", "model", "source"], as_index=False)["rows"].sum()
            fallback["percentage"] = 100 * fallback["rows"] / fallback["month"].map(totals)
            reconciled = fallback.groupby(["month","model"])["rows"].sum()
            if any(n != totals[m] for (m, model), n in reconciled.items()):
                raise ValueError("Fallback aggregate reconciliation failed")
            august = monthly[monthly["month"] == "2026-08"].sort_values(["wape", "model"])
            if not np.isfinite(august["wape"]).any():
                raise ValueError("No defined August WAPE")
            chosen = august.iloc[0]["model"]

            # Export identical validation keys + actual and all models.
            # October candidate file contains exactly official columns.
            hierarchy_parts = []
            validation = []
            for month, paths in file_parts.items():
                src = parquet(paths)
                n, feeders_n = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT {KEY}) FROM {src}").fetchone()
                if n != EXPECTED[month] or (month == "2026-10" and feeders_n != 1387):
                    raise ValueError(f"{month}: export count reconciliation failed")
                name = f"{month}_all_baselines.parquet"
                tmp = work / name
                con.execute(f"COPY (SELECT * FROM {src}) TO {sqlstr(tmp.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)")
                # Key uniqueness established within each disjoint DuckDB hash batch.
                if month != "2026-10":
                    print(f"Evaluating hierarchy for {month}...", flush=True)
                    hierarchy_parts.append(hierarchy_metrics(con, tmp, month))
                else:
                    submission_tmp = work / "october_baseline_candidate.parquet"
                    con.execute(f"""
                        COPY (SELECT {KEY}, {END}, CAST({chosen} AS DOUBLE) AS pred_kwh_import
                              FROM {parquet([tmp])})
                        TO {sqlstr(submission_tmp.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)
                    """)
                    rn, bad = con.execute(f"""
                        SELECT COUNT(*), COUNT(*) FILTER (
                          WHERE pred_kwh_import IS NULL OR NOT isfinite(pred_kwh_import) OR pred_kwh_import < 0
                        ) FROM {parquet([submission_tmp])}
                    """).fetchone()
                    if rn != EXPECTED[month] or bad != 0:
                        raise ValueError("October candidate validation failed")
                    submission_tmp.replace(output / submission_tmp.name)
                tmp.replace(output / name)
                validation.append(dict(month=month, expected_rows=EXPECTED[month], predicted_rows=n,
                                       feeders=feeders_n, missing_predictions=0,
                                       duplicate_keys=0, status="PASS"))
            hierarchy = finish_metrics(hierarchy_parts, ["level"])
            # Improvement relative to BOTH internal fixed-origin references.
            for ref in ("B4", "B5"):
                ref_wape = monthly[monthly.model == ref].set_index("month")["wape"]
                monthly[f"improvement_vs_{ref}_pct"] = 100 * (
                    1 - monthly["wape"] / monthly["month"].map(ref_wape).replace(0, np.nan))
            monthly["selected_on_august"] = monthly["model"] == chosen
            reports = {
                "baseline_model_comparison.csv": monthly,
                "baseline_monthly_metrics.csv": monthly,
                "baseline_feeder_metrics.csv": feeders,
                "baseline_peak_hour_metrics.csv": peaks,
                "baseline_fallback_summary.csv": fallback,
                "baseline_prediction_validation.csv": pd.DataFrame(validation),
                "baseline_fold_batch_audit.csv": pd.DataFrame(audit),
                "baseline_hierarchy_metrics.csv": hierarchy,
            }
            for name, df in reports.items():
                df.to_csv(stats / name, index=False)
            save_figures(monthly, peaks, feeders, fallback, chosen, figs)

            # Plot aligned observed-key system aggregate for a short August view,
            # not hypothetical total system load for non-reporting feeders.
            import matplotlib.pyplot as plt
            source = parquet([output / "2026-08_all_baselines.parquet"])
            p = con.execute(f"""
                SELECT {END}, SUM(actual) AS actual, SUM({chosen}) AS predicted
                FROM {source}
                WHERE {END} > TIMESTAMP '2026-08-01 00:00:00'
                  AND {END} <= TIMESTAMP '2026-08-08 00:00:00'
                GROUP BY {END} ORDER BY {END}
            """).fetchdf()
            ax = p.set_index(END).plot(figsize=(12, 5), color=["#222222", "#2869a7"])
            ax.set_ylabel("Recorded kWh per interval (observed keys)")
            ax.set_title(f"August observed-key coincident energy: actual vs {chosen}")
            ax.figure.tight_layout()
            ax.figure.savefig(figs / "baseline_actual_vs_predicted.png", dpi=160)
            plt.close(ax.figure)
            report = root / "outputs" / "analysis_reports" / "baseline_report.md"
            report.write_text(
                "# Task 2.6 — Fixed-origin baseline forecasting\n\n"
                f"Selected on August WAPE: {chosen} ({MODELS[chosen]}). September is a separate robustness check.\n\n"
                "No October actuals were used or scored. Daily, weekly and 28-day windows repeat the final pre-cutoff "
                "calendar window; missing historical keys use a deterministic fallback. This is not guaranteed to match the "
                "organisers' lag scoring protocol. WAPE is reported as a ratio and percentage. All predictions retain raw "
                "Int-kWh-I units. Hierarchy metrics use common observed keys, not full physical grid energy. "
                "September coverage is incomplete. All observed zeros are retained. Metadata-derived fallback is observation-weighted.\n",
                encoding="utf-8")
            print("\n--- BASELINE MODEL COMPARISON ---")
            print(monthly[["month","model","model_name","wape_pct","mae","rmse","bias_pct"]]
                  .sort_values(["month","wape_pct"]).round(4).to_string(index=False))
            print("\n--- PREDICTION KEY VALIDATION ---")
            print(pd.DataFrame(validation).to_string(index=False))
            print(f"\nSelected using August only: {chosen} — {MODELS[chosen]}")
            print(f"October candidate: {output / 'october_baseline_candidate.parquet'}")
            print(f"Elapsed seconds: {time.monotonic()-begin:.1f}")
            print("\n========================================\nTASK 2.6 PROCESSING COMPLETE\n========================================")
            print(f"Statistics: {stats}\nFigures: {figs}\nReport: {report}")
        finally:
            con.close()


def self_test():
    # Entirely synthetic examples; no challenge files are accessed.
    cutoff = pd.Timestamp("2026-08-01")
    raw = pd.DataFrame({KEY: ["A","A","A"], END: pd.to_datetime([
        "2026-07-25 00:15","2026-07-31 00:15","2026-07-31 00:30"]),
        "actual": [6., 0., 4.]})
    h = with_calendar(raw)
    f = with_calendar(pd.DataFrame({KEY: ["A","A","B","A"], END: pd.to_datetime([
        "2026-08-01 00:15","2026-08-08 00:15","2026-08-01 00:30","2026-08-01 00:30"])}))
    for c in META:
        f[c] = "X"
    leaf = pd.DataFrame({"circle":["X","X"],"division":["X","X"],"substation":["X","X"],
                         "slot":[0,1],"s":[6.,4.],"n":[2,1]})
    gp = globals_from_leaf(leaf)
    p, usage = predict_batch(h, f, cutoff, gp)
    assert p["B3"][0] == 0 and p["B3"][1] == 0, "Daily phase/observed zero"
    assert p["B4"][0] == 6 and p["B4"][1] == 6, "Weekly phase repeats"
    assert p["B3"][3] == 4, "15-minute phase"
    assert p["B2"][2] == 4, "Cold-start slot fallback"
    assert np.isclose(p["B1"][0], 10/3), "Weighted global mean"
    assert all(np.isfinite(x).all() for x in p.values())
    for m in PRED:
        assert sum(n for mm,s,n in usage if mm == m) == len(f)
    bad = h.copy(); bad.loc[0,"start"] = cutoff
    try:
        predict_batch(bad, f, cutoff, gp)
    except ValueError:
        pass
    else:
        raise AssertionError("Future history should be rejected")
    df = f[[KEY,END]].copy(); df["actual"] = [0., 2., 4., 4.]
    for m in PRED:
        df[m] = np.zeros(len(df))
    out = finish_metrics([metrics_rows(df,"2026-08")], [])
    assert np.allclose(out.wape, 1) and np.allclose(out.mae, 2.5)
    assert np.allclose(out.rmse, 3)
    empty = h.iloc[0:0]
    ep, _ = predict_batch(empty, f, cutoff, gp)
    assert np.isfinite(ep["B7"]).all(), "Entirely cold batch"
    print("Synthetic checks PASS: phases, zeros, fallback, coverage, leakage, WAPE, MAE, RMSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.batches < 1:
            parser.error("--batches must be positive")
        main(args.batches)
