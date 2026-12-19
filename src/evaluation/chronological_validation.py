"""Task 2.8 — expanding-window monthly baseline backtesting.
Place beside baseline_models.py in src/. Run from the repository root:
    python src/chronological_validation.py --self-test
    python src/chronological_validation.py
Reuses Task 2.6 August/September forecasts; never scores hidden October.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
from src.forecasting import baseline_models as bm

ROOT = Path(__file__).resolve().parents[2]
KEY, END, TARGET, META = bm.KEY, bm.END, bm.TARGET, bm.META
MODELS, PRED = bm.MODELS, bm.PRED
START = pd.Timestamp("2025-10-01")
OCT = pd.Timestamp("2026-10-01")
EXPECTED = {
    "2026-05": (3678110, 1279), "2026-06": (3540233, 1265),
    "2026-07": (3650381, 1299), "2026-08": (3679329, 1282),
    "2026-09": (2577159, 1352), "2026-10": (3771493, 1387),
}


@dataclass(frozen=True)
class Fold:
    month: str
    origin: pd.Timestamp
    end: pd.Timestamp
    role: str

    @property
    def expected_intervals(self):
        return int((self.end-self.origin) / pd.Timedelta(minutes=15))


def make_folds():
    roles = ["development", "development", "development",
             "original_baseline_selection", "robustness", "hidden_test"]
    return [
        Fold(x.strftime("%Y-%m"), x, x + pd.offsets.MonthBegin(1), role)
        for x, role in zip(pd.date_range("2026-05-01", "2026-10-01", freq="MS"), roles)
    ]


def split_fold(history, fold):
    # Interval ending exactly at the cutoff belongs to history, not forecast.
    h = history[(history["start"] >= START) & (history["start"] < fold.origin)]
    v = history[(history["start"] >= fold.origin) & (history["start"] < fold.end)]
    if not h.empty and h["start"].max() >= fold.origin:
        raise ValueError("Future target leaked into history")
    return h, v


def horizon_week(start, origin):
    # Days 1–7 => week 1; days 29–31 => week 5.
    return ((start - origin).dt.days // 7 + 1).astype("int8")


def aligned(frame, reference, month, predictions, check_actual=True):
    """Key-exact comparison to original supplied rows, with no silent inner join."""
    bm.check_keys(frame, month + " predictions")
    bm.check_keys(reference, month + " reference")
    a = frame.sort_values([KEY, END]).reset_index(drop=True)
    b = reference.sort_values([KEY, END]).reset_index(drop=True)
    # Compare values rather than pandas string dtype implementation details.
    if len(a) != len(b) or not np.array_equal(a[KEY].to_numpy(), b[KEY].to_numpy()) or not np.array_equal(
        pd.to_datetime(a[END]).to_numpy(dtype="datetime64[ns]"),
        pd.to_datetime(b[END]).to_numpy(dtype="datetime64[ns]"),
    ):
        raise ValueError(f"{month}: predictions and original keys differ")
    if check_actual and not np.array_equal(a["actual"].to_numpy(float), b["actual"].to_numpy(float)):
        raise ValueError(f"{month}: saved actual readings differ from processed input")
    for m in predictions:
        p = a[m].to_numpy(float)
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError(f"{month}: {m} contains missing, nonfinite or negative predictions")
    return a, b


def pooled(monthly, month_list, label):
    """Pool additive errors, not average WAPE. Excludes hidden test."""
    p = monthly[monthly.month.isin(month_list)].copy()
    p["month"] = label
    return bm.finish_metrics([p], []).rename(columns={"month": "scope"})


def safe_calendar(df):
    # Explicit modern spelling; does not depend on baseline_models.py's pandas version.
    df = df.copy()
    df[END] = pd.to_datetime(df[END])
    df["start"] = df[END] - pd.Timedelta(minutes=15)
    df["slot"] = (df["start"].dt.hour * 4 + df["start"].dt.minute // 15).astype("int16")
    df["weekday"] = df["start"].dt.day_of_week.astype("int8")
    return df


def validate_previous_audit(stats):
    p = stats / "baseline_fold_batch_audit.csv"
    if not p.exists():
        raise FileNotFoundError(f"Task 2.6 provenance report missing: {p}")
    a = pd.read_csv(p, dtype={"month": str})
    for fold in make_folds()[3:]:
        z = a[a.month == fold.month]
        if z.empty or z.forecast_rows.sum() != EXPECTED[fold.month][0]:
            raise ValueError(f"{fold.month}: prior batch audit count mismatch")
        if not ((z.key_validation == "PASS") & (z.no_future_history == "PASS")).all():
            raise ValueError(f"{fold.month}: prior baseline audit not PASS")
        if not (pd.to_datetime(z.forecast_origin) == fold.origin).all():
            raise ValueError(f"{fold.month}: prior forecast origin mismatch")
        history_end = pd.to_datetime(z.latest_history_start, errors="coerce")
        if ((z.history_rows > 0) & (history_end.isna() | (history_end >= fold.origin))).any():
            raise ValueError(f"{fold.month}: invalid latest history timestamp in prior audit")
    print("Task 2.6 provenance audit: PASS")


def figures(monthly, horizon, comparison, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    p = monthly.pivot(index="month", columns="model", values="wape_pct").reindex(columns=PRED)
    fig, ax = plt.subplots(figsize=(12,5))
    sns.heatmap(p.T, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "WAPE (%)"})
    ax.set_title("Monthly fixed-origin backtesting: WAPE (%)")
    fig.tight_layout(); fig.savefig(fig_dir / "backtest_monthly_heatmap.png", dpi=160); plt.close(fig)
    ax = p[["B3","B4","B5","B6","B8","B9"]].plot(marker="o", figsize=(11,5))
    ax.set_ylabel("WAPE (%)"); ax.set_title("Seasonal and profile baseline stability")
    ax.grid(alpha=.25); ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "backtest_baseline_stability.png", dpi=160); plt.close(ax.figure)
    h = horizon[horizon.model=="B8"].pivot(index="horizon_week", columns="month", values="wape_pct")
    ax = h.plot(marker="o", figsize=(10,5))
    ax.set_xticks([1,2,3,4,5]); ax.set_xlabel("Week of forecast month (fixed origin)")
    ax.set_ylabel("WAPE (%)"); ax.set_title("B8 error by forecast horizon")
    ax.grid(alpha=.25); ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "backtest_horizon_error.png", dpi=160); plt.close(ax.figure)
    c = comparison[comparison.scope=="all_observed_months"].sort_values("wape_pct")
    ax = c.plot.bar(x="model", y="wape_pct", legend=False, figsize=(10,5), color="#3276ad")
    ax.set_ylabel("Pooled WAPE (%)"); ax.set_title("Descriptive pooled errors across five months")
    ax.tick_params(axis="x", rotation=0); ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "backtest_pooled_wape.png", dpi=160); plt.close(ax.figure)


def main(batches):
    import duckdb
    folds = make_folds()
    data = ROOT / "data" / "processed" / "load_survey"
    stats = ROOT / "outputs" / "analysis_reports" / "statistics"
    figs = ROOT / "outputs" / "analysis_reports" / "figures"
    baseline_dir = ROOT / "outputs" / "forecasting" / "baselines"
    out = ROOT / "outputs" / "forecasting" / "backtests"
    for p in (stats, figs, out):
        p.mkdir(parents=True, exist_ok=True)
    files = {s: sorted((data/s/"feeder_load_survey").glob("*.parquet")) for s in ("train","val","test")}
    if not all(files.values()):
        raise FileNotFoundError(f"Missing processed parquet split in {data}")
    reuse = {m: baseline_dir/f"{m}_all_baselines.parquet" for m in ("2026-08","2026-09")}
    candidate = baseline_dir / "october_baseline_candidate.parquet"
    for p in [*reuse.values(), candidate]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing completed Task 2.6 output: {p}")
    validate_previous_audit(stats)
    hist_sql = bm.parquet(files["train"]+files["val"])
    early_sql = bm.parquet(files["train"])
    test_sql = bm.parquet(files["test"])
    t = f"CAST({END} AS TIMESTAMP) - INTERVAL '15 minutes'"
    begin = time.monotonic()
    print("\n--- TASK 2.8 CONFIGURATION ---")
    print(f"Folds: 5 scored + October hidden\nModels: 10\nBatches: {batches}\nMemory: 2GB\nThreads: 1")
    print("May-July recomputed; August-September verified and reused; October keys verified only.")
    with tempfile.TemporaryDirectory(prefix="backtest_work_",dir=out) as td:
        work = Path(td)
        con = duckdb.connect()
        try:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={bm.sqlstr((work/'spill').as_posix())}")
            cols = ", ".join([KEY]+META)
            metadata = con.execute(f"""
                SELECT DISTINCT {cols} FROM (
                    SELECT {cols} FROM {hist_sql} UNION ALL SELECT {cols} FROM {test_sql}
                )
            """).fetchdf()
            metadata[META] = metadata[META].fillna("__UNKNOWN__")
            metadata = metadata.drop_duplicates()
            if metadata[KEY].isna().any() or metadata[KEY].duplicated().any():
                raise ValueError("Non-unique static metadata")
            gps = {}
            for f in folds[:3]:
                print(f"Preparing pooled history before {f.origin.date()}...", flush=True)
                gps[f.month] = bm.load_globals(con, early_sql, f.origin)
            monthly_parts, horizon_parts, cold_parts, peak_parts = [], [], [], []
            audit, usage = [], []
            fragments = {f.month: [] for f in folds[:3]}
            for b in range(batches):
                print(f"\nProcessing batch {b+1}/{batches}", flush=True)
                where = f"hash({KEY}) % {batches} = {b}"
                raw = con.execute(f"""
                    SELECT {KEY}, CAST({END} AS TIMESTAMP) AS {END},
                           CAST("{TARGET}" AS DOUBLE) AS actual
                    FROM {hist_sql} WHERE {where} AND {t} >= {bm.stamp(START)}
                          AND {t} < {bm.stamp(OCT)}
                """).fetchdf()
                raw = safe_calendar(raw)
                bm.check_keys(raw,"history"); bm.check_target(raw,"history")
                for f in folds:
                    h, v = split_fold(raw, f)
                    if f.role == "hidden_test":
                        v = safe_calendar(con.execute(f"""
                            SELECT {KEY}, CAST({END} AS TIMESTAMP) AS {END}
                            FROM {test_sql} WHERE {where}
                        """).fetchdf())
                        saved = con.execute(f"""
                            SELECT {KEY}, {END}, pred_kwh_import FROM {bm.parquet([candidate])}
                            WHERE {where}
                        """).fetchdf()
                        aligned(saved,v,f.month,["pred_kwh_import"],False)
                        provenance = "Task 2.6 candidate; keys verified; not scored"
                    elif f.month in reuse:
                        saved = con.execute(f"SELECT * FROM {bm.parquet([reuse[f.month]])} WHERE {where}").fetchdf()
                        frame, v = aligned(saved,v,f.month,PRED)
                        provenance = "Task 2.6 reused; key/target equality verified"
                    else:
                        # Future keys and metadata only passed to forecasting function.
                        future = v.drop(columns=["actual"]).merge(metadata,on=KEY,how="left",validate="many_to_one")
                        if future[META].isna().any().any():
                            raise ValueError("Metadata missing")
                        if len(v):
                            preds, counts = bm.predict_batch(h,future,f.origin,gps[f.month])
                            frame = future[[KEY,END]+META].copy()
                            frame["actual"] = v["actual"].to_numpy()
                            for model,p in preds.items():
                                frame[model] = p
                            frame,v = aligned(frame,v,f.month,PRED)
                            for model,source,n in counts:
                                usage.append(dict(month=f.month,model=model,source=source,rows=n))
                            for model in PRED:
                                if sum(n for m,s,n in counts if m==model) != len(v):
                                    raise ValueError("Fallback count mismatch")
                            path = work/f"{f.month}_{b:03d}.parquet"
                            bm.write_parquet(con,frame,path)
                            fragments[f.month].append(path)
                        provenance = "Task 2.8 recomputed; fixed origin"
                    if ((v["start"] < f.origin) | (v["start"] >= f.end)).any():
                        raise ValueError(f"{f.month}: forecast key outside fold")
                    known = v[KEY].isin(h[KEY].unique())
                    audit.append(dict(month=f.month,role=f.role,batch=b,
                        history_start=str(START),forecast_origin=str(f.origin),forecast_end_exclusive=str(f.end),
                        latest_history_start=str(h["start"].max()),
                        history_rows=len(h),history_feeders=h[KEY].nunique(),
                        forecast_rows=len(v),forecast_feeders=v[KEY].nunique(),
                        cold_start_rows=int((~known).sum()),cold_start_feeders=v.loc[~known,KEY].nunique(),
                        status="PASS",provenance=provenance))
                    if f.role != "hidden_test" and len(v):
                        frame["horizon_week"] = horizon_week(v["start"],f.origin).to_numpy()
                        frame["history_status"] = np.where(known.to_numpy(),"known_feeder","cold_start")
                        monthly_parts.append(bm.metrics_rows(frame,f.month))
                        horizon_parts.append(bm.metrics_rows(frame,f.month,["horizon_week"]))
                        cold_parts.append(bm.metrics_rows(frame,f.month,["history_status"]))
                        # Fixed evening hours, not a peak definition learned using later folds.
                        peak = v["start"].dt.hour.isin([19,20,21,22]).to_numpy()
                        if peak.any():
                            peak_parts.append(bm.metrics_rows(frame.loc[peak],f.month))
                    print(f"  {f.month}: {len(v):,} rows | cutoff/key PASS",flush=True)
                del raw
            detail = pd.DataFrame(audit)
            summary = detail.groupby(["month","role"],as_index=False).agg(
                history_rows=("history_rows","sum"),history_feeders=("history_feeders","sum"),
                forecast_rows=("forecast_rows","sum"),forecast_feeders=("forecast_feeders","sum"),
                cold_start_rows=("cold_start_rows","sum"),cold_start_feeders=("cold_start_feeders","sum"))
            for f in folds:
                row = summary[summary.month==f.month].iloc[0]
                if (int(row.forecast_rows),int(row.forecast_feeders)) != EXPECTED[f.month]:
                    raise ValueError(f"{f.month}: row or feeder count differs from established processed data")
            summary["expected_reporting_feeder_intervals"] = [
                int(row.forecast_feeders) * next(f.expected_intervals for f in folds if f.month==row.month)
                for row in summary.itertuples()]
            summary["coverage_pct"] = 100*summary.forecast_rows/summary.expected_reporting_feeder_intervals
            summary["cold_start_row_pct"] = 100*summary.cold_start_rows/summary.forecast_rows
            summary["status"] = "PASS"
            summary["scored"] = summary.month!="2026-10"
            monthly = bm.finish_metrics(monthly_parts,[])
            horizon = bm.finish_metrics(horizon_parts,["horizon_week"])
            cold = bm.finish_metrics(cold_parts,["history_status"])
            peak = bm.finish_metrics(peak_parts,[])
            # All models must evaluate precisely the same observed rows; WAPE denominator reconciliation.
            for f in folds[:5]:
                scores = monthly[monthly.month==f.month]
                if len(scores)!=10 or not (scores.rows==EXPECTED[f.month][0]).all():
                    raise ValueError(f"{f.month}: model coverage mismatch")
                if not np.allclose(scores.actual_abs,scores.actual_abs.iloc[0]):
                    raise ValueError(f"{f.month}: actual WAPE denominators differ")
                for grouped in (horizon,cold):
                    totals = grouped[grouped.month==f.month].groupby("model")["rows"].sum()
                    if len(totals)!=10 or not (totals==EXPECTED[f.month][0]).all():
                        raise ValueError(f"{f.month}: subgroup coverage mismatch")
            comparison = pd.concat([
                pooled(monthly,["2026-05","2026-06","2026-07"],"development_may_jul"),
                pooled(monthly,["2026-08"],"original_selection_aug"),
                pooled(monthly,["2026-09"],"robustness_sep"),
                pooled(monthly,[f.month for f in folds[:5]],"all_observed_months")
            ],ignore_index=True)
            comparison["rank_within_scope"] = comparison.groupby("scope")["wape"].rank(method="min").astype(int)
            monthly["rank_in_month"] = monthly.groupby("month")["wape"].rank(method="min").astype(int)
            stability = monthly.groupby(["model","model_name"],as_index=False).agg(
                mean_month_wape_pct=("wape_pct","mean"),
                std_month_wape_pct=("wape_pct","std"),
                worst_month_wape_pct=("wape_pct","max"),
                best_month_wape_pct=("wape_pct","min"),
                monthly_wins=("rank_in_month",lambda x: int((x==1).sum())))
            stability = stability.merge(comparison[comparison.scope=="all_observed_months"][["model","wape_pct"]]
                                        .rename(columns={"wape_pct":"pooled_wape_pct"}),on="model")
            config = pd.DataFrame([dict(month=f.month,role=f.role,history_start=str(START),
                origin=str(f.origin),forecast_end_exclusive=str(f.end),interval_minutes=15,
                expected_keys=EXPECTED[f.month][0],expected_feeders=EXPECTED[f.month][1],
                scoring_allowed=f.role!="hidden_test") for f in folds])
            fallback = pd.DataFrame(usage).groupby(["month","model","source"],as_index=False)["rows"].sum()
            prior = pd.read_csv(stats/"baseline_fallback_summary.csv")
            prior = prior[prior.month.isin(["2026-08","2026-09","2026-10"])][["month","model","source","rows"]]
            fallback = pd.concat([fallback,prior],ignore_index=True)
            totals = fallback.groupby(["month","model"])["rows"].sum()
            for (month,model),n in totals.items():
                if n!=EXPECTED[month][0]:
                    raise ValueError(f"{month}: {model} fallback reconciliation failed")
            if len(totals)!=60:
                raise ValueError("Incomplete fallback inventory")
            fallback["percentage"] = 100*fallback.rows/fallback.month.map({m:x[0] for m,x in EXPECTED.items()})
            for month,paths in fragments.items():
                tmp = work/f"{month}_all_baselines.parquet"
                con.execute(f"COPY (SELECT * FROM {bm.parquet(paths)}) TO {bm.sqlstr(tmp.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)")
                n = con.execute(f"SELECT COUNT(*) FROM {bm.parquet([tmp])}").fetchone()[0]
                if n!=EXPECTED[month][0]: raise ValueError("Prediction export row mismatch")
                tmp.replace(out/tmp.name)
            outputs={"backtest_fold_config.csv":config,"backtest_fold_audit.csv":detail,
                     "backtest_fold_summary.csv":summary,"backtest_monthly_metrics.csv":monthly,
                     "backtest_pooled_metrics.csv":comparison,"backtest_model_stability.csv":stability,
                     "backtest_horizon_metrics.csv":horizon,"backtest_cold_start_metrics.csv":cold,
                     "backtest_evening_peak_metrics.csv":peak,"backtest_fallback_summary.csv":fallback}
            for name,df in outputs.items():
                df.to_csv(stats/name,index=False)
            figures(monthly,horizon,comparison,figs)
            dev = comparison[comparison.scope=="development_may_jul"].sort_values("wape")
            best = dev.iloc[0]
            # August-chosen B8 remains fixed; this retrospective comparison does not
            # convert any previously inspected month into an independent holdout.
            report = ROOT/"outputs" / "analysis_reports"/"chronological_validation_report.md"
            report.write_text(
                "# Task 2.8 — Expanding-window backtesting\n\n"
                "May–July were recomputed using cutoff-only history; August/September predictions were reused "
                "after exact key/actual reconciliation and prior audit checks. October was key-validated only. "
                "All models use identical observed keys. Missing timestamps are not zero-filled. "
                "September is incomplete and its coverage limits interpretations. "
                "Future calendar keys and static metadata are allowed; future actuals are forbidden. "
                "Peak definition is fixed at 19–22 IST.\n\n"
                f"Best pooled May–July development baseline: {best.model} ({best.model_name}), WAPE {best.wape_pct:.4f}%.\n\n"
                "B8 remains the original August-selected benchmark; all five months are descriptive now, "
                "not an untouched test. The 28-day and weekly naive references are internal fixed-origin repeats, "
                "not guaranteed identical to official scoring. Use the fold config for later ML feature fitting, "
                "and score on identical observed keys before comparing errors.\n",
                encoding="utf-8")
            print("\n--- FOLD COVERAGE / LEAKAGE AUDIT ---")
            print(summary[["month","history_rows","forecast_rows","forecast_feeders","coverage_pct","cold_start_feeders","status"]].round(4).to_string(index=False))
            print("\n--- MONTHLY WAPE (%) ---")
            print(monthly.pivot(index="model",columns="month",values="wape_pct").round(4).to_string())
            print("\n--- POOLED DEVELOPMENT RANKING (MAY-JULY) ---")
            print(dev[["model","model_name","wape_pct","mae","rmse","bias_pct","rank_within_scope"]].round(4).to_string(index=False))
            print("\n--- B8 WAPE BY HORIZON WEEK (%) ---")
            print(horizon[horizon.model=="B8"].pivot(index="horizon_week",columns="month",values="wape_pct").round(4).to_string())
            print(f"\nOriginal August-selected benchmark: B8\nBest development baseline: {best.model}")
            print("October exact keys: PASS; no October actuals scored.")
            print(f"Elapsed seconds: {time.monotonic()-begin:.1f}")
            print("\n========================================\nTASK 2.8 PROCESSING COMPLETE\n========================================")
            print(f"Statistics: {stats}\nFigures: {figs}\nReport: {report}")
        finally:
            con.close()


def self_test():
    fs = make_folds()
    assert len(fs)==6 and fs[-1].role=="hidden_test"
    assert fs[0].expected_intervals==31*96 and fs[1].expected_intervals==30*96
    f = fs[0]
    raw = safe_calendar(pd.DataFrame({KEY:["A","A","B","A"],END:pd.to_datetime([
        "2026-05-01 00:00","2026-05-01 00:15","2026-05-08 00:15","2026-06-01 00:15"]),
        "actual":[2.,0.,4.,8.]}))
    h,v = split_fold(raw,f)
    assert len(h)==1 and len(v)==2 and h.iloc[0]["actual"]==2
    assert list(horizon_week(v.start,f.origin))==[1,2]
    assert list(v[KEY].isin(h[KEY]))==[True,False]
    frame=v.copy()
    for m in PRED: frame[m]=[0.,2.]
    aligned(frame,v,f.month,PRED)
    try:
        aligned(frame.iloc[:1],v,f.month,PRED)
    except ValueError: pass
    else: raise AssertionError("Missing key not rejected")
    altered=frame.copy(); altered["actual"]+=1
    try:
        aligned(altered,v,f.month,PRED)
    except ValueError: pass
    else: raise AssertionError("Altered actual not rejected")
    bad=frame.copy(); bad["B8"]=np.nan
    try:
        aligned(bad,v,f.month,PRED)
    except ValueError: pass
    else: raise AssertionError("Invalid prediction not rejected")
    first=bm.metrics_rows(frame,"2026-05")
    second=frame.copy(); second["actual"]=[0.,12.]
    for m in PRED: second[m]=[0.,12.]
    monthly=bm.finish_metrics([first,bm.metrics_rows(second,"2026-06")],[])
    result=pooled(monthly,["2026-05","2026-06"],"test")
    assert np.allclose(result.wape,2/16), "Pool absolute errors, not monthly WAPE"
    print("Synthetic checks PASS: monthly boundaries, fold cutoff, horizon week, cold start, exact keys, actual equality, finite predictions, pooled WAPE")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--batches",type=int,default=32)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: self_test()
    elif args.batches<1: parser.error("--batches must be positive")
    else: main(args.batches)
