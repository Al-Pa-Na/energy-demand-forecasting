"""Member 2 final consolidation. Run from project root.
Validates reports and existing outputs; does not rerun model forecasting.
"""
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs" / "analysis_reports"
STATS = REPORT / "statistics"
FIGS = REPORT / "figures"
OUT = ROOT / "outputs" / "forecasting"
FINAL = OUT / "final"
EXPECTED = {
    "2026-05": (3678110, 1279, 24123916),
    "2026-06": (3540233, 1265, 27802026),
    "2026-07": (3650381, 1299, 31342259),
    "2026-08": (3679329, 1282, 34992640),
    "2026-09": (2577159, 1352, 38671969),
    "2026-10": (3771493, 1387, 41249128),
}
MODELS = {f"B{i}" for i in range(10)}
CHECKS = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(task, name, fn):
    try:
        detail = str(fn())
        status = "PASS"
    except Exception as exc:
        status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
    CHECKS.append(dict(task=task, check=name, status=status, detail=detail))
    print(f"[{status}] {task} | {name}: {detail}", flush=True)


def csv(name):
    p = STATS / name
    df = pd.read_csv(p)
    require(not df.empty, f"Empty report: {name}")
    return df


def inventory(files):
    missing = [str(p.relative_to(ROOT)) for p in files
               if not p.is_file() or p.stat().st_size == 0]
    require(not missing, "Missing/empty: " + "; ".join(missing))
    return f"{len(files)} nonempty files"


def figures(names):
    paths = [FIGS / f"{name}.png" for name in names]
    inventory(paths)
    # Validate PNG signatures, not visual or scientific interpretation.
    for p in paths:
        with p.open("rb") as handle:
            require(handle.read(8) == b"\x89PNG\r\n\x1a\n", f"Invalid PNG: {p.name}")
    return f"{len(paths)} PNG files present"


def check_target():
    t = csv("target_statistics.csv").set_index("dataset_split")
    require(set(t.index) == {"train", "val"}, "Incorrect splits")
    require(t.total_rows.to_dict() == {"train":34993825, "val":6256488}, "Row count mismatch")
    require((t[["null_count","non_finite_count","negative_count"]] == 0).all().all(),
            "Invalid target values")
    require((t.total_rows == t.valid_readings).all(), "Invalid target count")
    return "41,250,313 valid target readings; 0 invalid"


def check_temporal():
    t = csv("monthly_temporal_statistics.csv")
    t["month"] = pd.to_datetime(t.month_start).dt.strftime("%Y-%m")
    require(not t.month.duplicated().any(), "Duplicate month")
    require(np.allclose(t.coverage_percentage,
            100*t.observed_records/t.expected_records_observed_feeders), "Coverage mismatch")
    require(t.loc[t.dataset_split=="train","observed_records"].sum() == 34992640,
            "Training time-window count mismatch")
    require(t.loc[t.dataset_split=="val","observed_records"].sum() == 6256488,
            "Validation time-window count mismatch")
    for month,(rows,feeders,_) in EXPECTED.items():
        if month=="2026-10": continue
        r=t[t.month==month].iloc[0]
        require((r.observed_records,r.reporting_feeders)==(rows,feeders), f"{month} mismatch")
    return "Monthly coverage and 1,185 boundary-row exclusion reconciled"


def check_seasonality():
    lag=csv("lag_correlation_summary.csv")
    require(set(lag.lag)=={1,4,96,192,672,1344}, "Lag set mismatch")
    require(lag.median_correlation.between(-1,1).all(), "Invalid correlation")
    c=csv("feeder_seasonality_categories.csv")
    require(c.feeder_count.sum()==1392, "Feeder categories do not reconcile")
    require(np.isclose(c.percentage.sum(),100), "Category percentages do not reconcile")
    return "Six lags and 1,392 classified feeders reconciled"


def check_correlations():
    c=csv("correlation_report.csv")
    require(len(c)==21 and c.feature.nunique()==21, "Electrical feature count mismatch")
    require(c.pearson_full.dropna().between(-1,1).all(), "Invalid Pearson correlation")
    require(c.available_as_actual_october_feature.astype(str).str.lower().eq("no").all(),
            "Future electrical feature incorrectly available")
    h=csv("historical_feature_correlations.csv")
    require(len(h)==3 and h.pearson_correlation.between(-1,1).all(), "Historical profile mismatch")
    require(pd.to_datetime(h.profile_cutoff).eq(pd.Timestamp("2026-05-01")).all(), "Profile cutoff mismatch")
    return "21 electrical and three cutoff-safe historical profiles"


def check_availability():
    h=csv("test_feeder_history_availability.csv")
    require(len(h)==1387 and h.meter_code.nunique()==1387, "Test feeder count mismatch")
    require(h.test_rows.sum()==3771493, "Test history row count mismatch")
    cold=h[h.historical_readings.fillna(0)==0]
    require(len(cold)==7 and cold.test_rows.sum()==15358, "Cold-start mismatch")
    p=csv("historical_profile_availability.csv")
    require((p.available_rows+p.missing_rows==3771493).all(), "Profile counts mismatch")
    require(np.allclose(p.availability_percentage,100*p.available_rows/3771493), "Profile percentage mismatch")
    l=csv("october_lag_availability.csv")
    require((l.available_rows+l.missing_historical_rows+l.unavailable_future_rows==3771493).all(),
            "Lag availability mismatch")
    require(len(csv("feature_availability.csv"))==66, "Feature inventory mismatch")
    return "1,387 feeders, 7 cold starts and 66 feature entries reconciled"


def check_monthly_metrics(df, months):
    require(len(df)==len(months)*10 and not df.duplicated(["month","model"]).any(),
            "Incomplete or duplicated model-month metrics")
    require(set(df.month)==set(months), "Unexpected evaluation months")
    for month,g in df.groupby("month"):
        require(set(g.model)==MODELS, f"{month}: model set mismatch")
        require((g.rows==EXPECTED[month][0]).all(), f"{month}: row count mismatch")
        require(np.allclose(g.actual_abs,g.actual_abs.iloc[0]) and (g.actual_abs>0).all(),
                f"{month}: WAPE denominator mismatch")
    require(np.isfinite(df[["wape_pct","mae","rmse","bias_pct"]]).all().all(), "Invalid metrics")
    for column, formula in [
        ("wape_pct",100*df.abs_error/df.actual_abs),
        ("mae",df.abs_error/df.rows),
        ("rmse",np.sqrt(df.sq_error/df.rows)),
        ("bias_pct",100*(df.pred_sum-df.actual_sum)/df.actual_abs),
    ]:
        require(np.allclose(df[column],formula,rtol=1e-8,atol=1e-8), f"{column} formula mismatch")
    return f"{len(df)} model-month rows; all four metric formulas reconciled"


def check_baseline():
    v=csv("baseline_prediction_validation.csv")
    require(len(v)==3 and set(v.month)=={"2026-08","2026-09","2026-10"}, "Prediction fold mismatch")
    require(v.status.eq("PASS").all(), "Failed prediction audit")
    require((v[["missing_predictions","duplicate_keys"]]==0).all().all(), "Invalid prediction keys")
    for r in v.itertuples():
        require(r.expected_rows==r.predicted_rows==EXPECTED[r.month][0], f"{r.month}: count mismatch")
        require(r.feeders==EXPECTED[r.month][1], f"{r.month}: feeder mismatch")
    m=csv("baseline_monthly_metrics.csv")
    check_monthly_metrics(m,["2026-08","2026-09"])
    require(m.loc[m.month=="2026-08"].sort_values("wape_pct").iloc[0].model=="B8", "Baseline selection mismatch")
    return "B8 selected on August; 3 monthly key audits PASS"


def check_tests():
    r=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests",
                      "-p","test_metrics.py","-v"],cwd=ROOT,capture_output=True,text=True)
    log=r.stdout+r.stderr
    (REPORT/"metrics_test_results.txt").write_text(log,encoding="utf-8")
    require(r.returncode==0 and re.search(r"Ran\s+20\s+tests?",log) and
            re.search(r"^OK\s*$",log,re.M), "Unit tests missing or failed; see metrics_test_results.txt")
    return "20/20 tests passed locally"


def check_folds():
    f=csv("backtest_fold_summary.csv")
    require(len(f)==6 and set(f.month)==set(EXPECTED), "Fold set mismatch")
    require(f.status.eq("PASS").all(), "Fold failed")
    for r in f.itertuples():
        require((r.forecast_rows,r.forecast_feeders,r.history_rows)==EXPECTED[r.month], f"{r.month}: counts mismatch")
    a=csv("backtest_fold_audit.csv")
    require(a.status.eq("PASS").all(), "Batch failure")
    latest=pd.to_datetime(a.latest_history_start,errors="coerce")
    origin=pd.to_datetime(a.forecast_origin)
    require(not ((a.history_rows>0)&(latest.isna()|(latest>=origin))).any(), "Future history detected")
    require(a.groupby("month").forecast_rows.sum().to_dict()==
            {m:v[0] for m,v in EXPECTED.items()}, "Batch counts mismatch")
    return "All six cutoffs and existing key audits reconciled; October unscored"


def check_backtest():
    m=csv("backtest_monthly_metrics.csv")
    check_monthly_metrics(m,list(EXPECTED)[:5])
    old=csv("baseline_monthly_metrics.csv")
    compare=old.merge(m,on=["month","model"],suffixes=("_old","_new"),validate="one_to_one")
    require(len(compare)==20 and np.allclose(compare.wape_pct_old,compare.wape_pct_new),
            "Reused August/September WAPE changed")
    pooled=csv("backtest_pooled_metrics.csv")
    for scope,months in [("development_may_jul",list(EXPECTED)[:3]),
                         ("original_selection_aug",["2026-08"]),
                         ("robustness_sep",["2026-09"]),
                         ("all_observed_months",list(EXPECTED)[:5])]:
        p=pooled[pooled.scope==scope].set_index("model")
        add=m[m.month.isin(months)].groupby("model")[["abs_error","actual_abs","rows"]].sum()
        require(set(p.index)==MODELS and np.allclose(p.loc[add.index,"wape_pct"],
                100*add.abs_error/add.actual_abs), f"{scope}: pooled WAPE mismatch")
    require(pooled[pooled.scope=="development_may_jul"].sort_values("wape_pct").iloc[0].model=="B8",
            "Development winner mismatch")
    for name in ["backtest_horizon_metrics.csv","backtest_cold_start_metrics.csv","backtest_fallback_summary.csv"]:
        sub=csv(name)
        by=sub.groupby(["month","model"]).rows.sum()
        months=list(EXPECTED) if "fallback" in name else list(EXPECTED)[:5]
        require(len(by)==len(months)*10 and all(by.get((month,model))==EXPECTED[month][0]
                for month in months for model in MODELS), f"{name}: subgroup counts mismatch")
    return "50 model-month scores; pooled WAPE and subgroup coverage verified"


def check_prediction_files():
    import duckdb
    files={m:OUT/("backtests" if m<"2026-08" else "baselines")/f"{m}_all_baselines.parquet"
           for m in EXPECTED}
    candidate=OUT/"baselines"/"october_baseline_candidate.parquet"
    inventory(list(files.values())+[candidate])
    con=duckdb.connect()
    try:
        con.execute("SET memory_limit='2GB'")
        con.execute("SET threads=1")
        con.execute("SET preserve_insertion_order=false")
        for month,path in files.items():
            n=con.execute("SELECT count(*) FROM read_parquet(?)",[str(path)]).fetchone()[0]
            require(n==EXPECTED[month][0], f"{month}: Parquet rows mismatch")
        n,feeders,bad=con.execute("""
            SELECT count(*), count(distinct METER_CODE),
              count(*) FILTER (WHERE pred_kwh_import IS NULL OR
                NOT isfinite(pred_kwh_import) OR pred_kwh_import<0
                OR METER_CODE IS NULL OR INTERVAL_END_TIME IS NULL)
            FROM read_parquet(?)
        """,[str(candidate)]).fetchone()
        require((n,feeders,bad)==(3771493,1387,0), "Invalid October candidate")
        cols=con.execute("DESCRIBE SELECT * FROM read_parquet(?)",[str(candidate)]).fetchdf().column_name.tolist()
        require(set(cols)=={"METER_CODE","INTERVAL_END_TIME","pred_kwh_import"}, "Wrong submission schema")
    finally:
        con.close()
    return "7 prediction files; candidate count, schema and finite nonnegative values verified"


def main():
    FINAL.mkdir(parents=True,exist_ok=True)
    groups = {
      "2.1":(["target_statistics","feeder_target_statistics","monthly_target_statistics"],
             ["target_distribution","target_log_distribution","feeder_consumption_distribution","feeder_variability_distribution","monthly_target_boxplot"]),
      "2.2":(["monthly_temporal_statistics","daily_consumption_statistics","daily_peak_timing","hourly_profile","intraday_profile","weekday_weekend_profile"],
             ["temporal_monthly_consumption","temporal_monthly_coverage","temporal_intraday_profile","temporal_daily_peak_timing","temporal_weekday_hour_heatmap"]),
      "2.3":(["lag_correlation_summary","feeder_lag_correlations","feeder_seasonality_categories","seasonal_strength_summary"],
             ["seasonality_median_lag_correlation","seasonality_feeder_categories","seasonality_lag_distribution"]),
      "2.4":(["correlation_report","historical_feature_correlations","pearson_correlation_matrix","spearman_correlation_matrix"],
             ["correlation_pearson_heatmap","correlation_spearman_heatmap","correlation_historical_features"]),
      "2.5":(["feature_availability","metadata_availability","historical_profile_availability","october_lag_availability","test_feeder_history_availability"],
             ["availability_feeder_history","availability_historical_profiles","availability_october_lags"]),
      "2.6":(["baseline_model_comparison","baseline_monthly_metrics","baseline_feeder_metrics","baseline_peak_hour_metrics","baseline_fallback_summary","baseline_prediction_validation","baseline_fold_batch_audit","baseline_hierarchy_metrics"],
             ["baseline_wape_comparison","baseline_mae_comparison","baseline_monthly_performance","baseline_feeder_error_distribution","baseline_peak_hour_performance","baseline_fallback_coverage","baseline_actual_vs_predicted"]),
      "2.8":(["backtest_fold_config","backtest_fold_audit","backtest_fold_summary","backtest_monthly_metrics","backtest_pooled_metrics","backtest_model_stability","backtest_horizon_metrics","backtest_cold_start_metrics","backtest_evening_peak_metrics","backtest_fallback_summary"],
             ["backtest_monthly_heatmap","backtest_baseline_stability","backtest_horizon_error","backtest_pooled_wape"])
    }
    print("\n--- MEMBER 2 FINAL VALIDATION ---")
    for task,(stats,figs) in groups.items():
        check(task,"Statistical deliverables",lambda stats=stats:inventory([STATS/f"{n}.csv" for n in stats]))
        check(task,"Figure deliverables",lambda figs=figs:figures(figs))
    for task,name,fn in [
      ("2.1","Target reconciliation",check_target),
      ("2.2","Temporal coverage reconciliation",check_temporal),
      ("2.3","Lag and feeder categories",check_seasonality),
      ("2.4","Correlation and forecast availability",check_correlations),
      ("2.5","History and feature coverage",check_availability),
      ("2.6","Baseline metric/key reports",check_baseline),
      ("2.7","Standalone metrics tests",check_tests),
      ("2.8","Chronological fold audit",check_folds),
      ("2.8","Backtest metric reconciliation",check_backtest),
      ("2.8","Local prediction deliverables",check_prediction_files),
    ]: check(task,name,fn)
    results=pd.DataFrame(CHECKS)
    results.to_csv(FINAL/"member2_final_validation.csv",index=False)
    summary=results.groupby("task",as_index=False).agg(checks=("status","size"),
        passed=("status",lambda s:int((s=="PASS").sum())),failed=("status",lambda s:int((s=="FAIL").sum())))
    summary["status"]=np.where(summary.failed==0,"PASS","FAIL")
    summary.to_csv(FINAL/"member2_task_summary.csv",index=False)
    status="PASS" if results.status.eq("PASS").all() else "FAIL"
    handover=[
        ("Reference baseline","B8 recent 28-day feeder-slot mean; preserve B4/B5 references"),
        ("Validation","May-July development; August/September previously inspected; October unscored"),
        ("Feature engineering","Recent 7/14/28-day profiles, historical slots, calendar, safe historical electrical features"),
        ("Seasonal transitions","Investigate July 2026; test climatology and seasonal effects"),
        ("Cold start","Use cutoff-safe feeder and geographical fallback; evaluate separately"),
        ("Data restrictions","Keep recorded target scale; do not use future actual telemetry or apply MF automatically"),
        ("Metric convention","Official WAPE benchmark is a ratio; baseline/backtest wape_pct and standalone metrics.py wape are percentages; pool additive errors"),
        ("Business interpretation","No claim of confirmed October accuracy, physical energy scale, or monetary savings"),
    ]
    pd.DataFrame(handover,columns=["component","stage2_action"]).to_csv(FINAL/"member2_stage2_handover.csv",index=False)
    lines=["# Member 2 — Final validation",f"Status: {status}",
           f"Checks passed: {(results.status=='PASS').sum()}/{len(results)}",
           "", "This is a report-reconciliation audit, not a new forecasting run. "
           "Prediction key equality and chronological provenance were checked in Task 2.8; "
           "the final scan checks file counts, candidate schema and valid numerical values.",
           "", "## Task status"]
    for row in summary.itertuples():
        lines.append(f"- {row.task}: {row.status} ({row.passed}/{row.checks})")
    lines.extend(["","## Stage 2 handover"]+[f"- {k}: {v}" for k,v in handover])
    if status=="PASS":
        b=csv("backtest_monthly_metrics.csv")
        p=csv("backtest_pooled_metrics.csv")
        dev=p[(p.scope=="development_may_jul")&(p.model=="B8")].iloc[0]
        lines.extend(["","## Verified baseline findings",
                      f"- B8 pooled May-July WAPE: {dev.wape_pct:.4f}%."])
        for row in b[b.model=="B8"].sort_values("month").itertuples():
            lines.append(f"- {row.month}: {row.wape_pct:.4f}% WAPE.")
    (FINAL/"member2_final_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n--- FINAL TASK SUMMARY ---")
    print(summary.to_string(index=False))
    print(f"\nFINAL STATUS: {status}\nOutput: {FINAL}")
    if status!="PASS": sys.exit(1)


if __name__=="__main__":
    main()
