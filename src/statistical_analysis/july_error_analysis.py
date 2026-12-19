"""Task 2.9: retrospective July B8 error diagnosis (no model refitting)."""
from pathlib import Path
import argparse
import tempfile
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATS = ROOT / "outputs" / "analysis_reports" / "statistics"
FIGS = ROOT / "outputs" / "analysis_reports" / "figures"
BACK = ROOT / "outputs" / "forecasting" / "backtests"
BASE = ROOT / "outputs" / "forecasting" / "baselines"
EXPECTED = {"2026-05":3678110, "2026-06":3540233, "2026-07":3650381,
            "2026-08":3679329, "2026-09":2577159}
MODEL = "B8"
AGG = """count(*) AS rows, sum(actual) AS actual_sum, sum(pred) AS pred_sum,
sum(abs(pred-actual)) AS abs_error, sum(pow(pred-actual,2)) AS sq_error,
sum(greatest(pred-actual,0)) AS over_error,
sum(greatest(actual-pred,0)) AS under_error"""

def require(c, message):
    if not c:
        raise ValueError(message)

def metrics(df):
    df = df.copy()
    den = df.actual_sum.replace(0,np.nan)
    df["wape_pct"] = 100*df.abs_error/den
    df["bias_pct"] = 100*(df.pred_sum-df.actual_sum)/den
    df["mae"] = df.abs_error/df.rows
    df["rmse"] = np.sqrt(df.sq_error/df.rows)
    df["actual_mean"] = df.actual_sum/df.rows
    df["pred_mean"] = df.pred_sum/df.rows
    return df

def check_reconcile(group, total, name):
    for col in ("rows","actual_sum","pred_sum","abs_error","sq_error","over_error","under_error"):
        require(np.isclose(group[col].sum(),total[col],rtol=1e-8,atol=1e-6),
                f"{name}: {col} reconciliation failed")
    return group

def sqlstr(s):
    return "'" + str(s).replace("'","''") + "'"

def path_for(month):
    return (BACK if month < "2026-08" else BASE)/f"{month}_all_baselines.parquet"

def source(month):
    return f"""(SELECT METER_CODE, INTERVAL_END_TIME - INTERVAL '15 minutes' AS start,
        CAST(actual AS DOUBLE) AS actual, CAST(B8 AS DOUBLE) AS pred,
        circle, division, substation FROM read_parquet({sqlstr(path_for(month).as_posix())}))"""

def self_test():
    sample = pd.DataFrame({"rows":[2,1],"actual_sum":[2.0,0.0],"pred_sum":[3.0,1.0],
        "abs_error":[1.0,1.0],"sq_error":[1.0,1.0],"over_error":[1.0,1.0],"under_error":[0.,0.]})
    m = metrics(sample)
    assert m.wape_pct.iloc[0] == 50 and np.isnan(m.wape_pct.iloc[1])
    assert m.bias_pct.iloc[0] == 50
    total = sample.sum()
    check_reconcile(sample,total,"synthetic")
    print("Synthetic checks PASS: WAPE, bias, zero denominator, additive reconciliation")

def main():
    import duckdb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    STATS.mkdir(parents=True,exist_ok=True)
    FIGS.mkdir(parents=True,exist_ok=True)
    for month in EXPECTED:
        require(path_for(month).is_file(),f"Missing {path_for(month)}")
    reference = pd.read_csv(STATS/"backtest_monthly_metrics.csv")
    reference = reference[reference.model.eq("B8")].set_index("month")
    monthly = []
    with tempfile.TemporaryDirectory(prefix="july_error_spill_",dir=STATS) as tmp:
        with duckdb.connect() as con:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={sqlstr(Path(tmp).as_posix())}")
            print("--- TASK 2.9 JULY ERROR ANALYSIS ---")
            for month,n in EXPECTED.items():
                src = source(month)
                result = con.execute(f"""SELECT {AGG}, count(DISTINCT METER_CODE) AS feeders,
                    count(*) FILTER (WHERE actual IS NULL OR pred IS NULL OR
                        NOT isfinite(actual) OR NOT isfinite(pred) OR actual<0 OR pred<0
                        OR start IS NULL OR METER_CODE IS NULL
                        OR strftime(start,'%Y-%m') != ?) AS invalid
                    FROM {src}""",[month]).fetchdf()
                result = metrics(result)
                require(int(result.rows.iloc[0])==n and int(result.invalid.iloc[0])==0,
                        f"{month}: invalid input/count")
                require(np.isclose(result.wape_pct.iloc[0],reference.loc[month,"wape_pct"],atol=0.0001),
                        f"{month}: WAPE differs from existing report")
                result.insert(0,"month",month)
                monthly.append(result)
                print(f"[PASS] {month}: {n:,} rows | B8 WAPE {result.wape_pct.iloc[0]:.4f}%")
            monthly = pd.concat(monthly,ignore_index=True)
            july = monthly.loc[monthly.month.eq("2026-07")].iloc[0]
            jun = monthly.loc[monthly.month.eq("2026-06")].iloc[0]
            src = source("2026-07")
            group_specs = {
                "daily":"CAST(start AS DATE) AS day",
                "hourly":"hour(start) AS hour",
                "horizon_week":"CAST(floor((day(start)-1)/7)+1 AS INTEGER) AS horizon_week",
                "feeder":"METER_CODE",
                "circle":"circle",
                "zero_status":"CASE WHEN actual=0 THEN 'observed_zero' ELSE 'positive_actual' END AS target_group",
            }
            results={}
            for name,group in group_specs.items():
                df=con.execute(f"SELECT {group}, {AGG}, count(DISTINCT METER_CODE) AS feeders FROM {src} GROUP BY 1 ORDER BY 1").fetchdf()
                check_reconcile(df,july,name)
                df=metrics(df)
                df["error_share_pct"]=100*df.abs_error/july.abs_error
                results[name]=df
                print(f"[PASS] July {name} breakdown: {len(df)} groups")
            # Coverage is against the July reporting-feeder cohort, not all master feeders.
            daily=results["daily"]
            daily["coverage_pct"]=100*daily.rows/(96*july.feeders)
            feeder=results["feeder"].sort_values("abs_error",ascending=False).reset_index(drop=True)
            feeder["error_rank"]=np.arange(1,len(feeder)+1)
            feeder["cumulative_error_share_pct"]=feeder.error_share_pct.cumsum()
            results["feeder"]=feeder
            # Compare June vs July for common meter / quarter-hour slots, weighted
            # by observed July readings. This controls composition, not weather.
            slot="hour(start)*4+CAST(floor(minute(start)/15) AS INTEGER)"
            matched = con.execute(f"""
              WITH j AS (SELECT METER_CODE, {slot} AS slot, count(*) AS n,
                          sum(actual) AS y, sum(pred) AS p FROM {src} GROUP BY 1,2),
                   u AS (SELECT METER_CODE, {slot} AS slot, avg(actual) AS mean_y
                         FROM {source("2026-06")} GROUP BY 1,2)
              SELECT count(*) AS common_feeder_slots, count(DISTINCT j.METER_CODE) AS common_feeders,
                sum(j.n) AS matched_july_rows, sum(j.y) AS july_actual_sum,
                sum(j.p) AS july_pred_sum, sum(j.n*u.mean_y) AS june_matched_sum
              FROM j JOIN u USING(METER_CODE,slot)
            """).fetchdf()
            require(0<matched.matched_july_rows.iloc[0]<=july.rows,"Invalid matched coverage")
            matched["july_row_coverage_pct"]=100*matched.matched_july_rows/july.rows
            matched["june_matched_mean"]=matched.june_matched_sum/matched.matched_july_rows
            matched["july_matched_mean"]=matched.july_actual_sum/matched.matched_july_rows
            matched["july_pred_mean"]=matched.july_pred_sum/matched.matched_july_rows
            matched["actual_change_pct"]=100*(matched.july_actual_sum/matched.june_matched_sum.replace(0,np.nan)-1)
            print("[PASS] Matched June–July profile comparison")
    fallback = pd.read_csv(STATS/"backtest_fallback_summary.csv")
    fallback = fallback[fallback.model.eq("B8") & fallback.month.isin(EXPECTED)].copy()
    require(fallback.groupby("month").rows.sum().to_dict()==EXPECTED,"B8 fallback totals mismatch")
    print("[PASS] Existing B8 fallback counts reconciled")

    monthly.to_csv(STATS/"july_error_monthly_comparison.csv",index=False)
    for name,df in results.items():
        df.to_csv(STATS/f"july_error_{name}.csv",index=False)
    matched.to_csv(STATS/"july_error_matched_profile.csv",index=False)
    fallback.to_csv(STATS/"july_error_fallback_comparison.csv",index=False)

    fig,axs=plt.subplots(2,1,figsize=(11,7),sharex=True)
    axs[0].plot(daily.day,daily.actual_mean,label="Observed actual")
    axs[0].plot(daily.day,daily.pred_mean,label="B8 forecast")
    axs[0].set_ylabel("kWh per observed interval"); axs[0].legend()
    axs[1].plot(daily.day,daily.wape_pct,label="WAPE (%)")
    axs[1].plot(daily.day,daily.bias_pct,label="Bias (%)")
    axs[1].axhline(0,color="gray",linewidth=.8); axs[1].legend()
    axs[1].set_ylabel("Percent"); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(FIGS/"july_error_daily.png",dpi=150); plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(results["hourly"].hour,results["hourly"].wape_pct,marker="o",label="WAPE")
    ax.plot(results["hourly"].hour,results["hourly"].bias_pct,marker=".",label="Bias")
    ax.axhline(0,color="gray",linewidth=.8); ax.set_xlabel("Interval start hour (IST)")
    ax.set_ylabel("Percent"); ax.legend(); fig.tight_layout()
    fig.savefig(FIGS/"july_error_hourly.png",dpi=150); plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(100*feeder.error_rank/len(feeder),feeder.cumulative_error_share_pct)
    ax.set(xlabel="Feeders ranked by absolute error (%)",ylabel="Cumulative absolute error (%)",
           xlim=(0,100),ylim=(0,100)); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(FIGS/"july_error_concentration.png",dpi=150); plt.close(fig)

    top_count=max(1,int(np.ceil(.1*len(feeder))))
    top_share=feeder.head(top_count).error_share_pct.sum()
    zero_share=results["zero_status"].loc[results["zero_status"].target_group.eq("observed_zero"),"error_share_pct"].sum()
    print("\n--- B8 JULY DIAGNOSTIC SUMMARY ---")
    print(monthly[["month","wape_pct","bias_pct","actual_mean","pred_mean"]].round(4).to_string(index=False))
    print(f"July vs June WAPE change: {july.wape_pct-jun.wape_pct:+.4f} percentage points")
    print(f"July overprediction share of absolute error: {100*july.over_error/july.abs_error:.2f}%")
    print(f"Top {top_count} feeders' error share: {top_share:.2f}%")
    print(f"Observed-zero error share: {zero_share:.2f}%")
    print(matched[["common_feeders","july_row_coverage_pct","june_matched_mean",
                   "july_matched_mean","july_pred_mean","actual_change_pct"]].round(4).to_string(index=False))
    print("\n--- JULY HORIZON ---")
    print(results["horizon_week"][["horizon_week","rows","wape_pct","bias_pct"]].round(4).to_string(index=False))
    report=ROOT/"outputs"/"analysis_reports"/"july_error_report.md"
    report.write_text(f"""# Task 2.9 — July baseline error diagnosis

- B8 July WAPE: {july.wape_pct:.4f}%; June: {jun.wape_pct:.4f}%; change: {july.wape_pct-jun.wape_pct:+.4f} percentage points.
- July bias: {july.bias_pct:+.4f}%. Positive means aggregate overprediction.
- Overprediction accounts for {100*july.over_error/july.abs_error:.2f}% of absolute error.
- Top {top_count} of {len(feeder)} feeders account for {top_share:.2f}% of absolute error.
- Observed-zero intervals account for {zero_share:.2f}% of absolute error.
- Common June–July feeder-slot comparison covers {matched.july_row_coverage_pct.iloc[0]:.2f}% of July rows; observed mean change is {matched.actual_change_pct.iloc[0]:+.2f}%.
- Existing monthly WAPE and all July breakdowns reconcile. Zero denominators are undefined, not zero WAPE.
- This is descriptive retrospective analysis; no causal claims, no refitting, no October actuals.
- Feeder-level CSV is confidential. Coverage uses reporting feeders, and missing intervals are not treated as observed zeros.
""",encoding="utf-8")
    print("\nFINAL STATUS: PASS")
    print(f"Statistics: {STATS}\nFigures: {FIGS}\nReport: {report}")
    return 0

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    if p.parse_args().self_test: self_test()
    else: sys.exit(main())
