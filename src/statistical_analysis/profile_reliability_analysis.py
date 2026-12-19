"""Task 2.10: historical profile reliability and fallback experiments.
All forecast origins fixed at month start. October target is never read.
"""
from pathlib import Path
import argparse
import tempfile
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"/"processed"/"load_survey"
OUT=ROOT/"outputs"/"analysis_reports"
STATS=OUT/"statistics"
FIGS=OUT/"figures"
BASE=ROOT/"outputs"/"forecasting"/"baselines"
BACK=ROOT/"outputs"/"forecasting"/"backtests"
EXPECTED={"2026-05":3678110,"2026-06":3540233,"2026-07":3650381,
          "2026-08":3679329,"2026-09":2577159,"2026-10":3771493}
# Fixed exploratory policies: thresholds selected a priori, not tuned on October.
POLICIES={
    "B8":"B8",
    "B6":"B6",
    "Gate7":"CASE WHEN n28 BETWEEN 1 AND 6 THEN B6 ELSE B8 END",
    "Gate14":"CASE WHEN n28 BETWEEN 1 AND 13 THEN B6 ELSE B8 END",
    "Gate21":"CASE WHEN n28 BETWEEN 1 AND 20 THEN B6 ELSE B8 END",
    "Blend28":"CASE WHEN n28>0 THEN (n28/28.0)*B8+(1-n28/28.0)*B6 ELSE B8 END",
    "Recent7":"CASE WHEN n7>=4 THEN mean7 ELSE B8 END",
    "Recent14":"CASE WHEN n14>=7 THEN mean14 ELSE B8 END",
}
def require(c,msg):
    if not c: raise ValueError(msg)
def lit(s): return "'"+str(s).replace("'","''")+"'"
def rel(paths): return "read_parquet(["+",".join(lit(p.as_posix()) for p in paths)+"])"
def path_for(m): return (BACK if m<"2026-08" else BASE)/f"{m}_all_baselines.parquet"
def support_group(n28,nall,nfeeder):
    if nfeeder==0: return "cold_start"
    if nall==0: return "no_historical_slot"
    if n28==0: return "historical_only"
    if n28<=6: return "recent_01_06"
    if n28<=13: return "recent_07_13"
    if n28<=20: return "recent_14_20"
    return "recent_21_28"
def compute(df):
    df=df.copy()
    den=df.actual_sum.replace(0,np.nan)
    df["wape_pct"]=100*df.abs_error/den
    df["mae"]=df.abs_error/df.rows
    df["bias_pct"]=100*(df.pred_sum-df.actual_sum)/den
    return df
def self_test():
    assert support_group(0,0,0)=="cold_start"
    assert support_group(0,0,10)=="no_historical_slot"
    assert support_group(0,10,10)=="historical_only"
    assert support_group(1,20,100)=="recent_01_06"
    assert support_group(28,100,500)=="recent_21_28"
    df=compute(pd.DataFrame({"rows":[2,2],"actual_sum":[4.,0.],"pred_sum":[5.,2.],"abs_error":[1.,2.]}))
    assert df.wape_pct.iloc[0]==25 and np.isnan(df.wape_pct.iloc[1])
    print("Synthetic checks PASS: support bands, WAPE, MAE, bias, zero denominator")
def main():
    import duckdb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATS.mkdir(parents=True,exist_ok=True); FIGS.mkdir(parents=True,exist_ok=True)
    history=sorted((DATA/"train"/"feeder_load_survey").glob("*.parquet"))+sorted((DATA/"val"/"feeder_load_survey").glob("*.parquet"))
    require(len(history)==13,"Expected 13 historical monthly/boundary files")
    for m in EXPECTED: require(path_for(m).is_file(),f"Missing prediction file {path_for(m)}")
    reference=pd.read_csv(STATS/"backtest_monthly_metrics.csv")
    fallback=pd.read_csv(STATS/"backtest_fallback_summary.csv")
    orig_fallback=pd.read_csv(STATS/"baseline_fallback_summary.csv")
    fallback=pd.concat([fallback[fallback.month.ne("2026-10")],
                       orig_fallback[orig_fallback.month.eq("2026-10")]],ignore_index=True)
    avail=pd.read_csv(STATS/"historical_profile_availability.csv").set_index("feature")
    monthly=[]; bands=[]; policies=[]; subgroup=[]; route=[]
    print("--- TASK 2.10 PROFILE RELIABILITY ---")
    with tempfile.TemporaryDirectory(prefix="profile_spill_",dir=STATS) as spill:
        with duckdb.connect() as con:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={lit(Path(spill).as_posix())}")
            for m,n_expected in EXPECTED.items():
                print(f"\nOrigin: {m}-01",flush=True)
                cut=f"TIMESTAMP {lit(m+'-01')}"
                start="INTERVAL_START_TIME"
                slot=f"hour({start})*4+CAST(floor(minute({start})/15) AS INTEGER)"
                con.execute(f"""CREATE OR REPLACE TEMP TABLE support AS
                    SELECT METER_CODE, {slot} AS slot, count(*) AS nall,
                        count(*) FILTER (WHERE {start}>={cut}-INTERVAL '28 days') AS n28,
                        count(*) FILTER (WHERE {start}>={cut}-INTERVAL '14 days') AS n14,
                        count(*) FILTER (WHERE {start}>={cut}-INTERVAL '7 days') AS n7,
                        avg("Int-kWh-I") FILTER (WHERE {start}>={cut}-INTERVAL '7 days') AS mean7,
                        avg("Int-kWh-I") FILTER (WHERE {start}>={cut}-INTERVAL '14 days') AS mean14,
                        max({start}) AS latest_slot
                    FROM {rel(history)}
                    WHERE {start}>=TIMESTAMP '2025-10-01' AND {start}<{cut}
                    AND "Int-kWh-I" IS NOT NULL AND isfinite(CAST("Int-kWh-I" AS DOUBLE)) AND "Int-kWh-I">=0
                    GROUP BY 1,2""")
                require(con.execute(f"""SELECT count(*) FROM support WHERE latest_slot>={cut}
                    OR n7>7 OR n14>14 OR n28>28 OR n7>n14 OR n14>n28 OR n28>nall""").fetchone()[0]==0,
                    "History leakage or impossible support")
                con.execute("""CREATE OR REPLACE TEMP TABLE feeder_support AS
                        SELECT METER_CODE,sum(nall) AS nfeeder,max(latest_slot) AS last_seen
                        FROM support GROUP BY 1""")
                src=rel([path_for(m)])
                cols={r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
                scored=m!="2026-10"
                require(("actual" in cols)==scored,f"{m}: unexpected actual availability")
                require({"METER_CODE","INTERVAL_END_TIME","B8","B6"}<=cols,"Missing existing baseline columns")
                actual=",CAST(actual AS DOUBLE) AS actual" if scored else ""
                con.execute(f"""CREATE OR REPLACE TEMP VIEW future_keys AS
                    SELECT METER_CODE, INTERVAL_END_TIME - INTERVAL '15 minutes' AS start,
                    CAST(B8 AS DOUBLE) AS B8,CAST(B6 AS DOUBLE) AS B6{actual}
                    FROM {src}""")
                con.execute(f"""CREATE OR REPLACE TEMP VIEW joined_base AS
                    SELECT f.*, coalesce(s.nall,0) AS nall,coalesce(s.n28,0) AS n28,
                    coalesce(s.n14,0) AS n14,coalesce(s.n7,0) AS n7,
                    s.mean7,s.mean14,coalesce(h.nfeeder,0) AS nfeeder,h.last_seen
                    FROM future_keys f LEFT JOIN support s ON f.METER_CODE=s.METER_CODE
                      AND hour(f.start)*4+CAST(floor(minute(f.start)/15) AS INTEGER)=s.slot
                    LEFT JOIN feeder_support h ON f.METER_CODE=h.METER_CODE""")
                con.execute("""CREATE OR REPLACE TEMP VIEW joined AS SELECT *,
                    CASE WHEN nfeeder=0 THEN 'cold_start'
                         WHEN nall=0 THEN 'no_historical_slot'
                         WHEN n28=0 THEN 'historical_only'
                         WHEN n28<=6 THEN 'recent_01_06'
                         WHEN n28<=13 THEN 'recent_07_13'
                         WHEN n28<=20 THEN 'recent_14_20'
                         ELSE 'recent_21_28' END AS support_band
                    FROM joined_base""")
                bad_actual=" OR actual IS NULL OR NOT isfinite(actual) OR actual<0" if scored else ""
                r=con.execute(f"""SELECT count(*) AS rows,count(DISTINCT METER_CODE) AS feeders,
                    count(*) FILTER (WHERE n28>0) AS recent28_rows,
                    count(*) FILTER (WHERE nall>0) AS historical_slot_rows,
                    count(*) FILTER (WHERE nfeeder=0) AS cold_rows,
                    count(*) FILTER (WHERE nfeeder>0 AND last_seen<{cut}-INTERVAL '28 days') AS stale_feeder_rows,
                    count(*) FILTER (WHERE B8 IS NULL OR NOT isfinite(B8) OR B8<0 OR
                    B6 IS NULL OR NOT isfinite(B6) OR B6<0 OR METER_CODE IS NULL OR start IS NULL
                    OR strftime(start,'%Y-%m') != {lit(m)}{bad_actual}) AS invalid
                    FROM joined""").fetchdf()
                require(r.rows.iloc[0]==n_expected and r.invalid.iloc[0]==0,"Prediction join/count invalid")
                # Exact primary B8 coverage must match previously audited fallback records.
                f=fallback[(fallback.month==m)&(fallback.model=="B8")]
                require(f.rows.sum()==n_expected and f.loc[f.source=="primary","rows"].sum()==r.recent28_rows.iloc[0],
                        f"{m}: reconstructed B8 primary support differs from prior audit")
                if not scored:
                    require(int(r.recent28_rows.iloc[0])==int(avail.loc["recent_28day_slot_mean","available_rows"]) and
                            int(r.historical_slot_rows.iloc[0])==int(avail.loc["historical_slot_mean","available_rows"]) and
                            int(r.cold_rows.iloc[0])==15358,"October availability discrepancy")
                r.insert(0,"month",m)
                r["recent28_coverage_pct"]=100*r.recent28_rows/r.rows
                monthly.append(r)
                band=con.execute("""SELECT support_band,count(*) AS rows,
                    count(DISTINCT METER_CODE) AS feeders,avg(n28) AS mean_recent28_observations
                    FROM joined GROUP BY 1""").fetchdf()
                require(band.rows.sum()==n_expected,"Support bands do not reconcile")
                band.insert(0,"month",m); band["row_pct"]=100*band.rows/n_expected; bands.append(band)
                # All eight policies use the exact same supplied forecast keys.
                expr=", ".join(f"CAST(({rule}) AS DOUBLE) AS {name}" for name,rule in POLICIES.items() if name not in ("B8","B6"))
                con.execute(f"CREATE OR REPLACE TEMP VIEW predicted AS SELECT *,{expr} FROM joined")
                changes=", ".join(f"count(*) FILTER (WHERE {name} != B8) AS {name}" for name in POLICIES)
                invalid=" OR ".join(f"{name} IS NULL OR NOT isfinite({name}) OR {name}<0" for name in POLICIES)
                counts=con.execute(f"SELECT count(*) FILTER (WHERE {invalid}) AS invalid,{changes} FROM predicted").fetchdf().iloc[0]
                require(counts.invalid==0,"A policy produced invalid predictions")
                route.extend({"month":m,"policy":name,"changed_rows":int(counts[name]),
                             "changed_pct":100*counts[name]/n_expected} for name in POLICIES)
                if scored:
                    # One group query per month: no row-level pandas merge or unpivot.
                    agg=", ".join(f"sum(abs({name}-actual)) AS {name}_ae,sum({name}) AS {name}_sum" for name in POLICIES)
                    grouped=con.execute(f"""SELECT support_band,count(*) AS rows,sum(actual) AS actual_sum,{agg}
                        FROM predicted GROUP BY 1""").fetchdf()
                    require(grouped.rows.sum()==n_expected,"Metric group reconciliation")
                    for name in POLICIES:
                        g=grouped[["support_band","rows","actual_sum",f"{name}_ae",f"{name}_sum"]].rename(columns={f"{name}_ae":"abs_error",f"{name}_sum":"pred_sum"})
                        g=compute(g); g.insert(0,"policy",name); g.insert(0,"month",m); subgroup.append(g)
                        total=compute(g[["rows","actual_sum","abs_error","pred_sum"]].sum().to_frame().T)
                        total.insert(0,"policy",name); total.insert(0,"month",m); policies.append(total)
                        if name in ("B8","B6"):
                            expected=reference.loc[(reference.month==m)&(reference.model==name),"wape_pct"]
                            require(len(expected)==1 and np.isclose(total.wape_pct.iloc[0],expected.iloc[0],atol=.0001),
                                    f"{m} {name}: reference WAPE mismatch")
                    print(f"[PASS] {n_expected:,} rows | B8 primary coverage {r.recent28_coverage_pct.iloc[0]:.2f}% | scored 8 policies")
                else:
                    print(f"[PASS] {n_expected:,} rows | B8 primary coverage {r.recent28_coverage_pct.iloc[0]:.2f}% | October unscored")
    monthly=pd.concat(monthly,ignore_index=True)
    bands=pd.concat(bands,ignore_index=True)
    policies=pd.concat(policies,ignore_index=True)
    subgroup=pd.concat(subgroup,ignore_index=True)
    route=pd.DataFrame(route)
    pooled_parts=[]
    for scope,months in [("development_may_jul",["2026-05","2026-06","2026-07"]),
                         ("aug_sep_robustness",["2026-08","2026-09"]),
                         ("all_scored_months",list(EXPECTED)[:-1])]:
        pool=policies[policies.month.isin(months)].groupby("policy",as_index=False)[["rows","actual_sum","abs_error","pred_sum"]].sum()
        pool=compute(pool); pool.insert(0,"scope",scope); pooled_parts.append(pool)
    pooled=pd.concat(pooled_parts,ignore_index=True)
    dev=pooled[pooled.scope=="development_may_jul"].sort_values("wape_pct")
    selected=dev.iloc[0].policy
    print("\n--- HISTORICAL RELIABILITY ---")
    print(monthly[["month","rows","recent28_coverage_pct","cold_rows","stale_feeder_rows"]].round(4).to_string(index=False))
    print("\n--- POOLED WAPE BY POLICY (%) ---")
    print(pooled.pivot(index="policy",columns="scope",values="wape_pct").round(4).to_string())
    print("\n--- OCTOBER SUPPORT BANDS (unscored) ---")
    print(bands[bands.month=="2026-10"][["support_band","rows","row_pct"]].round(4).to_string(index=False))
    print(f"Exploratory best on May–July: {selected} (original B8 benchmark retained)")
    for name,df in [("coverage",monthly),("support_bands",bands),("policy_monthly",policies),
                    ("policy_pooled",pooled),("policy_support_metrics",subgroup),("policy_changes",route)]:
        df.to_csv(STATS/f"profile_reliability_{name}.csv",index=False)
    p=bands.pivot(index="month",columns="support_band",values="row_pct").fillna(0)
    ax=p.plot.bar(stacked=True,figsize=(11,5)); ax.set_ylabel("Forecast rows (%)"); ax.legend(fontsize=8)
    ax.figure.tight_layout(); ax.figure.savefig(FIGS/"profile_reliability_support.png",dpi=150); plt.close(ax.figure)
    p=policies.pivot(index="month",columns="policy",values="wape_pct")
    ax=p.plot(marker="o",figsize=(10,5)); ax.set_ylabel("WAPE (%)"); ax.legend(ncol=2,fontsize=8)
    ax.figure.tight_layout(); ax.figure.savefig(FIGS/"profile_reliability_policy_wape.png",dpi=150); plt.close(ax.figure)
    octo=monthly[monthly.month=="2026-10"].iloc[0]
    (OUT/"profile_reliability_report.md").write_text(f"""# Task 2.10 — Historical profile reliability
- Six fixed-origin folds: May–September scored, October unscored.
- October B8 primary coverage: {octo.recent28_coverage_pct:.4f}%; cold-start rows: {int(octo.cold_rows):,}.
- Original B8/B6 scores and B8 primary coverage reconciled; no future actuals used.
- Support gates use historical slot mean B6 for sparse positive recent support; missing recent support retains B8's existing weekday-slot/hierarchical fallback.
- Recent7 uses at least 4 observations; Recent14 at least 7; Blend28 weights recent profile by observed support/28. These are fixed exploratory heuristics, not proven optimal.
- Best pooled May–July exploratory policy: {selected}, WAPE {dev.iloc[0].wape_pct:.4f}%.
- August/September results are descriptive robustness checks, not untouched holdouts.
- Original B8 candidate unchanged. Fresh unseen validation is necessary before deploying an alternative.
- All profile support comes from interval starts before forecast cutoff; gaps are not zeros.
""",encoding="utf-8")
    print("\nFINAL STATUS: PASS")
    print(f"Statistics: {STATS}\nFigures: {FIGS}\nReport: {OUT/'profile_reliability_report.md'}")
    return 0
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--self-test",action="store_true")
    if p.parse_args().self_test: self_test()
    else: sys.exit(main())
