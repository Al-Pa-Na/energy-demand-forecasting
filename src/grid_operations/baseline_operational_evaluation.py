"""Task 4.10 — correct legacy pooled fallback and assess operational benchmarks.
Read-only for original baselines. All October outputs remain unscored.
"""
from pathlib import Path
import argparse
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"/"processed"/"load_survey"
OUT=ROOT/"outputs"/"operational_analysis"
STATS=OUT/"statistics"
FIGS=OUT/"figures"
OPS=OUT/"operations"
BASE=ROOT/"outputs"/"forecasting"/"baselines"
BACK=ROOT/"outputs"/"forecasting"/"backtests"
ANALYSIS=ROOT/"outputs"/"analysis_reports"/"statistics"
KEY="METER_CODE"
META=["circle","division","substation"]
MODELS=[f"B{i}" for i in range(10)]
ASSESS=["B4","B6","B8"]
EXPECTED={"2026-05":(3678110,7492),"2026-06":(3540233,14210),
          "2026-07":(3650381,12869),"2026-08":(3679329,12287),
          "2026-09":(2577159,11444),"2026-10":(3771493,15358)}
LEVELS=[("substation",META+["slot"]),("division",META[:2]+["slot"]),
        ("circle",META[:1]+["slot"]),("global_slot",["slot"])]
THRESHOLD=.90

def require(c,msg):
    if not c: raise ValueError(msg)
def lit(s): return "'"+str(s).replace("'","''")+"'"
def rel(paths): return "read_parquet(["+",".join(lit(p.as_posix()) for p in paths)+"])"
def path_for(m): return (BACK if m<"2026-08" else BASE)/f"{m}_all_baselines.parquet"
def safe_div(a,b): return a/b if b else np.nan
def basic(y,p):
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float)
    e=p-y
    return dict(rows=len(y),actual_sum=y.sum(),pred_sum=p.sum(),abs_error=np.abs(e).sum(),
        sq_error=np.square(e).sum(),wape_pct=100*safe_div(np.abs(e).sum(),np.abs(y).sum()),
        mae=safe_div(np.abs(e).sum(),len(y)),bias_pct=100*safe_div(e.sum(),np.abs(y).sum()))

def pooled_predict(donors,future,legacy=False):
    d=donors.copy()
    if legacy:
        slot=d.slot.to_numpy(int)
        d["slot"]=np.rint((slot//4)*4+(slot%4)*15/4).astype(int)
    out=np.full(len(future),np.nan)
    for _,keys in LEVELS:
        g=d.groupby(keys,observed=True,dropna=False)[["n","s"]].sum()
        val=g.s/g.n
        idx=pd.MultiIndex.from_frame(future[keys]) if len(keys)>1 else pd.Index(future[keys[0]])
        mapped=val.reindex(idx).to_numpy(float)
        mask=~np.isfinite(out)&np.isfinite(mapped)
        out[mask]=mapped[mask]
    out[~np.isfinite(out)]=d.s.sum()/d.n.sum()
    require(np.isfinite(out).all() and (out>=0).all(),"Invalid pooled prediction")
    return out

def self_test():
    donors=pd.DataFrame({"circle":["a","a"],"division":["b","b"],"substation":["c","c"],"slot":[1,4],"s":[10.,30.],"n":[10,10]})
    future=pd.DataFrame({"circle":["a","a"],"division":["b","b"],"substation":["c","c"],"slot":[1,4]})
    assert np.allclose(pooled_predict(donors,future),[1,3])
    assert np.allclose(pooled_predict(donors,future,legacy=True),[2,2])
    assert np.isclose(basic([1,2],[2,2])["wape_pct"],100/3)
    print("Synthetic checks PASS: correct vs legacy quarter-hour slots, hierarchy, WAPE")

def score_sql(con,source,models):
    expr=", ".join(f"sum({m}) AS {m}_sum,sum(abs({m}-actual)) AS {m}_ae,sum(pow({m}-actual,2)) AS {m}_se" for m in models)
    row=con.execute(f"SELECT count(*) AS n,sum(actual) AS a,{expr} FROM {source}").fetchdf().iloc[0]
    return {m:dict(rows=int(row.n),actual_sum=row.a,pred_sum=row[f"{m}_sum"],abs_error=row[f"{m}_ae"],sq_error=row[f"{m}_se"],
        wape_pct=100*safe_div(row[f"{m}_ae"],row.a),mae=safe_div(row[f"{m}_ae"],row.n),
        bias_pct=100*safe_div(row[f"{m}_sum"]-row.a,row.a)) for m in models}

def hierarchy(con,month):
    records=[]
    # Monthly reporting roster denominator, not an equipment capacity.
    for level,keys in [("system",[]),("circle",META[:1]),("division",META[:2]),("substation",META)]:
        keylist=", ".join(keys)
        prefix=keylist+", " if keys else ""
        join=" JOIN roster USING ("+keylist+")" if keys else " CROSS JOIN roster"
        group=" GROUP BY "+keylist if keys else ""
        join_group=prefix+"start"
        all_expr=", ".join(f"sum({m}) AS {m}" for m in ASSESS)
        sql=f"""WITH roster AS (SELECT {prefix}count(DISTINCT METER_CODE) AS expected_feeders FROM corrected{group}),
            intervals AS (SELECT {join_group},count(*) AS observed_feeders,sum(actual) AS actual,{all_expr}
              FROM corrected GROUP BY {join_group}),
            qualified AS (SELECT intervals.*,expected_feeders FROM intervals{join})
            SELECT * FROM qualified"""
        for scope,clause in [("all_observed",""),("coverage90","WHERE observed_feeders>=.9*expected_feeders")]:
            result=score_sql(con,f"({sql}) q {clause}",ASSESS)
            for model,metrics in result.items():
                records.append(dict(month=month,level=level,scope=scope,model=model,**metrics))
    return records

def system_table(con):
    expr=", ".join(f"sum({m}) AS {m}" for m in ASSESS)
    return con.execute(f"""SELECT start,count(*) AS observed_feeders,bit_xor(hash(METER_CODE)) AS cohort_signature,
        sum(actual) AS actual,{expr} FROM corrected GROUP BY start ORDER BY start""").fetchdf()

def system_diagnostics(sysdf,month,expected):
    df=sysdf.copy(); df["start"]=pd.to_datetime(df.start)
    df["date"]=df.start.dt.normalize(); df["qualified"]=df.observed_feeders>=THRESHOLD*expected
    peak=[]; ramp=[]; balancing=[]; daily=[]
    for model in ASSESS:
        for name,hours in [("empirical_peak",[7,8,18,22]),("evening",[19,20,21,22])]:
            part=df[df.qualified&df.start.dt.hour.isin(hours)]
            peak.append(dict(month=month,model=model,scope=name,**basic(part.actual,part[model])))
        # All 96 qualified intervals required for daily peak comparisons.
        for date,g in df.groupby("date"):
            if len(g)!=96 or not g.qualified.all(): continue
            g=g.sort_values("start")
            a=g.loc[g.actual.idxmax()]; p=g.loc[g[model].idxmax()]
            daily.append(dict(month=month,model=model,date=date,actual_peak=a.actual,pred_peak=p[model],
                peak_abs_error=abs(p[model]-a.actual),timing_abs_minutes=abs((p.start-a.start).total_seconds())/60))
        # Ramps on adjacent 15-min intervals with same observed roster signature
        # and count. This avoids mixing ordinary reporting changes with ramps.
        consecutive=df.start.diff().eq(pd.Timedelta(minutes=15))
        signature=df.cohort_signature.astype("UInt64")
        same=df.observed_feeders.eq(df.observed_feeders.shift()) & signature.eq(signature.shift()).fillna(False)
        ok=consecutive&same&df.qualified&df.qualified.shift(fill_value=False)
        ra=df.actual.diff()[ok].to_numpy(); rp=df[model].diff()[ok].to_numpy()
        err=rp-ra
        ramp.append(dict(month=month,model=model,matched_ramps=len(ra),possible_adjacent=int(consecutive.sum()),
            ramp_mae=safe_div(np.abs(err).sum(),len(ra)),ramp_rmse=np.sqrt(safe_div(np.square(err).sum(),len(ra))),
            ramp_direction_accuracy_pct=100*safe_div((np.sign(ra)==np.sign(rp)).sum(),len(ra)),
            actual_abs_ramp_sum=np.abs(ra).sum(),ramp_abs_error=np.abs(err).sum()))
        q=df[df.qualified]; e=q[model]-q.actual
        balancing.append(dict(month=month,model=model,qualified_intervals=len(q),observed_intervals=len(df),
            actual_sum=q.actual.sum(),overforecast_kwh_proxy=e.clip(lower=0).sum(),
            underforecast_kwh_proxy=(-e).clip(lower=0).sum(),absolute_imbalance_kwh_proxy=e.abs().sum()))
    return peak,ramp,balancing,daily

def main():
    import duckdb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for p in (STATS,FIGS,OPS): p.mkdir(parents=True,exist_ok=True)
    hist=sorted((DATA/"train"/"feeder_load_survey").glob("*.parquet"))+sorted((DATA/"val"/"feeder_load_survey").glob("*.parquet"))
    require(len(hist)==13,"Historical files incomplete")
    for month in EXPECTED: require(path_for(month).is_file(),f"Missing {path_for(month)}")
    reference=pd.read_csv(ANALYSIS/"backtest_monthly_metrics.csv")
    audit=[]; comparison=[]; hierarchy_rows=[]; peak_rows=[]; ramp_rows=[]; balancing_rows=[]; daily_rows=[]; corrections=[]
    corrected_candidate=BASE/"october_baseline_candidate_corrected.parquet"
    print("--- TASK 4.10 CORRECTED BASELINE AND OPERATIONAL ASSESSMENT ---")
    with tempfile.TemporaryDirectory(prefix="operational_spill_",dir=STATS) as tmp:
        tmp=Path(tmp)
        with duckdb.connect() as con:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={lit((tmp/'spill').as_posix())}")
            candidate_tmp=tmp/"october_corrected.parquet"
            for month,(n_expected,cold_expected) in EXPECTED.items():
                print(f"\nProcessing {month}...",flush=True)
                scored=month!="2026-10"; cut=f"TIMESTAMP {lit(month+'-01')}"
                src=rel([path_for(month)])
                cols={r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
                require(("actual" in cols)==scored and set(MODELS)<=cols,"Prediction schema mismatch")
                donors=con.execute(f"""SELECT METER_CODE,circle,division,substation,
                    hour(INTERVAL_START_TIME)*4+CAST(floor(minute(INTERVAL_START_TIME)/15) AS INTEGER) AS slot,
                    count(*) AS n,sum(CAST("Int-kWh-I" AS DOUBLE)) AS s FROM {rel(hist)}
                    WHERE INTERVAL_START_TIME>=TIMESTAMP '2025-10-01' AND INTERVAL_START_TIME<{cut}
                    AND "Int-kWh-I" IS NOT NULL AND isfinite(CAST("Int-kWh-I" AS DOUBLE)) AND "Int-kWh-I">=0
                    GROUP BY 1,2,3,4,5""").fetchdf()
                con.register("history_ids",donors[[KEY]].drop_duplicates())
                model_columns=", ".join(f"p.{m}" for m in MODELS[2:])
                cold=con.execute(f"""SELECT p.METER_CODE,p.INTERVAL_END_TIME,p.circle,p.division,p.substation,
                    hour(p.INTERVAL_END_TIME-INTERVAL '15 minutes')*4+
                    CAST(floor(minute(p.INTERVAL_END_TIME-INTERVAL '15 minutes')/15) AS INTEGER) AS slot,
                    {model_columns} FROM {src} p ANTI JOIN history_ids h ON p.METER_CODE=h.METER_CODE""").fetchdf()
                con.unregister("history_ids")
                require(len(cold)==cold_expected and not cold.duplicated([KEY,"INTERVAL_END_TIME"]).any(),"Cold-start inventory mismatch")
                require(not set(cold[KEY])&set(donors[KEY]),"Cold-start donor leakage")
                legacy=pooled_predict(donors,cold,True); fixed=pooled_predict(donors,cold,False)
                for model in MODELS[2:]:
                    require(np.allclose(cold[model],legacy,rtol=1e-7,atol=1e-9),
                        f"{month} {model}: legacy cold-start prediction not reproduced")
                change=cold[[KEY,"INTERVAL_END_TIME"]].copy()
                change["corrected"]=fixed
                change["legacy"]=legacy
                change["month"]=month
                corrections.append(change)
                con.register("fixes",change[[KEY,"INTERVAL_END_TIME","corrected"]])
                mcols=", ".join(f"CASE WHEN f.corrected IS NOT NULL THEN f.corrected ELSE p.{m} END AS {m}" for m in MODELS[2:])
                keep_actual=",p.actual" if scored else ""
                con.execute(f"""CREATE OR REPLACE TEMP VIEW corrected AS SELECT p.METER_CODE,p.INTERVAL_END_TIME,
                    p.INTERVAL_END_TIME-INTERVAL '15 minutes' AS start,p.circle,p.division,p.substation,
                    p.B0,p.B1,{mcols}{keep_actual}
                    FROM {src} p LEFT JOIN fixes f ON p.METER_CODE=f.METER_CODE AND p.INTERVAL_END_TIME=f.INTERVAL_END_TIME""")
                inv=" OR ".join(f"{m} IS NULL OR NOT isfinite({m}) OR {m}<0" for m in MODELS)
                n,bad,feeders=con.execute(f"SELECT count(*),count(*) FILTER (WHERE {inv}),count(DISTINCT METER_CODE) FROM corrected").fetchone()
                require(n==n_expected and bad==0,"Corrected prediction inventory invalid")
                differences=int((~np.isclose(legacy,fixed,rtol=1e-7,atol=1e-9)).sum())
                audit.append(dict(month=month,expected_rows=n_expected,corrected_rows=n,cold_rows=len(cold),
                                  changed_cold_rows=differences,feeders=feeders,legacy_reproduced=True,
                                  scored=scored,status="PASS"))
                print(f"[PASS] {n:,} keys; {len(cold):,} cold rows; {differences:,} numerically changed")
                if scored:
                    old=score_sql(con,src,MODELS); new=score_sql(con,"corrected",MODELS)
                    for model in MODELS:
                        ref=reference.loc[(reference.month==month)&(reference.model==model),"wape_pct"]
                        require(len(ref)==1 and np.isclose(old[model]["wape_pct"],ref.iloc[0],atol=.0001),"Legacy WAPE mismatch")
                        comparison.append(dict(month=month,model=model,legacy_wape_pct=old[model]["wape_pct"],
                            corrected_wape_pct=new[model]["wape_pct"],delta_percentage_points=new[model]["wape_pct"]-old[model]["wape_pct"],
                            **{k:v for k,v in new[model].items() if k!="wape_pct"}))
                    hierarchy_rows+=hierarchy(con,month)
                    df=system_table(con)
                    a,b,c,d=system_diagnostics(df,month,feeders)
                    peak_rows+=a; ramp_rows+=b; balancing_rows+=c; daily_rows+=d
                    print(f"[PASS] {month}: all ten model scores corrected; operational metrics complete")
                else:
                    require(feeders==1387,"October feeder count differs")
                    con.execute(f"""COPY (SELECT METER_CODE,INTERVAL_END_TIME,CAST(B8 AS DOUBLE) AS pred_kwh_import
                        FROM corrected) TO {lit(candidate_tmp.as_posix())} (FORMAT PARQUET,COMPRESSION ZSTD)""")
                    test=rel(sorted((DATA/"test"/"feeder_load_survey").glob("*.parquet")))
                    cand=rel([candidate_tmp])
                    checks=con.execute(f"SELECT count(*),count(DISTINCT (METER_CODE,INTERVAL_END_TIME)),count(*) FILTER (WHERE pred_kwh_import<0 OR NOT isfinite(pred_kwh_import) OR pred_kwh_import IS NULL) FROM {cand}").fetchone()
                    require(checks==(3771493,3771493,0),"October candidate count/uniqueness invalid")
                    for left,right in [(cand,test),(test,cand)]:
                        missing=con.execute(f"SELECT count(*) FROM {left} a ANTI JOIN {right} b ON a.METER_CODE=b.METER_CODE AND a.INTERVAL_END_TIME=b.INTERVAL_END_TIME").fetchone()[0]
                        require(missing==0,"October key mismatch")
                    print("[PASS] Corrected October B8 candidate: exact keys, no actuals scored")
                con.execute("DROP VIEW corrected")
                con.unregister("fixes")
            # Only publish the corrected candidate after all fold checks pass.
            candidate_tmp.replace(corrected_candidate)
            correction=pd.concat(corrections,ignore_index=True)
            con.register("correction_export",correction)
            overlay_tmp=tmp/"cold_start_slot_corrections.parquet"
            con.execute(f"COPY correction_export TO {lit(overlay_tmp.as_posix())} (FORMAT PARQUET,COMPRESSION ZSTD)")
            con.unregister("correction_export")
            overlay_tmp.replace(BASE/"cold_start_slot_corrections.parquet")
    monthly=pd.DataFrame(comparison)
    hierarchy_df=pd.DataFrame(hierarchy_rows)
    peaks=pd.DataFrame(peak_rows); ramps=pd.DataFrame(ramp_rows); balancing=pd.DataFrame(balancing_rows)
    daily=pd.DataFrame(daily_rows)
    require(not daily.empty,"No fully qualified days for peak evaluation")
    daily_summary=daily.groupby(["month","model"],as_index=False).agg(qualified_days=("date","size"),
        mean_peak_abs_error=("peak_abs_error","mean"),mean_peak_timing_abs_minutes=("timing_abs_minutes","mean"))
    pooled=monthly.groupby("model",as_index=False)[["rows","actual_sum","pred_sum","abs_error","sq_error"]].sum()
    pooled["corrected_wape_pct"]=100*pooled.abs_error/pooled.actual_sum
    pooled["bias_pct"]=100*(pooled.pred_sum-pooled.actual_sum)/pooled.actual_sum
    pooled=pooled.sort_values("corrected_wape_pct")
    for name,frame in [("baseline_slot_correction_audit",pd.DataFrame(audit)),
        ("baseline_corrected_monthly_metrics",monthly),("baseline_corrected_pooled_metrics",pooled),
        ("baseline_peak_operational_metrics",peaks),("baseline_daily_peak_metrics",daily_summary),
        ("baseline_daily_peak_detail",daily),("baseline_ramp_error_statistics",ramps),
        ("baseline_hierarchical_comparison",hierarchy_df),("baseline_balancing_proxies",balancing)]:
        frame.to_csv(STATS/f"{name}.csv",index=False)
    print("\n--- CORRECTED POOLED WAPE (%) ---")
    print(pooled[["model","corrected_wape_pct","bias_pct"]].round(4).to_string(index=False))
    print("\n--- CORRECTED SYSTEM WAPE (90% coverage) ---")
    h=hierarchy_df[(hierarchy_df.level=="system")&(hierarchy_df.scope=="coverage90")]
    print(h.pivot(index="month",columns="model",values="wape_pct").round(4).to_string())
    print("\n--- DAILY PEAK METRICS ---")
    print(daily_summary.round(4).to_string(index=False))
    p=h.pivot(index="month",columns="model",values="wape_pct")
    ax=p.plot(marker="o",figsize=(9,4)); ax.set_ylabel("System WAPE (%) — qualified intervals")
    ax.figure.tight_layout(); ax.figure.savefig(FIGS/"baseline_corrected_system_wape.png",dpi=150); plt.close(ax.figure)
    p=ramps.pivot(index="month",columns="model",values="ramp_mae")
    ax=p.plot(marker="o",figsize=(9,4)); ax.set_ylabel("Ramp MAE (recorded kWh per interval difference)")
    ax.figure.tight_layout(); ax.figure.savefig(FIGS/"baseline_corrected_ramp_mae.png",dpi=150); plt.close(ax.figure)
    p=daily_summary.pivot(index="month",columns="model",values="mean_peak_timing_abs_minutes")
    ax=p.plot.bar(figsize=(9,4)); ax.set_ylabel("Daily peak timing MAE (minutes)")
    ax.figure.tight_layout(); ax.figure.savefig(FIGS/"baseline_corrected_peak_timing.png",dpi=150); plt.close(ax.figure)
    (OPS/"baseline_operational_report.md").write_text(f"""# Task 4.10 — Corrected baseline operational assessment

- Legacy pooled fallback used minute/4 instead of minute/15. The algorithm enters pooled hierarchy only when no pre-origin feeder history exists; all B2–B9 cold-start predictions were reproduced independently before correction.
- Corrected the common cold-start fallback for every fold and evaluated all ten models; B0/B1 and non-cold rows unchanged. Original forecasts/reports are retained as legacy provenance.
- Corrected B8 October candidate: `outputs/forecasting/baselines/october_baseline_candidate_corrected.parquet`; exact 3,771,493 supplied keys, no actuals. The overlay `cold_start_slot_corrections.parquet` reproduces corrections for all models B2–B9.
- Best corrected pooled scored model: {pooled.iloc[0].model}, WAPE {pooled.iloc[0].corrected_wape_pct:.4f}%. B8 remains named benchmark; no new model fit or October model selection.
- Operational comparisons use B4, B6, B8, identical observed evaluation keys, 90% coverage relative to monthly reporting rosters, daily peaks with 96 qualified intervals, adjacent ramp pairs with matching reporting count and hash signature.
- Hierarchical WAPE aggregates coincident loads before computing absolute errors. Qualified system rows are reported separately from all observed rows.
- Balancing proxies use observed-key recorded import values only. No unverified multiplying-factor conversion, pricing, savings claim, dispatch, or equipment-limit assertion.
- All legacy downstream reports based on old scores are historical diagnostics, not corrected benchmarks. Update the source fallback slot expression to minute/15 before generator reuse; preserve corrected reports/candidate as the Stage 2 reference.
""",encoding="utf-8")
    print("\nFINAL STATUS: PASS")
    print(f"Corrected October candidate: {corrected_candidate}\nReport: {OPS/'baseline_operational_report.md'}")
    return 0
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--self-test",action="store_true")
    if p.parse_args().self_test: self_test()
    else: sys.exit(main())
