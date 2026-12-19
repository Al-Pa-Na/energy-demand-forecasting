"""Supplementary Task 3.10 — evaluate metadata-only cold-start fallback policies.
Simulated holdout feeders have ALL their pre-cutoff measurements removed.
Actual October cold starts are audited but never scored.
"""
from pathlib import Path
import argparse
import hashlib
import tempfile
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"/"processed"/"load_survey"
OUT=ROOT/"outputs"/"electrical_analysis"
STATS=OUT/"statistics"
FIGS=OUT/"figures"
REPORTS=OUT/"reports"
BASE=ROOT/"outputs"/"forecasting"/"baselines"
KEY="METER_CODE"
META=["circle","division","substation"]
MONTHS={"2026-08":(3679329,12287),"2026-09":(2577159,11444),"2026-10":(3771493,15358)}
METHODS=["GlobalSlot","HierarchyPooled","HierarchyMedian","Recent28Hierarchy","LegacyB8Fallback"]
LEVELS=[("substation",META+["slot"]),("division",META[:2]+["slot"]),
        ("circle",META[:1]+["slot"]),("global_slot",["slot"])]

def require(c,msg):
    if not c: raise ValueError(msg)
def lit(x): return "'"+str(x).replace("'","''")+"'"
def rel(paths): return "read_parquet(["+",".join(lit(p.as_posix()) for p in paths)+"])"
def lookup(table,keys,rows):
    idx=pd.MultiIndex.from_frame(rows[keys]) if len(keys)>1 else pd.Index(rows[keys[0]])
    return table.reindex(idx).to_numpy(dtype=float)
def tables(donors,recent=False,median=False,min_donors=1):
    n,s=("n28","s28") if recent else ("n","s")
    d=donors.loc[donors[n]>0].copy()
    d["feeder_mean"]=d[s]/d[n]
    result={}
    for name,keys in LEVELS:
        g=d.groupby(keys,observed=True,dropna=False)
        contributors=g[KEY].nunique()
        value=g.feeder_mean.median() if median else g[s].sum()/g[n].sum()
        result[name]=value.where(contributors>=min_donors)
    return result

def legacy_donor_slots(donors):
    # Historical baseline load_globals used hour*4 + minute/4.
    # For quarter-hour timestamps, .5 ties always round to an even integer
    # (7.5 -> 8), so this matches DuckDB CAST for these values.
    d=donors.copy()
    slot=d["slot"].to_numpy(dtype=int)
    d["slot"]=np.rint((slot//4)*4+(slot%4)*15/4).astype(int)
    return d.groupby([KEY]+META+["slot"],as_index=False,observed=True)[["n","s","n28","s28"]].sum()

def predict(donors,rows):
    require(len(donors)>0,"No donor history")
    require(not set(rows[KEY]).intersection(donors[KEY]),"Cold-start donor leakage")
    global_mean=donors.s.sum()/donors.n.sum()
    require(np.isfinite(global_mean) and global_mean>=0,"Invalid global mean")
    pooled=tables(donors)
    med=tables(donors,median=True,min_donors=3)
    recent=tables(donors,recent=True,min_donors=3)
    n=len(rows)
    def chain(primary,levels=LEVELS,back=None):
        pred=np.full(n,np.nan); source=np.full(n,"",dtype=object)
        for name,keys in levels:
            values=lookup(primary[name],keys,rows)
            mask=~np.isfinite(pred)&np.isfinite(values)
            pred[mask]=values[mask]; source[mask]=name
        if back is not None:
            p,s=back; mask=~np.isfinite(pred)
            pred[mask]=p[mask]; source[mask]=np.char.add("historical_",s[mask].astype(str))
        mask=~np.isfinite(pred); pred[mask]=global_mean; source[mask]="global_mean"
        require(np.isfinite(pred).all() and (pred>=0).all(),"Invalid prediction")
        return pred,source
    base=chain(pooled)
    return {"GlobalSlot":chain(pooled,levels=[LEVELS[-1]]),
            "HierarchyPooled":base,
            "HierarchyMedian":chain(med,back=base),
            "Recent28Hierarchy":chain(recent,back=base),
            "LegacyB8Fallback":chain(tables(legacy_donor_slots(donors)))}

def metric(rows,pred):
    y=rows.actual.to_numpy(dtype=float)
    err=pred-y
    return dict(rows=len(y),actual_sum=y.sum(),pred_sum=pred.sum(),abs_error=np.abs(err).sum(),sq_error=(err**2).sum())
def finish(df):
    df=df.copy(); den=df.actual_sum.replace(0,np.nan)
    df["wape_pct"]=100*df.abs_error/den
    df["mae"]=df.abs_error/df.rows
    df["rmse"]=np.sqrt(df.sq_error/df.rows)
    df["bias_pct"]=100*(df.pred_sum-df.actual_sum)/den
    return df
def cohorts(known,month):
    # Disjoint 10%-ish holdouts, stratified by known circle. Membership is a
    # reproducible hash of the feeder ID, not its demand or error.
    out=[set(),set(),set()]
    for _,g in known.groupby("circle",dropna=False):
        ids=sorted(g[KEY].unique(),key=lambda z:hashlib.sha256(f"seed42|{month}|{z}".encode()).hexdigest())
        size=max(1,len(ids)//10) if len(ids)>=10 else 0
        for i in range(3): out[i].update(ids[i*size:(i+1)*size])
    require(all(out) and not (out[0]&out[1] or out[0]&out[2] or out[1]&out[2]),"Holdout split invalid")
    return out
def self_test():
    donor=pd.DataFrame({KEY:["A","B","C"],"circle":["x"]*3,"division":["y"]*3,"substation":["z"]*3,
                        "slot":[1]*3,"n":[10]*3,"s":[10.,20.,90.],"n28":[3]*3,"s28":[3.,6.,27.]})
    future=pd.DataFrame({KEY:["D","E"],"circle":["x","u"],"division":["y","v"],"substation":["z","w"],"slot":[1,2]})
    p=predict(donor,future)
    assert np.allclose(p["HierarchyPooled"][0],[4.,4.])
    assert np.allclose(p["HierarchyMedian"][0],[2.,4.])
    # Slot 1 (00:15) was incorrectly stored under legacy slot 4 (01:00).
    test_rows=future.copy(); test_rows["slot"]=[4,1]
    legacy=legacy_donor_slots(donor)
    assert set(legacy.slot)=={4}
    assert predict(donor,test_rows)["LegacyB8Fallback"][1].tolist()==["substation","global_mean"]
    try: predict(donor,future.assign(METER_CODE="A"))
    except ValueError: pass
    else: raise AssertionError("Donor leakage not rejected")
    print("Synthetic checks PASS: pooled and median forecasts, hierarchical fallbacks, held-out feeder exclusion")
def main():
    import duckdb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for p in (STATS,FIGS,REPORTS): p.mkdir(parents=True,exist_ok=True)
    hist=sorted((DATA/"train"/"feeder_load_survey").glob("*.parquet"))+sorted((DATA/"val"/"feeder_load_survey").glob("*.parquet"))
    require(len(hist)==13,"Historical files incomplete")
    scores=[]; usage=[]; audit=[]; cohort_rows=[]; oct_summary=[]; reconciliation=[]
    print("--- TASK 3.10 COLD-START SIMULATION ---")
    with tempfile.TemporaryDirectory(prefix="cold_start_spill_",dir=STATS) as tmp:
        with duckdb.connect() as con:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={lit(Path(tmp).as_posix())}")
            for month,(expected,cold_expected) in MONTHS.items():
                cutoff=f"TIMESTAMP {lit(month+'-01')}"
                scored=month!="2026-10"
                path=BASE/f"{month}_all_baselines.parquet"
                require(path.is_file(),f"Missing {path}")
                src=rel([path])
                columns={r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
                require(("actual" in columns)==scored,"Unexpected actual availability")
                # Per-feeder-slot additive statistics, strictly before origin.
                donor_all=con.execute(f"""SELECT METER_CODE,circle,division,substation,
                    hour(INTERVAL_START_TIME)*4+CAST(floor(minute(INTERVAL_START_TIME)/15) AS INTEGER) AS slot,
                    count(*) AS n,sum(CAST("Int-kWh-I" AS DOUBLE)) AS s,
                    count(*) FILTER (WHERE INTERVAL_START_TIME>={cutoff}-INTERVAL '28 days') AS n28,
                    coalesce(sum(CAST("Int-kWh-I" AS DOUBLE)) FILTER
                        (WHERE INTERVAL_START_TIME>={cutoff}-INTERVAL '28 days'),0) AS s28
                    FROM {rel(hist)} WHERE INTERVAL_START_TIME>=TIMESTAMP '2025-10-01'
                    AND INTERVAL_START_TIME<{cutoff} AND "Int-kWh-I" IS NOT NULL
                    AND isfinite(CAST("Int-kWh-I" AS DOUBLE)) AND "Int-kWh-I">=0 GROUP BY 1,2,3,4,5""").fetchdf()
                require(not donor_all.duplicated([KEY,"slot"]).any(),"Donor metadata conflict")
                meta=con.execute(f"""SELECT METER_CODE,circle,division,substation,count(*) AS forecast_rows
                    FROM {src} GROUP BY 1,2,3,4""").fetchdf()
                require(meta.forecast_rows.sum()==expected and not meta[KEY].duplicated().any(),"Forecast inventory mismatch")
                known_ids=set(donor_all[KEY])
                cold=set(meta.loc[~meta[KEY].isin(known_ids),KEY])
                known=meta[meta[KEY].isin(known_ids)]
                require(meta.loc[meta[KEY].isin(cold),"forecast_rows"].sum()==cold_expected,"Genuine cold-start count differs")
                if not scored: require(len(cold)==7,"October cold-start feeder count differs")
                sets=[("genuine_cold",cold)]
                if scored:
                    sets += [(f"simulated_{i+1}",held) for i,held in enumerate(cohorts(known,month))]
                for group,held in sets:
                    require(bool(held),"Empty evaluation cohort")
                    donors=donor_all[~donor_all[KEY].isin(held)].copy()
                    require(not set(donors[KEY])&held,"Held-out history leaked")
                    con.register("held_ids",pd.DataFrame({KEY:sorted(held)}))
                    actual=",CAST(f.actual AS DOUBLE) AS actual" if scored else ""
                    future=con.execute(f"""SELECT f.METER_CODE,f.INTERVAL_END_TIME,f.circle,f.division,f.substation,
                      hour(f.INTERVAL_END_TIME-INTERVAL '15 minutes')*4+
                      CAST(floor(minute(f.INTERVAL_END_TIME-INTERVAL '15 minutes')/15) AS INTEGER) AS slot,
                      CAST(f.B8 AS DOUBLE) AS B8{actual}
                      FROM {src} f JOIN held_ids h ON f.METER_CODE=h.METER_CODE""").fetchdf()
                    con.unregister("held_ids")
                    n=int(meta.loc[meta[KEY].isin(held),"forecast_rows"].sum())
                    require(len(future)==n and not future.duplicated([KEY,"INTERVAL_END_TIME"]).any(),"Held-out key mismatch")
                    if scored: require(np.isfinite(future.actual).all() and (future.actual>=0).all(),"Invalid actual")
                    predictions=predict(donors,future)
                    # Genuine cold-start B8 falls directly into its pooled
                    # hierarchy. Reconciliation independently verifies the reconstruction.
                    if group=="genuine_cold":
                        correct=predictions["HierarchyPooled"][0]
                        legacy=predictions["LegacyB8Fallback"][0]
                        saved=future.B8.to_numpy(dtype=float)
                        same_correct=np.isclose(correct,saved,rtol=1e-7,atol=1e-9)
                        same_legacy=np.isclose(legacy,saved,rtol=1e-7,atol=1e-9)
                        record=dict(month=month,rows=n,correct_match_rows=int(same_correct.sum()),
                            legacy_match_rows=int(same_legacy.sum()),
                            corrected_vs_saved_mae=float(np.abs(correct-saved).mean()),
                            legacy_vs_saved_mae=float(np.abs(legacy-saved).mean()),
                            corrected_vs_saved_max_abs=float(np.abs(correct-saved).max()),
                            legacy_vs_saved_max_abs=float(np.abs(legacy-saved).max()))
                        reconciliation.append(record)
                        print(f"[AUDIT] {month}: corrected matches {record['correct_match_rows']:,}/{n:,}; legacy matches {record['legacy_match_rows']:,}/{n:,}")
                        if not (same_correct.all() or same_legacy.all()):
                            pd.DataFrame(reconciliation).to_csv(STATS/"cold_start_b8_reconciliation.csv",index=False)
                            raise ValueError(f"{month}: neither correct nor legacy pooled profile reproduces B8; see cold_start_b8_reconciliation.csv")
                        print(f"[PASS] {month}: saved B8 reproduced by {'correct slot mapping' if same_correct.all() else 'legacy minute/4 mapping'}")
                    for name,(pred,source) in predictions.items():
                        if scored: scores.append(dict(month=month,cohort=group,method=name,**metric(future,pred)))
                        else: oct_summary.append(dict(method=name,feeders=len(held),rows=n,
                            mean_prediction=float(pred.mean()),invalid_predictions=int((~np.isfinite(pred)|(pred<0)).sum())))
                        v,c=np.unique(source,return_counts=True)
                        usage.extend(dict(month=month,cohort=group,method=name,source=x,rows=int(y)) for x,y in zip(v,c))
                        require(c.sum()==n,"Fallback use mismatch")
                    audit.append(dict(month=month,cohort=group,heldout_feeders=len(held),evaluation_rows=n,
                                      donor_feeders=donors[KEY].nunique(),heldout_history_in_donors=0,scored=scored,status="PASS"))
                    cohort_rows.extend(dict(month=month,cohort=group,**{KEY:x}) for x in sorted(held))
                    print(f"[PASS] {month} | {group}: {len(held)} feeders, {n:,} rows | {'scored' if scored else 'unscored'}")
    scores=finish(pd.DataFrame(scores)); usage=pd.DataFrame(usage); audit=pd.DataFrame(audit)
    scores["cohort_type"]=np.where(scores.cohort.eq("genuine_cold"),"genuine","simulated")
    pooled=finish(scores.groupby(["cohort_type","method"],as_index=False)[["rows","actual_sum","pred_sum","abs_error","sq_error"]].sum())
    sim=pooled[pooled.cohort_type.eq("simulated") & pooled.method.ne("LegacyB8Fallback")].sort_values("wape_pct")
    real=pooled[pooled.cohort_type.eq("genuine") & pooled.method.ne("LegacyB8Fallback")].sort_values("wape_pct")
    print("\n--- POOLED COLD-START COMPARISON ---")
    print(pooled[["cohort_type","method","rows","wape_pct","mae","bias_pct"]].round(4).to_string(index=False))
    print(f"Best corrected simulated: {sim.iloc[0].method} | best corrected genuine: {real.iloc[0].method}")
    print("LegacyB8Fallback is a reproduction diagnostic, not an eligible corrected policy.")
    print("\n--- OCTOBER TRUE COLD START (unscored) ---")
    oct_summary=pd.DataFrame(oct_summary); print(oct_summary.round(4).to_string(index=False))
    for name,df in [("metrics",scores),("pooled_metrics",pooled),("fallback_usage",usage),("audit",audit),
                    ("cohort_membership",pd.DataFrame(cohort_rows)),("october_audit",oct_summary),("b8_reconciliation",pd.DataFrame(reconciliation))]:
        df.to_csv(STATS/f"cold_start_{name}.csv",index=False)
    ax=pooled.pivot(index="method",columns="cohort_type",values="wape_pct").plot.bar(figsize=(10,5))
    ax.set_ylabel("Pooled WAPE (%)"); ax.tick_params(axis="x",rotation=20)
    ax.figure.tight_layout(); ax.figure.savefig(FIGS/"cold_start_policy_comparison.png",dpi=150); plt.close(ax.figure)
    oct_usage=usage[usage.month=="2026-10"].pivot(index="method",columns="source",values="rows").fillna(0)
    ax=(oct_usage.div(oct_usage.sum(axis=1),axis=0)*100).plot.bar(stacked=True,figsize=(10,5))
    ax.set_ylabel("October cold-start rows (%)"); ax.tick_params(axis="x",rotation=15)
    ax.figure.tight_layout(); ax.figure.savefig(FIGS/"cold_start_october_fallback.png",dpi=150); plt.close(ax.figure)
    (REPORTS/"cold_start_simulation_report.md").write_text(f"""# Supplementary Task 3.10 — Cold start simulation

- August and September: three disjoint hash-selected, circle-stratified holdout cohorts per month; all measurements of the heldout feeders excluded from donor statistics.
- Genuine cold-start cohorts evaluated separately at each forecast origin.
- Compared corrected global pooled slot, hierarchy pooled slot, hierarchy median of donor feeder-slot means, recent-28-day hierarchy, and legacy B8 fallback reproduction.
- Hierarchy uses substation, division, circle and global slots. Median and recent profiles require at least three distinct donors, with full-history pooled fallback.
- Best pooled simulated method: {sim.iloc[0].method}, WAPE {sim.iloc[0].wape_pct:.4f}%.
- Best pooled genuine method: {real.iloc[0].method}, WAPE {real.iloc[0].wape_pct:.4f}%.
- Original saved B8 was independently reproduced on genuine cold starts using the matching mapping (correct or legacy); see cold_start_b8_reconciliation.csv. A legacy minute/4 mapping is incorrect for quarter-hour slots and is retained only as a reference. Corrected policies use minute/15.
- October: seven feeders, 15,358 supplied keys; each method has complete finite nonnegative predictions. No actual targets or scoring. Official candidate unchanged.
- Task 3.9 found singleton-dominated weak clusters; no unsupported cluster inference is used.
- Results are retrospective, not an independent future holdout; simulated existing feeders may differ from newly installed feeders. Cohort membership and per-feeder data are confidential.
""",encoding="utf-8")
    print("\nFINAL STATUS: PASS")
    print(f"Statistics: {STATS}\nFigures: {FIGS}\nReport: {REPORTS/'cold_start_simulation_report.md'}")
    return 0
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--self-test",action="store_true")
    if p.parse_args().self_test: self_test()
    else: sys.exit(main())
