"""Supplementary Task 3.9: forecast-safe load-shape clustering feasibility."""
from pathlib import Path
import argparse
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
KEY="METER_CODE"
SLOTS=[f"slot_{i:02d}" for i in range(96)]
SEEDS=[42,17,83]
# Exploratory eligibility rules; missing intervals are never filled with zero.
WINDOWS={"train":("2025-10-01","2026-08-01",30,14,34992640,1392),
         "val":("2026-08-01","2026-10-01",14,7,6256488,1375),
         "pre_october":("2025-10-01","2026-10-01",30,14,41249128,0)}
ELECTRICAL=["mean_recorded_energy_kwh","recorded_power_cv","zero_import_pct",
            "vc_mean_current","vc_mean_voltage","pf_import_mean_pf",
            "mean_voltage_thd","mean_current_thd","outage_suspected_outage_pct"]

def require(c,msg):
    if not c: raise ValueError(msg)
def lit(s): return "'"+str(s).replace("'","''")+"'"
def rel(paths): return "read_parquet(["+",".join(lit(p.as_posix()) for p in paths)+"])"

def profile_frame(raw,window):
    _,_,days,min_slot,expected,feeders=WINDOWS[window]
    totals=raw.groupby(KEY).agg(total_rows=("n","sum"),actual_sum=("s","sum"),
                               slots_observed=("slot","nunique"),min_slot_count=("n","min"))
    if expected:
        require(totals.total_rows.sum()==expected,f"{window} total rows mismatch")
        if feeders: require(len(totals)==feeders,f"{window} feeder count mismatch")
    totals["mean_actual"]=totals.actual_sum/totals.total_rows
    raw=raw.assign(slot_mean=raw.s/raw.n)
    wide=raw.pivot(index=KEY,columns="slot",values="slot_mean").reindex(columns=range(96))
    wide.columns=SLOTS
    # Equal-slot normalization uses 96 equally weighted slot means, not the
    # observation-weighted mean, so missingness does not alter slot weights.
    scale=wide.mean(axis=1,skipna=False)
    totals["shape_scale"]=scale
    totals["eligibility"]=np.select(
        [totals.total_rows<days*96,totals.slots_observed<96,
         totals.min_slot_count<min_slot,~np.isfinite(scale)|(scale<=0)],
        ["insufficient_rows","missing_slots","sparse_slots","nonpositive_mean"],
        default="eligible")
    normalized=wide.div(scale.replace(0,np.nan),axis=0)
    result=totals.join(normalized)
    result.insert(0,"window",window)
    return result.reset_index()

def eligible(frame):
    return frame[frame.eligibility.eq("eligible")].copy()

def fit_grid(x):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
    records=[]; models={}
    for k in range(2,min(8,len(x)-1)+1):
        fits=[KMeans(n_clusters=k,n_init=20,random_state=seed).fit(x) for seed in SEEDS]
        model=fits[0]; label=model.labels_
        counts=np.bincount(label,minlength=k)
        require(len(np.unique(label))>=2,"Degenerate KMeans solution")
        stability=np.mean([adjusted_rand_score(label,f.labels_) for f in fits[1:]])
        minsize=max(20,int(np.ceil(.02*len(x))))
        records.append(dict(k=k,silhouette=silhouette_score(x,label),davies_bouldin=davies_bouldin_score(x,label),
                            calinski_harabasz=calinski_harabasz_score(x,label),inertia=model.inertia_,
                            minimum_cluster_size=counts.min(),seed_ari=stability,
                            viable_size=bool(counts.min()>=minsize)))
        models[k]=model
    grid=pd.DataFrame(records)
    qualifying=grid[grid.viable_size]
    selected=int((qualifying if len(qualifying) else grid).sort_values(["silhouette","seed_ari"],ascending=False).iloc[0].k)
    return grid,models[selected]

def assign(frame,model):
    frame=frame.copy()
    frame["cluster"]=pd.Series(pd.NA,index=frame.index,dtype="Int64")
    frame["distance_to_centroid"]=np.nan
    ok=frame.eligibility.eq("eligible")
    if ok.any():
        x=frame.loc[ok,SLOTS].to_numpy()
        labels=model.predict(x)
        frame.loc[ok,"cluster"]=labels+1
        frame.loc[ok,"distance_to_centroid"]=model.transform(x)[np.arange(len(x)),labels]
    return frame

def self_test():
    from sklearn.cluster import KMeans
    t=np.arange(96)
    x=np.vstack([1+.4*np.sin(t/96*2*np.pi+i) for i in [0,.03,3,3.03]])
    x=x/x.mean(axis=1,keepdims=True)
    model=KMeans(n_clusters=2,n_init=10,random_state=42).fit(x)
    a=pd.DataFrame(x,columns=SLOTS).assign(eligibility="eligible")
    a.loc[3,"eligibility"]="sparse_slots"
    z=assign(a,model)
    require(z.cluster.notna().sum()==3 and z.cluster.isna().sum()==1,"Assignment gating failed")
    require(np.allclose(x.mean(axis=1),1),"Normalization failed")
    print("Synthetic checks PASS: normalization, KMeans assignment, ineligible profiles excluded")

def main():
    import duckdb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits
    for p in (STATS,FIGS,REPORTS): p.mkdir(parents=True,exist_ok=True)
    elec=pd.read_csv(STATS/"train_feeder_electrical_profile.csv",dtype={KEY:str})
    require(len(elec)==1392 and not elec[KEY].duplicated().any(),"Existing electrical profiles invalid")
    require(all(c in elec for c in ELECTRICAL),"Electrical summary schema changed")
    val_elec=pd.read_csv(STATS/"val_feeder_electrical_profile.csv",dtype={KEY:str})
    require(len(val_elec)==1375 and not val_elec[KEY].duplicated().any(),"Validation electrical profiles invalid")
    print("--- TASK 3.9 FEEDER CLUSTERING FEASIBILITY ---")
    raw={}
    with tempfile.TemporaryDirectory(prefix="cluster_spill_",dir=STATS) as tmp:
        with duckdb.connect() as con:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={lit(Path(tmp).as_posix())}")
            for window in ("train","val"):
                lo,hi,*_=WINDOWS[window]
                files=sorted((DATA/window/"feeder_load_survey").glob("*.parquet"))
                require(bool(files),f"Missing {window} files")
                raw[window]=con.execute(f"""SELECT METER_CODE,
                    hour(INTERVAL_START_TIME)*4+CAST(floor(minute(INTERVAL_START_TIME)/15) AS INTEGER) AS slot,
                    count(*) AS n,sum(CAST("Int-kWh-I" AS DOUBLE)) AS s
                    FROM {rel(files)} WHERE INTERVAL_START_TIME>=TIMESTAMP {lit(lo)}
                    AND INTERVAL_START_TIME<TIMESTAMP {lit(hi)}
                    AND "Int-kWh-I" IS NOT NULL AND isfinite(CAST("Int-kWh-I" AS DOUBLE))
                    AND "Int-kWh-I">=0 GROUP BY 1,2""").fetchdf()
                print(f"[PASS] {window}: {int(raw[window].n.sum()):,} observed records, {len(raw[window]):,} feeder-slot groups")
            files=sorted((DATA/"test"/"feeder_load_survey").glob("*.parquet"))
            require(bool(files),"Missing test file")
            test=con.execute(f"""SELECT METER_CODE,count(*) AS test_rows
                FROM {rel(files)} GROUP BY 1 ORDER BY 1""").fetchdf()
    require(len(test)==1387 and test.test_rows.sum()==3771493,"Test key inventory mismatch")
    raw["pre_october"]=pd.concat([raw["train"],raw["val"]],ignore_index=True).groupby([KEY,"slot"],as_index=False)[["n","s"]].sum()
    frames={w:profile_frame(raw[w],w) for w in WINDOWS}
    require(set(frames["train"][KEY])==set(elec[KEY]),"Train electrical/load keys differ")
    require(set(frames["val"][KEY])==set(val_elec[KEY]),"Validation electrical/load keys differ")
    profiles=pd.concat(frames.values(),ignore_index=True)
    for w,frame in frames.items():
        x=eligible(frame)[SLOTS].to_numpy()
        require(len(x)>0 and np.isfinite(x).all() and np.allclose(x.mean(axis=1),1),"Invalid normalized shape")
        print(f"{w}: {len(x):,}/{len(frame):,} eligible feeders")
    train=eligible(frames["train"])
    require(len(train)>=100,"Too few reliable training profiles")
    with threadpool_limits(limits=2):
        grid,model=fit_grid(train[SLOTS].to_numpy())
        grid["selected"]=grid.k.eq(model.n_clusters)
        assignments={w:assign(f,model) for w,f in frames.items()}
    chosen=grid[grid.selected].iloc[0]
    print("\n--- CLUSTER CANDIDATES ---")
    print(grid[["k","silhouette","davies_bouldin","minimum_cluster_size","seed_ari","viable_size","selected"]].round(4).to_string(index=False))
    tr=assignments["train"]; va=assignments["val"]; pre=assignments["pre_october"]
    common=tr[[KEY,"cluster"]].merge(va[[KEY,"cluster"]],on=KEY,suffixes=("_train","_val")).dropna()
    require(len(common)>0,"No common eligible validation feeders")
    agreement=100*(common.cluster_train==common.cluster_val).mean()
    ari=adjusted_rand_score(common.cluster_train.astype(int),common.cluster_val.astype(int))
    common_counts=tr[[KEY,"cluster"]].merge(pre[[KEY,"cluster"]],on=KEY,suffixes=("_train","_pre_october")).dropna()
    stability=pd.DataFrame([dict(common_eligible_feeders=len(common),assignment_agreement_pct=agreement,
                                  temporal_ari=ari,train_vs_pre_october_agreement_pct=100*(common_counts.cluster_train==common_counts.cluster_pre_october).mean())])
    test=test.merge(pre[[KEY,"cluster","eligibility","distance_to_centroid"]],on=KEY,how="left",validate="one_to_one")
    test["eligibility"]=test.eligibility.fillna("cold_start")
    require(test.eligibility.eq("cold_start").sum()==7 and test.loc[test.eligibility.eq("cold_start"),"test_rows"].sum()==15358,"Cold-start reconciliation failed")
    coverage=pd.DataFrame([dict(test_feeders=len(test),assigned_feeders=int(test.cluster.notna().sum()),
        unassigned_feeders=int(test.cluster.isna().sum()),assigned_rows=int(test.loc[test.cluster.notna(),"test_rows"].sum()),
        total_rows=int(test.test_rows.sum()),assigned_row_pct=100*test.loc[test.cluster.notna(),"test_rows"].sum()/test.test_rows.sum(),
        cold_start_feeders=int(test.eligibility.eq("cold_start").sum()))])
    # Electrical telemetry is a historical interpretation aid only, not an
    # input to the clustering model or a future-known feature.
    merged=tr.merge(elec[[KEY]+ELECTRICAL],on=KEY,how="left",validate="one_to_one")
    chars=[]
    for cluster,g in merged.dropna(subset=["cluster"]).groupby("cluster"):
        centroid=model.cluster_centers_[int(cluster)-1]
        peak=int(np.argmax(centroid)); trough=int(np.argmin(centroid))
        row=dict(cluster=int(cluster),feeders=len(g),feeder_pct=100*len(g)/len(train),
                 mean_recorded_kwh=g.mean_actual.mean(),
                 peak_time=f"{peak//4:02d}:{(peak%4)*15:02d}",
                 trough_time=f"{trough//4:02d}:{(trough%4)*15:02d}",
                 peak_to_mean=float(centroid.max()),
                 load_factor=float(1/centroid.max()),
                 daytime_ratio=float(centroid[24:72].mean()),
                 evening_ratio=float(centroid[76:92].mean()))
        row.update({f"median_{c}":g[c].median() for c in ELECTRICAL})
        chars.append(row)
    chars=pd.DataFrame(chars)
    require(chars.feeders.sum()==len(train),"Cluster counts do not reconcile")
    centroids=pd.DataFrame(model.cluster_centers_,columns=SLOTS)
    centroids.insert(0,"cluster",np.arange(1,len(centroids)+1))
    # These are exploratory, predeclared criteria rather than universal cutoffs.
    recommendation="PROMISING" if chosen.viable_size and chosen.silhouette>=.25 and chosen.seed_ari>=.75 and ari>=.5 else "WEAK_OR_UNSTABLE"
    print("\n--- CLUSTER CHARACTERISTICS ---")
    print(chars[["cluster","feeders","peak_time","trough_time","peak_to_mean","load_factor"]].round(4).to_string(index=False))
    print(f"Selected k: {model.n_clusters} | train silhouette: {chosen.silhouette:.4f} | seed ARI: {chosen.seed_ari:.4f}")
    print(f"Common eligible feeders: {len(common)} | agreement: {agreement:.2f}% | temporal ARI: {ari:.4f}")
    print(coverage.round(4).to_string(index=False))
    print(f"Feasibility interpretation: {recommendation}")
    profiles.to_csv(STATS/"feeder_load_profiles.csv",index=False)
    grid.to_csv(STATS/"clustering_evaluation.csv",index=False)
    pd.concat([f.drop(columns=SLOTS) for f in assignments.values()],ignore_index=True).to_csv(STATS/"feeder_cluster_assignments.csv",index=False)
    chars.to_csv(STATS/"cluster_characteristics.csv",index=False)
    centroids.to_csv(STATS/"cluster_centroids.csv",index=False)
    stability.to_csv(STATS/"cluster_temporal_stability.csv",index=False)
    common.to_csv(STATS/"cluster_transition_feeders.csv",index=False)
    test.to_csv(STATS/"october_cluster_coverage.csv",index=False)
    coverage.to_csv(STATS/"october_cluster_coverage_summary.csv",index=False)
    fig,ax=plt.subplots(figsize=(11,5))
    for _,r in centroids.iterrows():
        ax.plot(np.arange(96)/4,r[SLOTS].astype(float),label=f"Cluster {int(r.cluster)}")
    ax.set(xlabel="Interval start hour (IST)",ylabel="Normalized load (mean = 1)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGS/"cluster_daily_shapes.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(grid.k,grid.silhouette,marker="o"); ax.axvline(model.n_clusters,color="gray",linestyle="--")
    ax.set(xlabel="Number of clusters",ylabel="Silhouette score"); fig.tight_layout()
    fig.savefig(FIGS/"cluster_selection.png",dpi=150); plt.close(fig)
    transition=pd.crosstab(common.cluster_train,common.cluster_val,normalize="index")
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(transition,aspect="auto",vmin=0,vmax=1,cmap="Blues")
    ax.set_xticks(range(len(transition.columns)),transition.columns); ax.set_yticks(range(len(transition.index)),transition.index)
    ax.set(xlabel="Validation cluster",ylabel="Training cluster")
    fig.colorbar(im,ax=ax,label="Proportion"); fig.tight_layout()
    fig.savefig(FIGS/"cluster_temporal_transition.png",dpi=150); plt.close(fig)
    (REPORTS/"feeder_clustering_report.md").write_text(f"""# Supplementary Task 3.9 — Feeder clustering feasibility

- Fit KMeans only on eligible October 2025–July 2026 profiles with equal-slot mean normalization. No target from October 2026.
- Training eligibility: at least 30 days' equivalent readings, all 96 slots, at least 14 observations per slot and positive profile mean. Validation uses 14 days and 7 observations per slot because of shorter coverage.
- Tested k=2–8; selected highest silhouette among size-viable candidates (minimum 20 feeders or 2% of eligible sample, whichever larger).
- Selected k={model.n_clusters}; silhouette={chosen.silhouette:.4f}; seed ARI={chosen.seed_ari:.4f}.
- On common eligible train/validation feeders: {agreement:.2f}% same centroid assignment, temporal ARI={ari:.4f}.
- October assignments use available pre-October history and fixed train centroids: {int(coverage.assigned_feeders.iloc[0])}/{len(test)} feeders. Seven actual cold-start feeders are not assigned.
- Feasibility: {recommendation}. Exploratory criteria are silhouette >=0.25, seed ARI >=0.75, temporal ARI >=0.50 and viable cluster size.
- Electrical profile medians describe training clusters but were not used to fit them.
- Shapes do not prove customer type. No forecast improvement claimed. Task 3.10 must test cold-start alternatives on held-out feeders.
- Per-feeder artifacts are private challenge data.
""",encoding="utf-8")
    print("\nFINAL STATUS: PASS")
    print(f"Statistics: {STATS}\nFigures: {FIGS}\nReport: {REPORTS/'feeder_clustering_report.md'}")
    return 0
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--self-test",action="store_true")
    if p.parse_args().self_test: self_test()
    else: sys.exit(main())
