"""Task 4.9 — October 2026 season and event evidence, offline/read-only inputs."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs"/"operational_analysis"
STATS=OUT/"statistics"
FIGS=OUT/"figures"
REPORT=OUT/"operations"
CUTOFF=pd.Timestamp("2026-10-01")
END=pd.Timestamp("2026-11-01")

def require(c,msg):
    if not c: raise ValueError(msg)
def yes(s):
    return s.astype(str).str.strip().str.lower().isin(["true","1","1.0","yes"])
def read(root,name,dates=()):
    p=root/f"{name}.csv"
    require(p.is_file(),f"Missing existing report: {p}")
    df=pd.read_csv(p)
    for c in dates: df[c]=pd.to_datetime(df[c],errors="coerce")
    return df

def analyse(stats):
    cal=read(stats,"odisha_event_calendar",["date"])
    octcal=read(stats,"october_2026_event_calendar",["date"])
    reg=read(stats,"odisha_event_registry",["date","known_from","known_until"])
    daily=read(stats,"seasonal_daily_statistics",["date"])
    pairs=read(stats,"festival_matched_pair_statistics",["event_date","control_date"])
    audit=read(stats,"festival_matching_audit",["event_date"])
    require(cal.date.is_unique and len(cal)==396,"Calendar dates/count mismatch")
    require(octcal.date.is_unique and set(octcal.date)==set(pd.date_range(CUTOFF,END-pd.Timedelta(days=1))),"October calendar mismatch")
    f=cal[cal.date.between(CUTOFF,END,inclusive="left")].set_index("date")
    o=octcal.set_index("date")
    for c in ("season","event_name","is_event_day","is_festival","day_of_week"):
        require(f[c].fillna("").astype(str).equals(o[c].fillna("").astype(str)),f"Calendar mismatch: {c}")
    octreg=reg[reg.date.between(CUTOFF,END,inclusive="left")].copy()
    known=octreg.known_from.notna() & (octreg.known_from<=CUTOFF) & (octreg.known_until.isna()|(octreg.known_until>=CUTOFF))
    require(known.all(),"October event registry includes unknown-at-origin dates")
    event_dates=set(octcal.loc[yes(octcal.is_event_day),"date"])
    require(len(event_dates)==7 and event_dates==set(octreg.date),"October event dates mismatch")
    print("[PASS] 31 October calendar days, 7 event days; sources known at origin")
    print("[PASS] Calendar and event registry reconciled")

    # Re-audit already matched historical comparisons. No fresh data download,
    # no causal assertion. Prior pair metrics compare common observed feeders.
    p=pairs[(pairs.hierarchy_level=="system")&yes(pairs.eligible_pair)].copy()
    require(p.event_date.notna().all() and p.control_date.notna().all(),"Invalid matched date")
    require((p.event_date<CUTOFF).all() and (p.control_date<CUTOFF).all(),"Post-cutoff actuals")
    require(not p.duplicated(["event_date","control_date"]).any(),"Duplicate system matched pairs")
    season=cal.set_index("date").season
    is_event=cal.set_index("date").is_event_day
    require((p.event_date.dt.dayofweek==p.control_date.dt.dayofweek).all(),"Matched weekday mismatch")
    require((p.event_date.map(season)==p.control_date.map(season)).all(),"Matched season mismatch")
    require((p.control_date.map(is_event)==0).all(),"Event included as control")
    require((p.mean_feeder_overlap>=90).all(),"Insufficient feeder overlap in accepted pair")
    # Existing audit has one row per historical event date. Only accepted events
    # with >=2 controls become usable analogues.
    require(audit.event_date.is_unique,"Multiple event audit rows per date")
    counts=p.groupby("event_date").control_date.nunique()
    accepted=set(audit.loc[audit.status.eq("PASS"),"event_date"])
    valid_dates={d for d,n in counts.items() if d in accepted and n>=2}
    hist=p[p.event_date.isin(valid_dates)].copy()
    print(f"[PASS] {len(p)} matched system pairs: same weekday/season, non-event controls, >=90% feeder overlap")
    print(f"Historical event days with sufficient controls: {len(valid_dates)}")

    histreg=reg[reg.date<CUTOFF].copy()
    matches=[]; impact=[]
    for row in octreg.sort_values("date").itertuples():
        # Exact single-event matches rank first. Event-family comparisons are
        # always labelled as such; combined prior-day holidays are confounded.
        exact_dates=set(histreg.loc[histreg.event_name.eq(row.event_name),"date"])
        family_dates=set(histreg.loc[histreg.event_group.eq(row.event_group),"date"])
        same_season={d for d in valid_dates if season.loc[d]==season.loc[row.date]}
        candidates=sorted((exact_dates|family_dates)&same_season)
        for d in candidates:
            q=hist[hist.event_date.eq(d)]
            names=histreg.loc[histreg.date.eq(d),"event_name"].unique()
            exact=row.event_name in names
            confounded=len(names)>1 or "|" in str(q.event_name.iloc[0])
            match_type=("exact" if exact else "family") + ("_combined" if confounded else "_single")
            matches.append(dict(october_date=row.date,event_name=row.event_name,event_group=row.event_group,
                historical_event_date=d,historical_event_name=q.event_name.iloc[0],match_type=match_type,
                control_days=q.control_date.nunique(),median_demand_change_pct=q.demand_change_percentage.median(),
                min_demand_change_pct=q.demand_change_percentage.min(),max_demand_change_pct=q.demand_change_percentage.max(),
                median_peak_change_pct=q.peak_change_percentage.median(),mean_feeder_overlap_pct=q.mean_feeder_overlap.mean()))
        impact.append(dict(date=row.date,event_name=row.event_name,event_group=row.event_group,
            prior_event_days=len(candidates),exact_clean_days=sum(1 for x in matches if x["october_date"]==row.date and x["match_type"]=="exact_single"),
            exact_combined_days=sum(1 for x in matches if x["october_date"]==row.date and x["match_type"]=="exact_combined"),
            family_days=sum(1 for x in matches if x["october_date"]==row.date and x["match_type"].startswith("family")),
            evidence_status=("no_accepted_analogue" if not candidates else "limited_descriptive_evidence"),
            # No automatic multiplier: one year of history isn't enough to infer causal effects.
            recommended_use="calendar flag; no fixed demand uplift"))
    matches=pd.DataFrame(matches,columns=["october_date","event_name","event_group","historical_event_date",
        "historical_event_name","match_type","control_days","median_demand_change_pct","min_demand_change_pct",
        "max_demand_change_pct","median_peak_change_pct","mean_feeder_overlap_pct"])
    impact=pd.DataFrame(impact)

    # Seasonal reference at one consistent historical cohort; normal, reliable
    # days only. Not a forecast and not an estimate of October 2026 actuals.
    d=daily[(daily.panel=="fixed_cohort")&(daily.hierarchy_level=="system")&
            yes(daily.normal_day)&yes(daily.reliable_day)&(daily.date<CUTOFF)].copy()
    require(not d.empty and d.date.is_unique,"Fixed-cohort daily reference missing or duplicated")
    d["weekday"]=d.date.dt.dayofweek
    require(np.isfinite(d.mean_demand_per_feeder).all(),"Invalid normal-day seasonal reference")
    byseason=d.groupby("season",as_index=False).agg(reliable_normal_days=("date","size"),
        mean_interval_demand_per_feeder=("mean_demand_per_feeder","mean"),
        median_interval_demand_per_feeder=("mean_demand_per_feeder","median"),
        mean_daily_peak=("daily_peak_demand","mean"),mean_coverage_pct=("mean_interval_coverage","mean"))
    refs=[]
    for r in octcal.itertuples():
        q=d[(d.season==r.season)&(d.weekday==r.date.dayofweek)]
        source="same_season_weekday"
        if len(q)<2:
            q=d[d.season==r.season]; source="same_season_all_weekdays"
        require(len(q)>0,f"No seasonal reference for {r.date}")
        refs.append(dict(date=r.date,day_name=r.day_name,season=r.season,is_event_day=r.is_event_day,
            is_pre_event_day=r.is_pre_event_day,is_post_event_day=r.is_post_event_day,event_name=r.event_name,
            reference_days=len(q),reference_scope=source,
            normal_reference_kwh_per_feeder=q.mean_demand_per_feeder.mean(),
            normal_reference_median_kwh_per_feeder=q.mean_demand_per_feeder.median(),
            reference_coverage_pct=q.mean_interval_coverage.mean(),
            actual_october_available=False))
    references=pd.DataFrame(refs)
    print("[PASS] Historical normal-day fixed-cohort references constructed; no October actuals read")
    return octcal,byseason,references,impact,matches

def main(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stats=Path(args.statistics_dir).resolve() if args.statistics_dir else STATS
    out=Path(args.output_dir).resolve() if args.output_dir else OUT
    for path in (out/"statistics",out/"figures",out/"operations"): path.mkdir(parents=True,exist_ok=True)
    print("--- TASK 4.9 OCTOBER EVENT AND SEASONAL ANALYSIS ---")
    calendar,season,refs,impact,matches=analyse(stats)
    print("\n--- OCTOBER EVENT EVIDENCE ---")
    print(impact[["date","event_name","prior_event_days","exact_clean_days","exact_combined_days","evidence_status"]].to_string(index=False))
    print("\n--- HISTORICAL SEASONAL REFERENCE (normal reliable days) ---")
    print(season.round(4).to_string(index=False))
    print("\n--- MATCHED HISTORICAL ANALOGUES ---")
    if matches.empty: print("No accepted historical analogues.")
    else: print(matches[["event_name","historical_event_name","match_type","control_days","median_demand_change_pct","median_peak_change_pct"]].round(4).to_string(index=False))
    for name,frame in [("seasonal_reference",season),("daily_reference",refs),("event_evidence",impact),("event_analogues",matches)]:
        frame.to_csv(out/"statistics"/f"october_{name}.csv",index=False)
    fig,ax=plt.subplots(figsize=(11,4))
    ax.plot(refs.date,refs.normal_reference_kwh_per_feeder,marker=".",label="Historical normal-day reference")
    for date in impact.date: ax.axvline(date,color="orange",alpha=.45)
    ax.set_ylabel("Recorded kWh per feeder per interval"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(out/"figures"/"october_normal_day_reference.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    if not matches.empty:
        x=np.arange(len(matches)); mid=matches.median_demand_change_pct.to_numpy()
        ax.errorbar(x,mid,yerr=[mid-matches.min_demand_change_pct.to_numpy(),matches.max_demand_change_pct.to_numpy()-mid],fmt="o",capsize=4)
        labels=[f"{r.event_name}\n{r.historical_event_date:%Y-%m-%d}\n{r.match_type}" for r in matches.itertuples()]
        ax.set_xticks(x,labels,rotation=55,ha="right"); ax.axhline(0,color="gray")
    else: ax.text(.5,.5,"No accepted analogues",ha="center",va="center",transform=ax.transAxes)
    ax.set_ylabel("Historical matched demand change (%)"); fig.tight_layout()
    fig.savefig(out/"figures"/"october_event_analogue_evidence.png",dpi=150); plt.close(fig)
    (out/"operations"/"october_season_event_report.md").write_text(f"""# Task 4.9 — October seasonal and festival evidence

- Reused the existing source-documented Odisha calendar. October forecast cutoff: 1 Oct 2026. All seven event dates were known by then.
- Historical evidence: accepted matched event/control comparisons have the same weekday and season, non-event controls, and at least 90% mean feeder overlap.
- {int((impact.prior_event_days>0).sum())}/7 October events have an accepted same-season exact or family analogue; {int((impact.exact_clean_days>0).sum())}/7 have an accepted isolated exact event analogue.
- Combined holidays remain confounded. Event family analogues are not exact event estimates. The ranges shown are variation across historical matched controls, not prediction intervals.
- Fixed-cohort, normal, reliable seasonal daily summaries provide a descriptive reference only; do not apply them as an October forecast or fixed uplift.
- Use calendar flags, including adjacent days, for later modelling. Validate effects across origins before deployment.
- No October actuals, forecast edits, new external data or causal inference. Earlier raw B8 fallback bug is not involved in this analysis.
""",encoding="utf-8")
    print("\nFINAL STATUS: PASS")
    print(f"Statistics: {out/'statistics'}\nFigures: {out/'figures'}\nReport: {out/'operations'/'october_season_event_report.md'}")
    return 0
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--statistics-dir")
    p.add_argument("--output-dir")
    sys.exit(main(p.parse_args()))
