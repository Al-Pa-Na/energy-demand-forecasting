"""Task 1.A: read-only contract validation for processed Statement 1 data.

Run from repository root:
    python src/data_processing/data_contract_validation.py
    python src/data_processing/data_contract_validation.py --self-test

Default processed root: data/processed/load_survey
Optional: --processed-root <path> --batches 32
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from datetime import datetime
import csv

KEY = "METER_CODE"
END = "INTERVAL_END_TIME"
START = "INTERVAL_START_TIME"
TARGET = "Int-kWh-I"
META = ["circle", "division", "substation", "feeder_mask_id", "multiplying_factor"]
TELEMETRY = ["CSQ","IB","IR","IY","Int-kVAh-E","Int-kVAh-I",
             "Int-kVArh-Q1","Int-kVArh-Q2","Int-kVArh-Q3","Int-kVArh-Q4",
             "Int-kWh-E","THD-IB","THD-IR","THD-IY","THD-VB","THD-VR",
             "THD-VY","TermTemp","VB","VR","VY"]
BASE = [KEY, END, START] + META
HIST = set(BASE + [TARGET] + TELEMETRY)
TEST = set(BASE)
PERIODS = {
    "train": ("2025-10-01", "2026-08-01", 34992640, 1392),
    "val": ("2026-08-01", "2026-10-01", 6256488, 1375),
    "test": ("2026-10-01", "2026-11-01", 3771493, 1387),
}
BOUNDARY_START = "2025-09-30 23:45:00"
BOUNDARY_END = "2025-10-01 00:00:00"
MONTH_COUNTS = {
    "2025-10":3365257,"2025-11":3435357,"2025-12":3464371,
    "2026-01":3590374,"2026-02":3181989,"2026-03":3558285,
    "2026-04":3528283,"2026-05":3678110,"2026-06":3540233,
    "2026-07":3650381,"2026-08":3679329,"2026-09":2577159,
    "2026-10":3771493,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ident(name):
    return '"' + name.replace('"','""') + '"'


def lit(value):
    return "'" + str(value).replace("'","''") + "'"


def relation(files):
    return "read_parquet([" + ",".join(lit(p.as_posix()) for p in files) + "], union_by_name=true)"


def locate_project():
    for p in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (p/"data"/"processed").is_dir():
            return p.resolve()
    raise FileNotFoundError("Cannot locate project root containing data/processed.")


def split_files(directory):
    base = directory/"feeder_load_survey"
    if base.is_dir():
        return sorted(base.glob("*.parquet"))
    return sorted(directory.glob("*.parquet"))


def candidate(base):
    val = base/"val" if (base/"val").is_dir() else base/"validation"
    out = {"train":split_files(base/"train"),"val":split_files(val),"test":split_files(base/"test")}
    return out if all(out.values()) else None


def discover(processed, override=None):
    if override is not None:
        files = candidate(override)
        require(files is not None, f"No complete train/val/test split at {override}")
        return override, files
    # Search only below processed data, never the raw dataset or public repo.
    roots = {processed.resolve()}
    roots.update(p.parent.resolve() for p in processed.rglob("train") if p.is_dir())
    found = [(r,f) for r in sorted(roots) if (f:=candidate(r)) is not None]
    if not found:
        raise FileNotFoundError("No complete processed train/val/test dataset found under data/processed")
    # Prefer split roots that have the canonical feeder_load_survey subdirectories.
    nested = [(r,f) for r,f in found if all(p.parent.name=="feeder_load_survey"
                                                    for ps in f.values() for p in ps)]
    selected = nested if nested else found
    if len(selected)!=1:
        raise ValueError("Multiple possible processed datasets. Use --processed-root with the correct root: "
                         + "; ".join(str(r) for r,_ in selected))
    return selected[0]


def write_csv(path, rows, fields):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def schema(con,path):
    # Inspect each file separately; a union must not silently hide missing columns.
    return {r[0]: r[1].upper() for r in con.execute(f"DESCRIBE SELECT * FROM {relation([path])}").fetchall()}


def is_numeric(t):
    return t.startswith(("DOUBLE","FLOAT","REAL","DECIMAL","TINYINT","SMALLINT","INTEGER","BIGINT",
                         "HUGEINT","UTINYINT","USMALLINT","UINTEGER","UBIGINT","UHUGEINT"))


def valid_type(col,t):
    if col in (KEY,"circle","division","substation","feeder_mask_id"):
        return t=="VARCHAR"
    if col in (START,END):
        return t.startswith("TIMESTAMP") and "TIME ZONE" not in t and "TZ" not in t
    return is_numeric(t)


def self_test():
    assert len(TELEMETRY)==21 and len(HIST)==30 and len(TEST)==8
    assert sum(MONTH_COUNTS[m] for m in MONTH_COUNTS if m<"2026-08")==34992640
    assert sum(MONTH_COUNTS[m] for m in ("2026-08","2026-09"))==6256488
    assert valid_type(END,"TIMESTAMP_NS") and not valid_type(END,"TIMESTAMP WITH TIME ZONE")
    assert valid_type(TARGET,"DOUBLE") and not valid_type(TARGET,"VARCHAR")
    assert valid_type(KEY,"VARCHAR") and not valid_type(KEY,"BIGINT")
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for split in ("train","val","test"):
            p=root/"core"/split/"feeder_load_survey";p.mkdir(parents=True)
            (p/"synthetic.parquet").touch()
        r,f=discover(root)
        assert r==root/"core" and len(f)==3
        assert discover(root,root/"core")[0]==r
        for split in ("train","val","test"):
            p=root/"copy"/split/"feeder_load_survey";p.mkdir(parents=True)
            (p/"synthetic.parquet").touch()
        try: discover(root)
        except ValueError: pass
        else: raise AssertionError("Ambiguous roots should fail")
    print("Synthetic checks PASS: schema policy, count reconciliation, root discovery and ambiguity rejection.")


def main(args):
    import duckdb
    project=locate_project()
    out=project/"outputs"/"analysis_reports"/"statistics"
    config=project/"configs"
    config.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    checks=[]; schemas=[]; summaries=[]; monthly=[]
    contract={"target":TARGET,"target_scale":"original recorded scale; no multiplying-factor transformation",
              "key":[KEY,END],"interval_start":START,"interval_minutes":15,
              "timezone":"naive local IST","forecast_origin":"2026-10-01 00:00:00",
              "future_actual_telemetry": "forbidden",
              "allowed_test_columns":sorted(TEST),"required_history_columns":sorted(HIST),
              "boundary_policy":"Exclude pre-period boundary rows from modelling; allow 1,185 stored or zero if already removed",
              "expected_model_rows":{"train":34992640,"val":6256488,"all_history":41249128,"test":3771493},
              "expected_feeders":{"train":1392,"val":1375,"test":1387,"cold_start_test":7},
              "missing_intervals":"Do not equate to observed zero demand",
              "data_use":"Private challenge data. Do not publish datasets, identifiers or data-bearing artifacts."}
    def check(name,fn):
        try: detail=str(fn()); status="PASS"
        except Exception as e: detail=f"{type(e).__name__}: {e}"; status="FAIL"
        checks.append(dict(check=name,status=status,detail=detail))
        print(f"[{status}] {name}: {detail}",flush=True)
        return status=="PASS"

    def finish():
        status="PASS" if checks and all(c["status"]=="PASS" for c in checks) else "FAIL"
        contract["validation_status"]=status
        contract["generated_at_local"]=datetime.now().astimezone().isoformat(timespec="seconds")
        # JSON is valid YAML 1.2; use PyYAML if installed for a more readable mapping.
        try:
            import yaml
            content=yaml.safe_dump(contract,sort_keys=False,allow_unicode=True)
        except ImportError:
            content=json.dumps(contract,indent=2)
        (config/"data_contract.yaml").write_text(content,encoding="utf-8")
        write_csv(out/"data_contract_validation.csv",checks,["check","status","detail"])
        write_csv(out/"data_contract_schema.csv",schemas,["split","file","column","type"])
        write_csv(out/"data_contract_split_summary.csv",summaries,
                  ["split","stored_rows","model_rows","boundary_rows","feeders","first_start","last_start","duplicate_keys"])
        write_csv(out/"data_contract_monthly_coverage.csv",monthly,
                  ["split","month","observed_rows","feeders","calendar_expected_rows","coverage_pct"])
        lines=["# Task 1.A - Data contract validation",f"Final status: **{status}**",
               f"Passed: {sum(c['status']=='PASS' for c in checks)}/{len(checks)}",
               "", "Read-only validation. No datasets modified and no missing timestamps zero-filled.",
               "The schema contract is intended for base processed data, not feature-engineered model tables.",
               "Historical electrical values are not available as actual October features.",
               "", "## Checks"]
        lines.extend(f"- {c['status']} | {c['check']}: {c['detail']}" for c in checks)
        (out.parent/"data_contract_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        print(f"\nFINAL STATUS: {status}\nChecks: {sum(c['status']=='PASS' for c in checks)}/{len(checks)}")
        print(f"Contract: {config / 'data_contract.yaml'}")
        print(f"Statistics: {out}")
        print(f"Report: {out.parent / 'data_contract_report.md'}")
        return 0 if status=="PASS" else 1

    override=Path(args.processed_root).resolve() if args.processed_root else project/"data"/"processed"/"load_survey"
    try:
        root,files=discover(project/"data"/"processed",override)
        contract["processed_root"]=str(root.relative_to(project)) if root.is_relative_to(project) else str(root)
        contract["split_file_counts"]={k:len(v) for k,v in files.items()}
        checks.append(dict(check="Processed split discovery",status="PASS",
                           detail=f"{contract['processed_root']} | {contract['split_file_counts']}"))
        print("\n--- TASK 1.A DATA CONTRACT ---")
        print(f"Processed data root: {root}\nBatches: {args.batches}\nMemory limit: 2GB\nThreads: 1")
    except Exception as e:
        checks.append(dict(check="Processed split discovery",status="FAIL",detail=str(e)))
        return finish()

    with tempfile.TemporaryDirectory(prefix="contract_spill_",dir=out) as spill:
        con=duckdb.connect()
        try:
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=1")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory={lit(Path(spill).as_posix())}")
            common_types={}
            def schema_check():
                errors=[]
                for split,paths in files.items():
                    required=TEST if split=="test" else HIST
                    for path in paths:
                        s=schema(con,path)
                        for col,t in s.items():
                            schemas.append(dict(split=split,file=path.name,column=col,type=t))
                        missing=required-set(s)
                        extra=set(s)-required
                        if missing: errors.append(f"{split}/{path.name}: missing {sorted(missing)}")
                        if extra: errors.append(f"{split}/{path.name}: unexpected {sorted(extra)}")
                        for col,t in s.items():
                            if col in required and not valid_type(col,t):
                                errors.append(f"{split}/{path.name}: invalid {col} type {t}")
                            if col in required:
                                if col in common_types and common_types[col]!=t:
                                    errors.append(f"{split}/{path.name}: inconsistent {col} type {t} vs {common_types[col]}")
                                common_types.setdefault(col,t)
                require(not errors,"; ".join(errors))
                contract["column_types"]=common_types
                return f"{sum(map(len,files.values()))} Parquet files; historical/test schema and types consistent"
            if not check("Per-file schemas, types and withheld-column exclusion",schema_check):
                return finish()

            rel={s:relation(paths) for s,paths in files.items()}
            # Naive IST; original start/end must be exactly one quarter-hour apart.
            for split,(lo,hi,expected,feeder_count) in PERIODS.items():
                source=rel[split]
                in_period=f"{ident(START)} >= TIMESTAMP {lit(lo)} AND {ident(START)} < TIMESTAMP {lit(hi)}"
                boundary=(f"{ident(START)}=TIMESTAMP {lit(BOUNDARY_START)} AND {ident(END)}=TIMESTAMP {lit(BOUNDARY_END)}"
                          if split=="train" else "FALSE")
                invalid_meta=" OR ".join(
                    [f"{ident(c)} IS NULL OR trim({ident(c)})=''" for c in META[:-1]]
                    +[f"{ident(META[-1])} IS NULL OR NOT isfinite(CAST({ident(META[-1])} AS DOUBLE)) OR {ident(META[-1])}<=0"])
                target_bad=(f"{ident(TARGET)} IS NULL OR NOT isfinite(CAST({ident(TARGET)} AS DOUBLE)) OR {ident(TARGET)}<0"
                            if split!="test" else "FALSE")
                def split_check():
                    r=con.execute(f"""
                        SELECT count(*) AS stored,
                          count(*) FILTER (WHERE {in_period}) AS model_rows,
                          count(*) FILTER (WHERE {boundary}) AS boundary_rows,
                          count(*) FILTER (WHERE NOT (({in_period}) OR ({boundary})) OR {ident(START)} IS NULL) AS outside,
                          count(DISTINCT {ident(KEY)}) FILTER (WHERE {in_period}) AS feeders,
                          min({ident(START)}) FILTER (WHERE {in_period}) AS first_start,
                          max({ident(START)}) FILTER (WHERE {in_period}) AS last_start,
                          count(*) FILTER (WHERE {ident(KEY)} IS NULL OR trim({ident(KEY)})='' OR {ident(START)} IS NULL OR {ident(END)} IS NULL) AS invalid_keys,
                          count(*) FILTER (WHERE {ident(END)}-{ident(START)} != INTERVAL '15 minutes'
                            OR date_trunc('minute',{ident(START)}) != {ident(START)}
                            OR date_part('minute',{ident(START)}) % 15 != 0
                            OR date_trunc('minute',{ident(END)}) != {ident(END)}
                            OR date_part('minute',{ident(END)}) % 15 != 0) AS invalid_timestamps,
                          count(*) FILTER (WHERE {invalid_meta}) AS invalid_metadata,
                          count(*) FILTER (WHERE {target_bad}) AS invalid_target
                        FROM {source}
                    """).fetchone()
                    stored,n,b,outside,nfeed,tmin,tmax,invalid_keys,invalid_ts,invalid_m,invalid_y=r
                    summaries.append(dict(split=split,stored_rows=stored,model_rows=n,boundary_rows=b,
                                          feeders=nfeed,first_start=str(tmin),last_start=str(tmax),duplicate_keys="PENDING"))
                    require(n==expected and nfeed==feeder_count,f"Expected {expected:,}/{feeder_count} rows/feeders; got {n:,}/{nfeed}")
                    require(b in ([0,1185] if split=="train" else [0]) and stored==n+b,
                            f"Unexpected boundary count {b} or stored total {stored}")
                    require(outside==invalid_keys==invalid_ts==invalid_m==invalid_y==0,
                            f"outside={outside}, invalid_keys={invalid_keys}, invalid_timestamps={invalid_ts}, invalid_metadata={invalid_m}, invalid_target={invalid_y}")
                    return f"{stored:,} stored, {n:,} model rows, {b:,} boundary, {nfeed:,} feeders; all valid"
                check(f"{split}: counts, chronology, metadata and target validity",split_check)

                def duplicate_check():
                    total=0
                    for b in range(args.batches):
                        # All rows for one meter go to the same batch, so no duplicate can straddle batches.
                        n,u=con.execute(f"""
                            SELECT count(*), count(DISTINCT ({ident(KEY)}, {ident(END)}))
                            FROM {source}
                            WHERE hash({ident(KEY)}) % {args.batches} = {b}
                        """).fetchone()
                        total += n-u
                        if (b+1)%8==0 or b+1==args.batches:
                            print(f"    {split} duplicate audit: batch {b+1}/{args.batches}",flush=True)
                    for row in summaries:
                        if row["split"]==split: row["duplicate_keys"]=total
                    require(total==0,f"{total:,} duplicate keys")
                    return "0 duplicate meter/interval-end keys (all stored rows)"
                check(f"{split}: exact unique keys",duplicate_check)

                def monthly_check():
                    import calendar
                    data=con.execute(f"""
                        SELECT strftime({ident(START)},'%Y-%m') AS month,
                            count(*),count(DISTINCT {ident(KEY)})
                        FROM {source} WHERE {in_period} GROUP BY 1 ORDER BY 1
                    """).fetchall()
                    expected_months={m:v for m,v in MONTH_COUNTS.items()
                                     if lo[:7]<=m<hi[:7]}
                    require({m:n for m,n,_ in data}==expected_months,"Monthly row counts do not reconcile")
                    for month,n,feeders in data:
                        yy,mm=map(int,month.split("-"))
                        expected_rows=calendar.monthrange(yy,mm)[1]*96*feeders
                        require(n<=expected_rows and expected_rows>0,f"{month}: impossible calendar coverage")
                        monthly.append(dict(split=split,month=month,observed_rows=n,feeders=feeders,
                                            calendar_expected_rows=expected_rows,coverage_pct=100*n/expected_rows))
                    return f"{len(data)} months reconciled; coverage computed for reporting feeders"
                check(f"{split}: monthly coverage",monthly_check)

            def metadata_check():
                columns=", ".join(ident(c) for c in [KEY]+META)
                union=" UNION ALL ".join(f"SELECT DISTINCT {columns} FROM {rel[s]}" for s in PERIODS)
                rows,distinct_m,conflicts=con.execute(f"""
                    WITH profiles AS (SELECT DISTINCT {columns} FROM ({union})),
                         groups AS (SELECT {ident(KEY)},count(*) AS n FROM profiles GROUP BY 1)
                    SELECT coalesce(sum(n),0),count(*),count(*) FILTER (WHERE n>1) FROM groups
                """).fetchone()
                require(distinct_m==1435 and conflicts==0,
                        f"{distinct_m} unique meters, {conflicts} conflicting metadata mappings")
                return f"{distinct_m:,} observed meters; {conflicts} conflicting static mappings"
            check("Cross-split static metadata consistency",metadata_check)

            def cold_check():
                hist=" UNION ".join(
                    f"SELECT DISTINCT {ident(KEY)} FROM {rel[s]} WHERE {ident(START)}>=TIMESTAMP '2025-10-01' AND {ident(START)}<TIMESTAMP '2026-10-01'"
                    for s in ("train","val"))
                cold,rows=con.execute(f"""
                    WITH history AS ({hist})
                    SELECT count(DISTINCT t.{ident(KEY)}), count(*)
                    FROM {rel['test']} t
                    ANTI JOIN history h ON t.{ident(KEY)}=h.{ident(KEY)}
                """).fetchone()
                require((cold,rows)==(7,15358),f"Cold-start reconciliation mismatch: {cold} feeders, {rows} rows")
                return f"{cold} cold-start feeders; {rows:,} test rows"
            check("October cold-start reconciliation",cold_check)

            def total_check():
                by={r["split"]:r for r in summaries}
                require(set(by)==set(PERIODS),"Split summaries incomplete")
                require(by["train"]["model_rows"]+by["val"]["model_rows"]==41249128,
                        "Pre-October model row count differs")
                require(by["test"]["model_rows"]==3771493,"October row count differs")
                # The half-open interval-start periods are disjoint; together with
                # exact 15-minute start/end alignment and per-split key uniqueness,
                # this establishes no cross-split duplicate keys.
                require(all(c["status"]=="PASS" for c in checks if "counts, chronology" in c["check"] or "exact unique" in c["check"]),
                        "Cannot establish disjoint chronological key ranges")
                return "41,249,128 historical model rows; 3,771,493 hidden test keys; split windows disjoint"
            check("Global modelling totals and split disjointness",total_check)
        finally:
            con.close()
    return finish()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--processed-root",default=None,help="Override data/processed/load_survey")
    parser.add_argument("--batches",type=int,default=32)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.batches<1: parser.error("--batches must be positive")
    if args.self_test: self_test()
    else: sys.exit(main(args))
