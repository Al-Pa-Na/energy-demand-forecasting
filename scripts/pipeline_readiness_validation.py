"""Task 1.B: audit the refactored Stage 1 handoff without rerunning models."""
from pathlib import Path
import csv
import json
import re
import subprocess
import sys
import importlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis_reports" / "statistics"
DATA = ROOT / "data" / "processed" / "load_survey"
BASE = ROOT / "outputs" / "forecasting" / "baselines"
BACK = ROOT / "outputs" / "forecasting" / "backtests"
CANDIDATE = BASE / "october_baseline_candidate.parquet"
MODULES = ("data_processing", "statistical_analysis", "electrical_analysis",
           "evaluation", "feature_engineering", "forecasting", "external_data",
           "grid_operations", "business", "utils")
CHECKS = []

def require(condition, message):
    if not condition:
        raise ValueError(message)

def run(*args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")

def check(name, fn):
    try:
        detail = str(fn())
        status = "PASS"
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        status = "FAIL"
    CHECKS.append({"check": name, "status": status, "detail": detail})
    print(f"[{status}] {name}: {detail}", flush=True)

def layout():
    paths = [ROOT/"src"/m for m in MODULES]
    paths += [ROOT/"scripts"/"validate_stage1.py", ROOT/"tests"/"test_metrics.py",
              ROOT/"tests"/"test_preprocessing.py", ROOT/"requirements.txt",
              ROOT/"docs"/"data_handling_policy.md"]
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    require(not missing, "Missing: " + ", ".join(missing))
    return "10 functional modules; validator, tests and policy present"

def dependencies():
    for name in ("duckdb", "pandas", "numpy", "pyarrow", "yaml"):
        importlib.import_module(name)
    result = run(sys.executable, "-m", "pip", "check")
    require(result.returncode == 0, (result.stdout + result.stderr).strip())
    return "Core data libraries import; pip check clean"

def contract():
    path = ROOT/"configs"/"data_contract.yaml"
    require(path.is_file(), "Run Task 1.A first")
    try:
        import yaml
        c = yaml.safe_load(path.read_text(encoding="utf-8"))
    except ImportError:
        c = json.loads(path.read_text(encoding="utf-8"))
    require(c.get("validation_status") == "PASS", "Data contract not PASS")
    require(c.get("processed_root", "").replace("\\","/") == "data/processed/load_survey",
            "Contract path mismatch")
    require(c["key"] == ["METER_CODE","INTERVAL_END_TIME"] and
            c["target"] == "Int-kWh-I" and c["interval_minutes"] == 15,
            "Contract key, target or interval mismatch")
    require(c["expected_model_rows"] == {"train":34992640,"val":6256488,
            "all_history":41249128,"test":3771493}, "Contract counts mismatch")
    audit = OUT/"data_contract_validation.csv"
    with audit.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==14 and all(r["status"]=="PASS" for r in rows),
            "Task 1.A report does not contain 14 passes")
    return "Task 1.A contract and 14/14 checks reconciled"

def splits():
    counts = {}
    for split in ("train","val","test"):
        paths = list((DATA/split/"feeder_load_survey").glob("*.parquet"))
        require(paths and all(p.stat().st_size>0 for p in paths), f"{split} missing/empty")
        counts[split] = len(paths)
    require(sum(counts.values())==14, f"Expected 14 Parquet files; found {counts}")
    return str(counts)

def legacy_paths():
    pattern = re.compile(r"outputs[/\\\\]member[234]|data[/\\\\]processed[/\\\\]member[14]|PROCESSED_ROOT\s*/\s*[\"']member1", re.I)
    hits = []
    for folder in ("src","tests","configs","scripts"):
        for p in (ROOT/folder).rglob("*"):
            if not p.is_file() or p.suffix.lower() not in {".py",".yaml",".yml",".json",".toml"} or p.resolve()==Path(__file__).resolve():
                continue
            for n,line in enumerate(p.read_text(encoding="utf-8-sig",errors="replace").splitlines(),1):
                if not line.lstrip().startswith("#") and pattern.search(line):
                    hits.append(f"{p.relative_to(ROOT)}:{n}")
    require(not hits, "Legacy references: "+", ".join(hits))
    return "No legacy member-based path references in code/configs"

def artifacts():
    expected = [BACK/f"2026-{m:02d}_all_baselines.parquet" for m in (5,6,7)]
    expected += [BASE/f"2026-{m:02d}_all_baselines.parquet" for m in (8,9,10)]
    expected += [CANDIDATE]
    reports = [
        OUT/"baseline_monthly_metrics.csv", OUT/"backtest_monthly_metrics.csv",
        OUT/"backtest_pooled_metrics.csv",
        ROOT/"outputs"/"electrical_analysis"/"reports"/"electrical_validation_report.md",
        ROOT/"outputs"/"forecasting"/"final"/"member2_final_validation.csv",
        ROOT/"outputs"/"operational_analysis"/"final"/"member4_final_validation.csv"]
    missing = [str(p.relative_to(ROOT)) for p in expected+reports if not p.is_file() or not p.stat().st_size]
    require(not missing, "Missing/empty: "+", ".join(missing))
    return f"{len(expected)} forecast files and {len(reports)} reports accessible"

def submission():
    import duckdb
    with duckdb.connect() as con:
        con.execute("SET memory_limit='2GB'")
        con.execute("SET threads=1")
        cols = {r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)",[str(CANDIDATE)]).fetchall()}
        require(cols=={"METER_CODE","INTERVAL_END_TIME","pred_kwh_import"}, "Wrong candidate schema")
        n,bad = con.execute("""SELECT count(*),count(*) FILTER (WHERE pred_kwh_import IS NULL
            OR NOT isfinite(pred_kwh_import) OR pred_kwh_import<0)
            FROM read_parquet(?)""",[str(CANDIDATE)]).fetchone()
        require((n,bad)==(3771493,0), f"Candidate rows/invalid: {n}/{bad}")
    return "October candidate readable; 3,771,493 finite nonnegative predictions"

def privacy():
    result=run("git","ls-files","-z")
    require(result.returncode==0, "Git index could not be inspected")
    tracked=result.stdout.split("\0")
    unsafe=[p for p in tracked if p and (
        p.lower().endswith((".parquet",".zip",".duckdb",".xlsx",".pkl",".joblib"))
        or (p.startswith(("data/","outputs/","reports/")) and
            Path(p).name.lower() not in {"readme.md",".gitkeep",".gitignore"}))]
    require(not unsafe, "Potentially private tracked files: "+", ".join(unsafe[:20]))
    examples=list(DATA.rglob("*.parquet"))+[CANDIDATE]
    for p in examples:
        rel=p.relative_to(ROOT).as_posix()
        r=run("git","check-ignore","--no-index","-q","--",rel)
        require(r.returncode==0, f"Not ignored: {rel}")
    return "No disallowed tracked data/output files; dataset and candidate ignored"

def main():
    print("--- TASK 1.B PIPELINE READINESS ---")
    for title, fn in [
        ("Functional repository layout",layout), ("Dependencies",dependencies),
        ("Data contract reconciliation",contract), ("Processed split access",splits),
        ("Retired paths",legacy_paths), ("Forecast and report access",artifacts),
        ("October candidate interface",submission), ("Git confidentiality guard",privacy)]:
        check(title,fn)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"pipeline_readiness_validation.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["check","status","detail"])
        writer.writeheader()
        writer.writerows(CHECKS)
    passed=sum(r["status"]=="PASS" for r in CHECKS)
    status="PASS" if passed==len(CHECKS) else "FAIL"
    report=ROOT/"docs"/"stage2_data_interface.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(f"""# Stage 2 data interface

Readiness audit: **{status}** ({passed}/{len(CHECKS)}).

- Authoritative contract: `configs/data_contract.yaml`
- Base data: `data/processed/load_survey/{{train,val,test}}/feeder_load_survey/`
- Key: `METER_CODE`, `INTERVAL_END_TIME`; interval-start chronology (15 minutes, naive IST)
- Target: `Int-kWh-I`, original recorded scale; exclude pre-October 2025 boundary rows.
- Training: Oct 2025–Jul 2026; validation: Aug–Sep 2026; hidden test: Oct 2026.
- Use only information available at each forecast origin; do not use actual October telemetry.
- Missing intervals are not zero consumption. Seven October cold-start feeders need a fallback.
- Baseline: `outputs/forecasting/baselines/october_baseline_candidate.parquet`
- Candidate interface: `METER_CODE`, `INTERVAL_END_TIME`, `pred_kwh_import`.
- Keep challenge data, forecasts and data-bearing outputs private.
- This audit checks the current Git index/ignore rules, not remote history or all possible disclosures.
- Existing Stage 1 full validator: `python scripts/validate_stage1.py`; not rerun here.

## Readiness checks

"""+"\n".join(f"- {r['status']} | {r['check']}: {r['detail']}" for r in CHECKS)+"\n",encoding="utf-8")
    print(f"\nFINAL STATUS: {status}\nChecks: {passed}/{len(CHECKS)}")
    return 0 if status=="PASS" else 1

if __name__=="__main__":
    sys.exit(main())
