# Stage 2 data interface

Readiness audit: **PASS** (8/8).

- Authoritative contract: `configs/data_contract.yaml`
- Base data: `data/processed/load_survey/{train,val,test}/feeder_load_survey/`
- Key: `METER_CODE`, `INTERVAL_END_TIME`; interval-start chronology (15 minutes, naive IST)
- Target: `Int-kWh-I`, original recorded scale; exclude pre-October 2025 boundary rows.
- Training: Oct 2025–Jul 2026; validation: Aug–Sep 2026; hidden test: Oct 2026.
- Use only information available at each forecast origin; do not use actual October telemetry.
- Missing intervals are not zero consumption. Seven October cold-start feeders need a fallback.
- Baseline: `outputs/forecasting/baselines/october_baseline_candidate_corrected.parquet`
- Candidate interface: `METER_CODE`, `INTERVAL_END_TIME`, `pred_kwh_import`.
- Keep challenge data, forecasts and data-bearing outputs private.
- This audit checks the current Git index/ignore rules, not remote history or all possible disclosures.
- Existing Stage 1 full validator: `python scripts/validate_stage1.py`; not rerun here.

## Readiness checks

- PASS | Functional repository layout: 10 functional modules; validator, tests and policy present
- PASS | Dependencies: Core data libraries import; pip check clean
- PASS | Data contract reconciliation: Task 1.A contract and 14/14 checks reconciled
- PASS | Processed split access: {'train': 11, 'val': 2, 'test': 1}
- PASS | Retired paths: No legacy member-based path references in code/configs
- PASS | Forecast and report access: 7 forecast files and 6 reports accessible
- PASS | October candidate interface: October candidate readable; 3,771,493 finite nonnegative predictions
- PASS | Git confidentiality guard: No disallowed tracked data/output files; dataset and candidate ignored

<!-- supplementary-stage1-start -->
## Supplementary Stage 1 update

Use the corrected October B8 candidate and corrected pooled WAPE of 24.8848%. Legacy benchmark artifacts are not authoritative.
<!-- supplementary-stage1-end -->
