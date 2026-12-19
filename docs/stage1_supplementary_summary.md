# Stage 1 Supplementary Research Summary

## Completion status

All eight supplementary Stage 1 research tasks passed.

| Task | Findings |
|---|---|
| 1.A Data contract | 14/14 checks passed; 41,249,128 usable historical records and 3,771,493 October keys. |
| 1.B Pipeline readiness | 8/8 checks passed. |
| 2.9 July error analysis | July B8 WAPE 33.7267%; matched demand fell 20.6264%; overprediction accounted for 86.15% of absolute error. |
| 2.10 Profile reliability | Recent14 exploratory pooled WAPE 24.3977%; B8 better on Aug-Sep. October recent profile coverage 73.6539%. |
| 3.9 Clustering | Singleton-dominated clustering; no reliable cluster-based forecasting strategy established. |
| 3.10 Cold start | HierarchyMedian best on simulated feeders; GlobalSlot best on genuine cold starts. Legacy pooled slot bug reproduced. |
| 4.9 October events | Seven forecast-known event days; 130 matched historical system comparisons; no fixed festival uplift justified. |
| 4.10 Operational assessment | Corrected all six forecast folds; B8 remains best corrected pooled benchmark. |

## Corrected baseline benchmark

| Model | Corrected pooled WAPE |
|---|---:|
| B8 | 24.8848% |
| B3 | 30.5796% |
| B4 | 30.6316% |
| B5 | 32.0044% |
| B6 | 35.4288% |
| B7 | 35.4423% |
| B9 | 36.8561% |
| B2 | 37.0689% |
| B1 | 79.5496% |
| B0 | 100.0000% |

The pooled fallback slot calculation was corrected from minute/4
to minute/15. The original predictions and reports are retained
as legacy research artifacts.

The corrected benchmark supersedes previous uncorrected scores.
Earlier diagnostics remain useful but must not be treated as
corrected benchmark evaluations.

## Stage 2 recommendations

- Retain B8 as the main benchmark and B4 as the weekly reference.
- Investigate Recent14, adaptive demand weighting and regime changes.
- Evaluate metadata-based fallback methods independently.
- Do not rely on the weak feeder clusters.
- Include calendar and festival indicators without fixed uplifts.
- Improve daily peak timing and ramp prediction.
- Preserve chronological cutoffs and the original recorded target scale.
- Do not treat missing observations as zero consumption.

## Corrected October candidate

Local artifact:

outputs/forecasting/baselines/october_baseline_candidate_corrected.parquet

All 3,771,493 prediction keys validated. October actuals remain
unavailable and unscored.

## Confidentiality

Commit source code, configuration and suitable documentation only.
Keep private datasets, feeder-level reports, predictions and
data-bearing figures outside Git.
