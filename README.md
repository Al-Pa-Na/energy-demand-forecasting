# Energy Demand Forecasting for Grid Balancing

A modular feeder-level electricity demand forecasting project
developed for the Odisha Energy Innovation Hackathon.

## Project Structure

| Directory | Responsibility |
|---|---|
| src/data_processing | Data ingestion and preprocessing |
| src/statistical_analysis | Statistical and temporal analysis |
| src/electrical_analysis | Electrical consistency and power quality |
| src/feature_engineering | Feature availability and leakage prevention |
| src/external_data | Weather, festivals and calendar analysis |
| src/forecasting | Forecasting models |
| src/evaluation | Metrics and chronological validation |
| src/grid_operations | Operational demand analysis |
| src/business | Economic impact and business feasibility |
| src/utils | Benchmarking and utilities |
| configs | Configuration |
| docs | Technical documentation |
| tests | Automated tests |
| scripts | Execution and validation utilities |

## Installation

    python -m venv .venv
    .venv/Scripts/Activate.ps1
    python -m pip install -r requirements.txt

## Validation

Run unit tests:

    python scripts/validate_stage1.py --unit-only

Run consolidated Stage 1 validation:

    python scripts/validate_stage1.py

Full validation requires locally generated deliverables.

## Project Status

Stage 1 research, data preprocessing, electrical analysis,
statistical analysis, baseline forecasting and chronological
validation are completed.

Advanced forecasting and operational model development
remain subsequent work.

## Documentation

- [Architecture](docs/architecture.md)
- [Methodology](docs/methodology.md)
- [Stage 1 Summary](docs/stage1_summary.md)
- [Artifact Inventory](docs/artifacts.md)
- [Data Handling Policy](docs/data_handling_policy.md)

## Data Confidentiality

Restricted challenge datasets and derived outputs are not
intended for public distribution.

<!-- supplementary-stage1-start -->
## Supplementary Stage 1 update

All eight supplementary tasks passed. Corrected B8 pooled WAPE: 24.8848%. See docs/stage1_supplementary_summary.md.
<!-- supplementary-stage1-end -->
