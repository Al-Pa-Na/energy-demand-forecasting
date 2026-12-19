# Stage 2 Reproducibility

## Environment

Install requirements-stage2.txt in a Python virtual environment.
Fresh-environment compatibility requires verification.

## Prerequisites

Authorized datasets and completed independent member
artifacts must be available locally.

## Joint execution

    python src/evaluation/stage2_joint_integration.py
    python src/evaluation/stage2_joint_final_model.py
    python src/deployment/stage2_release.py

## Dashboard

    python -m streamlit run src/dashboard/stage2_dashboard.py --server.address localhost

## Final validation

    python src/evaluation/stage2_final_submission.py

## Methodological restrictions

- No future actual telemetry.
- Preserve original forecasting keys.
- No automatic multiplying-factor application.
- No zero-filling of missing observations.
- Use additive-error pooling for WAPE.
- October accuracy remains unknown.
- Economic projections remain illustrative.
- Confidential data and model artifacts remain private.
