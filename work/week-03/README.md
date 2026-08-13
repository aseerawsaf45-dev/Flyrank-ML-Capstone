# Week 03 — Data Contract & Feature Leakage Audit (ML-04 & ML-05)

## Objective
Establish the formal data contract, inspect telemetry missingness, and perform strict feature leakage auditing.

## Notebooks
- [`w03_data_contract.ipynb`](./w03_data_contract.ipynb)
- [`w03_feature_leakage_check.ipynb`](./w03_feature_leakage_check.ipynb)

## Key Deliverables
- Validated all 44 telemetry fields from the FlyRank dataset.
- Formalized the temporal boundary: strictly historical feature calculation ($T-90 \to T$) with zero access to future window ($T \to T+30$).
- Blacklisted target-derived features (`trend_direction`, `trend_pct`, `*_last_30d`, `*_prev_30d`).
