# Week 04 — Signal Audit & Rule-Based Baseline (ML-06 & ML-07)

## Objective
Audit marginal signal distributions and establish a transparent, domain-rule heuristic baseline.

## Notebooks
- [`w04_signal_audit.ipynb`](./w04_signal_audit.ipynb)
- [`w04_baseline_score.ipynb`](./w04_baseline_score.ipynb)

## Key Deliverables
- Evaluated signal correlation across impressions, CTR, position, and freshness deficit.
- Built a multi-component heuristic baseline combining log impressions, age, CTR gap, and position tier.
- Evaluated baseline on holdout split: ROC-AUC = 0.5344, Precision@50 = 0.7000 (1.36x lift).
