# Week 06 — Validation Audit & Model Evaluation (ML-09)

## Objective
Execute client-grouped validation, cross-validation stability checks, and comparative evaluation.

## Notebook
- [`w06_validation_audit.ipynb`](./w06_validation_audit.ipynb)

## Key Deliverables
- Executed 5-Fold Grouped Cross-Validation (Mean ROC-AUC: 0.7117 ± 0.0810).
- Confirmed zero cross-client page leakage.
- Verified that HistGradientBoosting achieves higher Precision@50 (74.0% vs 70.0%) and higher NDCG@50 (0.7799 vs 0.7290) than the heuristic baseline.
