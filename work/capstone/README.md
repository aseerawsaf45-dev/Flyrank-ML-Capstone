# FlyRank Capstone: Refresh / Content Opportunity Scoring

This folder contains the complete capstone deliverables for the **Refresh / Content Opportunity Scoring** research project.

## Research Objective
> **Can historical search-performance signals be used to identify pages that deserve refresh, investigation, protection, or monitoring attention?**

## Files & Deliverables
- [`capstone.ipynb`](./capstone.ipynb): Complete end-to-end reproducible research notebook executing data loading, leakage audit, baseline modeling, gradient boosting, cross-validation, and prioritized recommendation generation.
- [`data_dictionary.md`](./data_dictionary.md): Comprehensive schema data dictionary documenting all 44 telemetry fields, types, meanings, and public safety flags.
- [`results/`](./results/): Verified experiment artifacts:
  - `model_comparison.csv`: Head-to-head metrics comparing Rule Baseline, Logistic Regression, and HistGradientBoosting on unseen client holdouts.
  - `metrics_summary.json`: Granular precision@K, recall@K, lift@K, and NDCG@K scores.
  - `experiment_log.csv`: Full experiment iteration log across model architectures.
  - `ranked_recommendations.csv`: Top public-safe prioritized content recommendations with deterministic reason codes.

## Key Empirical Findings (Unseen Test Clients)
| Metric | Rule Baseline | Logistic Regression | HistGradientBoosting (Final) |
| :--- | :--- | :--- | :--- |
| **ROC-AUC** | 0.5344 | 0.6116 | **0.6203** |
| **PR-AUC** | 0.5565 | 0.6052 | **0.6124** |
| **Precision@50** | 0.7000 | 0.7000 | **0.7400** |
| **Lift@50** | 1.36x | 1.36x | **1.43x** |
| **Precision@100** | 0.6900 | 0.7200 | **0.7400** |
| **Lift@100** | 1.34x | 1.39x | **1.43x** |
| **NDCG@50** | 0.7290 | 0.7356 | **0.7799** |

## Attribution
*Built on the FlyRank ML Internship dataset* — [https://flyrank.ai](https://flyrank.ai)
