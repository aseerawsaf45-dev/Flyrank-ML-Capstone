# Week 02 — Machine Learning Task Framing (ML-03)

## Objective
Formalize the ML formulation, unit of analysis, label construction, and candidate evaluation metrics.

## Notebook
- [`w02_ml_task_framing.ipynb`](./w02_ml_task_framing.ipynb)

## Key Deliverables
- **Unit of Analysis**: `page_id × 28-day window`.
- **Target Formulation**: Binary decline indicator ($Y = 1$ when traffic experiences sustained negative trend, $0$ otherwise).
- **Ranking Focus**: Primary focus on Precision@K, Lift@K, and NDCG@K to evaluate prioritization quality at top editorial queue depths.
