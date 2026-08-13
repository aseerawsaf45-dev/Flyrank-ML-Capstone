# Week 07 — Action Playbook & Reason Code System (ML-10)

## Objective
Convert raw model predictions into a business action layer with deterministic, human-readable reason codes.

## Notebook
- [`w07_action_playbook.ipynb`](./w07_action_playbook.ipynb)

## Key Deliverables
- Designed 5 distinct action states: `REFRESH`, `INVESTIGATE`, `PROTECT`, `IMPROVE`, `MONITOR`.
- Implemented deterministic reason codes (`HIGH_VISIBILITY`, `CTR_DECLINE`, `FRESHNESS_DEFICIT`, `STRIKING_DISTANCE`, `HIGH_VOLATILITY`, `SUFFICIENT_VOLUME`).
- Formulated natural language evidence strings for editorial explainability.
