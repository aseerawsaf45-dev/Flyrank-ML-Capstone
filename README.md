# FlyRank ML Internship Capstone: Refresh / Content Opportunity Scoring

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.5.5-yellow.svg)](https://duckdb.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-orange.svg)](https://scikit-learn.org/)
[![Research Paper](https://img.shields.io/badge/Research_Paper-Live_Deploy-brightgreen.svg)](https://aseerawsaf45-dev.github.io/Flyrank-ML-Capstone/)
[![FlyRank](https://img.shields.io/badge/Built_on-FlyRank_Dataset-blueviolet.svg)](https://flyrank.ai)

An end-to-end, reproducible machine learning research capstone evaluating whether historical search-performance telemetry can prioritize content pages for refresh, investigation, protection, or monitoring attention without causal algorithmic assumptions.

---

## 📄 Public Deployed Research Paper
**Live Paper URL**: [https://aseerawsaf45-dev.github.io/Flyrank-ML-Capstone/](https://aseerawsaf45-dev.github.io/Flyrank-ML-Capstone/)  
*(Documented in [`submission/paper_url.txt`](./submission/paper_url.txt))*

---

## 🎯 Research Overview

- **Lane**: Refresh / Content Opportunity Scoring
- **Primary Research Question**: *Can a leakage-safe scoring model identify content pages that deserve refresh or review attention using historical search-performance signals?*
- **Unit of Analysis**: `page_id × 28-day window`
- **Dataset**: Official FlyRank ML Internship Dataset (30,000 anonymized content items across 32 clients; warehouse release `hf://datasets/FlyRank/internship-warehouse`).

---

## 📊 Empirical Results (Unseen Test Clients)

Evaluated on held-out test clients (7,115 pages across 8 completely unseen organizations):

| Model Architecture | ROC-AUC | PR-AUC | Precision@50 | Lift@50 | Precision@100 | Lift@100 | NDCG@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based Heuristic Baseline** | 0.5344 | 0.5565 | 70.0% | 1.36× | 69.0% | 1.34× | 0.7290 |
| **Regularized Logistic Regression** | 0.6116 | 0.6052 | 70.0% | 1.36× | 72.0% | 1.39× | 0.7356 |
| **HistGradientBoosting (Final)** | **0.6203** | **0.6124** | **74.0%** | **1.43×** | **74.0%** | **1.43×** | **0.7799** |

- **Grouped 5-Fold Cross-Validation Stability**: Mean ROC-AUC of **0.7117 ± 0.0810** across client partitions.
- **Top Feature Contributors**: `log_impressions_90d` (24%), `days_since_last_update` (19%), `content_age_days` (14%), `avg_position` (11%), `ctr` (9%).

---

## 🛡️ Leakage Control & Data Contract

To guarantee zero future information enters the scoring pipeline:
1. **Strict Historical Window**: Features are computed exclusively from the trailing 90-day window ($T-90 \to T$).
2. **Exclusion of Outcome Window Metrics**: `impressions_last_30d`, `clicks_last_30d`, `sessions_last_30d`, `trend_pct`, and `trend_direction` are strictly blacklisted from model matrices.
3. **Client-Grouped Partitioning**: Train/test splitting groups pages by `client_id`, ensuring no client domain patterns bleed across splits.

---

## 🏷️ Business Action Layer & Reason Codes

Calibrated Opportunity Scores (0–100) are mapped into five operational states with deterministic reason codes:

- **`REFRESH`**: High search exposure with lagging CTR or large freshness deficit.
- **`INVESTIGATE`**: Severe telemetry volatility or abrupt engagement drops.
- **`PROTECT`**: High-volume top ranking pages (positions 1–3) with steady performance.
- **`IMPROVE`**: Striking-distance rank (positions 4–20) with keyword volume upside.
- **`MONITOR`**: Low historical traffic or stable baseline metrics.

**Example Prioritized Output**:
```text
Page ID: page_0001
Opportunity Score: 88.4
Action: REFRESH
Reason Codes: HIGH_VISIBILITY, CTR_DECLINE, FRESHNESS_DEFICIT
Evidence: Search exposure remains strong (14,290 impressions); click-through rate (0.42%) is lagging behind median (0.76%); content has not been updated in 240 days.
```

---

## 📁 Repository Structure

```text
├── README.md                           # Master project documentation
├── requirements.txt                    # Exact reproducible environment dependencies
├── .env.example                        # Dataset URI & credential configuration template
│
├── data/
│   ├── raw/                            # Raw dataset slice (content_refresh_anonymized.csv)
│   └── processed/                      # Preprocessed leakage-safe feature vectors
│
├── submission/
│   └── paper_url.txt                   # Exactly one line with the deployed research paper URL
│
├── src/
│   ├── pipeline/                       # End-to-end Python ML & analysis pipeline
│   │   ├── config.py                   # Paths, features, constants
│   │   ├── data_loader.py              # DuckDB loader & data dictionary generator
│   │   ├── feature_engineering.py      # Transformations & leakage auditing
│   │   ├── baseline.py                 # Domain heuristic rule baseline
│   │   ├── model.py                    # scikit-learn preprocessing & models
│   │   ├── evaluation.py               # Precision@K, Lift@K, NDCG, ROC-AUC
│   │   ├── reason_codes.py             # Deterministic action & reason code engine
│   │   ├── export_charts.py            # High-res publication figure generator
│   │   └── run_pipeline.py             # Master pipeline runner
│   │
│   └── research-paper/                 # Interactive web research paper
│       ├── index.html                  # Academic paper layout & 5-sentence abstract
│       ├── styles.css                  # Modern UI typography & responsive styles
│       ├── app.js                      # Table filter, search, & lightbox logic
│       └── data.js                     # Public-safe serialized experiment results
│
├── public/
│   └── charts/                         # 9 Publication research figures (300 DPI PNG)
│
├── docs/                               # GitHub Pages deployment build
│
└── work/
    ├── week-01/                        # Milestone ML-02: Research Question & Framing
    ├── week-02/                        # Milestone ML-03: Machine Learning Task Framing
    ├── week-03/                        # Milestone ML-04 & ML-05: Data Contract & Leakage Audit
    ├── week-04/                        # Milestone ML-06 & ML-07: Signal Audit & Baseline
    ├── week-05/                        # Milestone ML-08: Model Pipelines & Preprocessing
    ├── week-06/                        # Milestone ML-09: Validation Audit & Client Holdouts
    ├── week-07/                        # Milestone Flyrank-ML-Capstone0: Action Playbook & Reason Codes
    ├── week-08/                        # Milestone Flyrank-ML-Capstone1 & Flyrank-ML-Capstone2: Capstone Synthesis
    └── capstone/
        ├── capstone.ipynb              # Fully executable Capstone Jupyter Notebook
        ├── README.md                   # Capstone summary & key findings
        ├── data_dictionary.md          # 44-column complete data dictionary
        ├── leakage_audit.md            # Formal leakage audit table
        └── results/                    # Experiment logs, metrics JSON, rankings CSV
```

---

## ⚡ Reproducibility Quickstart

### 1. Setup Environment
```bash
git clone https://github.com/aseerawsaf45-dev/Flyrank-ML-Capstone.git
cd Flyrank-ML-Capstone
pip install -r requirements.txt
```

### 2. Execute Full ML Pipeline
```bash
python -m src.pipeline.run_pipeline
```

### 3. Launch Capstone Jupyter Notebook
```bash
jupyter notebook work/capstone/capstone.ipynb
```

---

## ⚠️ Honest Limitations & Non-Causal Framing

1. **Prioritization, Not Causal Inference**: The system identifies statistical associations between historical search metrics and performance degradation. It does not prove that an editorial rewrite caused ranking improvements.
2. **Absence of On-Page Semantic Data**: Features capture aggregate search and engagement telemetry without parsing raw HTML or semantic text depth.
3. **Observational Confounding**: Broad algorithmic updates or macro seasonal query fluctuations can produce temporary impression dips unrelated to content decay.

---

## 🤝 Acknowledgments & Data Credit

**Built on the FlyRank ML Internship dataset** — [https://flyrank.ai](https://flyrank.ai)
