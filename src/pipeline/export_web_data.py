"""
Export JSON data for the interactive web research paper.
"""

import json
from pathlib import Path
import pandas as pd

def export_paper_data():
    results_dir = Path("work/capstone/results")
    rankings_csv = results_dir / "ranked_recommendations.csv"
    metrics_json = results_dir / "metrics_summary.json"
    comparison_csv = results_dir / "model_comparison.csv"
    exp_log_csv = results_dir / "experiment_log.csv"

    rankings_df = pd.read_csv(rankings_csv)
    comparison_df = pd.read_csv(comparison_csv)
    exp_log_df = pd.read_csv(exp_log_csv)
    with open(metrics_json, "r") as f:
        metrics = json.load(f)

    web_data = {
        "rankings": rankings_df.to_dict(orient="records"),
        "model_comparison": comparison_df.to_dict(orient="records"),
        "experiment_log": exp_log_df.to_dict(orient="records"),
        "metrics": metrics
    }

    out_file = Path("src/research-paper/data.js")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(f"window.RESEARCH_DATA = {json.dumps(web_data, indent=2)};", encoding="utf-8")
    print(f"Exported research data to {out_file}")

if __name__ == "__main__":
    export_paper_data()
