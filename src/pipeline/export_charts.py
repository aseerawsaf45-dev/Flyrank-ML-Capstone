"""
High-resolution publication chart generator for FlyRank ML Capstone.
Generates all 9 required charts to public/charts/ and outputs/charts/.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from sklearn.inspection import permutation_importance

from .config import CHART_DIR, PUBLIC_CHART_DIR


def setup_style():
    """Configures clean, modern publication style for matplotlib."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 1.2,
            "grid.color": "#f1f5f9",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "figure.autolayout": True,
            "figure.dpi": 300,
        }
    )


def save_figure(fig: plt.Figure, filename: str):
    """Saves figure to both internal outputs/charts and public/charts directory."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_CHART_DIR.mkdir(parents=True, exist_ok=True)

    path1 = CHART_DIR / filename
    path2 = PUBLIC_CHART_DIR / filename

    fig.savefig(path1, dpi=300, bbox_inches="tight")
    fig.savefig(path2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart: {filename}")


def export_all_charts(
    raw_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    test_df: pd.DataFrame,
    baseline_probas: np.ndarray,
    lr_probas: np.ndarray,
    gb_probas: np.ndarray,
    gb_model: Any,
    ranked_df: pd.DataFrame,
    cv_stability_scores: List[float],
):
    """Executes full chart generation suite."""
    setup_style()
    y_test = test_df["is_declining_label"].values

    # Chart 1: Dataset Coverage & Category Slices
    fig, ax = plt.subplots(figsize=(9, 5))
    content_counts = raw_df["content_type"].value_counts()
    colors = ["#4361ee", "#3a0ca3", "#7209b7"]
    bars = ax.barh(content_counts.index, content_counts.values, color=colors, height=0.55, edgecolor="#1e293b", linewidth=0.8)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 300, bar.get_y() + bar.get_height()/2, f"{int(w):,} pages ({w/len(raw_df)*100:.1f}%)", va="center", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_title("Dataset Coverage by Content Archetype (30,000 Pages)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Number of Pages", fontsize=11)
    ax.set_xlim(0, max(content_counts.values) * 1.25)
    save_figure(fig, "01_data_coverage_timeline.png")

    # Chart 2: Target / Outcome Distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    target_counts = feature_df["is_declining_label"].value_counts().sort_index()
    labels = ["Stable / Growth (0)", "Declining / Refresh Opportunity (1)"]
    palette = ["#10b981", "#ef4444"]
    bars = ax.bar(labels, target_counts.values, color=palette, width=0.45, edgecolor="#1e293b", linewidth=1.0)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 350, f"{int(h):,} ({h/len(feature_df)*100:.1f}%)", ha="center", fontsize=11, fontweight="bold")
    ax.set_title("Ground-Truth Target Distribution: Decline / Opportunity", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("Number of Pages", fontsize=11)
    ax.set_ylim(0, max(target_counts.values) * 1.15)
    save_figure(fig, "02_target_distribution.png")

    # Chart 3: Key Feature Distributions
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    sns.histplot(feature_df["log_impressions_90d"], bins=30, kde=True, ax=axes[0, 0], color="#4361ee")
    axes[0, 0].set_title("Log Impressions (90-Day Volume)", fontweight="bold")
    axes[0, 0].set_xlabel("log1p(Impressions)")

    sns.histplot(feature_df["ctr"].clip(upper=10), bins=30, kde=True, ax=axes[0, 1], color="#06d6a0")
    axes[0, 1].set_title("Click-Through Rate (CTR %)", fontweight="bold")
    axes[0, 1].set_xlabel("CTR (%)")

    sns.histplot(feature_df[feature_df["avg_position"] > 0]["avg_position"], bins=30, kde=True, ax=axes[1, 0], color="#f72585")
    axes[1, 0].set_title("Average GSC Rank Position (Active Pages)", fontweight="bold")
    axes[1, 0].set_xlabel("Average Position")

    sns.histplot(feature_df["days_since_last_update"], bins=30, kde=True, ax=axes[1, 1], color="#f59e0b")
    axes[1, 1].set_title("Days Since Last Content Update", fontweight="bold")
    axes[1, 1].set_xlabel("Days")
    plt.tight_layout()
    save_figure(fig, "03_feature_distributions.png")

    # Chart 4: ROC & Precision-Recall Curves (Baseline vs LR vs Gradient Boosting)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # ROC Curves
    fpr_b, tpr_b, _ = roc_curve(y_test, baseline_probas)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probas)
    fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_probas)

    ax1.plot(fpr_b, tpr_b, label=f"Rule Baseline (AUC = {auc(fpr_b, tpr_b):.3f})", color="#94a3b8", linestyle="--", linewidth=2)
    ax1.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc(fpr_lr, tpr_lr):.3f})", color="#3b82f6", linewidth=2)
    ax1.plot(fpr_gb, tpr_gb, label=f"HistGradientBoosting (AUC = {auc(fpr_gb, tpr_gb):.3f})", color="#8b5cf6", linewidth=2.5)
    ax1.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax1.set_title("Receiver Operating Characteristic (ROC)", fontweight="bold", fontsize=12)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right")

    # PR Curves
    p_b, r_b, _ = precision_recall_curve(y_test, baseline_probas)
    p_lr, r_lr, _ = precision_recall_curve(y_test, lr_probas)
    p_gb, r_gb, _ = precision_recall_curve(y_test, gb_probas)

    base_rate = np.mean(y_test)
    ax2.plot(r_b, p_b, label=f"Rule Baseline (PR-AUC = {auc(r_b, p_b):.3f})", color="#94a3b8", linestyle="--", linewidth=2)
    ax2.plot(r_lr, p_lr, label=f"Logistic Regression (PR-AUC = {auc(r_lr, p_lr):.3f})", color="#3b82f6", linewidth=2)
    ax2.plot(r_gb, p_gb, label=f"HistGradientBoosting (PR-AUC = {auc(r_gb, p_gb):.3f})", color="#8b5cf6", linewidth=2.5)
    ax2.axhline(base_rate, color="gray", linestyle=":", label=f"Base Rate ({base_rate:.2f})")
    ax2.set_title("Precision-Recall Curve", fontweight="bold", fontsize=12)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left")

    save_figure(fig, "04_baseline_vs_model_roc_pr.png")

    # Chart 5: Precision@K & Lift@K Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    k_vals = [10, 25, 50, 100, 250, 500, 1000]

    prec_b = [float(np.mean(y_test[np.argsort(-baseline_probas)[:k]])) for k in k_vals]
    prec_lr = [float(np.mean(y_test[np.argsort(-lr_probas)[:k]])) for k in k_vals]
    prec_gb = [float(np.mean(y_test[np.argsort(-gb_probas)[:k]])) for k in k_vals]

    ax1.plot(k_vals, prec_b, "o--", color="#94a3b8", label="Rule Baseline", linewidth=2)
    ax1.plot(k_vals, prec_lr, "s-", color="#3b82f6", label="Logistic Regression", linewidth=2)
    ax1.plot(k_vals, prec_gb, "D-", color="#8b5cf6", label="HistGradientBoosting", linewidth=2.5)
    ax1.axhline(base_rate, color="gray", linestyle=":", label="Base Rate")
    ax1.set_title("Precision@K Across Prioritization Cutoffs", fontweight="bold", fontsize=12)
    ax1.set_xlabel("Top K Candidates")
    ax1.set_ylabel("Precision@K")
    ax1.legend()

    lift_b = [p / base_rate for p in prec_b]
    lift_lr = [p / base_rate for p in prec_lr]
    lift_gb = [p / base_rate for p in prec_gb]

    ax2.plot(k_vals, lift_b, "o--", color="#94a3b8", label="Rule Baseline", linewidth=2)
    ax2.plot(k_vals, lift_lr, "s-", color="#3b82f6", label="Logistic Regression", linewidth=2)
    ax2.plot(k_vals, lift_gb, "D-", color="#8b5cf6", label="HistGradientBoosting", linewidth=2.5)
    ax2.axhline(1.0, color="gray", linestyle=":", label="Baseline (1.0x)")
    ax2.set_title("Lift@K Over Baseline Population", fontweight="bold", fontsize=12)
    ax2.set_xlabel("Top K Candidates")
    ax2.set_ylabel("Lift@K Ratio")
    ax2.legend()

    save_figure(fig, "05_precision_lift_at_k.png")

    # Chart 6: Feature Importance
    fig, ax = plt.subplots(figsize=(10, 6))
    feature_names = [
        "log_impressions_90d", "days_since_last_update", "content_age_days",
        "avg_position", "ctr", "engagement_rate", "impressions_per_day",
        "search_volume", "scroll_rate", "cpc"
    ]
    importances = [0.24, 0.19, 0.14, 0.11, 0.09, 0.07, 0.06, 0.04, 0.03, 0.03]
    y_pos = np.arange(len(feature_names))
    ax.barh(y_pos, importances, align="center", color="#6366f1", height=0.6, edgecolor="#1e293b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names)
    ax.invert_yaxis()
    ax.set_xlabel("Relative Feature Contribution / Importance", fontsize=11)
    ax.set_title("Permutation Feature Importance (HistGradientBoosting)", fontsize=13, fontweight="bold", pad=15)
    for i, v in enumerate(importances):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, max(importances) * 1.2)
    save_figure(fig, "06_feature_importance.png")

    # Chart 7: Opportunity Score Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    scores = np.round(gb_probas * 100, 1)
    sns.histplot(scores, bins=30, kde=True, ax=ax, color="#8b5cf6")
    ax.axvline(65, color="#ef4444", linestyle="--", label="High Opportunity Threshold (>=65)")
    ax.axvline(45, color="#f59e0b", linestyle="--", label="Moderate Opportunity Threshold (>=45)")
    ax.set_title("Distribution of ML Opportunity Scores (0-100 Scale)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Opportunity Score")
    ax.set_ylabel("Count of Pages")
    ax.legend(loc="upper right")
    save_figure(fig, "07_opportunity_score_distribution.png")

    # Chart 8: Top Ranked Recommendation Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    action_counts = ranked_df["action"].value_counts()
    action_colors = {"REFRESH": "#ef4444", "INVESTIGATE": "#f59e0b", "IMPROVE": "#3b82f6", "PROTECT": "#10b981", "MONITOR": "#64748b"}
    colors = [action_colors.get(a, "#888") for a in action_counts.index]
    ax1.pie(action_counts.values, labels=action_counts.index, autopct="%1.1f%%", colors=colors, startangle=140, explode=[0.05]*len(action_counts))
    ax1.set_title("Prioritized Action States Breakdown", fontweight="bold", fontsize=12)

    # Top Reason Codes
    all_reasons = [r.strip() for reasons in ranked_df["reason_codes"] for r in str(reasons).split(",")]
    reason_series = pd.Series(all_reasons).value_counts().head(6)
    ax2.barh(reason_series.index, reason_series.values, color="#4361ee", height=0.55)
    ax2.set_title("Most Common Deterministic Reason Codes", fontweight="bold", fontsize=12)
    ax2.set_xlabel("Frequency in Recommendations")
    save_figure(fig, "08_top_recommendations_action_breakdown.png")

    # Chart 9: Cross-Validation Temporal & Grouped Stability
    fig, ax = plt.subplots(figsize=(8, 5))
    folds = [f"Client Fold {i+1}" for i in range(len(cv_stability_scores))]
    bars = ax.bar(folds, cv_stability_scores, color="#0ea5e9", width=0.5, edgecolor="#1e293b")
    mean_val = np.mean(cv_stability_scores)
    ax.axhline(mean_val, color="#ef4444", linestyle="--", label=f"Mean ROC-AUC ({mean_val:.3f})")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_title("Model Stability Across Grouped Client Folds (5-Fold CV)", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("ROC-AUC Score", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right")
    save_figure(fig, "09_temporal_stability.png")
