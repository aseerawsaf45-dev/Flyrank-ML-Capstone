"""
Comprehensive evaluation metrics suite for classification and ranking prioritization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    ndcg_score,
)


def compute_precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Calculates Precision@K for top K ranked candidates."""
    if len(y_true) == 0 or k <= 0:
        return 0.0
    k = min(k, len(y_true))
    order = np.argsort(-y_score)
    top_k_labels = y_true[order[:k]]
    return float(np.mean(top_k_labels))


def compute_recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Calculates Recall@K for top K ranked candidates."""
    total_positives = np.sum(y_true)
    if total_positives == 0 or k <= 0:
        return 0.0
    k = min(k, len(y_true))
    order = np.argsort(-y_score)
    top_k_labels = y_true[order[:k]]
    return float(np.sum(top_k_labels) / total_positives)


def compute_lift_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Calculates Lift@K over the dataset base rate."""
    base_rate = np.mean(y_true)
    if base_rate == 0 or k <= 0:
        return 1.0
    p_at_k = compute_precision_at_k(y_true, y_score, k)
    return float(p_at_k / base_rate)


def compute_ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Calculates Normalized Discounted Cumulative Gain (NDCG@K)."""
    if len(y_true) == 0 or k <= 0:
        return 0.0
    k = min(k, len(y_true))
    return float(ndcg_score(np.asarray([y_true]), np.asarray([y_score]), k=k))


def evaluate_model_performance(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5, k_list: List[int] = [10, 50, 100, 250, 500, 1000]
) -> Dict[str, Any]:
    """
    Computes complete performance profile for classification and ranking prioritization.
    """
    y_pred = (y_score >= threshold).astype(int)
    base_rate = float(np.mean(y_true))

    # Standard Classification Metrics
    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true, y_score))

    # Ranking Metrics across K cutoffs
    ranking_metrics = {}
    for k in k_list:
        if k <= len(y_true):
            ranking_metrics[f"precision@{k}"] = round(compute_precision_at_k(y_true, y_score, k), 4)
            ranking_metrics[f"recall@{k}"] = round(compute_recall_at_k(y_true, y_score, k), 4)
            ranking_metrics[f"lift@{k}"] = round(compute_lift_at_k(y_true, y_score, k), 2)
            ranking_metrics[f"ndcg@{k}"] = round(compute_ndcg_at_k(y_true, y_score, k), 4)

    return {
        "base_rate": round(base_rate, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "brier_score": round(brier, 4),
        "ranking_metrics": ranking_metrics,
    }


def compare_models_summary(
    eval_results: Dict[str, Dict[str, Any]]
) -> pd.DataFrame:
    """
    Builds clean comparison table across baseline and candidate models.
    """
    rows = []
    for model_name, res in eval_results.items():
        rm = res.get("ranking_metrics", {})
        row = {
            "Model": model_name,
            "ROC-AUC": res.get("roc_auc"),
            "PR-AUC": res.get("pr_auc"),
            "F1 Score": res.get("f1"),
            "Precision@50": rm.get("precision@50"),
            "Recall@50": rm.get("recall@50"),
            "Lift@50": rm.get("lift@50"),
            "NDCG@50": rm.get("ndcg@50"),
            "Precision@100": rm.get("precision@100"),
            "Lift@100": rm.get("lift@100"),
        }
        rows.append(row)
    return pd.DataFrame(rows)
