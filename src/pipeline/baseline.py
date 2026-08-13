"""
Transparent rule-based baseline scoring model for content refresh opportunity prioritization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple


class RuleBasedOpportunityBaseline:
    """
    Transparent domain-rule baseline prioritizing content refresh opportunities.
    Computes a composite heuristic score from:
    1. Historical traffic visibility volume (log impressions / percentile)
    2. Freshness deficit (days since last update / content age)
    3. Performance gap (CTR deficit / position tier)
    """

    def __init__(self, volume_percentile: float = 0.5, age_threshold: int = 90):
        self.volume_percentile = volume_percentile
        self.age_threshold = age_threshold
        self.median_impressions_ = 0.0
        self.median_ctr_ = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray = None) -> "RuleBasedOpportunityBaseline":
        """Calibrate threshold medians using training split only."""
        self.median_impressions_ = float(X["impressions_90d"].quantile(self.volume_percentile))
        self.median_ctr_ = float(X["ctr"].median())
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Calculates heuristic opportunity probability scores [P(non-opportunity), P(opportunity)].
        """
        # 1. Visibility Component (Normalized log impressions)
        vol_score = np.log1p(X["impressions_90d"].clip(lower=0)) / 12.0
        vol_score = np.clip(vol_score, 0.0, 1.0)

        # 2. Freshness Deficit Component (Age & Update gap)
        age_score = np.clip(X["days_since_last_update"] / 365.0, 0.0, 1.0)

        # 3. CTR Deficit (Lower CTR relative to traffic potential)
        ctr_gap = np.where(X["ctr"] < self.median_ctr_, 1.0 - (X["ctr"] / (self.median_ctr_ + 1e-6)), 0.0)
        ctr_gap = np.clip(ctr_gap, 0.0, 1.0)

        # 4. Position Striking Distance Factor (Striking position ranks 4-20 have high upside upon refresh)
        pos_factor = np.where(
            (X["avg_position"] >= 4.0) & (X["avg_position"] <= 20.0),
            0.8,
            np.where(X["avg_position"] > 20.0, 0.5, 0.3)
        )

        # Composite Weighted Rule Score
        heuristic_score = 0.35 * vol_score + 0.30 * age_score + 0.20 * ctr_gap + 0.15 * pos_factor
        heuristic_score = np.clip(heuristic_score, 0.0, 1.0)

        # Format as standard sklearn binary proba array
        p1 = heuristic_score
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Binary classification using calibrated threshold."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
