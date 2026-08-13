"""
Deterministic Reason Code and Action Layer engine for FlyRank Capstone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple


def assign_reason_codes_and_actions(
    df: pd.DataFrame, scores: np.ndarray
) -> pd.DataFrame:
    """
    Transforms model scores into an actionable decision-support output table.
    Produces:
    - opportunity_score (0-100 scale)
    - action state (REFRESH, INVESTIGATE, PROTECT, IMPROVE, MONITOR)
    - deterministic reason codes (1-4 transparent codes)
    - supporting signal evidence sentence (decision-support language)
    """
    out = df.copy()
    out["opportunity_score"] = np.round(scores * 100, 1)

    # Threshold benchmarks for signal derivation
    vol_75th = float(df["impressions_90d"].quantile(0.75))
    ctr_median = float(df["ctr"].median())

    actions = []
    reason_codes_list = []
    evidence_list = []

    for _, row in out.iterrows():
        score = row["opportunity_score"]
        impr = row["impressions_90d"]
        ctr = row["ctr"]
        pos = row["avg_position"]
        age_update = row["days_since_last_update"]
        days_impr = row["days_with_impressions"]

        reasons = []

        # 1. Evaluate Signals for deterministic codes
        if impr >= vol_75th:
            reasons.append("HIGH_VISIBILITY")
        elif impr >= 100:
            reasons.append("SUFFICIENT_VOLUME")

        if ctr < ctr_median and impr >= 100:
            reasons.append("CTR_DECLINE")

        if age_update >= 180:
            reasons.append("FRESHNESS_DEFICIT")

        if 4.0 <= pos <= 20.0:
            reasons.append("STRIKING_DISTANCE")
        elif pos > 20.0 and pos > 0:
            reasons.append("DEEP_RANKING")

        if days_impr < 45 and impr >= 300:
            reasons.append("HIGH_VOLATILITY")

        if len(reasons) == 0:
            reasons.append("STABLE_PERFORMANCE")

        # Keep 1-4 reasons
        selected_reasons = reasons[:4]

        # 2. Determine Action State
        if score >= 65.0:
            if "FRESHNESS_DEFICIT" in selected_reasons or "CTR_DECLINE" in selected_reasons:
                action = "REFRESH"
            elif "HIGH_VOLATILITY" in selected_reasons:
                action = "INVESTIGATE"
            else:
                action = "REFRESH"
        elif 45.0 <= score < 65.0:
            if "STRIKING_DISTANCE" in selected_reasons:
                action = "IMPROVE"
            elif "HIGH_VOLATILITY" in selected_reasons:
                action = "INVESTIGATE"
            else:
                action = "MONITOR"
        else:
            if 0 < pos <= 3.0 and impr >= vol_75th:
                action = "PROTECT"
            else:
                action = "MONITOR"

        # 3. Formulate Evidence String (decision-support language)
        evidence_parts = []
        if "HIGH_VISIBILITY" in selected_reasons:
            evidence_parts.append(f"Search exposure remains strong ({int(impr):,} impressions)")
        if "CTR_DECLINE" in selected_reasons:
            evidence_parts.append(f"click-through rate ({ctr:.2f}%) is lagging behind median ({ctr_median:.2f}%)")
        if "FRESHNESS_DEFICIT" in selected_reasons:
            evidence_parts.append(f"content has not been updated in {int(age_update)} days")
        if "STRIKING_DISTANCE" in selected_reasons:
            evidence_parts.append(f"ranking in striking distance (position {pos:.1f}) indicates upside")
        if "HIGH_VOLATILITY" in selected_reasons:
            evidence_parts.append("telemetry exhibits high variance across trailing active days")

        if not evidence_parts:
            evidence_str = "Observed historical metrics show stable baseline engagement across trailing window."
        else:
            evidence_str = "; ".join(evidence_parts) + "."

        actions.append(action)
        reason_codes_list.append(", ".join(selected_reasons))
        evidence_list.append(evidence_str)

    out["action"] = actions
    out["reason_codes"] = reason_codes_list
    out["supporting_evidence"] = evidence_list

    return out


def generate_public_safe_rankings(
    action_df: pd.DataFrame, top_n: int = 100
) -> pd.DataFrame:
    """
    Produces anonymized, public-safe ranking table for final publication.
    Ensures zero exposure of client IDs, raw private domains, or PII.
    """
    sorted_df = action_df.sort_values("opportunity_score", ascending=False).reset_index(drop=True)
    
    # Anonymize IDs with sequential public IDs
    sorted_df["anonymized_page_id"] = [f"page_{i+1:04d}" for i in range(len(sorted_df))]
    
    public_cols = [
        "anonymized_page_id",
        "opportunity_score",
        "action",
        "reason_codes",
        "impressions_90d",
        "ctr",
        "avg_position",
        "days_since_last_update",
        "supporting_evidence",
    ]
    
    return sorted_df[public_cols].head(top_n)
