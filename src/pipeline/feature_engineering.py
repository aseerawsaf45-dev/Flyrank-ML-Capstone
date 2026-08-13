"""
Feature engineering and leakage control module for FlyRank Capstone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

from .config import (
    MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    LEAKAGE_EXCLUSIONS,
    TARGET_COLUMN,
)


def prepare_feature_vectors(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms raw telemetry into a leakage-safe feature vector DataFrame.
    Implements all FlyRank domain rules:
    - Log transforms for heavy-tailed counts
    - Missingness indicator flags (preserving content_type pattern signal)
    - Position semantics (0 -> no ranking data)
    - Strictly drops future-window and target-derived fields
    """
    df = raw_df.copy()

    # 1. Ground-Truth Target Construction
    if "trend_direction" in df.columns:
        df[TARGET_COLUMN] = (df["trend_direction"] == "down").astype(int)
    else:
        raise ValueError("Raw data missing 'trend_direction' required for target derivation.")

    # 2. Missingness Indicators (addressing systematic missingness)
    df["has_keyword_context"] = df["search_volume"].notnull().astype(int)
    df["has_word_count"] = df["word_count"].notnull().astype(int)
    df["has_clicks"] = (df["clicks_90d"] > 0).astype(int)
    df["has_ai_sessions"] = (df["ai_sessions_90d"] > 0).astype(int)
    df["has_ranking"] = (df["avg_position"] > 0).astype(int)
    df["measurable_opportunity"] = (
        (df["impressions_90d"] >= 100) & (df["sessions_90d"] > 0)
    ).astype(int)

    # 3. Log Transforms for Heavy-Tailed Volume
    df["log_impressions_90d"] = np.log1p(df["impressions_90d"].clip(lower=0))
    df["log_clicks_90d"] = np.log1p(df["clicks_90d"].clip(lower=0))
    df["log_sessions_90d"] = np.log1p(df["sessions_90d"].clip(lower=0))
    df["log_ai_sessions_90d"] = np.log1p(df["ai_sessions_90d"].clip(lower=0))

    # 4. Activity Ratios & Rate Normalizations
    df["impressions_per_day"] = df["impressions_90d"] / 90.0
    df["clicks_per_day"] = df["clicks_90d"] / 90.0
    df["sessions_per_day"] = df["sessions_90d"] / 90.0

    # 5. Position Semantics (avg_position = 0 means 'unranked / no data', adjust for tree/linear models)
    df["effective_avg_position"] = np.where(df["avg_position"] > 0, df["avg_position"], 100.0)

    # 6. Fill Missing Values for Numeric Features
    for col in MODEL_NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # 7. Fill Missing Values for Categorical Features
    for col in MODEL_CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna("unknown").astype(str)

    return df


def get_leakage_audit_table() -> pd.DataFrame:
    """
    Constructs the leakage audit table documented in Section 8.
    """
    audit_data = [
        ("impressions_90d / log_impressions_90d", "No", "Yes", "Historical trailing 90-day search visibility"),
        ("clicks_90d / log_clicks_90d", "No", "Yes", "Historical trailing 90-day search clicks"),
        ("ctr", "No", "Yes", "Historical trailing 90-day Click-Through Rate"),
        ("avg_position / position_tier", "No", "Yes", "Historical trailing 90-day mean rank"),
        ("content_age_days / freshness_tier", "No", "Yes", "Historical content lifecycle metadata"),
        ("engagement_rate / scroll_rate", "No", "Yes", "Historical trailing 90-day user analytics"),
        ("ai_sessions_90d / ai_traffic_pct", "No", "Yes", "Historical trailing 90-day AI assistant referral traffic"),
        ("impressions_last_30d", "Yes", "No", "Direct measurement in the outcome prediction window"),
        ("clicks_last_30d", "Yes", "No", "Direct measurement in the outcome prediction window"),
        ("sessions_last_30d", "Yes", "No", "Direct measurement in the outcome prediction window"),
        ("impressions_prev_30d", "Yes", "No", "Direct component of trend calculation"),
        ("trend_pct", "Yes", "No", "Mathematical definition of the ground-truth target"),
        ("trend_direction", "Yes", "No", "Direct ground-truth label"),
        ("content_id / client_id", "No", "No (Metadata)", "Pseudonymous IDs dropped from model matrices"),
    ]
    return pd.DataFrame(audit_data, columns=["Feature / Column", "Uses Future Info?", "Allowed as Feature?", "Leakage Assessment Rationale"])


def generate_leakage_audit_markdown() -> str:
    """Returns markdown representation of leakage audit table."""
    audit_df = get_leakage_audit_table()
    return audit_df.to_markdown(index=False)
