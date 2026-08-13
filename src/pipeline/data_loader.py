"""
Data loader and schema inspector using DuckDB for the FlyRank ML Internship dataset.
"""

from __future__ import annotations

import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

from .config import (
    RAW_DATA_FILE,
    FLYRANK_DATASET_URI,
    HF_TOKEN,
    RAW_NUMERIC_COLUMNS,
    RAW_CATEGORICAL_COLUMNS,
)


def get_duckdb_connection() -> duckdb.DuckDBPyConnection:
    """Initialize a DuckDB in-memory connection configured for Hugging Face if token exists."""
    con = duckdb.connect(database=":memory:")
    if HF_TOKEN:
        try:
            con.execute("INSTALL httpfs; LOAD httpfs;")
            con.execute(f"SET hf_token='{HF_TOKEN}';")
        except Exception as e:
            print(f"Warning: Could not configure HF extension in DuckDB: {e}")
    return con


def load_raw_dataset(file_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the raw FlyRank anonymized content dataset using DuckDB.
    Returns a pandas DataFrame.
    """
    path = file_path or RAW_DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset file not found at: {path}")

    con = get_duckdb_connection()
    query = f"SELECT * FROM read_csv_auto('{path.as_posix()}', header=True)"
    df = con.execute(query).df()
    con.close()
    return df


def inspect_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate complete summary metrics of the raw dataset.
    """
    total_rows = len(df)
    total_cols = len(df.columns)
    unique_content = df["content_id"].nunique() if "content_id" in df else 0
    unique_clients = df["client_id"].nunique() if "client_id" in df else 0

    missing_series = df.isnull().sum()
    missing_summary = {
        col: {"missing_count": int(cnt), "missing_pct": round(float(cnt) / total_rows * 100, 2)}
        for col, cnt in missing_series.items()
        if cnt > 0
    }

    target_dist = {}
    if "trend_direction" in df:
        target_dist = df["trend_direction"].value_counts(dropna=False).to_dict()

    return {
        "total_rows": total_rows,
        "total_cols": total_cols,
        "unique_content_ids": unique_content,
        "unique_client_ids": unique_clients,
        "missing_columns": missing_summary,
        "trend_direction_distribution": target_dist,
    }


def generate_data_dictionary_markdown(df: pd.DataFrame) -> str:
    """
    Build the Data Dictionary markdown table required by Section 5 of the Capstone rules.
    """
    field_descriptions = {
        "content_id": ("Pseudonymous page identifier (content_ + 12 hex chars). Join/grouping only.", "No - Anonymize in public reports"),
        "client_id": ("Pseudonymous client identifier (client_ + 10 hex chars). Grouped splitting only.", "No - Anonymize in public reports"),
        "search_volume": ("Search volume estimate for page target keyword (0 to 74,000).", "Yes - Aggregate / Relative"),
        "competition": ("Keyword competition index between 0.0 and 1.0.", "Yes"),
        "competition_level": ("Categorical keyword difficulty: LOW, MEDIUM, HIGH.", "Yes"),
        "cpc": ("Estimated Cost-Per-Click for target keyword.", "Yes"),
        "content_type": ("Content archetype: keyword article, feedly article, comparison article.", "Yes"),
        "main_intent": ("Search intent classification: informational, transactional, commercial, navigational.", "Yes"),
        "word_count": ("Article word count (empty for unmeasured articles).", "Yes"),
        "char_count": ("Article character count.", "Yes"),
        "provider_used": ("LLM provider metadata (openai, google, other). Metadata only.", "Yes"),
        "model_used": ("LLM model designation (e.g., gemini-2.5-flash, gpt-4o-mini). Metadata only.", "Yes"),
        "content_age_days": ("Days elapsed since article publication (>= 90 days in slice).", "Yes"),
        "days_since_last_update": ("Days elapsed since content was last modified/refreshed.", "Yes"),
        "impressions_90d": ("Total Google Search Console (GSC) search impressions over 90 days.", "Yes"),
        "clicks_90d": ("Total Google Search Console (GSC) clicks over 90 days.", "Yes"),
        "pageviews_90d": ("Total Google Analytics 4 (GA4) pageviews over 90 days.", "Yes"),
        "sessions_90d": ("Total GA4 sessions over 90 days.", "Yes"),
        "users_90d": ("Total GA4 unique users over 90 days.", "Yes"),
        "engaged_sessions_90d": ("Total GA4 engaged sessions (lasting >= 10s or 2+ views or 1+ conversion).", "Yes"),
        "ai_sessions_90d": ("GA4 sessions referred from AI assistants/chat tools.", "Yes"),
        "scroll_events_90d": ("Total GA4 90% scroll depth events.", "Yes"),
        "days_with_impressions": ("Count of days in 90d window with >= 1 search impression (0-90).", "Yes"),
        "days_with_sessions": ("Count of days in 90d window with >= 1 GA4 session (0-90).", "Yes"),
        "impressions_last_30d": ("GSC search impressions in the most recent 30-day window (Outcome window).", "No - Feature Leakage"),
        "clicks_last_30d": ("GSC clicks in most recent 30-day window (Outcome window).", "No - Feature Leakage"),
        "sessions_last_30d": ("GA4 sessions in most recent 30-day window (Outcome window).", "No - Feature Leakage"),
        "impressions_prev_30d": ("GSC impressions in days 31-60 back (Comparison window).", "No - Feature Leakage"),
        "clicks_prev_30d": ("GSC clicks in days 31-60 back (Comparison window).", "No - Feature Leakage"),
        "sessions_prev_30d": ("GA4 sessions in days 31-60 back (Comparison window).", "No - Feature Leakage"),
        "ctr": ("Click-Through Rate (clicks_90d / impressions_90d * 100). Note: Rate is x100 percentage.", "Yes"),
        "avg_position": ("Mean GSC rank position. Note: 0 indicates 'no ranking data', not position zero.", "Yes"),
        "engagement_rate": ("GA4 Engagement rate (engaged_sessions / sessions * 100).", "Yes"),
        "scroll_rate": ("Scroll events per pageview * 100 (can exceed 100 due to multiple events).", "Yes"),
        "ai_traffic_pct": ("AI assistant referred sessions percentage (ai_sessions / sessions * 100).", "Yes"),
        "trend_pct": ("Impression trend % ((last_30d - prev_30d) / prev_30d * 100). Label source.", "No - Direct Target Leakage"),
        "age_tier": ("Categorical age bucket (31-90, 91-180, 181-365, 365+).", "Yes"),
        "age_tier_order": ("Ordinal integer representation of age_tier (1 to 6).", "Yes"),
        "freshness_tier": ("Time since last update bucket (0-30, 31-90, 91-180, 181+).", "Yes"),
        "word_count_tier": ("Word count bucket (<1000, 1000-2000, 2000-3500, 3500+).", "Yes"),
        "char_count_tier": ("Character count bucket (<8000, 8000-15000, 15000-25000, 25000+).", "Yes"),
        "impression_tier": ("Impression volume tier: none, low, moderate, good, excellent.", "Yes"),
        "position_tier": ("Position bracket: top_3, page_1, striking (4-20), page_3_5, deep, no_data.", "Yes"),
        "trend_direction": ("Ground-truth direction (down, stable, up, new, flat). Label ground truth.", "No - Target Column"),
    }

    lines = [
        "# Data Dictionary — FlyRank ML Internship Dataset",
        "",
        "| Field | Table | Type | Meaning | Safe to publish? |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for col in df.columns:
        dtype = str(df[col].dtype)
        meaning, safe = field_descriptions.get(col, ("Historical search and engagement telemetry.", "Yes"))
        table_name = "dim_content_telemetry"
        lines.append(f"| `{col}` | `{table_name}` | `{dtype}` | {meaning} | {safe} |")

    return "\n".join(lines)
