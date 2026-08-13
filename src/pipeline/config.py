"""
Configuration and constants for the FlyRank ML Internship Capstone project.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables if .env exists
load_dotenv()

# Root directory of the repository
ROOT_DIR = Path(__file__).resolve().parents[2]

# Data paths
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_FILE = RAW_DATA_DIR / "content_refresh_anonymized.csv"
PROCESSED_FEATURE_FILE = PROCESSED_DATA_DIR / "refresh_feature_vector.csv"

# Output paths
OUTPUT_DIR = ROOT_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
PUBLIC_CHART_DIR = ROOT_DIR / "public" / "charts"
RESULTS_DIR = ROOT_DIR / "work" / "capstone" / "results"

# Hugging Face Warehouse URI configuration
FLYRANK_DATASET_URI = os.getenv("FLYRANK_DATASET_URI", "hf://datasets/FlyRank/internship-warehouse")
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Random seed
RANDOM_SEED = 42

# Unit of analysis
UNIT_OF_ANALYSIS = "page_id × 28-day window"

# All Raw Numeric Columns
RAW_NUMERIC_COLUMNS = [
    "search_volume",
    "competition",
    "cpc",
    "word_count",
    "char_count",
    "impressions_90d",
    "clicks_90d",
    "pageviews_90d",
    "sessions_90d",
    "users_90d",
    "engaged_sessions_90d",
    "ai_sessions_90d",
    "scroll_events_90d",
    "days_with_impressions",
    "days_with_sessions",
    "impressions_last_30d",
    "clicks_last_30d",
    "sessions_last_30d",
    "impressions_prev_30d",
    "clicks_prev_30d",
    "sessions_prev_30d",
    "content_age_days",
    "age_tier_order",
    "days_since_last_update",
    "ctr",
    "avg_position",
    "engagement_rate",
    "scroll_rate",
    "ai_traffic_pct",
    "trend_pct",
]

# Raw Categorical Columns
RAW_CATEGORICAL_COLUMNS = [
    "competition_level",
    "content_type",
    "main_intent",
    "provider_used",
    "model_used",
    "age_tier",
    "freshness_tier",
    "word_count_tier",
    "char_count_tier",
    "impression_tier",
    "position_tier",
    "trend_direction",
]

# Target Column Definition
TARGET_COLUMN = "is_declining_label"

# Leakage Blacklist - Columns that CANNOT be used as model features
LEAKAGE_EXCLUSIONS = [
    "is_declining_label",     # Target label
    "trend_direction",        # Direct label source (trend_direction == 'down')
    "trend_pct",              # Mathematical formula source for trend_direction
    "impressions_last_30d",   # Future outcome window component
    "clicks_last_30d",        # Future outcome window component
    "sessions_last_30d",      # Future outcome window component
    "impressions_prev_30d",   # Future comparison window component
    "clicks_prev_30d",        # Future comparison window component
    "sessions_prev_30d",      # Future comparison window component
    "content_id",             # Identifier / pseudonym (not a feature)
    "client_id",              # Identifier / pseudonym (used only for grouped splitting)
    "provider_used",          # Metadata not relevant for search ranking
    "model_used",             # Metadata not relevant for search ranking
]

# Model Numeric Features (strictly historical & leakage-safe)
MODEL_NUMERIC_FEATURES = [
    "search_volume",
    "competition",
    "cpc",
    "word_count",
    "char_count",
    "log_impressions_90d",
    "log_clicks_90d",
    "log_sessions_90d",
    "log_ai_sessions_90d",
    "days_with_impressions",
    "days_with_sessions",
    "content_age_days",
    "days_since_last_update",
    "ctr",
    "avg_position",
    "engagement_rate",
    "scroll_rate",
    "ai_traffic_pct",
    "has_clicks",
    "has_ai_sessions",
    "has_keyword_context",
    "has_word_count",
    "impressions_per_day",
    "clicks_per_day",
]

# Model Categorical Features
MODEL_CATEGORICAL_FEATURES = [
    "competition_level",
    "content_type",
    "main_intent",
    "age_tier",
    "freshness_tier",
    "word_count_tier",
    "impression_tier",
    "position_tier",
]

# Action Taxonomy
ACTION_STATES = {
    "REFRESH": "High historical traffic with substantial CTR/ranking decay and high freshness deficit.",
    "INVESTIGATE": "Moderate to high traffic exhibiting abnormal volatility or severe engagement drop.",
    "PROTECT": "Top tier traffic driver with stable performance; maintain monitoring and protect rankings.",
    "IMPROVE": "Striking distance ranking (positions 4-20) with high keyword volume and upside potential.",
    "MONITOR": "Low historical volume or stable baseline; observe across upcoming measurement windows."
}
