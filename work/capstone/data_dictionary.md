# Data Dictionary — FlyRank ML Internship Dataset

| Field | Table | Type | Meaning | Safe to publish? |
| :--- | :--- | :--- | :--- | :--- |
| `content_id` | `dim_content_telemetry` | `str` | Pseudonymous page identifier (content_ + 12 hex chars). Join/grouping only. | No - Anonymize in public reports |
| `client_id` | `dim_content_telemetry` | `str` | Pseudonymous client identifier (client_ + 10 hex chars). Grouped splitting only. | No - Anonymize in public reports |
| `search_volume` | `dim_content_telemetry` | `Int64` | Search volume estimate for page target keyword (0 to 74,000). | Yes - Aggregate / Relative |
| `competition` | `dim_content_telemetry` | `float64` | Keyword competition index between 0.0 and 1.0. | Yes |
| `competition_level` | `dim_content_telemetry` | `str` | Categorical keyword difficulty: LOW, MEDIUM, HIGH. | Yes |
| `cpc` | `dim_content_telemetry` | `float64` | Estimated Cost-Per-Click for target keyword. | Yes |
| `content_type` | `dim_content_telemetry` | `str` | Content archetype: keyword article, feedly article, comparison article. | Yes |
| `main_intent` | `dim_content_telemetry` | `str` | Search intent classification: informational, transactional, commercial, navigational. | Yes |
| `word_count` | `dim_content_telemetry` | `Int64` | Article word count (empty for unmeasured articles). | Yes |
| `char_count` | `dim_content_telemetry` | `Int64` | Article character count. | Yes |
| `provider_used` | `dim_content_telemetry` | `str` | LLM provider metadata (openai, google, other). Metadata only. | Yes |
| `model_used` | `dim_content_telemetry` | `str` | LLM model designation (e.g., gemini-2.5-flash, gpt-4o-mini). Metadata only. | Yes |
| `impressions_90d` | `dim_content_telemetry` | `int64` | Total Google Search Console (GSC) search impressions over 90 days. | Yes |
| `clicks_90d` | `dim_content_telemetry` | `int64` | Total Google Search Console (GSC) clicks over 90 days. | Yes |
| `pageviews_90d` | `dim_content_telemetry` | `int64` | Total Google Analytics 4 (GA4) pageviews over 90 days. | Yes |
| `sessions_90d` | `dim_content_telemetry` | `int64` | Total GA4 sessions over 90 days. | Yes |
| `users_90d` | `dim_content_telemetry` | `int64` | Total GA4 unique users over 90 days. | Yes |
| `engaged_sessions_90d` | `dim_content_telemetry` | `int64` | Total GA4 engaged sessions (lasting >= 10s or 2+ views or 1+ conversion). | Yes |
| `ai_sessions_90d` | `dim_content_telemetry` | `int64` | GA4 sessions referred from AI assistants/chat tools. | Yes |
| `scroll_events_90d` | `dim_content_telemetry` | `int64` | Total GA4 90% scroll depth events. | Yes |
| `days_with_impressions` | `dim_content_telemetry` | `int64` | Count of days in 90d window with >= 1 search impression (0-90). | Yes |
| `days_with_sessions` | `dim_content_telemetry` | `int64` | Count of days in 90d window with >= 1 GA4 session (0-90). | Yes |
| `impressions_last_30d` | `dim_content_telemetry` | `int64` | GSC search impressions in the most recent 30-day window (Outcome window). | No - Feature Leakage |
| `clicks_last_30d` | `dim_content_telemetry` | `int64` | GSC clicks in most recent 30-day window (Outcome window). | No - Feature Leakage |
| `sessions_last_30d` | `dim_content_telemetry` | `int64` | GA4 sessions in most recent 30-day window (Outcome window). | No - Feature Leakage |
| `impressions_prev_30d` | `dim_content_telemetry` | `int64` | GSC impressions in days 31-60 back (Comparison window). | No - Feature Leakage |
| `clicks_prev_30d` | `dim_content_telemetry` | `int64` | GSC clicks in days 31-60 back (Comparison window). | No - Feature Leakage |
| `sessions_prev_30d` | `dim_content_telemetry` | `int64` | GA4 sessions in days 31-60 back (Comparison window). | No - Feature Leakage |
| `content_age_days` | `dim_content_telemetry` | `int64` | Days elapsed since article publication (>= 90 days in slice). | Yes |
| `age_tier` | `dim_content_telemetry` | `str` | Categorical age bucket (31-90, 91-180, 181-365, 365+). | Yes |
| `age_tier_order` | `dim_content_telemetry` | `int64` | Ordinal integer representation of age_tier (1 to 6). | Yes |
| `days_since_last_update` | `dim_content_telemetry` | `int64` | Days elapsed since content was last modified/refreshed. | Yes |
| `freshness_tier` | `dim_content_telemetry` | `str` | Time since last update bucket (0-30, 31-90, 91-180, 181+). | Yes |
| `word_count_tier` | `dim_content_telemetry` | `str` | Word count bucket (<1000, 1000-2000, 2000-3500, 3500+). | Yes |
| `char_count_tier` | `dim_content_telemetry` | `str` | Character count bucket (<8000, 8000-15000, 15000-25000, 25000+). | Yes |
| `ctr` | `dim_content_telemetry` | `float64` | Click-Through Rate (clicks_90d / impressions_90d * 100). Note: Rate is x100 percentage. | Yes |
| `avg_position` | `dim_content_telemetry` | `float64` | Mean GSC rank position. Note: 0 indicates 'no ranking data', not position zero. | Yes |
| `engagement_rate` | `dim_content_telemetry` | `float64` | GA4 Engagement rate (engaged_sessions / sessions * 100). | Yes |
| `scroll_rate` | `dim_content_telemetry` | `float64` | Scroll events per pageview * 100 (can exceed 100 due to multiple events). | Yes |
| `ai_traffic_pct` | `dim_content_telemetry` | `float64` | AI assistant referred sessions percentage (ai_sessions / sessions * 100). | Yes |
| `impression_tier` | `dim_content_telemetry` | `str` | Impression volume tier: none, low, moderate, good, excellent. | Yes |
| `position_tier` | `dim_content_telemetry` | `str` | Position bracket: top_3, page_1, striking (4-20), page_3_5, deep, no_data. | Yes |
| `trend_direction` | `dim_content_telemetry` | `str` | Ground-truth direction (down, stable, up, new, flat). Label ground truth. | No - Target Column |
| `trend_pct` | `dim_content_telemetry` | `float64` | Impression trend % ((last_30d - prev_30d) / prev_30d * 100). Label source. | No - Direct Target Leakage |