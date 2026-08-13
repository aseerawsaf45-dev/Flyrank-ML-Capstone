| Feature / Column                      | Uses Future Info?   | Allowed as Feature?   | Leakage Assessment Rationale                             |
|:--------------------------------------|:--------------------|:----------------------|:---------------------------------------------------------|
| impressions_90d / log_impressions_90d | No                  | Yes                   | Historical trailing 90-day search visibility             |
| clicks_90d / log_clicks_90d           | No                  | Yes                   | Historical trailing 90-day search clicks                 |
| ctr                                   | No                  | Yes                   | Historical trailing 90-day Click-Through Rate            |
| avg_position / position_tier          | No                  | Yes                   | Historical trailing 90-day mean rank                     |
| content_age_days / freshness_tier     | No                  | Yes                   | Historical content lifecycle metadata                    |
| engagement_rate / scroll_rate         | No                  | Yes                   | Historical trailing 90-day user analytics                |
| ai_sessions_90d / ai_traffic_pct      | No                  | Yes                   | Historical trailing 90-day AI assistant referral traffic |
| impressions_last_30d                  | Yes                 | No                    | Direct measurement in the outcome prediction window      |
| clicks_last_30d                       | Yes                 | No                    | Direct measurement in the outcome prediction window      |
| sessions_last_30d                     | Yes                 | No                    | Direct measurement in the outcome prediction window      |
| impressions_prev_30d                  | Yes                 | No                    | Direct component of trend calculation                    |
| trend_pct                             | Yes                 | No                    | Mathematical definition of the ground-truth target       |
| trend_direction                       | Yes                 | No                    | Direct ground-truth label                                |
| content_id / client_id                | No                  | No (Metadata)         | Pseudonymous IDs dropped from model matrices             |