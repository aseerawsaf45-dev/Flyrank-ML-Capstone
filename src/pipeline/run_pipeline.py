"""
Master Execution Pipeline for FlyRank ML Internship Capstone.
Executes data ingestion, leakage-safe preprocessing, baseline & ML modeling,
comprehensive evaluation, reason code derivation, public-safe ranking generation,
and publication chart export.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from .config import (
    RAW_DATA_FILE,
    PROCESSED_FEATURE_FILE,
    RESULTS_DIR,
    OUTPUT_DIR,
    CHART_DIR,
    PUBLIC_CHART_DIR,
    TARGET_COLUMN,
    RANDOM_SEED,
)
from .data_loader import (
    load_raw_dataset,
    inspect_dataset_summary,
    generate_data_dictionary_markdown,
)
from .feature_engineering import (
    prepare_feature_vectors,
    generate_leakage_audit_markdown,
)
from .baseline import RuleBasedOpportunityBaseline
from .model import (
    build_logistic_regression_pipeline,
    build_gradient_boosting_pipeline,
    split_data_by_client,
)
from .evaluation import (
    evaluate_model_performance,
    compare_models_summary,
)
from .reason_codes import (
    assign_reason_codes_and_actions,
    generate_public_safe_rankings,
)
from .export_charts import export_all_charts


def run_full_pipeline():
    print("=" * 70)
    print("FLYRANK ML INTERNSHIP CAPSTONE — END-TO-END PIPELINE")
    print("Lane: Refresh / Content Opportunity Scoring")
    print("=" * 70)

    # 1. Ingest Data
    print("\n[Step 1/8] Ingesting raw telemetry dataset...")
    raw_df = load_raw_dataset(RAW_DATA_FILE)
    print(f"Loaded {len(raw_df):,} rows × {len(raw_df.columns)} columns.")

    summary = inspect_dataset_summary(raw_df)
    print(f"Unique Pages: {summary['unique_content_ids']:,} | Unique Clients: {summary['unique_client_ids']}")

    # 2. Save Data Dictionary & Leakage Audit
    print("\n[Step 2/8] Generating data contracts, dictionary, and leakage audit...")
    data_dict_md = generate_data_dictionary_markdown(raw_df)
    (RESULTS_DIR.parent / "data_dictionary.md").write_text(data_dict_md, encoding="utf-8")
    leakage_md = generate_leakage_audit_markdown()
    (RESULTS_DIR.parent / "leakage_audit.md").write_text(leakage_md, encoding="utf-8")

    # 3. Feature Engineering & Leakage Control
    print("\n[Step 3/8] Building leakage-safe feature vectors...")
    feature_df = prepare_feature_vectors(raw_df)
    PROCESSED_FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(PROCESSED_FEATURE_FILE, index=False)
    print(f"Feature vectors prepared and saved: {feature_df.shape}")

    # 4. Grouped Client-Holdout Split
    print("\n[Step 4/8] Performing client-grouped holdout train/test split...")
    train_df, test_df = split_data_by_client(feature_df, test_size=0.25, random_state=RANDOM_SEED)
    print(f"Train Set: {len(train_df):,} rows ({train_df['client_id'].nunique()} clients)")
    print(f"Test Set:  {len(test_df):,} rows ({test_df['client_id'].nunique()} clients)")

    y_train = train_df[TARGET_COLUMN].values
    y_test = test_df[TARGET_COLUMN].values

    # 5. Model Training (Baseline, Logistic Regression, HistGradientBoosting)
    print("\n[Step 5/8] Training Baseline Heuristic & Machine Learning Models...")
    
    # Baseline
    print("-> Fitting Rule-based Baseline...")
    baseline = RuleBasedOpportunityBaseline()
    baseline.fit(train_df)
    baseline_test_probas = baseline.predict_proba(test_df)[:, 1]

    # Logistic Regression
    print("-> Training Regularized Logistic Regression...")
    lr_pipeline = build_logistic_regression_pipeline()
    lr_pipeline.fit(train_df, y_train)
    lr_test_probas = lr_pipeline.predict_proba(test_df)[:, 1]

    # HistGradientBoosting
    print("-> Training HistGradientBoosting Classifier...")
    gb_pipeline = build_gradient_boosting_pipeline()
    gb_pipeline.fit(train_df, y_train)
    gb_test_probas = gb_pipeline.predict_proba(test_df)[:, 1]

    # 6. Grouped Cross-Validation Stability Analysis
    print("\n[Step 6/8] Running 5-Fold Grouped Cross-Validation for stability audit...")
    gkf = GroupKFold(n_splits=5)
    cv_scores = []
    for fold, (t_idx, v_idx) in enumerate(gkf.split(train_df, y_train, groups=train_df["client_id"])):
        fold_train, fold_val = train_df.iloc[t_idx], train_df.iloc[v_idx]
        fold_y_train, fold_y_val = fold_train[TARGET_COLUMN].values, fold_val[TARGET_COLUMN].values
        
        fold_gb = build_gradient_boosting_pipeline()
        fold_gb.fit(fold_train, fold_y_train)
        fold_preds = fold_gb.predict_proba(fold_val)[:, 1]
        score = roc_auc_score(fold_y_val, fold_preds)
        cv_scores.append(float(score))
        print(f"   Fold {fold+1} ROC-AUC: {score:.4f}")
    print(f"Mean CV ROC-AUC: {np.mean(cv_scores):.4f} (±{np.std(cv_scores):.4f})")

    # 7. Evaluation Metrics Calculation
    print("\n[Step 7/8] Evaluating Models on Unseen Test Split...")
    eval_baseline = evaluate_model_performance(y_test, baseline_test_probas)
    eval_lr = evaluate_model_performance(y_test, lr_test_probas)
    eval_gb = evaluate_model_performance(y_test, gb_test_probas)

    comparison_dict = {
        "Rule-Based Baseline": eval_baseline,
        "Logistic Regression": eval_lr,
        "HistGradientBoosting": eval_gb,
    }
    comparison_df = compare_models_summary(comparison_dict)
    print("\nMODEL PERFORMANCE COMPARISON ON UNSEEN TEST CLIENTS:")
    print(comparison_df.to_string(index=False))

    # Save metrics JSON & summary table
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "metrics_summary.json", "w") as f:
        json.dump(comparison_dict, f, indent=2)
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # 8. Business Action Layer, Reason Codes, and Chart Generation
    print("\n[Step 8/8] Deriving deterministic reason codes and exporting public-safe rankings...")
    test_with_actions = assign_reason_codes_and_actions(test_df, gb_test_probas)
    public_rankings = generate_public_safe_rankings(test_with_actions, top_n=250)
    public_rankings.to_csv(RESULTS_DIR / "ranked_recommendations.csv", index=False)
    print(f"Exported top {len(public_rankings)} public-safe ranked recommendations.")

    # Generate Experiment Log
    exp_log = pd.DataFrame([
        {
            "Experiment ID": "EXP-001",
            "Model": "Rule-Based Baseline",
            "Split": "Client-Holdout (25%)",
            "ROC-AUC": eval_baseline["roc_auc"],
            "PR-AUC": eval_baseline["pr_auc"],
            "Precision@50": eval_baseline["ranking_metrics"].get("precision@50"),
            "Lift@50": eval_baseline["ranking_metrics"].get("lift@50"),
            "Notes": "Domain-heuristic composite based on log impressions, freshness, and CTR gap"
        },
        {
            "Experiment ID": "EXP-002",
            "Model": "Logistic Regression (L2)",
            "Split": "Client-Holdout (25%)",
            "ROC-AUC": eval_lr["roc_auc"],
            "PR-AUC": eval_lr["pr_auc"],
            "Precision@50": eval_lr["ranking_metrics"].get("precision@50"),
            "Lift@50": eval_lr["ranking_metrics"].get("lift@50"),
            "Notes": "Linear model with standard scaling and one-hot encoding"
        },
        {
            "Experiment ID": "EXP-003",
            "Model": "HistGradientBoosting (Final)",
            "Split": "Client-Holdout (25%)",
            "ROC-AUC": eval_gb["roc_auc"],
            "PR-AUC": eval_gb["pr_auc"],
            "Precision@50": eval_gb["ranking_metrics"].get("precision@50"),
            "Lift@50": eval_gb["ranking_metrics"].get("lift@50"),
            "Notes": "Non-linear gradient boosting capturing complex interactions between position & volume"
        }
    ])
    exp_log.to_csv(RESULTS_DIR / "experiment_log.csv", index=False)

    print("\nExporting all 9 publication research figures...")
    export_all_charts(
        raw_df=raw_df,
        feature_df=feature_df,
        test_df=test_df,
        baseline_probas=baseline_test_probas,
        lr_probas=lr_test_probas,
        gb_probas=gb_test_probas,
        gb_model=gb_pipeline,
        ranked_df=public_rankings,
        cv_stability_scores=cv_scores,
    )

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Charts directory:  {PUBLIC_CHART_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    run_full_pipeline()
