"""
10_run_models_m1_prauc.py -- M1 baseline using PR-AUC as primary metric
========================================================================

PURPOSE:
  Re-run M1 (BRFSS individual factors only) using PR-AUC (Average Precision)
  as the PRIMARY evaluation metric instead of AUC-ROC.

WHY PR-AUC INSTEAD OF AUC-ROC:
  Both diabetes (16.65%) and CVD (9.33%) are minority-class problems with
  prevalence below 20%. AUC-ROC inflates apparent performance on imbalanced
  data because it rewards correct ranking of the abundant negatives.
  PR-AUC focuses on the precision-recall trade-off for the minority class,
  which is what we actually care about clinically.

PR-AUC BASELINE:
  A random classifier gets PR-AUC = positive class prevalence.
    - Diabetes random baseline: 0.1665
    - CVD random baseline:      0.0933
  Any meaningful model must beat these baselines. We also report
  PR-AUC LIFT = PR-AUC / baseline -- how many times better than random.

THRESHOLD SELECTION:
  We use F1-optimal threshold (maximizes harmonic mean of precision and
  recall) instead of Youden's J. F1 is more appropriate for imbalanced
  classification because it balances precision and recall directly,
  while Youden's J can be dominated by the abundant negative class.

INPUT:  data/final/analysis_ready.csv
        data/final/feature_sets.json
OUTPUT: reports/m1_results.csv (PR-AUC primary)
        reports/figures/pr_m1_*.png (Precision-Recall curves)
        reports/figures/confusion_m1_*.png (using F1-optimal threshold)
"""

import pandas as pd
import numpy as np
import json
import sys
import yaml
import warnings
from pathlib import Path
from collections import defaultdict

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,    # PR-AUC (Average Precision)
    precision_recall_curve,     # PR curve points
    f1_score,
    precision_score,
    confusion_matrix,
    brier_score_loss,           # Calibration (lower is better)
)

from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.modeling_utils import default_logreg, default_rf

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# STEP 0: CONFIGURATION
# =============================================================================
project_root = Path(__file__).resolve().parent.parent
with open(project_root / "config" / "config.yaml", "r") as f:
    config = yaml.safe_load(f)

with open(project_root / "data" / "final" / "feature_sets.json", "r") as f:
    feature_sets = json.load(f)

RANDOM_STATE = config["project"]["random_state"]
CV_FOLDS = config["modeling"]["cv_folds"]

reports_path = project_root / "reports"
figures_path = reports_path / "figures"
figures_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================
print("=" * 70)
print("STEP 1: LOADING DATA")
print("=" * 70)

df = pd.read_csv(project_root / "data" / "final" / "analysis_ready.csv")
print(f"Loaded: {len(df):,} rows x {len(df.columns)} columns")

M1_features = feature_sets["M1"]
print(f"M1 features ({len(M1_features)}): {M1_features}")

outcomes = {
    "diabetes": "diabetes_binary",
    "cvd":      "cvd_binary",
}

# Compute PR-AUC baselines (positive class prevalence)
print("\nPR-AUC BASELINES (random classifier = positive class prevalence):")
baselines = {}
for outcome_name, outcome_col in outcomes.items():
    valid = df[outcome_col].notna()
    prevalence = df.loc[valid, outcome_col].mean()
    baselines[outcome_name] = prevalence
    print(f"  {outcome_name.upper():10s} baseline PR-AUC = {prevalence:.4f}  "
          f"({prevalence*100:.2f}% prevalence)")

# =============================================================================
# STEP 2: DEFINE MODELS
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: DEFINING MODELS")
print("=" * 70)

def get_models(n_positive, n_negative):
    """Return dict of model_name -> (model, needs_scaling).

    LR and RF use the canonical defaults from `common.modeling_utils`, ensuring
    M1 uses the same model construction as M2-M4. XGBoost is built locally as
    an UNTUNED baseline (different from scripts 11-13 which use Optuna-tuned
    XGB). eval_metric matches the rest of the pipeline (aucpr).
    """
    scale = n_negative / n_positive if n_positive > 0 else 1.0
    lr, lr_scale = default_logreg(RANDOM_STATE)
    rf, rf_scale = default_rf(RANDOM_STATE)
    return {
        "LogisticRegression": (lr, lr_scale),
        "RandomForest": (rf, rf_scale),
        "XGBoost": (
            XGBClassifier(
                n_estimators=300,
                scale_pos_weight=scale,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                eval_metric="aucpr",
                verbosity=0,
                n_jobs=-1,
            ),
            False,
        ),
    }


print("Models: LogisticRegression, RandomForest, XGBoost")
print("Imbalance handling: class_weight='balanced' (LR/RF), scale_pos_weight (XGB)")

# =============================================================================
# STEP 3: CROSS-VALIDATION LOOP (PR-AUC PRIMARY)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: 5-FOLD STRATIFIED CV WITH PR-AUC PRIMARY METRIC")
print("=" * 70)

all_results = []
all_fold_predictions = defaultdict(list)

for outcome_name, outcome_col in outcomes.items():
    print(f"\n{'='*40}")
    print(f"OUTCOME: {outcome_name.upper()}  (baseline PR-AUC = {baselines[outcome_name]:.4f})")
    print(f"{'='*40}")

    valid_mask = df[outcome_col].notna()
    df_valid = df[valid_mask].copy()
    X = df_valid[M1_features].values
    y = df_valid[outcome_col].values.astype(int)

    n_positive = int(y.sum())
    n_negative = int(len(y) - n_positive)
    print(f"  Samples: {len(y):,} (positive={n_positive:,}, negative={n_negative:,})")
    print(f"  Positive rate: {100*n_positive/len(y):.2f}%")

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = get_models(n_positive, n_negative)

    for model_name, (model_template, needs_scaling) in models.items():
        print(f"\n  --- {model_name} ---")
        fold_metrics = {
            "pr_auc": [],
            "pr_auc_lift": [],   # PR-AUC / baseline
            "f1": [],
            "sensitivity": [],
            "specificity": [],
            "precision": [],
            "brier": [],
            "f1_threshold": [],
        }
        all_y_test = []
        all_y_prob = []

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if needs_scaling:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)

            model = clone(model_template)
            if model_name == "XGBoost":
                fp = int(y_train.sum())
                fn_count = int(len(y_train) - fp)
                model.set_params(scale_pos_weight=fn_count / fp)

            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_test)[:, 1]

            # PR-AUC (Average Precision) -- PRIMARY METRIC
            pr_auc = average_precision_score(y_test, y_prob)
            pr_auc_lift = pr_auc / baselines[outcome_name]

            # F1-optimal threshold (better for imbalanced classes than Youden's J)
            precisions, recalls, thresholds_pr = precision_recall_curve(y_test, y_prob)
            # f1 = 2*p*r/(p+r); compute over all PR points (drop final point with no threshold)
            f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-10)
            best_idx = int(np.argmax(f1_scores))
            f1_threshold = thresholds_pr[best_idx]

            y_pred = (y_prob >= f1_threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

            fold_metrics["pr_auc"].append(pr_auc)
            fold_metrics["pr_auc_lift"].append(pr_auc_lift)
            fold_metrics["f1"].append(f1_score(y_test, y_pred, zero_division=0))
            fold_metrics["sensitivity"].append(tp / (tp + fn) if (tp + fn) > 0 else 0)
            fold_metrics["specificity"].append(tn / (tn + fp) if (tn + fp) > 0 else 0)
            fold_metrics["precision"].append(precision_score(y_test, y_pred, zero_division=0))
            fold_metrics["brier"].append(brier_score_loss(y_test, y_prob))
            fold_metrics["f1_threshold"].append(f1_threshold)

            all_y_test.extend(y_test)
            all_y_prob.extend(y_prob)

            print(f"    Fold {fold_idx+1}: "
                  f"PR-AUC={pr_auc:.4f} (lift={pr_auc_lift:.2f}x)  "
                  f"F1={fold_metrics['f1'][-1]:.4f}  "
                  f"Sens={fold_metrics['sensitivity'][-1]:.4f}  "
                  f"Prec={fold_metrics['precision'][-1]:.4f}  "
                  f"thr={f1_threshold:.3f}")

        avg = {k: np.mean(v) for k, v in fold_metrics.items()}
        std = {k: np.std(v) for k, v in fold_metrics.items()}

        print(f"\n    MEAN +/- STD across {CV_FOLDS} folds:")
        for m in ["pr_auc", "pr_auc_lift", "f1", "sensitivity", "specificity", "precision", "brier"]:
            print(f"      {m:15s}: {avg[m]:.4f} +/- {std[m]:.4f}")

        result = {
            "outcome": outcome_name,
            "model_tier": "M1",
            "algorithm": model_name,
            "baseline_pr_auc": baselines[outcome_name],
        }
        for k in fold_metrics:
            result[f"{k}_mean"] = avg[k]
            result[f"{k}_std"] = std[k]
        all_results.append(result)
        all_fold_predictions[(outcome_name, model_name)] = (
            np.array(all_y_test), np.array(all_y_prob)
        )

# =============================================================================
# STEP 4: RESULTS SUMMARY (PR-AUC RANKED)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: RESULTS SUMMARY (RANKED BY PR-AUC)")
print("=" * 70)

results_df = pd.DataFrame(all_results)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    print(f"\n  {outcome_name.upper()}  (random baseline PR-AUC = {bl:.4f})")
    print(f"  {'Algorithm':<22s} {'PR-AUC':>14s} {'Lift':>8s} {'F1':>10s} "
          f"{'Sens':>10s} {'Spec':>10s} {'Brier':>10s}")
    print(f"  {'-'*88}")

    subset = results_df[results_df["outcome"] == outcome_name].copy()
    subset = subset.sort_values("pr_auc_mean", ascending=False)
    for _, row in subset.iterrows():
        print(f"  {row['algorithm']:<22s} "
              f"{row['pr_auc_mean']:.4f}+/-{row['pr_auc_std']:.3f} "
              f"{row['pr_auc_lift_mean']:>6.2f}x "
              f"{row['f1_mean']:.4f}+/-{row['f1_std']:.3f} "
              f"{row['sensitivity_mean']:.4f}+/-{row['sensitivity_std']:.3f} "
              f"{row['specificity_mean']:.4f}+/-{row['specificity_std']:.3f} "
              f"{row['brier_mean']:.4f}+/-{row['brier_std']:.3f}")

results_file = reports_path / "m1_results.csv"
results_df.to_csv(results_file, index=False)
print(f"\nResults saved to: {results_file}")

# =============================================================================
# STEP 5: PRECISION-RECALL CURVES
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: PRECISION-RECALL CURVES")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    for model_name in ["LogisticRegression", "RandomForest", "XGBoost"]:
        key = (outcome_name, model_name)
        if key in all_fold_predictions:
            y_true, y_scores = all_fold_predictions[key]
            precisions, recalls, _ = precision_recall_curve(y_true, y_scores)
            pr_auc = average_precision_score(y_true, y_scores)
            lift = pr_auc / bl
            ax.plot(recalls, precisions,
                    label=f"{model_name} (PR-AUC={pr_auc:.4f}, lift={lift:.2f}x)",
                    linewidth=2)

    # Random baseline = horizontal line at y = positive prevalence
    ax.axhline(y=bl, color="k", linestyle="--", alpha=0.5,
               label=f"Random (PR-AUC={bl:.4f})")

    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curves -- {outcome_name.upper()} (M1 Baseline)\n"
                 f"Prevalence = {bl*100:.2f}%", fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)

    fig_file = figures_path / f"pr_m1_{outcome_name}.png"
    fig.savefig(fig_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig_file}")

# =============================================================================
# STEP 6: CONFUSION MATRICES (BEST MODEL BY PR-AUC, F1-OPTIMAL THRESHOLD)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 6: CONFUSION MATRICES (BEST MODEL BY PR-AUC)")
print("=" * 70)

for outcome_name in outcomes:
    subset = results_df[results_df["outcome"] == outcome_name]
    best_row = subset.loc[subset["pr_auc_mean"].idxmax()]
    best_model = best_row["algorithm"]

    key = (outcome_name, best_model)
    y_true, y_scores = all_fold_predictions[key]

    precisions, recalls, thresholds_pr = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = int(np.argmax(f1_scores))
    threshold = thresholds_pr[best_idx]
    y_pred = (y_scores >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"], ax=ax)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_title(f"Confusion Matrix -- {outcome_name.upper()}\n"
                 f"Best M1 Model: {best_model} (F1-optimal threshold={threshold:.3f})",
                 fontsize=12)

    fig_file = figures_path / f"confusion_m1_{outcome_name}.png"
    fig.savefig(fig_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig_file}")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY -- M1 BASELINE (PR-AUC PRIMARY)")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    subset = results_df[results_df["outcome"] == outcome_name]
    best_row = subset.loc[subset["pr_auc_mean"].idxmax()]
    print(f"\n  {outcome_name.upper()}:")
    print(f"    Random baseline PR-AUC: {bl:.4f}  (= {bl*100:.2f}% prevalence)")
    print(f"    Best algorithm:         {best_row['algorithm']}")
    print(f"    Best PR-AUC:            {best_row['pr_auc_mean']:.4f} +/- {best_row['pr_auc_std']:.4f}")
    print(f"    Lift over random:       {best_row['pr_auc_lift_mean']:.2f}x")
    print(f"    F1:                     {best_row['f1_mean']:.4f}")
    print(f"    Sensitivity:            {best_row['sensitivity_mean']:.4f}")
    print(f"    Specificity:            {best_row['specificity_mean']:.4f}")
    print(f"    Brier (calibration):    {best_row['brier_mean']:.4f}")

print(f"\nKey methodology:")
print(f"  - PR-AUC (Average Precision) is the PRIMARY metric (AUC-ROC removed)")
print(f"  - Baseline = positive class prevalence (random classifier)")
print(f"  - Lift = PR-AUC / baseline (how many times better than random)")
print(f"  - F1-optimal threshold (better than Youden's J for imbalanced)")
print(f"  - Brier score for calibration (lower is better)")

print(f"\nOutputs:")
print(f"  Results table:      {reports_path / 'm1_results.csv'}")
print(f"  PR curves:          {figures_path / 'pr_m1_*.png'}")
print(f"  Confusion matrices: {figures_path / 'confusion_m1_*.png'}")
print("\nNEXT: When you say 'go for M2', we add EPA air quality and run paired comparison.")
print("=" * 70)
