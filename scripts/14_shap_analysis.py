"""
14_shap_analysis.py -- SHAP feature importance for best models
================================================================================

PURPOSE:
  Run SHAP (SHapley Additive exPlanations) analysis on the best XGBoost
  models to interpret which features drive predictions and how.

MODELS ANALYZED (best XGBoost per outcome + full M4 model):
  1. XGBoost M2 for DIABETES  -- peak performer (PR-AUC 0.4787)
  2. XGBoost M2 for CVD       -- peak performer (PR-AUC 0.3508)
  3. XGBoost M4 for DIABETES  -- full feature set (shows where everything ranks)
  4. XGBoost M4 for CVD       -- full feature set

WHAT SHAP TELLS US:
  - Global feature importance: mean |SHAP value| across all samples
  - Direction of effect: high feature value -> increase or decrease risk?
  - Interactions: where does each feature push predictions for each person?

OUTPUTS:
  reports/shap_importance.csv           Master importance table
  reports/figures/shap_bar_*.png        Bar plot (mean |SHAP|)
  reports/figures/shap_beeswarm_*.png   Summary/beeswarm plot
  reports/figures/shap_dep_*.png        Dependence plots for top env features
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.modeling_utils import build_xgb

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================
project_root = Path(__file__).resolve().parent.parent
with open(project_root / "config" / "config.yaml", "r") as f:
    config = yaml.safe_load(f)
with open(project_root / "data" / "final" / "feature_sets.json", "r") as f:
    feature_sets = json.load(f)
with open(project_root / "reports" / "best_hyperparameters.json", "r") as f:
    best_hp = json.load(f)

RANDOM_STATE = config["project"]["random_state"]

reports_path = project_root / "reports"
figures_path = reports_path / "figures"
figures_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# LOAD DATA
# =============================================================================
print("=" * 70)
print("STEP 1: LOAD DATA")
print("=" * 70)
df = pd.read_csv(project_root / "data" / "final" / "analysis_ready.csv")
print(f"Loaded: {len(df):,} rows x {len(df.columns)} columns")


# Friendly feature labels for plots
FEATURE_LABELS = {
    "_AGEG5YR": "Age (5yr group)",
    "SEXVAR": "Sex",
    "_RACE1": "Race",
    "_EDUCAG": "Education",
    "_INCOMG1": "Income",
    "MARITAL": "Marital status",
    "EMPLOY1": "Employment",
    "RENTHOM1": "Home ownership",
    "_SMOKER3": "Smoker status",
    "EXERANY2": "Any exercise",
    "_RFBING6": "Binge drinking",
    "SLEPTIM1": "Sleep hours",
    "drinks_per_month": "Drinks/month",
    "GENHLTH": "General health",
    "bmi": "BMI",
    "PHYSHLTH": "Phys unhealthy days",
    "MENTHLTH": "Mental unhealthy days",
    "_HLTHPLN": "Has health plan",
    "CHECKUP1": "Last checkup",
    "HAVARTH4": "Has arthritis",
    "CHCKDNY2": "Has kidney disease",
    "pm25_mean": "PM2.5 (regional)",
    "ozone_mean": "Ozone (regional)",
    "median_hh_income": "Median HH income",
    "unemployment_pct": "Unemployment %",
    "poverty_pct": "Poverty %",
    "pct_insured": "Insured %",
    "median_age": "Median age",
    "pct_hispanic": "Hispanic %",
    "pct_food_desert": "Food desert %",
    "avg_low_access_pct": "Low food access %",
}

ENV_FEATURES = {"pm25_mean", "ozone_mean", "median_hh_income", "unemployment_pct",
                "poverty_pct", "pct_insured", "median_age", "pct_hispanic",
                "pct_food_desert", "avg_low_access_pct"}


def run_shap(outcome_name, outcome_col, tier, friendly_label):
    """Train tuned XGBoost on 80/20 split, compute SHAP on test set, save plots."""
    print(f"\n{'='*70}")
    print(f"SHAP: {friendly_label}")
    print(f"{'='*70}")

    feats = feature_sets[tier]
    valid = df[outcome_col].notna()
    df_v = df.loc[valid].copy()
    X = df_v[feats].values
    y = df_v[outcome_col].values.astype(int)

    # 80/20 stratified split (use same RANDOM_STATE for reproducibility)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Train tuned XGBoost on full training set
    params = best_hp[tier][outcome_name]["XGBoost"]["params"]
    model, _ = build_xgb(params, RANDOM_STATE)
    model.fit(X_tr, y_tr)
    print(f"  Trained: {tier} XGBoost ({len(feats)} features, n_train={len(X_tr):,})")

    # Compute SHAP values on test set
    explainer = shap.TreeExplainer(model)
    # For binary classification with XGBClassifier, shap_values returns 2D array (n_samples, n_features)
    shap_values = explainer.shap_values(X_te)
    print(f"  SHAP values computed on test set (n={len(X_te):,})")

    # Get friendly labels
    feat_names = [FEATURE_LABELS.get(f, f) for f in feats]

    # ===== Bar plot (mean |SHAP|) =====
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feats,
        "label": feat_names,
        "mean_abs_shap": mean_abs_shap,
        "is_environmental": [f in ENV_FEATURES for f in feats],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance_df["rank"] = importance_df.index + 1

    print(f"\n  Top 10 features by mean |SHAP|:")
    for _, row in importance_df.head(10).iterrows():
        marker = " (ENV)" if row["is_environmental"] else ""
        print(f"    {row['rank']:2d}. {row['label']:<25s} |SHAP|={row['mean_abs_shap']:.4f}{marker}")

    # Bar plot
    n_show = min(20, len(feats))
    top_df = importance_df.head(n_show).iloc[::-1]  # reverse for top-down display
    fig, ax = plt.subplots(figsize=(10, max(6, n_show * 0.35)))
    colors = ["#C44E52" if env else "#4C72B0" for env in top_df["is_environmental"]]
    ax.barh(top_df["label"], top_df["mean_abs_shap"], color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP value| (impact on model output)")
    ax.set_title(f"SHAP Feature Importance -- {friendly_label}\n"
                 f"(red = environmental/socioeconomic, blue = individual)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    bar_file = figures_path / f"shap_bar_{outcome_name}_{tier}.png"
    fig.savefig(bar_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved bar plot: {bar_file}")

    # ===== Beeswarm plot =====
    fig = plt.figure(figsize=(10, max(6, n_show * 0.35)))
    shap.summary_plot(
        shap_values, X_te, feature_names=feat_names,
        max_display=n_show, show=False, plot_size=None,
    )
    fig.suptitle(f"SHAP Beeswarm -- {friendly_label}", fontsize=12, y=1.02)
    plt.tight_layout()
    bee_file = figures_path / f"shap_beeswarm_{outcome_name}_{tier}.png"
    fig.savefig(bee_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved beeswarm:  {bee_file}")

    # ===== Dependence plots for top environmental features =====
    env_in_model = [f for f in feats if f in ENV_FEATURES]
    if env_in_model:
        # Sort env features by importance, take top 4
        env_importance = importance_df[importance_df["is_environmental"]].head(4)
        for _, row in env_importance.iterrows():
            f = row["feature"]
            f_idx = feats.index(f)
            fig = plt.figure(figsize=(8, 5))
            shap.dependence_plot(
                f_idx, shap_values, X_te, feature_names=feat_names,
                show=False, ax=plt.gca(),
            )
            plt.title(f"SHAP Dependence: {row['label']} -- {friendly_label}")
            plt.tight_layout()
            dep_file = figures_path / f"shap_dep_{outcome_name}_{tier}_{f}.png"
            plt.savefig(dep_file, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  Saved dependence: {dep_file}")

    return importance_df.assign(outcome=outcome_name, tier=tier, friendly=friendly_label)


# =============================================================================
# RUN SHAP FOR FOUR (OUTCOME, TIER) COMBINATIONS
# =============================================================================
all_importance = []

# 1. Diabetes M2 (peak performer)
all_importance.append(run_shap(
    "diabetes", "diabetes_binary", "M2",
    "Diabetes -- M2 XGBoost (peak: PR-AUC 0.4787)"
))

# 2. CVD M2 (peak performer + headline finding)
all_importance.append(run_shap(
    "cvd", "cvd_binary", "M2",
    "CVD -- M2 XGBoost (peak: PR-AUC 0.3508, +0.025 vs M1, p<0.0001)"
))

# 3. Diabetes M4 (full feature set, shows where env features rank)
all_importance.append(run_shap(
    "diabetes", "diabetes_binary", "M4",
    "Diabetes -- M4 XGBoost (all 31 features)"
))

# 4. CVD M4 (full feature set)
all_importance.append(run_shap(
    "cvd", "cvd_binary", "M4",
    "CVD -- M4 XGBoost (all 31 features)"
))

# Combine and save importance table
combined = pd.concat(all_importance, ignore_index=True)
out_csv = reports_path / "shap_importance.csv"
combined.to_csv(out_csv, index=False)
print(f"\n{'='*70}")
print(f"FULL IMPORTANCE TABLE saved to: {out_csv}")
print(f"{'='*70}")

# =============================================================================
# CROSS-MODEL ENVIRONMENTAL FEATURE COMPARISON
# =============================================================================
print(f"\n{'='*70}")
print(f"ENVIRONMENTAL FEATURE RANKING ACROSS MODELS")
print(f"{'='*70}")

env_only = combined[combined["is_environmental"]].copy()
for outcome_name in ["diabetes", "cvd"]:
    print(f"\n  {outcome_name.upper()}:")
    for tier in ["M2", "M4"]:
        sub = env_only[(env_only.outcome == outcome_name) & (env_only.tier == tier)]
        if len(sub) == 0:
            continue
        print(f"    {tier} (rank/total):")
        for _, row in sub.sort_values("rank").iterrows():
            total = combined[(combined.outcome == outcome_name)
                             & (combined.tier == tier)]["rank"].max()
            print(f"      #{int(row['rank']):2d}/{int(total):2d} {row['label']:<25s} "
                  f"|SHAP|={row['mean_abs_shap']:.4f}")

print(f"\n  All SHAP outputs:")
print(f"    Importance table:    {out_csv}")
print(f"    Bar plots:           reports/figures/shap_bar_*.png")
print(f"    Beeswarm plots:      reports/figures/shap_beeswarm_*.png")
print(f"    Dependence plots:    reports/figures/shap_dep_*.png")
print(f"\n  NEXT: Sensitivity analysis (alcohol correction at 1.0x, 1.5x, 2.0x)")
print("=" * 70)
