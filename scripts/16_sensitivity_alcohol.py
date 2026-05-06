"""
16_sensitivity_alcohol.py -- Sensitivity analysis on alcohol correction factor
================================================================================

PURPOSE:
  Test whether the project's findings are robust to the choice of alcohol
  underreporting correction factor. The primary analysis used 1.5x (Stockwell
  et al., 2004); we re-run the full nested model evaluation with 1.0x (no
  correction) and 2.0x (more aggressive) to verify that:
    (a) The M1->M4 PR-AUC progression is stable
    (b) The headline finding (XGB CVD M2 = +0.025 vs M1, p<0.0001) holds
    (c) Drinks_per_month feature behavior is consistent

METHODOLOGY:
  - Recompute drinks_per_month = drinks_per_month_raw * c for c in {1.0, 1.5, 2.0}
  - For each correction:
    - Run 5-fold paired CV with all 3 algos and all 4 tiers (M1-M4)
    - Use CACHED XGBoost HP from the 1.5x baseline (intentional -- isolates
      the alcohol-correction effect from re-tuning variance)
    - Default config for LogReg and RandomForest
    - Paired bootstrap (M1 vs M2, M1 vs M4) for XGBoost (where the headline finding lives)

INPUT:
  data/final/analysis_ready.csv (uses drinks_per_month_raw column)
  data/final/feature_sets.json
  reports/best_hyperparameters.json (M1-M4 XGB HP from 1.5x baseline)

OUTPUT:
  reports/sensitivity_alcohol_results.csv
  reports/sensitivity_alcohol_bootstrap.csv
  reports/figures/sensitivity_alcohol_*.png
"""

import json
import sys
import warnings
import yaml
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.modeling_utils import (
    default_logreg,
    default_rf,
    build_xgb,
    paired_bootstrap_pr_auc,
    sig_label,
    fit_score_fold,
    summarize_fold_metrics,
)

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
CV_FOLDS = config["modeling"]["cv_folds"]
N_BOOTSTRAP = 5000

reports_path = project_root / "reports"
figures_path = reports_path / "figures"
figures_path.mkdir(parents=True, exist_ok=True)

CORRECTION_FACTORS = [1.0, 1.5, 2.0]

# =============================================================================
# LOAD DATA
# =============================================================================
print("=" * 70)
print("STEP 1: LOAD DATA")
print("=" * 70)
df_master = pd.read_csv(project_root / "data" / "final" / "analysis_ready.csv")
print(f"Loaded: {len(df_master):,} rows x {len(df_master.columns)} columns")
print(f"  drinks_per_month_raw range:  {df_master['drinks_per_month_raw'].min():.2f} - "
      f"{df_master['drinks_per_month_raw'].max():.2f}")
print(f"  drinks_per_month (1.5x) range: {df_master['drinks_per_month'].min():.2f} - "
      f"{df_master['drinks_per_month'].max():.2f}")
print(f"  Zero count: {(df_master['drinks_per_month_raw']==0).sum()} of {len(df_master)}")

outcomes = {"diabetes": "diabetes_binary", "cvd": "cvd_binary"}
baselines = {}
for name, col in outcomes.items():
    baselines[name] = df_master.loc[df_master[col].notna(), col].mean()
    print(f"  {name.upper():10s} baseline PR-AUC = {baselines[name]:.4f}")


def get_model(algo, tier, outcome_name):
    if algo == "LogisticRegression":
        return default_logreg(RANDOM_STATE)
    if algo == "RandomForest":
        return default_rf(RANDOM_STATE)
    if algo == "XGBoost":
        return build_xgb(best_hp[tier][outcome_name]["XGBoost"]["params"], RANDOM_STATE)
    raise ValueError(algo)


# =============================================================================
# STEP 2: FOR EACH CORRECTION FACTOR -- PAIRED 5-FOLD CV
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: PAIRED 5-FOLD CV ACROSS THREE CORRECTION FACTORS")
print("=" * 70)

algos = ["LogisticRegression", "RandomForest", "XGBoost"]
tiers = {"M1": feature_sets["M1"], "M2": feature_sets["M2"],
         "M3": feature_sets["M3"], "M4": feature_sets["M4"]}

all_results = []
all_predictions = {}  # (correction, outcome, algo, tier) -> aggregated y/preds

for c in CORRECTION_FACTORS:
    print(f"\n  --- Correction factor: {c}x ---")
    df = df_master.copy()
    # Replace drinks_per_month with the correction factor applied
    df["drinks_per_month"] = df["drinks_per_month_raw"] * c
    print(f"    drinks_per_month range: {df['drinks_per_month'].min():.2f} - "
          f"{df['drinks_per_month'].max():.2f}  (mean nonzero = "
          f"{df.loc[df['drinks_per_month']>0, 'drinks_per_month'].mean():.2f})")

    for outcome_name, outcome_col in outcomes.items():
        bl = baselines[outcome_name]
        valid = df[outcome_col].notna()
        df_v = df.loc[valid].copy()
        y = df_v[outcome_col].values.astype(int)
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

        for algo in algos:
            fold_metrics = {tier: defaultdict(list) for tier in tiers}
            agg_y = []
            agg_preds = {tier: [] for tier in tiers}

            for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
                y_tr, y_te = y[tr_idx], y[te_idx]
                for tier, feats in tiers.items():
                    X = df_v[feats].values
                    X_tr, X_te = X[tr_idx], X[te_idx]
                    model, needs_scaling = get_model(algo, tier, outcome_name)
                    y_prob, m = fit_score_fold(model, X_tr, X_te, y_tr, y_te, needs_scaling, bl)
                    # Keep only the subset reported in the sensitivity CSV.
                    for k in ("pr_auc", "sensitivity", "specificity", "brier"):
                        fold_metrics[tier][k].append(m[k])
                    agg_preds[tier].extend(y_prob)
                agg_y.extend(y_te)

            for tier in tiers:
                row = {"correction": c, "outcome": outcome_name,
                       "model_tier": tier, "algorithm": algo,
                       "baseline_pr_auc": bl, "n_features": len(tiers[tier])}
                row.update(summarize_fold_metrics(fold_metrics[tier]))
                all_results.append(row)
                all_predictions[(c, outcome_name, algo, tier)] = (
                    np.array(agg_y), np.array(agg_preds[tier])
                )

            # Print summary line
            pr_means = [np.mean(fold_metrics[tier]["pr_auc"]) for tier in tiers]
            print(f"    {outcome_name:8s} | {algo:<22s} "
                  f"M1={pr_means[0]:.4f} M2={pr_means[1]:.4f} "
                  f"M3={pr_means[2]:.4f} M4={pr_means[3]:.4f}")

results_df = pd.DataFrame(all_results)
results_df.to_csv(reports_path / "sensitivity_alcohol_results.csv", index=False)
print(f"\n  Results saved to: reports/sensitivity_alcohol_results.csv")


# =============================================================================
# STEP 3: PAIRED BOOTSTRAP (XGBoost: M1 vs M2, M1 vs M4) FOR EACH CORRECTION
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: PAIRED BOOTSTRAP (XGBoost only -- where the headline finding lives)")
print("=" * 70)


bootstrap_rows = []
for c in CORRECTION_FACTORS:
    print(f"\n  Correction = {c}x:")
    for outcome_name in outcomes:
        for base, target, label in [("M1", "M2", "M1->M2 (EPA effect)"),
                                     ("M1", "M4", "M1->M4 (cumulative)")]:
            y, p1 = all_predictions[(c, outcome_name, "XGBoost", base)]
            _, p2 = all_predictions[(c, outcome_name, "XGBoost", target)]
            d_obs, pv, lo, hi = paired_bootstrap_pr_auc(
                y, p1, p2, n_boot=N_BOOTSTRAP, seed=RANDOM_STATE,
            )
            sig = sig_label(pv)
            bootstrap_rows.append({
                "correction": c, "outcome": outcome_name, "comparison": label,
                "delta_pr_auc": d_obs, "ci_lower_95": lo, "ci_upper_95": hi,
                "p_value": pv, "significance": sig,
            })
            print(f"    {outcome_name:8s} | {label:<24s} "
                  f"DeltaPR-AUC={d_obs:+.4f}  "
                  f"95% CI=[{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  {sig}")

boot_df = pd.DataFrame(bootstrap_rows)
boot_df.to_csv(reports_path / "sensitivity_alcohol_bootstrap.csv", index=False)
print(f"\n  Bootstrap saved to: reports/sensitivity_alcohol_bootstrap.csv")


# =============================================================================
# STEP 4: SENSITIVITY VISUALIZATION
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: SENSITIVITY PLOTS")
print("=" * 70)

# Plot 1: PR-AUC vs correction factor for each (outcome, algo, tier)
for outcome_name in outcomes:
    bl = baselines[outcome_name]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, algo in zip(axes, algos):
        for tier in tiers:
            sub = results_df[(results_df.outcome == outcome_name)
                             & (results_df.algorithm == algo)
                             & (results_df.model_tier == tier)].sort_values("correction")
            ax.errorbar(sub["correction"], sub["pr_auc_mean"], yerr=sub["pr_auc_std"],
                        fmt="o-", capsize=4, linewidth=2, label=tier)
        ax.axhline(bl, color="k", linestyle="--", alpha=0.4, linewidth=1)
        ax.set_xticks(CORRECTION_FACTORS)
        ax.set_xticklabels([f"{c}x" for c in CORRECTION_FACTORS])
        ax.set_xlabel("Alcohol correction factor")
        if ax is axes[0]:
            ax.set_ylabel("PR-AUC (mean +/- std)")
        ax.set_title(f"{algo}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Sensitivity to alcohol correction -- {outcome_name.upper()}\n"
                 f"(baseline PR-AUC = {bl:.4f})", fontsize=12)
    plt.tight_layout()
    f = figures_path / f"sensitivity_alcohol_{outcome_name}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {f}")


# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY -- SENSITIVITY TO ALCOHOL CORRECTION")
print("=" * 70)

# Headline table: XGBoost only, all tiers, all corrections
print("\n  XGBoost PR-AUC by correction factor:")
for outcome_name in outcomes:
    bl = baselines[outcome_name]
    print(f"\n  {outcome_name.upper()}  (baseline PR-AUC = {bl:.4f})")
    print(f"  {'Correction':<12s} {'M1':>10s} {'M2':>10s} {'M3':>10s} {'M4':>10s} "
          f"{'M2-M1':>9s} {'p':>7s} {'M4-M1':>9s} {'p':>7s}")
    print(f"  {'-'*94}")
    for c in CORRECTION_FACTORS:
        rows = {tier: results_df[(results_df.correction == c)
                                  & (results_df.outcome == outcome_name)
                                  & (results_df.algorithm == "XGBoost")
                                  & (results_df.model_tier == tier)].iloc[0]
                for tier in ["M1", "M2", "M3", "M4"]}
        b12 = next(b for b in bootstrap_rows
                   if b["correction"] == c and b["outcome"] == outcome_name
                   and b["comparison"] == "M1->M2 (EPA effect)")
        b14 = next(b for b in bootstrap_rows
                   if b["correction"] == c and b["outcome"] == outcome_name
                   and b["comparison"] == "M1->M4 (cumulative)")
        print(f"  {str(c)+'x':<12s} "
              f"{rows['M1'].pr_auc_mean:.4f} "
              f"{rows['M2'].pr_auc_mean:.4f} "
              f"{rows['M3'].pr_auc_mean:.4f} "
              f"{rows['M4'].pr_auc_mean:.4f} "
              f"{b12['delta_pr_auc']:+.4f} "
              f"{b12['p_value']:>5.3f}{b12['significance'] if b12['significance']!='ns' else ' '} "
              f"{b14['delta_pr_auc']:+.4f} "
              f"{b14['p_value']:>5.3f}{b14['significance'] if b14['significance']!='ns' else ' '}")

# Stability check
print("\n  Stability check (max - min PR-AUC across corrections):")
for outcome_name in outcomes:
    print(f"\n  {outcome_name.upper()}:")
    for tier in tiers:
        for algo in algos:
            sub = results_df[(results_df.outcome == outcome_name)
                             & (results_df.algorithm == algo)
                             & (results_df.model_tier == tier)]
            range_ = sub["pr_auc_mean"].max() - sub["pr_auc_mean"].min()
            print(f"    {tier} | {algo:<22s} range = {range_:.4f}")

print(f"\n  Outputs:")
print(f"    Results:       reports/sensitivity_alcohol_results.csv")
print(f"    Bootstrap:     reports/sensitivity_alcohol_bootstrap.csv")
print(f"    Plots:         reports/figures/sensitivity_alcohol_*.png")
print("=" * 70)
