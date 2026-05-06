"""
17_sensitivity_drop_alcohol.py -- Does alcohol contribute predictive value?
================================================================================

PURPOSE:
  The previous sensitivity analysis (16_sensitivity_alcohol.py) showed that
  scaling drinks_per_month by any constant has zero effect on predictions
  (tree invariance + LogReg standardization). This script asks the more
  meaningful question:

    "Does alcohol consumption contribute predictive value AT ALL?"

  We run two complementary tests:
    Variant A: M1 with drinks_per_month + binge drinking (current)
    Variant B: M1 WITHOUT alcohol features (drinks_per_month, _RFBING6 dropped)

  Compared against M1 baseline using paired bootstrap to determine if
  alcohol features add statistically significant predictive value.

METHODOLOGY:
  - 5-fold stratified CV (same fold seed as M1-M4 evaluation)
  - Default LR/RF + tuned XGBoost (using cached M1 HP -- intentional, isolates
    the feature-drop effect from re-tuning variance)
  - Paired bootstrap on aggregated test predictions

INPUT:
  data/final/analysis_ready.csv
  reports/best_hyperparameters.json (M1 XGB HP from 1.5x baseline)

OUTPUT:
  reports/sensitivity_drop_alcohol.csv
  reports/sensitivity_drop_alcohol_bootstrap.csv
  reports/figures/sensitivity_drop_alcohol.png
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

# =============================================================================
# DATA + FEATURE SETS
# =============================================================================
print("=" * 70)
print("STEP 1: LOAD DATA AND DEFINE VARIANTS")
print("=" * 70)
df = pd.read_csv(project_root / "data" / "final" / "analysis_ready.csv")

M1_with_alcohol = feature_sets["M1"]
ALCOHOL_FEATURES = ["drinks_per_month", "_RFBING6"]
M1_no_alcohol = [f for f in M1_with_alcohol if f not in ALCOHOL_FEATURES]

print(f"  M1 with alcohol:    {len(M1_with_alcohol)} features (includes drinks_per_month, _RFBING6)")
print(f"  M1 without alcohol: {len(M1_no_alcohol)} features (alcohol dropped)")

outcomes = {"diabetes": "diabetes_binary", "cvd": "cvd_binary"}
baselines = {}
for name, col in outcomes.items():
    baselines[name] = df.loc[df[col].notna(), col].mean()
    print(f"  {name.upper():10s} baseline PR-AUC = {baselines[name]:.4f}")


def get_model(algo, outcome_name):
    if algo == "LogisticRegression":
        return default_logreg(RANDOM_STATE)
    if algo == "RandomForest":
        return default_rf(RANDOM_STATE)
    if algo == "XGBoost":
        return build_xgb(best_hp["M1"][outcome_name]["XGBoost"]["params"], RANDOM_STATE)
    raise ValueError(algo)


# =============================================================================
# STEP 2: PAIRED 5-FOLD CV (with-alcohol vs no-alcohol)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: PAIRED 5-FOLD CV (with vs without alcohol features)")
print("=" * 70)

algos = ["LogisticRegression", "RandomForest", "XGBoost"]
variants = {
    "with_alcohol": M1_with_alcohol,
    "no_alcohol":   M1_no_alcohol,
}

all_results = []
predictions = {}

for outcome_name, outcome_col in outcomes.items():
    bl = baselines[outcome_name]
    print(f"\n  OUTCOME: {outcome_name.upper()}  (baseline = {bl:.4f})")

    valid = df[outcome_col].notna()
    df_v = df.loc[valid].copy()
    y = df_v[outcome_col].values.astype(int)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for algo in algos:
        fold_metrics = {variant: defaultdict(list) for variant in variants}
        agg_y = []
        agg = {variant: [] for variant in variants}

        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            y_tr, y_te = y[tr_idx], y[te_idx]
            for variant, feats in variants.items():
                X = df_v[feats].values
                X_tr, X_te = X[tr_idx], X[te_idx]
                model, needs_scaling = get_model(algo, outcome_name)
                # baseline_pr_auc is irrelevant here (lift not reported); use 1.0.
                y_prob, m = fit_score_fold(model, X_tr, X_te, y_tr, y_te, needs_scaling, 1.0)
                fold_metrics[variant]["pr_auc"].append(m["pr_auc"])
                agg[variant].extend(y_prob)
            agg_y.extend(y_te)

        for variant in variants:
            row = {"outcome": outcome_name, "algorithm": algo, "variant": variant,
                   "n_features": len(variants[variant])}
            row.update(summarize_fold_metrics(fold_metrics[variant]))
            all_results.append(row)
            predictions[(outcome_name, algo, variant)] = (np.array(agg_y), np.array(agg[variant]))

        wa = next(r for r in all_results if r["outcome"] == outcome_name
                  and r["algorithm"] == algo and r["variant"] == "with_alcohol")
        na = next(r for r in all_results if r["outcome"] == outcome_name
                  and r["algorithm"] == algo and r["variant"] == "no_alcohol")
        print(f"    {algo:<22s} with={wa['pr_auc_mean']:.4f}+/-{wa['pr_auc_std']:.3f}  "
              f"no_alc={na['pr_auc_mean']:.4f}+/-{na['pr_auc_std']:.3f}  "
              f"delta={wa['pr_auc_mean']-na['pr_auc_mean']:+.4f}")

results_df = pd.DataFrame(all_results)
results_df.to_csv(reports_path / "sensitivity_drop_alcohol.csv", index=False)
print(f"\n  Results saved to: reports/sensitivity_drop_alcohol.csv")


# =============================================================================
# STEP 3: PAIRED BOOTSTRAP TEST (with vs without alcohol)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: PAIRED BOOTSTRAP (with_alcohol vs no_alcohol)")
print("=" * 70)


bootstrap_rows = []
for outcome_name in outcomes:
    print(f"\n  {outcome_name.upper()}:")
    for algo in algos:
        y, p_no = predictions[(outcome_name, algo, "no_alcohol")]
        _, p_with = predictions[(outcome_name, algo, "with_alcohol")]
        # Direction: positive delta => alcohol features help
        d_obs, pv, lo, hi = paired_bootstrap_pr_auc(
            y, p_no, p_with, n_boot=N_BOOTSTRAP, seed=RANDOM_STATE,
        )
        sig = sig_label(pv)
        bootstrap_rows.append({
            "outcome": outcome_name, "algorithm": algo,
            "delta_pr_auc_with_minus_without": d_obs,
            "ci_lower_95": lo, "ci_upper_95": hi,
            "p_value": pv, "significance": sig,
        })
        print(f"    {algo:<22s} alcohol contribution = {d_obs:+.4f}  "
              f"95% CI=[{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  {sig}")

boot_df = pd.DataFrame(bootstrap_rows)
boot_df.to_csv(reports_path / "sensitivity_drop_alcohol_bootstrap.csv", index=False)


# =============================================================================
# STEP 4: PLOT
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: PLOT")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
for ax, outcome_name in zip(axes, outcomes):
    bl = baselines[outcome_name]
    sub = results_df[results_df.outcome == outcome_name].copy()
    algos_x = list(algos)
    width = 0.35
    x = np.arange(len(algos_x))
    with_vals = [sub[(sub.algorithm == a) & (sub.variant == "with_alcohol")].iloc[0].pr_auc_mean
                 for a in algos_x]
    with_stds = [sub[(sub.algorithm == a) & (sub.variant == "with_alcohol")].iloc[0].pr_auc_std
                 for a in algos_x]
    no_vals = [sub[(sub.algorithm == a) & (sub.variant == "no_alcohol")].iloc[0].pr_auc_mean
               for a in algos_x]
    no_stds = [sub[(sub.algorithm == a) & (sub.variant == "no_alcohol")].iloc[0].pr_auc_std
               for a in algos_x]

    ax.bar(x - width/2, with_vals, width, yerr=with_stds, capsize=4,
           label="With alcohol", color="#4C72B0", edgecolor="black", linewidth=0.5)
    ax.bar(x + width/2, no_vals, width, yerr=no_stds, capsize=4,
           label="Without alcohol", color="#C44E52", edgecolor="black", linewidth=0.5)
    ax.axhline(bl, color="k", linestyle="--", alpha=0.5, label=f"Random = {bl:.4f}")

    # Annotate each pair with delta and significance
    for i, a in enumerate(algos_x):
        b = next(bb for bb in bootstrap_rows
                 if bb["outcome"] == outcome_name and bb["algorithm"] == a)
        delta = b["delta_pr_auc_with_minus_without"]
        sig = b["significance"]
        ymax = max(with_vals[i] + with_stds[i], no_vals[i] + no_stds[i]) + 0.01
        ax.annotate(f"Δ={delta:+.4f}\n({sig})",
                    (x[i], ymax), ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(algos_x, rotation=15)
    ax.set_ylabel("PR-AUC")
    ax.set_title(f"{outcome_name.upper()} -- Alcohol contribution\n"
                 f"(baseline PR-AUC = {bl:.4f})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

plt.tight_layout()
f = figures_path / "sensitivity_drop_alcohol.png"
fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved: {f}")


# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY -- ALCOHOL FEATURE CONTRIBUTION")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    print(f"\n  {outcome_name.upper()}  (baseline = {bl:.4f})")
    print(f"  {'Algorithm':<22s} {'M1 with alc':>14s} {'M1 no alc':>14s} "
          f"{'Delta':>8s} {'p':>8s}")
    print(f"  {'-'*72}")
    for algo in algos:
        wa = results_df[(results_df.outcome == outcome_name)
                        & (results_df.algorithm == algo)
                        & (results_df.variant == "with_alcohol")].iloc[0]
        na = results_df[(results_df.outcome == outcome_name)
                        & (results_df.algorithm == algo)
                        & (results_df.variant == "no_alcohol")].iloc[0]
        b = next(bb for bb in bootstrap_rows
                 if bb["outcome"] == outcome_name and bb["algorithm"] == algo)
        sig = b["significance"]
        print(f"  {algo:<22s} "
              f"{wa.pr_auc_mean:.4f}+/-{wa.pr_auc_std:.3f} "
              f"{na.pr_auc_mean:.4f}+/-{na.pr_auc_std:.3f} "
              f"{b['delta_pr_auc_with_minus_without']:+.4f} "
              f"{b['p_value']:>5.3f}{sig if sig!='ns' else ''}")

print(f"\n  Outputs:")
print(f"    Results:    reports/sensitivity_drop_alcohol.csv")
print(f"    Bootstrap:  reports/sensitivity_drop_alcohol_bootstrap.csv")
print(f"    Plot:       reports/figures/sensitivity_drop_alcohol.png")
print("=" * 70)
