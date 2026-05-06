"""
12_run_models_m3_prauc.py -- M3 with hybrid strategy (default LR/RF, tuned XGB)
================================================================================

PURPOSE:
  Run M3 (M2 + Census ACS socioeconomic features) using the agreed strategy:
    - LogisticRegression: default config (no tuning)
    - RandomForest:       default config (no tuning)
    - XGBoost:            Optuna-tuned per tier
  Compare M3 paired against BOTH M1 and M2 using bootstrap PR-AUC test.

  Added Census ACS features (6):
    - median_hh_income
    - unemployment_pct
    - poverty_pct
    - pct_insured
    - median_age
    - pct_hispanic

INPUT:  data/final/analysis_ready.csv
        data/final/feature_sets.json
        reports/best_hyperparameters.json (cached XGB HP for M1, M2)
OUTPUT: reports/m3_results.csv
        reports/bootstrap_m1_vs_m3.csv
        reports/bootstrap_m2_vs_m3.csv
        reports/best_hyperparameters.json (updated with M3)
        reports/figures/pr_m3_*.png
        reports/figures/confusion_m3_*.png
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
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.modeling_utils import (
    default_logreg,
    default_rf,
    tune_xgb,
    build_xgb,
    paired_bootstrap_pr_auc,
    sig_label,
    fit_score_fold,
    summarize_fold_metrics,
    f1_optimal_threshold,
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

RANDOM_STATE = config["project"]["random_state"]
CV_FOLDS = config["modeling"]["cv_folds"]
N_TRIALS = 30
N_BOOTSTRAP = 5000
TUNE_INNER_FOLDS = 3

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

M1_features = feature_sets["M1"]
M2_features = feature_sets["M2"]
M3_features = feature_sets["M3"]
print(f"M1: {len(M1_features)} features")
print(f"M2: {len(M2_features)} features (added EPA: {sorted(set(M2_features)-set(M1_features))})")
print(f"M3: {len(M3_features)} features (added Census: {sorted(set(M3_features)-set(M2_features))})")

outcomes = {"diabetes": "diabetes_binary", "cvd": "cvd_binary"}
baselines = {}
for name, col in outcomes.items():
    baselines[name] = df.loc[df[col].notna(), col].mean()
    print(f"  {name.upper():10s} baseline PR-AUC = {baselines[name]:.4f} ({baselines[name]*100:.2f}%)")



# =============================================================================
# STEP 2: TUNE XGBOOST FOR M3 (M1, M2 reused from cache)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: XGBOOST TUNING (M3) -- M1/M2 reused from cache")
print("=" * 70)

hp_path = reports_path / "best_hyperparameters.json"
if hp_path.exists():
    with open(hp_path, "r") as f:
        existing_hp = json.load(f)
else:
    existing_hp = {}

tiers = {"M1": M1_features, "M2": M2_features, "M3": M3_features}
xgb_hp = {tier: {} for tier in tiers}

for tier in tiers:
    for outcome_name, outcome_col in outcomes.items():
        cached = (existing_hp.get(tier, {})
                  .get(outcome_name, {})
                  .get("XGBoost", None))
        if cached is not None:
            xgb_hp[tier][outcome_name] = cached
            print(f"  {tier} | {outcome_name:8s} | XGBoost: cached "
                  f"(PR-AUC={cached.get('tune_pr_auc', float('nan')):.4f})")
        else:
            valid = df[outcome_col].notna()
            Xf = df.loc[valid, tiers[tier]].values
            yf = df.loc[valid, outcome_col].values.astype(int)
            print(f"  {tier} | {outcome_name:8s} | XGBoost tuning ({N_TRIALS} trials)...",
                  end=" ", flush=True)
            params, best_score = tune_xgb(Xf, yf, RANDOM_STATE, N_TRIALS, TUNE_INNER_FOLDS)
            xgb_hp[tier][outcome_name] = {"params": params, "tune_pr_auc": best_score}
            print(f"-> best PR-AUC = {best_score:.4f}")

# Persist updated HP cache
out_hp = {}
for tier in tiers:
    out_hp[tier] = {}
    for outcome_name in outcomes:
        out_hp[tier][outcome_name] = {"XGBoost": xgb_hp[tier][outcome_name]}
with open(hp_path, "w") as f:
    json.dump(out_hp, f, indent=2, default=str)
print(f"\n  XGBoost HP saved to: {hp_path}")


# =============================================================================
# STEP 3: PAIRED 5-FOLD EVALUATION (M1, M2, M3 ON SAME FOLDS)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: PAIRED 5-FOLD CV EVALUATION (M1 + M2 + M3 on identical folds)")
print("=" * 70)

algos = ["LogisticRegression", "RandomForest", "XGBoost"]
all_results = []
paired_predictions = {}


def get_model(algo, tier, outcome_name):
    if algo == "LogisticRegression":
        return default_logreg(RANDOM_STATE)
    if algo == "RandomForest":
        return default_rf(RANDOM_STATE)
    if algo == "XGBoost":
        return build_xgb(xgb_hp[tier][outcome_name]["params"], RANDOM_STATE)
    raise ValueError(algo)


for outcome_name, outcome_col in outcomes.items():
    bl = baselines[outcome_name]
    print(f"\n  OUTCOME: {outcome_name.upper()}  (baseline PR-AUC = {bl:.4f})")

    valid = df[outcome_col].notna()
    df_v = df.loc[valid].copy()
    y = df_v[outcome_col].values.astype(int)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for algo in algos:
        print(f"\n    -- {algo} --")
        fold_metrics = {tier: defaultdict(list) for tier in tiers}
        agg_y, agg = [], {tier: [] for tier in tiers}

        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            y_tr, y_te = y[tr_idx], y[te_idx]
            for tier, feats in tiers.items():
                X = df_v[feats].values
                X_tr, X_te = X[tr_idx], X[te_idx]
                model, needs_scaling = get_model(algo, tier, outcome_name)
                y_prob, m = fit_score_fold(model, X_tr, X_te, y_tr, y_te, needs_scaling, bl)
                for k, v in m.items():
                    fold_metrics[tier][k].append(v)
                agg[tier].extend(y_prob)
            agg_y.extend(y_te)

            print(f"      Fold {fold_idx+1}: "
                  f"M1={fold_metrics['M1']['pr_auc'][-1]:.4f}  "
                  f"M2={fold_metrics['M2']['pr_auc'][-1]:.4f}  "
                  f"M3={fold_metrics['M3']['pr_auc'][-1]:.4f}  "
                  f"d3-1={fold_metrics['M3']['pr_auc'][-1] - fold_metrics['M1']['pr_auc'][-1]:+.4f}  "
                  f"d3-2={fold_metrics['M3']['pr_auc'][-1] - fold_metrics['M2']['pr_auc'][-1]:+.4f}")

        for tier in tiers:
            row = {"outcome": outcome_name, "model_tier": tier, "algorithm": algo,
                   "baseline_pr_auc": bl}
            row.update(summarize_fold_metrics(fold_metrics[tier]))
            all_results.append(row)

        paired_predictions[(outcome_name, algo)] = {
            "y": np.array(agg_y),
            "M1": np.array(agg["M1"]),
            "M2": np.array(agg["M2"]),
            "M3": np.array(agg["M3"]),
        }

results_df = pd.DataFrame(all_results)
m3_only = results_df[results_df["model_tier"] == "M3"].copy()
m3_path = reports_path / "m3_results.csv"
m3_only.to_csv(m3_path, index=False)
print(f"\n  M3 results saved to: {m3_path}")


# =============================================================================
# STEP 4: PAIRED BOOTSTRAP TESTS (M1 vs M3, M2 vs M3)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: PAIRED BOOTSTRAP TESTS (PR-AUC, two-sided)")
print("=" * 70)
print(f"  Bootstrap samples: {N_BOOTSTRAP}")


# M1 vs M3
print("\n  M1 vs M3 (cumulative effect of EPA + Census):")
boot_m1_m3 = []
for outcome_name in outcomes:
    for algo in algos:
        d = paired_predictions[(outcome_name, algo)]
        d_obs, pv, lo, hi = paired_bootstrap_pr_auc(d["y"], d["M1"], d["M3"],
                                                    n_boot=N_BOOTSTRAP, seed=RANDOM_STATE)
        sig = sig_label(pv)
        boot_m1_m3.append({"outcome": outcome_name, "algorithm": algo,
                           "delta_pr_auc": d_obs, "ci_lower_95": lo, "ci_upper_95": hi,
                           "p_value": pv, "significance": sig})
        print(f"    {outcome_name:8s} | {algo:<22s} "
              f"DeltaPR-AUC={d_obs:+.4f}  "
              f"95% CI=[{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  {sig}")

# M2 vs M3
print("\n  M2 vs M3 (incremental effect of Census ACS over EPA):")
boot_m2_m3 = []
for outcome_name in outcomes:
    for algo in algos:
        d = paired_predictions[(outcome_name, algo)]
        d_obs, pv, lo, hi = paired_bootstrap_pr_auc(d["y"], d["M2"], d["M3"],
                                                    n_boot=N_BOOTSTRAP, seed=RANDOM_STATE)
        sig = sig_label(pv)
        boot_m2_m3.append({"outcome": outcome_name, "algorithm": algo,
                           "delta_pr_auc": d_obs, "ci_lower_95": lo, "ci_upper_95": hi,
                           "p_value": pv, "significance": sig})
        print(f"    {outcome_name:8s} | {algo:<22s} "
              f"DeltaPR-AUC={d_obs:+.4f}  "
              f"95% CI=[{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  {sig}")

pd.DataFrame(boot_m1_m3).to_csv(reports_path / "bootstrap_m1_vs_m3.csv", index=False)
pd.DataFrame(boot_m2_m3).to_csv(reports_path / "bootstrap_m2_vs_m3.csv", index=False)
print(f"\n  Saved: reports/bootstrap_m1_vs_m3.csv")
print(f"  Saved: reports/bootstrap_m2_vs_m3.csv")


# =============================================================================
# STEP 5: PR CURVES + CONFUSION MATRICES
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: PR CURVES + CONFUSION MATRICES (M3)")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    for algo in algos:
        d = paired_predictions[(outcome_name, algo)]
        pr, rc, _ = precision_recall_curve(d["y"], d["M3"])
        ap = average_precision_score(d["y"], d["M3"])
        ax.plot(rc, pr, label=f"{algo} (PR-AUC={ap:.4f}, lift={ap/bl:.2f}x)", linewidth=2)
    ax.axhline(bl, color="k", linestyle="--", alpha=0.5, label=f"Random (PR-AUC={bl:.4f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves -- {outcome_name.upper()} (M3: M2 + Census ACS)\n"
                 f"Prevalence = {bl*100:.2f}%")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05]); ax.grid(True, alpha=0.3)
    f = figures_path / f"pr_m3_{outcome_name}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {f}")

for outcome_name in outcomes:
    subset = m3_only[m3_only["outcome"] == outcome_name]
    best_row = subset.loc[subset["pr_auc_mean"].idxmax()]
    best_algo = best_row["algorithm"]
    d = paired_predictions[(outcome_name, best_algo)]
    t = f1_optimal_threshold(d["y"], d["M3"])
    yp = (d["M3"] >= t).astype(int)
    cm = confusion_matrix(d["y"], yp, labels=[0, 1])
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"], ax=ax)
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    ax.set_title(f"Confusion Matrix -- {outcome_name.upper()}\n"
                 f"Best M3: {best_algo} (F1-optimal threshold={t:.3f})")
    f = figures_path / f"confusion_m3_{outcome_name}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {f}")


# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY -- M1 vs M2 vs M3 (PR-AUC)")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    print(f"\n  {outcome_name.upper()}  (random baseline PR-AUC = {bl:.4f})")
    print(f"  {'Algorithm':<22s} {'M1':>10s} {'M2':>10s} {'M3':>10s} "
          f"{'d3-1':>9s} {'p':>7s} {'d3-2':>9s} {'p':>7s}")
    print(f"  {'-'*92}")
    for algo in algos:
        m1 = results_df[(results_df.outcome == outcome_name)
                        & (results_df.model_tier == "M1")
                        & (results_df.algorithm == algo)].iloc[0]
        m2 = results_df[(results_df.outcome == outcome_name)
                        & (results_df.model_tier == "M2")
                        & (results_df.algorithm == algo)].iloc[0]
        m3 = results_df[(results_df.outcome == outcome_name)
                        & (results_df.model_tier == "M3")
                        & (results_df.algorithm == algo)].iloc[0]
        b13 = next(b for b in boot_m1_m3 if b["outcome"] == outcome_name and b["algorithm"] == algo)
        b23 = next(b for b in boot_m2_m3 if b["outcome"] == outcome_name and b["algorithm"] == algo)
        print(f"  {algo:<22s} "
              f"{m1.pr_auc_mean:.4f} "
              f"{m2.pr_auc_mean:.4f} "
              f"{m3.pr_auc_mean:.4f} "
              f"{b13['delta_pr_auc']:+.4f} "
              f"{b13['p_value']:>6.3f}{b13['significance']:>1s} "
              f"{b23['delta_pr_auc']:+.4f} "
              f"{b23['p_value']:>6.3f}{b23['significance']:>1s}")

print(f"\n  Outputs:")
print(f"    Results:              {m3_path}")
print(f"    Bootstrap M1 vs M3:   reports/bootstrap_m1_vs_m3.csv")
print(f"    Bootstrap M2 vs M3:   reports/bootstrap_m2_vs_m3.csv")
print(f"    Best XGB HP:          {hp_path}")
print(f"\n  NEXT: When you say 'go for M4', we add USDA food access features.")
print("=" * 70)
