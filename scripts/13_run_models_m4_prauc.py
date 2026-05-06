"""
13_run_models_m4_prauc.py -- M4 (final tier) with hybrid strategy
================================================================================

PURPOSE:
  Run M4 (M3 + USDA food access features) with:
    - LogisticRegression: default config (no tuning)
    - RandomForest:       default config (no tuning)
    - XGBoost:            Optuna-tuned per tier
  Compare M4 paired against M1, M2, AND M3 with bootstrap PR-AUC tests.
  Produce the full M1 -> M2 -> M3 -> M4 progression table.

  Added USDA features (2):
    - pct_food_desert       (% of population in food deserts)
    - avg_low_access_pct    (avg % low food access in the region)

INPUT:  data/final/analysis_ready.csv
        data/final/feature_sets.json
        reports/best_hyperparameters.json (M1, M2, M3 XGB cached)
OUTPUT: reports/m4_results.csv
        reports/bootstrap_m1_vs_m4.csv
        reports/bootstrap_m2_vs_m4.csv
        reports/bootstrap_m3_vs_m4.csv
        reports/full_progression.csv          (all tiers, all algos, all metrics)
        reports/best_hyperparameters.json     (updated with M4)
        reports/figures/pr_m4_*.png
        reports/figures/confusion_m4_*.png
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
M4_features = feature_sets["M4"]
print(f"M1: {len(M1_features)} (BRFSS individual)")
print(f"M2: {len(M2_features)} (+EPA: {sorted(set(M2_features)-set(M1_features))})")
print(f"M3: {len(M3_features)} (+Census: {sorted(set(M3_features)-set(M2_features))})")
print(f"M4: {len(M4_features)} (+USDA: {sorted(set(M4_features)-set(M3_features))})")

outcomes = {"diabetes": "diabetes_binary", "cvd": "cvd_binary"}
baselines = {}
for name, col in outcomes.items():
    baselines[name] = df.loc[df[col].notna(), col].mean()
    print(f"  {name.upper():10s} baseline PR-AUC = {baselines[name]:.4f} ({baselines[name]*100:.2f}%)")




# =============================================================================
# STEP 2: TUNE XGBOOST FOR M4 (M1, M2, M3 reused from cache)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: XGBOOST TUNING (M4) -- M1/M2/M3 reused from cache")
print("=" * 70)

hp_path = reports_path / "best_hyperparameters.json"
if hp_path.exists():
    with open(hp_path, "r") as f:
        existing_hp = json.load(f)
else:
    existing_hp = {}

tiers = {"M1": M1_features, "M2": M2_features, "M3": M3_features, "M4": M4_features}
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

# Persist
out_hp = {}
for tier in tiers:
    out_hp[tier] = {}
    for outcome_name in outcomes:
        out_hp[tier][outcome_name] = {"XGBoost": xgb_hp[tier][outcome_name]}
with open(hp_path, "w") as f:
    json.dump(out_hp, f, indent=2, default=str)
print(f"\n  XGBoost HP saved to: {hp_path}")


# =============================================================================
# STEP 3: PAIRED 5-FOLD EVALUATION (ALL FOUR TIERS ON SAME FOLDS)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: PAIRED 5-FOLD CV EVALUATION (M1 + M2 + M3 + M4 on identical folds)")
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
                  f"M4={fold_metrics['M4']['pr_auc'][-1]:.4f}")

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
            "M4": np.array(agg["M4"]),
        }

results_df = pd.DataFrame(all_results)

# Save M4-only results + full progression
m4_only = results_df[results_df["model_tier"] == "M4"].copy()
m4_path = reports_path / "m4_results.csv"
m4_only.to_csv(m4_path, index=False)
print(f"\n  M4 results saved to: {m4_path}")

full_path = reports_path / "full_progression.csv"
results_df.to_csv(full_path, index=False)
print(f"  Full progression (M1-M4) saved to: {full_path}")


# =============================================================================
# STEP 4: PAIRED BOOTSTRAP TESTS (M1 vs M4, M2 vs M4, M3 vs M4)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: PAIRED BOOTSTRAP TESTS (PR-AUC, two-sided)")
print("=" * 70)
print(f"  Bootstrap samples: {N_BOOTSTRAP}")


def run_bootstrap(label, base_tier, target_tier):
    rows = []
    print(f"\n  {label}:")
    for outcome_name in outcomes:
        for algo in algos:
            d = paired_predictions[(outcome_name, algo)]
            d_obs, pv, lo, hi = paired_bootstrap_pr_auc(
                d["y"], d[base_tier], d[target_tier],
                n_boot=N_BOOTSTRAP, seed=RANDOM_STATE,
            )
            sig = sig_label(pv)
            rows.append({
                "outcome": outcome_name, "algorithm": algo,
                "delta_pr_auc": d_obs, "ci_lower_95": lo, "ci_upper_95": hi,
                "p_value": pv, "significance": sig,
            })
            print(f"    {outcome_name:8s} | {algo:<22s} "
                  f"DeltaPR-AUC={d_obs:+.4f}  "
                  f"95% CI=[{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  {sig}")
    return rows


boot_m1_m4 = run_bootstrap("M1 vs M4 (cumulative effect of all environmental layers)", "M1", "M4")
boot_m2_m4 = run_bootstrap("M2 vs M4 (incremental effect over EPA)", "M2", "M4")
boot_m3_m4 = run_bootstrap("M3 vs M4 (incremental effect of USDA food access)", "M3", "M4")

pd.DataFrame(boot_m1_m4).to_csv(reports_path / "bootstrap_m1_vs_m4.csv", index=False)
pd.DataFrame(boot_m2_m4).to_csv(reports_path / "bootstrap_m2_vs_m4.csv", index=False)
pd.DataFrame(boot_m3_m4).to_csv(reports_path / "bootstrap_m3_vs_m4.csv", index=False)
print(f"\n  Saved: reports/bootstrap_m{{1,2,3}}_vs_m4.csv")


# =============================================================================
# STEP 5: PR CURVES + CONFUSION MATRICES (M4)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: PR CURVES + CONFUSION MATRICES (M4)")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    for algo in algos:
        d = paired_predictions[(outcome_name, algo)]
        pr, rc, _ = precision_recall_curve(d["y"], d["M4"])
        ap = average_precision_score(d["y"], d["M4"])
        ax.plot(rc, pr, label=f"{algo} (PR-AUC={ap:.4f}, lift={ap/bl:.2f}x)", linewidth=2)
    ax.axhline(bl, color="k", linestyle="--", alpha=0.5, label=f"Random (PR-AUC={bl:.4f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves -- {outcome_name.upper()} (M4: full feature set)\n"
                 f"Prevalence = {bl*100:.2f}%")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05]); ax.grid(True, alpha=0.3)
    f = figures_path / f"pr_m4_{outcome_name}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {f}")

for outcome_name in outcomes:
    subset = m4_only[m4_only["outcome"] == outcome_name]
    best_row = subset.loc[subset["pr_auc_mean"].idxmax()]
    best_algo = best_row["algorithm"]
    d = paired_predictions[(outcome_name, best_algo)]
    t = f1_optimal_threshold(d["y"], d["M4"])
    yp = (d["M4"] >= t).astype(int)
    cm = confusion_matrix(d["y"], yp, labels=[0, 1])
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"], ax=ax)
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    ax.set_title(f"Confusion Matrix -- {outcome_name.upper()}\n"
                 f"Best M4: {best_algo} (F1-optimal threshold={t:.3f})")
    f = figures_path / f"confusion_m4_{outcome_name}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {f}")


# =============================================================================
# STEP 6: PROGRESSION PLOT (M1 -> M4)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 6: PROGRESSION PLOT (M1 -> M4)")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    fig, ax = plt.subplots(1, 1, figsize=(9, 6))

    tier_order = ["M1", "M2", "M3", "M4"]
    x = np.arange(len(tier_order))
    width = 0.25
    colors = {"LogisticRegression": "#4C72B0", "RandomForest": "#55A868", "XGBoost": "#C44E52"}

    for i, algo in enumerate(algos):
        means = [results_df[(results_df.outcome == outcome_name)
                            & (results_df.model_tier == tier)
                            & (results_df.algorithm == algo)].iloc[0].pr_auc_mean
                 for tier in tier_order]
        stds = [results_df[(results_df.outcome == outcome_name)
                           & (results_df.model_tier == tier)
                           & (results_df.algorithm == algo)].iloc[0].pr_auc_std
                for tier in tier_order]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=4,
               label=algo, color=colors[algo], alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.axhline(bl, color="k", linestyle="--", alpha=0.5, label=f"Random baseline = {bl:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n({len(tiers[t])} feats)" for t in tier_order])
    ax.set_ylabel("PR-AUC (mean +/- std across 5 folds)")
    ax.set_title(f"PR-AUC Progression M1 -> M4 -- {outcome_name.upper()}\n"
                 f"Prevalence = {bl*100:.2f}%")
    ax.legend(loc="lower right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim([0, max(0.55, max(means) * 1.15)])

    f = figures_path / f"progression_{outcome_name}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {f}")


# =============================================================================
# STEP 7: MASTER COMPARISON TABLE
# =============================================================================
print("\n" + "=" * 70)
print("STEP 7: MASTER COMPARISON TABLE (M1 -> M4)")
print("=" * 70)

# Build a long-format combined bootstrap table
all_boot = []
for rows, label in [(boot_m1_m4, "M1->M4"),
                    (boot_m2_m4, "M2->M4"),
                    (boot_m3_m4, "M3->M4")]:
    for r in rows:
        all_boot.append({**r, "comparison": label})
all_boot_df = pd.DataFrame(all_boot)
all_boot_df.to_csv(reports_path / "bootstrap_all_vs_m4.csv", index=False)


def fmt_p(p, sig):
    return f"{p:.3f}{sig if sig != 'ns' else ''}"


for outcome_name in outcomes:
    bl = baselines[outcome_name]
    print(f"\n  {outcome_name.upper()}  (random baseline PR-AUC = {bl:.4f})")
    print(f"  {'Algorithm':<22s} {'M1':>8s} {'M2':>8s} {'M3':>8s} {'M4':>8s} "
          f"{'M4-M1':>9s} {'p':>8s} {'M4-M3':>9s} {'p':>8s}")
    print(f"  {'-'*92}")
    for algo in algos:
        m_rows = {tier: results_df[(results_df.outcome == outcome_name)
                                    & (results_df.model_tier == tier)
                                    & (results_df.algorithm == algo)].iloc[0]
                  for tier in ["M1", "M2", "M3", "M4"]}
        b14 = next(b for b in boot_m1_m4 if b["outcome"] == outcome_name and b["algorithm"] == algo)
        b34 = next(b for b in boot_m3_m4 if b["outcome"] == outcome_name and b["algorithm"] == algo)
        print(f"  {algo:<22s} "
              f"{m_rows['M1'].pr_auc_mean:.4f} "
              f"{m_rows['M2'].pr_auc_mean:.4f} "
              f"{m_rows['M3'].pr_auc_mean:.4f} "
              f"{m_rows['M4'].pr_auc_mean:.4f} "
              f"{b14['delta_pr_auc']:+.4f} "
              f"{fmt_p(b14['p_value'], b14['significance']):>8s} "
              f"{b34['delta_pr_auc']:+.4f} "
              f"{fmt_p(b34['p_value'], b34['significance']):>8s}")

print(f"\n  Outputs:")
print(f"    M4 results:               {m4_path}")
print(f"    Full progression:         {full_path}")
print(f"    Bootstrap M1/M2/M3 vs M4: reports/bootstrap_m{{1,2,3}}_vs_m4.csv")
print(f"    Combined bootstrap:       reports/bootstrap_all_vs_m4.csv")
print(f"    PR curves + confusion:    reports/figures/pr_m4_*.png, confusion_m4_*.png")
print(f"    Progression plots:        reports/figures/progression_*.png")
print("\n  ALL FOUR TIERS COMPLETE. Next steps: SHAP analysis, sensitivity, final report.")
print("=" * 70)
