"""
15_shap_lean_models.py -- SHAP-based feature selection (lean models)
================================================================================

PURPOSE:
  Test whether trimming low-importance features improves or maintains
  predictive performance. Use SHAP rankings from 14_shap_analysis.py to
  build progressively leaner models and compare against the full M4
  feature set.

VARIANTS (per outcome):
  - Lean-5:      Top 5 features by mean |SHAP|
  - Lean-10:     Top 10 features by mean |SHAP|
  - Lean-cutoff: All features with mean |SHAP| > 0.05 (data-driven)
  - Full:        All 31 features (M4 baseline)

METHODOLOGY:
  - SHAP rankings from M4 XGBoost (already computed) as the feature prior
  - Re-tune XGBoost with Optuna for each lean variant (HP changes with
    feature count: optimal max_depth, colsample_bytree, etc. are different)
  - 5-fold stratified CV with same fold seed as M1-M4 evaluation
  - Paired bootstrap test (5,000 resamples) for each lean variant vs M4
  - PR-AUC primary metric

INPUT:
  reports/shap_importance.csv (M4 SHAP rankings)
  reports/best_hyperparameters.json (M4 HP for the full baseline)
  data/final/analysis_ready.csv

OUTPUT:
  reports/lean_models_results.csv   PR-AUC for each variant
  reports/lean_models_bootstrap.csv Paired bootstrap vs M4
  reports/figures/lean_curve_*.png  PR-AUC vs feature count curve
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
    tune_xgb,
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

RANDOM_STATE = config["project"]["random_state"]
CV_FOLDS = config["modeling"]["cv_folds"]
N_TRIALS = 30
N_BOOTSTRAP = 5000
TUNE_INNER_FOLDS = 3
SHAP_CUTOFF = 0.05  # mean |SHAP| threshold for "Lean-cutoff" variant

reports_path = project_root / "reports"
figures_path = reports_path / "figures"
figures_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# LOAD DATA + SHAP RANKINGS
# =============================================================================
print("=" * 70)
print("STEP 1: LOAD DATA AND SHAP RANKINGS")
print("=" * 70)
df = pd.read_csv(project_root / "data" / "final" / "analysis_ready.csv")
shap_df = pd.read_csv(reports_path / "shap_importance.csv")
print(f"Loaded data: {len(df):,} rows")
print(f"Loaded SHAP rankings: {len(shap_df):,} rows")

outcomes = {"diabetes": "diabetes_binary", "cvd": "cvd_binary"}
baselines = {}
for name, col in outcomes.items():
    baselines[name] = df.loc[df[col].notna(), col].mean()
    print(f"  {name.upper():10s} baseline PR-AUC = {baselines[name]:.4f}")

M4_features = feature_sets["M4"]
print(f"\n  M4 (full) feature count: {len(M4_features)}")


# =============================================================================
# DEFINE LEAN VARIANTS PER OUTCOME
# =============================================================================
def get_variants(outcome_name):
    """Return dict of variant_name -> list of features (ordered by SHAP rank)."""
    sub = shap_df[(shap_df.outcome == outcome_name) & (shap_df.tier == "M4")].copy()
    sub = sub.sort_values("rank")

    top5 = sub.head(5)["feature"].tolist()
    top10 = sub.head(10)["feature"].tolist()
    cutoff = sub[sub.mean_abs_shap > SHAP_CUTOFF]["feature"].tolist()

    return {
        "Lean-5": top5,
        "Lean-10": top10,
        f"Lean-cutoff (|SHAP|>{SHAP_CUTOFF})": cutoff,
        "Full (M4)": M4_features,
    }




# =============================================================================
# STEP 2: TUNE + EVALUATE EACH VARIANT
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: TUNE AND EVALUATE LEAN VARIANTS")
print("=" * 70)

all_results = []
all_predictions = {}  # (outcome, variant) -> (y_test_agg, y_prob_agg)
all_feature_lists = {}

for outcome_name, outcome_col in outcomes.items():
    bl = baselines[outcome_name]
    print(f"\n  OUTCOME: {outcome_name.upper()}  (baseline PR-AUC = {bl:.4f})")

    valid = df[outcome_col].notna()
    df_v = df.loc[valid].copy()
    y = df_v[outcome_col].values.astype(int)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    variants = get_variants(outcome_name)
    for variant_name, feats in variants.items():
        print(f"\n    -- {variant_name} ({len(feats)} features) --")
        print(f"       Features: {feats}")
        X = df_v[feats].values

        # Tune XGB on this lean feature set
        print(f"       Tuning XGBoost ({N_TRIALS} trials)...", end=" ", flush=True)
        params, best_score = tune_xgb(X, y, RANDOM_STATE, N_TRIALS, TUNE_INNER_FOLDS)
        print(f"-> best PR-AUC = {best_score:.4f}")
        all_feature_lists[(outcome_name, variant_name)] = feats

        # 5-fold CV evaluation with tuned params (XGBoost has no scaling step)
        fold_metrics = defaultdict(list)
        agg_y, agg_p = [], []
        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            X_tr, X_te = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            model, _ = build_xgb(params, RANDOM_STATE)
            y_prob, m = fit_score_fold(model, X_tr, X_te, y_tr, y_te, False, bl)
            for k, v in m.items():
                fold_metrics[k].append(v)
            agg_y.extend(y_te)
            agg_p.extend(y_prob)
            print(f"         Fold {fold_idx+1}: PR-AUC={m['pr_auc']:.4f}")

        summary = summarize_fold_metrics(fold_metrics)
        row = {"outcome": outcome_name, "variant": variant_name,
               "n_features": len(feats), "tune_pr_auc": best_score,
               "features": ";".join(feats)}
        row.update(summary)
        all_results.append(row)
        all_predictions[(outcome_name, variant_name)] = (np.array(agg_y), np.array(agg_p))

        print(f"       MEAN PR-AUC = {summary['pr_auc_mean']:.4f} +/- "
              f"{summary['pr_auc_std']:.4f}  "
              f"Sens={summary['sensitivity_mean']:.4f}  "
              f"Spec={summary['specificity_mean']:.4f}")

results_df = pd.DataFrame(all_results)
results_df.to_csv(reports_path / "lean_models_results.csv", index=False)
print(f"\n  Results saved to: reports/lean_models_results.csv")


# =============================================================================
# STEP 3: PAIRED BOOTSTRAP -- EACH LEAN VARIANT vs FULL (M4)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: PAIRED BOOTSTRAP TESTS (lean vs Full M4)")
print("=" * 70)


bootstrap_rows = []
for outcome_name in outcomes:
    full_y, full_p = all_predictions[(outcome_name, "Full (M4)")]
    print(f"\n  {outcome_name.upper()} (Full M4 PR-AUC = "
          f"{average_precision_score(full_y, full_p):.4f}):")
    for variant_name in ["Lean-5", "Lean-10",
                         f"Lean-cutoff (|SHAP|>{SHAP_CUTOFF})"]:
        if (outcome_name, variant_name) not in all_predictions:
            continue
        ly, lp = all_predictions[(outcome_name, variant_name)]
        # Note: aggregated predictions across folds are paired (same fold structure)
        # but the lean variant predictions are computed on the same y_test as full
        # because we used same fold seed. To pair correctly, we need to ensure
        # the y_test ordering matches.
        assert np.array_equal(ly, full_y), "Fold ordering mismatch!"
        d_obs, pv, lo, hi = paired_bootstrap_pr_auc(
            full_y, full_p, lp, n_boot=N_BOOTSTRAP, seed=RANDOM_STATE,
        )
        sig = sig_label(pv)
        n_feats = next(r["n_features"] for r in all_results
                       if r["outcome"] == outcome_name and r["variant"] == variant_name)
        bootstrap_rows.append({
            "outcome": outcome_name, "variant": variant_name,
            "n_features": n_feats, "delta_pr_auc": d_obs,
            "ci_lower_95": lo, "ci_upper_95": hi,
            "p_value": pv, "significance": sig,
        })
        sign = "+" if d_obs >= 0 else ""
        print(f"    {variant_name:<28s} ({n_feats:>2} feats) "
              f"DeltaPR-AUC={sign}{d_obs:+.4f}  "
              f"95% CI=[{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  {sig}")

boot_df = pd.DataFrame(bootstrap_rows)
boot_df.to_csv(reports_path / "lean_models_bootstrap.csv", index=False)
print(f"\n  Bootstrap saved to: reports/lean_models_bootstrap.csv")


# =============================================================================
# STEP 4: PR-AUC vs FEATURE COUNT PLOT
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: PR-AUC vs FEATURE COUNT")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    sub = results_df[results_df.outcome == outcome_name].copy()
    sub = sub.sort_values("n_features")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(sub["n_features"], sub["pr_auc_mean"], yerr=sub["pr_auc_std"],
                fmt="o-", capsize=5, linewidth=2, markersize=8, color="#C44E52",
                label="Tuned XGBoost")
    ax.axhline(bl, color="k", linestyle="--", alpha=0.5, label=f"Random baseline = {bl:.4f}")

    # Annotate each point
    for _, row in sub.iterrows():
        ax.annotate(row["variant"], (row["n_features"], row["pr_auc_mean"]),
                    textcoords="offset points", xytext=(8, 8), fontsize=9)

    ax.set_xlabel("Number of features")
    ax.set_ylabel("PR-AUC (mean +/- std across 5 folds)")
    ax.set_title(f"PR-AUC vs Feature Count -- {outcome_name.upper()}\n"
                 f"(SHAP-based feature selection)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    f = figures_path / f"lean_curve_{outcome_name}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {f}")


# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY -- Lean vs Full XGBoost Models")
print("=" * 70)

for outcome_name in outcomes:
    bl = baselines[outcome_name]
    print(f"\n  {outcome_name.upper()}  (random baseline PR-AUC = {bl:.4f})")
    print(f"  {'Variant':<32s} {'Feats':>7s} {'PR-AUC':>16s} "
          f"{'Lift':>7s} {'vs M4 Delta':>13s} {'p':>8s}")
    print(f"  {'-'*92}")
    sub = results_df[results_df.outcome == outcome_name].sort_values("n_features")
    full_pr = sub[sub.variant == "Full (M4)"].iloc[0].pr_auc_mean
    for _, row in sub.iterrows():
        if row.variant == "Full (M4)":
            d_str = "(reference)"
            p_str = ""
        else:
            b = next((b for b in bootstrap_rows
                      if b["outcome"] == outcome_name and b["variant"] == row.variant), None)
            if b:
                d_str = f"{b['delta_pr_auc']:+.4f}"
                p_str = f"{b['p_value']:>6.3f}{b['significance'] if b['significance']!='ns' else ''}"
            else:
                d_str = ""
                p_str = ""
        print(f"  {row.variant:<32s} {row.n_features:>7d} "
              f"{row.pr_auc_mean:.4f}+/-{row.pr_auc_std:.3f} "
              f"{row.pr_auc_lift_mean:>6.2f}x "
              f"{d_str:>13s} {p_str:>8s}")

print(f"\n  Outputs:")
print(f"    Results:            reports/lean_models_results.csv")
print(f"    Bootstrap vs M4:    reports/lean_models_bootstrap.csv")
print(f"    Curves:             reports/figures/lean_curve_*.png")
print("=" * 70)
