"""
modeling_utils.py -- Shared helpers for the PR-AUC modeling pipeline (scripts 11-17)
=====================================================================================

All functions that were duplicated verbatim across the modeling scripts live here.
Each script imports only what it needs; no analysis logic has changed.

Functions
---------
default_logreg(random_state)
    Default LogisticRegression config (no tuning needed -- gains are within noise).

default_rf(random_state)
    Default RandomForestClassifier config (no tuning needed).

objective_xgb(trial, X, y, random_state, tune_inner_folds)
    Optuna objective: 3-fold CV of PR-AUC with early stopping.

tune_xgb(X, y, random_state, n_trials, tune_inner_folds)
    Run an Optuna study and return (best_params, best_pr_auc).

build_xgb(tuned_params, random_state)
    Construct a final XGBClassifier from tuned params (handles JSON-loaded
    string values via numeric coercion). Returns (model, needs_scaling=False).

paired_bootstrap_pr_auc(y, p1, p2, n_boot, seed)
    Paired bootstrap of the PR-AUC difference between two score vectors.
    Returns (delta, p_value, ci_lower_95, ci_upper_95).

sig_label(p_value)
    Convert a p-value to a significance label: "***" / "**" / "*" / "ns".
"""

import numpy as np
import optuna

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Quiet Optuna globally for any caller of this module.
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Default model constructors
# ---------------------------------------------------------------------------

def default_logreg(random_state: int) -> tuple:
    """Return (LogisticRegression, needs_scaling=True).

    Default config is empirically near-optimal: tuning shifts PR-AUC by
    at most +/-0.003, which is within cross-validation noise.
    """
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
        solver="lbfgs",
    )
    return model, True


def default_rf(random_state: int) -> tuple:
    """Return (RandomForestClassifier, needs_scaling=False).

    Default config is empirically near-optimal: tuning shifts PR-AUC by
    at most +/-0.003, which is within cross-validation noise.
    """
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        max_depth=None,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )
    return model, False


# ---------------------------------------------------------------------------
# XGBoost Optuna tuning
# ---------------------------------------------------------------------------

def objective_xgb(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    random_state: int,
    tune_inner_folds: int,
) -> float:
    """Optuna objective: average PR-AUC across inner CV folds with early stopping."""
    params = {
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "subsample": trial.suggest_float("subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 10.0),
        "n_estimators": 500,
        "eval_metric": "aucpr",
        "random_state": random_state,
        "verbosity": 0,
        "n_jobs": -1,
    }
    skf = StratifiedKFold(
        n_splits=tune_inner_folds, shuffle=True, random_state=random_state
    )
    scores = []
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr2, X_es, y_tr2, y_es = train_test_split(
            X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=random_state
        )
        model = XGBClassifier(**params, early_stopping_rounds=50)
        model.fit(X_tr2, y_tr2, eval_set=[(X_es, y_es)], verbose=False)
        y_prob = model.predict_proba(X_va)[:, 1]
        scores.append(average_precision_score(y_va, y_prob))
    return float(np.mean(scores))


def tune_xgb(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int,
    n_trials: int,
    tune_inner_folds: int,
) -> tuple:
    """Run an Optuna TPE study and return (best_params, best_pr_auc)."""
    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=5)
    study = optuna.create_study(
        direction="maximize", sampler=sampler, pruner=pruner
    )
    study.optimize(
        lambda t: objective_xgb(t, X, y, random_state, tune_inner_folds),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    return study.best_params, study.best_value


def build_xgb(tuned_params: dict, random_state: int) -> tuple:
    """Construct XGBClassifier from tuned params; return (model, needs_scaling=False).

    Applies numeric coercion so the function works correctly when params are
    loaded from JSON (where integers and floats may be stored as strings).
    """
    p: dict = {}
    for k, v in tuned_params.items():
        if isinstance(v, str):
            try:
                p[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except ValueError:
                p[k] = v
        else:
            p[k] = v
    p.update({
        "n_estimators": 500,
        "eval_metric": "aucpr",
        "random_state": random_state,
        "verbosity": 0,
        "n_jobs": -1,
    })
    return XGBClassifier(**p), False


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def paired_bootstrap_pr_auc(
    y: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple:
    """Paired bootstrap of the PR-AUC difference (p2 minus p1).

    Parameters
    ----------
    y : true binary labels (aggregated across CV folds)
    p1 : predicted probabilities for the baseline model
    p2 : predicted probabilities for the comparison model
    n_boot : number of bootstrap resamples
    seed : random seed for reproducibility

    Returns
    -------
    (delta, p_value, ci_lower_95, ci_upper_95) as floats
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    d_obs = average_precision_score(y, p2) - average_precision_score(y, p1)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            deltas[b] = 0.0
            continue
        deltas[b] = (
            average_precision_score(yb, p2[idx])
            - average_precision_score(yb, p1[idx])
        )
    p_value = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return float(d_obs), float(p_value), float(ci_low), float(ci_high)


def sig_label(p_value: float) -> str:
    """Convert a p-value to a significance label."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


# ---------------------------------------------------------------------------
# CV-loop primitives
# ---------------------------------------------------------------------------

def f1_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Probability cutoff that maximizes the F1 score on the precision-recall curve.

    Preferred over Youden's J (Sens + Spec - 1) for imbalanced classification:
    Youden's J is dominated by the abundant negative class, while F1 directly
    balances precision and recall on the minority class.
    """
    pr, rc, thr = precision_recall_curve(y_true, y_prob)
    f1s = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-10)
    return float(thr[int(np.argmax(f1s))])


def fit_score_fold(
    model,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    needs_scaling: bool,
    baseline_pr_auc: float,
) -> tuple:
    """Fit a model on (X_tr, y_tr), score on (X_te, y_te), return predictions + metrics.

    If needs_scaling is True, fits a StandardScaler on X_tr and transforms both
    splits before fitting the model. Returns:
        (y_prob, metrics_dict)
    where metrics_dict has keys:
        pr_auc, pr_auc_lift, f1, sensitivity, specificity, precision, brier
    All scores are computed at the F1-optimal threshold.
    """
    if needs_scaling:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)
    model.fit(X_tr, y_tr)
    y_prob = model.predict_proba(X_te)[:, 1]

    pr_auc = average_precision_score(y_te, y_prob)
    threshold = f1_optimal_threshold(y_te, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "pr_auc": float(pr_auc),
        "pr_auc_lift": float(pr_auc / baseline_pr_auc),
        "f1": float(f1_score(y_te, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(y_te, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_te, y_prob)),
    }
    return y_prob, metrics


def summarize_fold_metrics(fold_metrics: dict) -> dict:
    """Convert {metric: [values_per_fold]} to {metric_mean, metric_std} floats."""
    out: dict = {}
    for k, vals in fold_metrics.items():
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out
