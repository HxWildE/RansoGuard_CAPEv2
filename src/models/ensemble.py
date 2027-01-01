"""Leak-free nested out-of-fold probability calibration and BiGRU + XGBoost ensembling."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.eval.metrics import compute_binary_metrics


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def fit_calibrator(
    probs: np.ndarray,
    y_true: np.ndarray,
    method: str = "isotonic",
) -> Any:
    """Fit a probability calibrator strictly on out-of-fold training predictions."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if method == "isotonic":
        cal = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        cal.fit(p, y)
        return cal
    if method == "platt":
        cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        cal.fit(_logit(p).reshape(-1, 1), y)
        return cal
    raise ValueError(f"Unsupported calibration method: {method}")


def apply_calibrator(cal: Any, probs: np.ndarray, method: str = "isotonic") -> np.ndarray:
    """Transform probabilities using a previously fitted calibrator."""
    p = np.asarray(probs, dtype=np.float64)
    if method == "isotonic":
        return np.clip(cal.predict(p), 0.0, 1.0)
    if method == "platt":
        return np.clip(cal.predict_proba(_logit(p).reshape(-1, 1))[:, 1], 0.0, 1.0)
    raise ValueError(f"Unsupported calibration method: {method}")


def find_best_blend_weight(
    y_true: np.ndarray,
    p_rnn: np.ndarray,
    p_xgb: np.ndarray,
    grid_steps: int = 21,
) -> float:
    """Select blend weight ``w`` maximizing PR-AUC (with Brier-score tie-break).

    Using negative Brier score as a tie-breaker avoids selecting noisy models when
    PR-AUC hits a plateau (e.g., 1.000 on easy splits).
    """
    y = np.asarray(y_true, dtype=np.float64)
    best_w = 1.0
    best_key = (-1.0, -float("inf"))
    for w in np.linspace(1.0, 0.0, grid_steps):
        blend = w * p_rnn + (1.0 - w) * p_xgb
        pr_auc = round(float(compute_binary_metrics(y_true, blend)["pr_auc"]), 6)
        neg_brier = -float(np.mean((blend - y) ** 2))
        key = (pr_auc, neg_brier)
        if key > best_key:
            best_key = key
            best_w = float(w)
    return best_w


def find_best_f1_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_grid: int = 99,
) -> float:
    """Find decision threshold maximizing F1 strictly on training-fold OOF predictions."""
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.01, 0.99, n_grid):
        f1 = compute_binary_metrics(y_true, probs, threshold=float(thr))["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def calibrate_and_blend_nested_oof(
    y_true: np.ndarray,
    oof_rnn: np.ndarray,
    oof_xgb: np.ndarray,
    folds: np.ndarray,
    method: str = "platt",
) -> dict[str, Any]:
    """Nested fold-safe calibration, blend-weight search, and F1 threshold tuning.

    For each held-out fold ``f``, calibrators, blend weight ``w``, and decision
    threshold ``thr`` are fit strictly on ``folds != f`` — ZERO validation leakage!
    """
    y = np.asarray(y_true, dtype=np.int64)
    p_r = np.asarray(oof_rnn, dtype=np.float64)
    p_x = np.asarray(oof_xgb, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    unique_folds = sorted(np.unique(f_arr).tolist())

    oof_r_cal = np.zeros_like(p_r)
    oof_x_cal = np.zeros_like(p_x)
    oof_blend = np.zeros_like(p_r)
    oof_blend_pred = np.zeros_like(y)
    oof_rnn_cal_pred = np.zeros_like(y)
    fold_details: list[dict[str, float]] = []

    for f in unique_folds:
        val_m = f_arr == f
        tr_m = ~val_m

        cal_r = fit_calibrator(p_r[tr_m], y[tr_m], method=method)
        cal_x = fit_calibrator(p_x[tr_m], y[tr_m], method=method)

        r_tr_cal = apply_calibrator(cal_r, p_r[tr_m], method=method)
        x_tr_cal = apply_calibrator(cal_x, p_x[tr_m], method=method)
        r_va_cal = apply_calibrator(cal_r, p_r[val_m], method=method)
        x_va_cal = apply_calibrator(cal_x, p_x[val_m], method=method)

        w = find_best_blend_weight(y[tr_m], r_tr_cal, x_tr_cal, grid_steps=21)
        b_tr = w * r_tr_cal + (1.0 - w) * x_tr_cal
        b_va = w * r_va_cal + (1.0 - w) * x_va_cal

        thr_r = find_best_f1_threshold(y[tr_m], r_tr_cal)
        thr_b = find_best_f1_threshold(y[tr_m], b_tr)

        oof_r_cal[val_m] = r_va_cal
        oof_x_cal[val_m] = x_va_cal
        oof_blend[val_m] = b_va
        oof_rnn_cal_pred[val_m] = (r_va_cal >= thr_r).astype(np.int64)
        oof_blend_pred[val_m] = (b_va >= thr_b).astype(np.int64)

        fold_details.append(
            {
                "fold": int(f),
                "weight_rnn": round(w, 3),
                "thr_rnn_cal": round(thr_r, 3),
                "thr_blend": round(thr_b, 3),
            }
        )

    def _metrics_from_preds(probs: np.ndarray, preds: np.ndarray) -> dict[str, float]:
        base = compute_binary_metrics(y, probs, threshold=0.5)
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        return {
            "accuracy": float(accuracy_score(y, preds)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "f1": float(f1_score(y, preds, zero_division=0)),
            "pr_auc": base["pr_auc"],
            "roc_auc": base["roc_auc"],
            "fpr_at_95_recall": base["fpr_at_95_recall"],
        }

    return {
        "method": method,
        "fold_params": fold_details,
        "mean_weight_rnn": float(np.mean([d["weight_rnn"] for d in fold_details])),
        "oof_rnn_cal": oof_r_cal,
        "oof_xgb_cal": oof_x_cal,
        "oof_blend": oof_blend,
        "metrics_rnn_raw_05": compute_binary_metrics(y, p_r, threshold=0.5),
        "metrics_xgb_raw_05": compute_binary_metrics(y, p_x, threshold=0.5),
        "metrics_rnn_cal_tuned": _metrics_from_preds(oof_r_cal, oof_rnn_cal_pred),
        "metrics_blend_tuned": _metrics_from_preds(oof_blend, oof_blend_pred),
        "metrics_blend_05": compute_binary_metrics(y, oof_blend, threshold=0.5),
    }
