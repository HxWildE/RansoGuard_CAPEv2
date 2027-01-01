"""Checkpoint 6 tests: nested OOF calibration/blending and duration outlier clipping."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.ensemble import calibrate_and_blend_nested_oof
from src.train_winmet_cp6 import MAX_DELTA_T_SECONDS, clip_delta_t, inject_junk_numpy


def test_clip_delta_t_handles_outliers_and_negatives() -> None:
    """308-day CAPEv2 clock spike must clip safely; negative deltas clamp to 0."""
    assert clip_delta_t(-5.0) == 0.0
    assert clip_delta_t(0.25) == 0.25
    assert clip_delta_t(26_682_826.0) == MAX_DELTA_T_SECONDS


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_nested_oof_calibration_and_blending_valid_and_favors_good_model(method: str) -> None:
    """Nested calibrator outputs valid [0,1] probs and down-weights a noisy baseline."""
    rng = np.random.default_rng(42)
    n = 400
    y = rng.integers(0, 2, size=n)
    folds = np.arange(n) % 5
    # Strong uncalibrated RNN (compressed near 0.2..0.45!) + useless random XGB
    oof_rnn = np.clip(0.2 + 0.2 * y + rng.normal(0, 0.04, size=n), 0.01, 0.99)
    oof_xgb = rng.uniform(0.0, 1.0, size=n)

    res = calibrate_and_blend_nested_oof(y, oof_rnn, oof_xgb, folds, method=method)
    assert np.all((res["oof_rnn_cal"] >= 0.0) & (res["oof_rnn_cal"] <= 1.0))
    assert np.all((res["oof_blend"] >= 0.0) & (res["oof_blend"] <= 1.0))
    assert res["mean_weight_rnn"] > 0.60, f"Expected RNN weight > 0.60, got {res['mean_weight_rnn']}"
    # Calibration + nested threshold tuning must rescue compressed probabilities dramatically!
    assert res["metrics_rnn_cal_tuned"]["f1"] > 0.90
    assert res["metrics_rnn_cal_tuned"]["f1"] > res["metrics_rnn_raw_05"]["f1"]


def test_inject_junk_numpy_preserves_shapes_and_alignment() -> None:
    """NumPy junk injection keeps token, cat, dt, and length arrays aligned."""
    tok = np.array([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 0, 0]], dtype=np.int16)
    cat = np.array([[1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 0, 0, 0, 0]], dtype=np.int8)
    dt = np.full((1, 14), 0.1, dtype=np.float16)
    dt[0, 10:] = 0.0
    lens = np.array([10], dtype=np.int16)

    ot, oc, od, ol = inject_junk_numpy(tok, cat, dt, lens, junk_tok_ids=[99], junk_cat_id=5, rate=0.20, seed=42)
    assert int(ol[0]) == 12
    assert int((ot[0, :12] == 99).sum()) == 2
    assert int((oc[0, :12] == 5).sum()) == 2
    assert np.all(ot[0, 12:] == 0)
