"""Checkpoint 4 tests: pre-attack onset slicing and zero family-overlap splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import detect_encryption_onset, slice_preattack
from src.data.schema import validate_parquet
from src.data.winmet_splits import build_family_disjoint_folds, verify_zero_family_overlap

REPO_ROOT = Path(__file__).resolve().parent.parent
WINMET_PATH = REPO_ROOT / "data" / "processed" / "winmet_lite.parquet"
SPLITS_PATH = REPO_ROOT / "data" / "processed" / "winmet_splits.json"


def test_onset_detector_crypto_burst_and_no_false_hash_trigger() -> None:
    """Harmless hashing APIs must NOT trigger; sustained BCryptEncrypt burst MUST slice strictly prior."""
    harmless_hash = ["NtOpenKey", "CryptCreateHash", "CryptHashData", "CryptDestroyHash"] * 6
    idx, reason = detect_encryption_onset(harmless_hash, window_size=15, crypto_burst_threshold=3)
    assert idx is None and reason == "none"

    trace = ["NtOpenKey", "RegQueryValueExA", "NtCreateFile", "GetSystemInfo", "BCryptEncrypt", "NtWriteFile", "BCryptEncrypt", "BCryptEncrypt", "DeleteFileW"]
    dts = [0.0, 0.1, 0.1, 0.2, 0.1, 0.0, 0.0, 0.0, 0.1]
    cats = ["registry", "registry", "filesystem", "system", "crypto", "filesystem", "crypto", "crypto", "filesystem"]
    reps = [1] * len(trace)

    p_apis, p_dts, p_cats, p_reps, onset_idx, onset_reason = slice_preattack(
        trace, dts, cats, reps, window_size=15, crypto_burst_threshold=3, file_burst_threshold=6
    )
    assert onset_idx == 4 and onset_reason == "crypto_burst"
    assert p_apis == ["NtOpenKey", "RegQueryValueExA", "NtCreateFile", "GetSystemInfo"]
    assert len(p_apis) == len(p_dts) == len(p_cats) == len(p_reps) == 4
    assert "BCryptEncrypt" not in p_apis


def test_onset_detector_file_mutation_burst() -> None:
    """Mass write + rename/delete burst triggers file_mutation_burst onset cleanly."""
    trace = [
        "LdrLoadDll",
        "NtQueryKey",
        "NtWriteFile",
        "NtSetInformationFile",
        "NtWriteFile",
        "DeleteFileW",
        "NtWriteFile",
        "MoveFileWithProgressTransactedW",
    ]
    idx, reason = detect_encryption_onset(trace, window_size=15, crypto_burst_threshold=3, file_burst_threshold=6)
    assert idx == 2 and reason == "file_mutation_burst"


def test_family_disjoint_folds_zero_overlap_and_determinism() -> None:
    """Synthetic family-disjoint split must keep zero family overlap and be deterministic."""
    rows = []
    for fam, lbl, cnt in [
        ("stop", 1, 20), ("virlock", 1, 15), ("lockbit", 1, 8), ("wannacry", 1, 6), ("petya", 1, 4),
        ("redline", 0, 25), ("vbclone", 0, 20), ("berbew", 0, 15), ("amadey", 0, 10), ("qbot", 0, 8),
    ]:
        for i in range(cnt):
            rows.append({"sample_id": f"{fam}_{i}", "family": fam, "label": lbl})
    df = pd.DataFrame(rows)

    f1 = build_family_disjoint_folds(df, n_splits=5, seed=42)
    f2 = build_family_disjoint_folds(df, n_splits=5, seed=42)
    assert np.array_equal(f1, f2)
    verify_zero_family_overlap(df, f1, n_splits=5)

    # Verify detector catches intentional leakage
    bad_folds = f1.copy()
    bad_folds[0] = (bad_folds[1] + 1) % 5  # split 'stop' across two folds!
    with pytest.raises(AssertionError, match="FAMILY LEAKAGE"):
        verify_zero_family_overlap(df, bad_folds, n_splits=5)


def test_real_winmet_splits_zero_family_overlap() -> None:
    """Verify real winmet_lite.parquet and persisted splits have zero family leakage."""
    if not (WINMET_PATH.exists() and SPLITS_PATH.exists()):
        pytest.skip("winmet_lite.parquet or winmet_splits.json not present locally.")

    df = validate_parquet(WINMET_PATH)
    assert len(df) == 30603
    payload = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    s2f = payload["sample_to_fold"]
    assert len(s2f) == len(df)
    folds = df["sample_id"].map(s2f).to_numpy(dtype=np.int64)
    verify_zero_family_overlap(df, folds, n_splits=int(payload["n_splits"]))
    # Every fold must contain BOTH ransomware and non-ransomware validation samples
    for f in range(int(payload["n_splits"])):
        sub_labels = set(df.loc[folds == f, "label"].unique().tolist())
        assert sub_labels == {0, 1}, f"Fold {f} missing a class: {sub_labels}"
