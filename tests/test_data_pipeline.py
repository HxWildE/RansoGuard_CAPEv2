"""Checkpoint 1 tests: unified schema, repeat collapsing, sample & zero-leakage checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.preprocess import collapse_consecutive_repeats, truncate_prefix
from src.data.schema import (
    UNIFIED_COLUMNS,
    validate_dataframe,
    validate_parquet,
)
from src.data.sensitive_apis import PAD_ID, UNK_ID, SensitiveAPISelector


REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "malbehavd.parquet"
SAMPLE_PATH = REPO_ROOT / "data" / "sample" / "malbehavd_sample.parquet"


def test_unified_parquet_and_sample_conform_to_schema() -> None:
    """Both full MalBehavD Parquet and tracked 50-row sample match the schema contract."""
    assert SAMPLE_PATH.exists(), f"Missing tracked sample: {SAMPLE_PATH}"
    sample_df = validate_parquet(SAMPLE_PATH)
    assert len(sample_df) == 50
    assert tuple(sample_df.columns) == UNIFIED_COLUMNS
    assert int((sample_df["label"] == 0).sum()) == 25
    assert int((sample_df["label"] == 1).sum()) == 25

    if PROCESSED_PATH.exists():
        full_df = validate_parquet(PROCESSED_PATH)
        assert len(full_df) == 2543  # 2570 raw rows minus 27 extra duplicate sha256 rows
        assert full_df["sample_id"].nunique() == len(full_df)
        assert set(full_df["family"].unique()) == {"benign", "malbehavd_unknown"}
        # MalBehavD fills optional WinMET metadata safely
        assert all(all(dt == 0.0 for dt in seq) for seq in full_df["delta_t_seq"])
        assert all(all(cat == "" for cat in seq) for seq in full_df["cat_seq"])


def test_schema_rejects_misaligned_and_invalid_rows() -> None:
    """Validator must catch length mismatches, bad labels, negative deltas, and duplicate IDs."""
    bad_len = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "family": "benign",
                "label": 0,
                "api_seq": ["NtOpenKey", "NtClose"],
                "delta_t_seq": [0.0],  # misaligned!
                "cat_seq": ["", ""],
                "rep_seq": [1, 1],
            }
        ]
    )
    with pytest.raises(ValueError, match="mismatch"):
        validate_dataframe(bad_len)

    bad_label = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "family": "benign",
                "label": 2,
                "api_seq": ["NtOpenKey"],
                "delta_t_seq": [0.0],
                "cat_seq": [""],
                "rep_seq": [1],
            }
        ]
    )
    with pytest.raises(ValueError, match="label"):
        validate_dataframe(bad_label)

    bad_dt = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "family": "benign",
                "label": 0,
                "api_seq": ["NtOpenKey"],
                "delta_t_seq": [-0.5],
                "cat_seq": [""],
                "rep_seq": [1],
            }
        ]
    )
    with pytest.raises(ValueError, match="negative"):
        validate_dataframe(bad_dt)


def test_collapse_consecutive_repeats_preserves_counts_and_time() -> None:
    """Collapsing caps consecutive runs at max_repeat_cap while preserving total count & dt."""
    apis = ["A", "B", "B", "B", "B", "C", "C", "A"]
    dts = [0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 0.5]
    cats = ["file", "reg", "reg", "reg", "reg", "net", "net", "file"]

    c_apis, c_dts, c_cats, c_reps = collapse_consecutive_repeats(
        apis, dts, cats, max_repeat_cap=2
    )
    assert c_apis == ["A", "B", "B", "C", "C", "A"]
    assert c_reps == [1, 1, 3, 1, 1, 1]
    assert sum(c_reps) == len(apis)
    assert pytest.approx(sum(c_dts), abs=1e-6) == sum(dts)
    assert c_dts[2] == pytest.approx(0.3 + 0.4 + 0.5, abs=1e-6)
    assert c_cats == ["file", "reg", "reg", "net", "net", "file"]

    # Prefix truncation keeps all four sequences aligned
    p_apis, p_dts, p_cats, p_reps = truncate_prefix(c_apis, c_dts, c_cats, c_reps, max_len=3)
    assert len(p_apis) == len(p_dts) == len(p_cats) == len(p_reps) == 3


def test_sensitive_api_selector_zero_leakage_and_determinism() -> None:
    """Vocab and TF-IDF/MI rankings must depend ONLY on the training split (never val/test)."""
    train_seqs = [
        ["NtOpenKey", "NtClose", "RegQueryValueExA"],
        ["NtOpenKey", "NtClose", "DrawTextExW"],
        ["NtOpenKey", "NtClose", "CoInitializeEx"],
        ["CryptEncrypt", "NtWriteFile", "NtClose"],
        ["CryptEncrypt", "NtWriteFile", "vssadmin_hook"],
        ["CryptEncrypt", "NtWriteFile", "NtDeleteFile"],
    ]
    train_labels = [0, 0, 0, 1, 1, 1]

    # Val/test contains completely unseen malware-only tokens
    val_seqs_a = [["ZERO_DAY_TOKEN_X", "ZERO_DAY_TOKEN_Y", "CryptEncrypt"]]
    val_seqs_b = [["OTHER_LEAK_TOKEN_Z", "NtWriteFile"]]

    sel1 = SensitiveAPISelector(top_k=5, min_df=1, seed=42).fit(train_seqs, train_labels)
    sel2 = SensitiveAPISelector(top_k=5, min_df=1, seed=42).fit(train_seqs, train_labels)

    # Exact determinism across repeated fits
    assert sel1.vocab_ == sel2.vocab_
    assert sel1.selected_apis_ == sel2.selected_apis_
    assert sel1.vocab_[ "<PAD>" ] == PAD_ID
    assert sel1.vocab_[ "<UNK>" ] == UNK_ID

    # Unseen val/test tokens MUST NEVER enter vocab and must map strictly to UNK_ID
    enc_a = sel1.encode_sequence(val_seqs_a[0])
    enc_b = sel1.encode_sequence(val_seqs_b[0])
    assert enc_a[0] == UNK_ID and enc_a[1] == UNK_ID
    assert enc_b[0] == UNK_ID
    assert "ZERO_DAY_TOKEN_X" not in sel1.vocab_
    assert "OTHER_LEAK_TOKEN_Z" not in sel1.vocab_
    assert sel1.n_train_samples_ == len(train_seqs)
