"""Checkpoint 3 tests: perturbations, replay alarm, and Kaggle WinMET ETL parser tests."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import orjson
import pandas as pd
import pytest
import torch

from src.data.schema import UNIFIED_COLUMNS, validate_dataframe
from src.eval.replay import compute_alarm_trajectory
from src.eval.robustness import (
    extract_benign_api_pool,
    perturb_inject_benign,
    perturb_window_swaps,
)
from src.models.ransoguard_rnn import RansoGuardRNN
from src.train import set_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benign_injection_and_determinism() -> None:
    """Injection adds exact token count drawn strictly from benign pool deterministically."""
    train_seqs = [["NtOpenKey", "DrawTextExW", "NtClose"], ["CreateProcessInternalW", "CopyFileA"]]
    train_labels = [0, 1]
    pool = extract_benign_api_pool(train_seqs, train_labels, top_n=10)
    assert "CopyFileA" not in pool
    assert set(pool) == {"NtOpenKey", "DrawTextExW", "NtClose"}

    val_seqs = [["A"] * 20]
    p1 = perturb_inject_benign(val_seqs, pool, rate=0.15, seed=42)
    p2 = perturb_inject_benign(val_seqs, pool, rate=0.15, seed=42)
    assert p1 == p2
    assert len(p1[0]) == 23  # 20 + round(20 * 0.15) = 23
    injected = [t for t in p1[0] if t != "A"]
    assert len(injected) == 3
    assert all(t in pool for t in injected)


def test_window_swaps_preserves_multiset() -> None:
    """Window-3 swaps perturb local order while keeping exact token counts."""
    seqs = [["A", "B", "C", "D", "E", "F", "G"]]
    swapped = perturb_window_swaps(seqs, window_size=3, swap_prob=1.0, seed=42)
    assert len(swapped[0]) == len(seqs[0])
    assert Counter(swapped[0]) == Counter(seqs[0])
    assert swapped[0] != seqs[0]


def test_replay_alarm_trajectory_and_top_attention() -> None:
    """Streaming replay returns valid trigger index, bounded probs, and sorted attention."""
    set_seed(42)
    vocab = {"<PAD>": 0, "<UNK>": 1, "NtOpenKey": 2, "CopyFileA": 3, "NtWriteFile": 4}
    model = RansoGuardRNN(vocab_size=len(vocab), embed_dim=8, hidden_dim=12, num_layers=1, dropout=0.0)
    seq = ["NtOpenKey", "CopyFileA", "NtWriteFile", "UNSEEN_API", "CopyFileA"]

    res = compute_alarm_trajectory(
        model=model,
        vocab=vocab,
        api_seq=seq,
        threshold=0.0,  # Guaranteed trigger at confirm_steps=2 -> step 2
        confirm_steps=2,
        top_k_attn=3,
        device="cpu",
    )
    assert res["total_calls"] == 5
    assert res["trigger_index"] == 2
    assert len(res["trajectory"]) == 5
    assert all(0.0 <= float(item["prob"]) <= 1.0 for item in res["trajectory"])
    top_attn = res["top_attended"]
    assert len(top_attn) == 2  # trigger happened at step 2 -> only 2 tokens seen so far
    assert top_attn[0]["weight"] >= top_attn[1]["weight"]
    assert pytest.approx(sum(x["weight"] for x in top_attn), abs=1e-5) == 1.0


def test_kaggle_etl_mock_capev2_json_parser() -> None:
    """Validate 02_crush_winmet_volume.py parser on realistic multi-process CAPEv2 JSON."""
    mod = _load_module("crush_vol", "kaggle_etl/02_crush_winmet_volume.py")

    mock_cape = {
        "behavior": {
            "processes": [
                {
                    "process_id": 200,
                    "calls": [
                        {"timestamp": "2025-01-01 10:00:02.000", "api": "NtWriteFile", "category": "FILE"},
                        {"timestamp": "2025-01-01 10:00:02.100", "api": "NtWriteFile", "category": "FILE"},
                        {"timestamp": "2025-01-01 10:00:02.250", "api": "NtWriteFile", "category": "FILE"},
                        {"timestamp": "2025-01-01 10:00:02.500", "api": "CryptEncrypt", "category": "CRYPTO"},
                    ],
                },
                {
                    "process_id": 100,
                    "calls": [
                        {"timestamp": "2025-01-01 10:00:01.000", "api": "CreateProcessInternalW", "category": "PROCESS"},
                        {"timestamp": None, "api": "NtClose", "category": "SYSTEM"},
                    ],
                },
            ]
        }
    }
    raw_bytes = orjson.dumps(mock_cape)
    row = mod.parse_cape_report_bytes(
        raw_bytes,
        sample_id="rep_001",
        family="lockbit",
        label=1,
        max_repeat_cap=2,
        max_calls=100,
    )
    assert row is not None
    # Chronological across PIDs: PID 100 CreateProcess -> 3x NtWriteFile (collapsed to 2!) -> CryptEncrypt -> missing-ts NtClose
    assert row["api_seq"] == [
        "CreateProcessInternalW",
        "NtWriteFile",
        "NtWriteFile",
        "CryptEncrypt",
        "NtClose",
    ]
    assert row["cat_seq"] == ["process", "file", "file", "crypto", "system"]
    assert row["rep_seq"] == [1, 1, 2, 1, 1]
    assert sum(row["rep_seq"]) == 6
    assert row["delta_t_seq"][0] == pytest.approx(0.0, abs=1e-6)
    assert row["delta_t_seq"][1] == pytest.approx(1.0, abs=1e-4)
    # Collapsed tail sums (2.100-2.000) + (2.250-2.100) = 0.250 s
    assert row["delta_t_seq"][2] == pytest.approx(0.25, abs=1e-4)
    assert row["delta_t_seq"][3] == pytest.approx(0.25, abs=1e-4)

    # Confirm exact compatibility with unified RansoGuard schema validator!
    df = pd.DataFrame([row], columns=list(UNIFIED_COLUMNS))
    validate_dataframe(df)

    # Corrupt JSON returns None cleanly instead of crashing batch ETL
    assert mod.parse_cape_report_bytes(b"{not-valid-json", "bad", "benign", 0) is None


def test_kaggle_etl_manifest_label_classifier() -> None:
    """Validate 01_build_winmet_manifest.py on the real WinMET consensus JSON schema."""
    mod = _load_module("build_manifest", "kaggle_etl/01_build_winmet_manifest.py")
    sample_consensus = {
        "reports_avclass_no_consensus": 1846,
        "reports_cape_no_consensus": 7256,
        "reports_both_no_consensus": 1241,
        "AAA111": {"avclass": "Lockbit", "cape": "Lockbit"},
        "bbb222": {"avclass": "(n/a)", "cape": "Stop"},
        "ccc333": {"avclass": "Snakelogger", "cape": "Snakelogger"},
        "ddd444": {"avclass": "Agenttesla", "cape": "(n/a)"},
        "eee555": {"avclass": "(n/a)", "cape": "(n/a)"},
    }
    rows, stats = mod.build_manifest_from_consensus(sample_consensus)
    by_id = {r["sample_id"]: (r["label"], r["family"]) for r in rows}
    assert by_id["aaa111"] == (1, "lockbit")
    assert by_id["bbb222"] == (1, "stop")
    # Critical false-positive guards!
    assert by_id["ccc333"] == (0, "snakelogger")
    assert by_id["ddd444"] == (0, "agenttesla")
    assert "eee555" not in by_id
    assert stats["skipped_metadata_keys"] == 3
    assert stats["dropped_both_na"] == 1
    assert stats["kept_label_1"] == 2
    assert stats["kept_label_0"] == 2
