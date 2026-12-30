"""Checkpoint 2 tests: padding mask integrity, shapes, overfit sanity, determinism, XGBoost."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data.dataset import APITraceDataset, collate_padded_traces
from src.eval.metrics import compute_binary_metrics, compute_fpr_at_recall
from src.models.ransoguard_rnn import RansoGuardRNN
from src.models.xgb_ngram import XGBNgramBaseline
from src.train import set_seed


def _make_sample_items() -> list[dict[str, object]]:
    ds = APITraceDataset(
        token_ids=[
            [2, 5, 8, 3, 7, 4, 9, 6],
            [3, 4, 1],
            [5, 6, 7, 2, 10],
        ],
        labels=[1, 0, 1],
        delta_t_seqs=[
            [0.0, 0.1, 0.2, 0.5, 0.1, 0.3, 1.2, 0.2],
            [0.0, 0.4, 0.1],
            [0.0, 0.2, 0.2, 0.2, 0.9],
        ],
        cat_ids=[
            [1, 2, 2, 3, 1, 2, 4, 1],
            [1, 3, 1],
            [2, 2, 3, 1, 4],
        ],
    )
    return [ds[i] for i in range(len(ds))]


@pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
def test_padding_mask_zero_weight_and_length_invariance(rnn_type: str) -> None:
    """<PAD> tokens must receive exact 0.0 attention weight and extra padding must not shift logits."""
    set_seed(42)
    model = RansoGuardRNN(
        vocab_size=32,
        embed_dim=16,
        hidden_dim=24,
        num_layers=2,
        rnn_type=rnn_type,
        dropout=0.0,
    )
    model.eval()

    items = _make_sample_items()
    batch_short = collate_padded_traces(items, min_pad_len=10)
    batch_long = collate_padded_traces(items, min_pad_len=32)

    with torch.no_grad():
        logits_short, attn_short = model(
            batch_short["tokens"],
            batch_short["lengths"],
            batch_short["mask"],
            return_attention=True,
        )
        logits_long, attn_long = model(
            batch_long["tokens"],
            batch_long["lengths"],
            batch_long["mask"],
            return_attention=True,
        )

    # Exact 0.0 attention weight on every <PAD> position
    assert torch.all(attn_short[~batch_short["mask"]] == 0.0), "Non-zero PAD weight (short)!"
    assert torch.all(attn_long[~batch_long["mask"]] == 0.0), "Non-zero PAD weight (long)!"

    # Attention weights over valid positions sum to 1.0
    assert torch.allclose(attn_short.sum(dim=1), torch.ones(3), atol=1e-6)
    assert torch.allclose(attn_long.sum(dim=1), torch.ones(3), atol=1e-6)

    # Changing padding length MUST NOT alter output logits or real-token attention
    assert torch.allclose(logits_short, logits_long, atol=1e-5, rtol=1e-5), (
        f"Logits shifted under extra padding: {logits_short} vs {logits_long}"
    )
    assert torch.allclose(
        attn_short[:, :8], attn_long[:, :8], atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
def test_forward_backward_shapes_and_fusion_hooks(rnn_type: str) -> None:
    """Verify shapes, finite gradients, and optional delta_t + category fusion hooks."""
    set_seed(42)
    model = RansoGuardRNN(
        vocab_size=32,
        embed_dim=16,
        hidden_dim=20,
        num_layers=2,
        rnn_type=rnn_type,
        dropout=0.2,
        use_time_features=True,
        use_category_features=True,
        num_categories=8,
        cat_embed_dim=6,
    )
    batch = collate_padded_traces(_make_sample_items())
    logits, attn = model(
        batch["tokens"],
        batch["lengths"],
        batch["mask"],
        delta_t=batch["delta_t"],
        cat_ids=batch["cat_ids"],
        return_attention=True,
    )
    assert logits.shape == (3,)
    assert attn.shape == (3, int(batch["tokens"].size(1)))
    assert torch.isfinite(logits).all()

    loss = nn.BCEWithLogitsLoss()(logits, batch["labels"])
    loss.backward()

    # Check gradients actually reached embedding, time projection, cat embedding, and RNN
    assert model.embedding.weight.grad is not None and model.embedding.weight.grad.abs().sum() > 0
    assert model.time_proj is not None and model.time_proj.weight.grad is not None
    assert model.cat_embedding is not None and model.cat_embedding.weight.grad is not None
    assert model.classifier.weight.grad is not None


def test_one_batch_overfit_sanity() -> None:
    """A small BiGRU must easily memorize a tiny synthetic batch (proves wiring is sound)."""
    set_seed(42)
    ds = APITraceDataset(
        token_ids=[
            [2, 3, 4, 5, 6],
            [2, 3, 5, 6, 4],
            [10, 11, 12, 13],
            [10, 12, 11, 13, 14],
            [3, 2, 4, 6],
            [11, 10, 13, 12],
        ],
        labels=[1, 1, 0, 0, 1, 0],
    )
    batch = collate_padded_traces([ds[i] for i in range(len(ds))])
    model = RansoGuardRNN(vocab_size=20, embed_dim=16, hidden_dim=24, num_layers=2, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    criterion = nn.BCEWithLogitsLoss()

    losses: list[float] = []
    for _ in range(40):
        opt.zero_grad()
        logits = model(batch["tokens"], batch["lengths"], batch["mask"])
        loss = criterion(logits, batch["labels"])
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < 0.05, f"Expected loss < 0.05 after 40 steps, got {losses[-1]:.4f}"
    preds = (torch.sigmoid(model(batch["tokens"], batch["lengths"], batch["mask"])) >= 0.5).float()
    assert torch.equal(preds, batch["labels"])


def test_seed_determinism_identical_val_logits() -> None:
    """Fixed seed (seed=42) must produce identical validation logits across two runs."""
    items = _make_sample_items()
    batch = collate_padded_traces(items, min_pad_len=12)

    def _run_once() -> torch.Tensor:
        set_seed(42)
        model = RansoGuardRNN(vocab_size=32, embed_dim=16, hidden_dim=24, num_layers=2, dropout=0.3)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        crit = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(3):
            opt.zero_grad()
            loss = crit(model(batch["tokens"], batch["lengths"], batch["mask"]), batch["labels"])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            return model(batch["tokens"], batch["lengths"], batch["mask"]).clone()

    out1 = _run_once()
    out2 = _run_once()
    assert torch.equal(out1, out2), f"Non-deterministic logits:\n{out1}\nvs\n{out2}"


def test_xgb_ngram_baseline_and_metrics() -> None:
    """XGBoost n-gram baseline fits strictly on train tokens and returns valid metrics."""
    train_seqs = [
        ["NtOpenKey", "NtClose", "DrawTextExW", "GetCursorPos"],
        ["NtOpenKey", "CoInitializeEx", "DrawTextExW", "NtClose"],
        ["NtOpenKey", "NtClose", "GetForegroundWindow", "DrawTextExW"],
        ["NtOpenKey", "NtClose", "CoInitializeEx", "GetCursorPos"],
        ["CreateProcessInternalW", "CopyFileA", "NtWriteFile", "RegSetValueExA"],
        ["CreateProcessInternalW", "NtWriteFile", "CopyFileA", "RegCreateKeyExA"],
        ["CopyFileA", "RegSetValueExA", "NtWriteFile", "CreateProcessInternalW"],
        ["RegCreateKeyExA", "CreateProcessInternalW", "NtWriteFile", "CopyFileA"],
    ]
    y_train = [0, 0, 0, 0, 1, 1, 1, 1]
    val_seqs = [
        ["UNSEEN_TOKEN_1", "DrawTextExW", "NtClose"],
        ["UNSEEN_TOKEN_2", "CopyFileA", "NtWriteFile"],
    ]
    y_val = [0, 1]

    xgb = XGBNgramBaseline(ngram_range=(1, 3), min_df=1, n_estimators=20, max_depth=3, seed=42)
    xgb.fit(train_seqs, y_train)
    probs = xgb.predict_proba(val_seqs)
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert "UNSEEN_TOKEN_1" not in xgb.vectorizer_.vocabulary_

    metrics = compute_binary_metrics(y_val, probs)
    for key in ("accuracy", "recall", "precision", "f1", "pr_auc", "roc_auc", "fpr_at_95_recall"):
        assert key in metrics
    assert compute_fpr_at_recall(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.95) == 0.0
