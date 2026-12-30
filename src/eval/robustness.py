"""Adversarial / noise robustness stress tests: benign junk-API injection & window-3 swaps."""

from __future__ import annotations

import random
from collections import Counter
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import APITraceDataset, collate_padded_traces
from src.data.sensitive_apis import SensitiveAPISelector
from src.eval.metrics import compute_binary_metrics
from src.models.ransoguard_rnn import RansoGuardRNN
from src.models.xgb_ngram import XGBNgramBaseline


def extract_benign_api_pool(
    train_seqs: Sequence[Sequence[str]],
    train_labels: Sequence[int],
    top_n: int = 30,
) -> list[str]:
    """Build benign junk-API pool strictly from the training fold (label == 0)."""
    counts: Counter[str] = Counter()
    for seq, lbl in zip(train_seqs, train_labels):
        if int(lbl) == 0:
            counts.update(str(tok) for tok in seq)
    if not counts:
        raise ValueError("No benign training samples found to construct junk-API pool.")
    return [api for api, _ in counts.most_common(top_n)]


def perturb_inject_benign(
    seqs: Sequence[Sequence[str]],
    benign_pool: Sequence[str],
    rate: float,
    seed: int = 42,
) -> list[list[str]]:
    """Inject ``round(len(seq) * rate)`` benign API calls at random positions per trace."""
    if rate < 0.0:
        raise ValueError(f"Injection rate must be >= 0, got {rate}.")
    if rate == 0.0 or not benign_pool:
        return [list(s) for s in seqs]

    rng = random.Random(seed)
    pool = list(benign_pool)
    perturbed: list[list[str]] = []
    for seq in seqs:
        out = [str(tok) for tok in seq]
        n_inject = max(1, int(round(len(out) * rate))) if len(out) > 0 else 0
        for _ in range(n_inject):
            pos = rng.randint(0, len(out))
            out.insert(pos, rng.choice(pool))
        perturbed.append(out)
    return perturbed


def perturb_window_swaps(
    seqs: Sequence[Sequence[str]],
    window_size: int = 3,
    swap_prob: float = 1.0,
    seed: int = 42,
) -> list[list[str]]:
    """Randomly swap two tokens inside each non-overlapping window of size ``window_size``.

    Preserves the exact token multiset while testing sensitivity to local API ordering.
    """
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}.")

    rng = random.Random(seed)
    perturbed: list[list[str]] = []
    for seq in seqs:
        out = [str(tok) for tok in seq]
        for start in range(0, len(out) - 1, window_size):
            end = min(start + window_size, len(out))
            if end - start >= 2 and rng.random() <= swap_prob:
                i, j = rng.sample(range(start, end), 2)
                out[i], out[j] = out[j], out[i]
        perturbed.append(out)
    return perturbed


@torch.no_grad()
def eval_rnn_on_seqs(
    model: RansoGuardRNN,
    selector: SensitiveAPISelector,
    seqs: Sequence[Sequence[str]],
    labels: np.ndarray,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a fitted RansoGuardRNN on arbitrary (truncated/perturbed) sequences."""
    ids = selector.encode_batch(seqs, max_len=max_seq_len)
    loader = DataLoader(
        APITraceDataset(ids, labels),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_padded_traces,
        num_workers=0,
    )
    model.eval()
    probs_list: list[np.ndarray] = []
    for batch in loader:
        logits = model(
            batch["tokens"].to(device),
            batch["lengths"],
            batch["mask"].to(device),
        )
        probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(probs_list)
    return compute_binary_metrics(labels, probs)


def eval_xgb_on_seqs(
    model: XGBNgramBaseline,
    seqs: Sequence[Sequence[str]],
    labels: np.ndarray,
) -> dict[str, float]:
    """Evaluate a fitted XGBNgramBaseline on arbitrary (truncated/perturbed) sequences."""
    probs = model.predict_proba(seqs)
    return compute_binary_metrics(labels, probs)
