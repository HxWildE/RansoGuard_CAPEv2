"""PyTorch Dataset and dynamic-padding collate utilities for unified API traces."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.sensitive_apis import PAD_ID


class APITraceDataset(Dataset):
    """Wraps variable-length unified API trace sequences for PyTorch DataLoader."""

    def __init__(
        self,
        token_ids: Sequence[Sequence[int]],
        labels: Sequence[int],
        delta_t_seqs: Sequence[Sequence[float]] | None = None,
        cat_ids: Sequence[Sequence[int]] | None = None,
        rep_seqs: Sequence[Sequence[int]] | None = None,
    ) -> None:
        if len(token_ids) != len(labels):
            raise ValueError("token_ids and labels must have identical length.")
        self.token_ids = [list(s) for s in token_ids]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.delta_t_seqs = (
            [list(s) for s in delta_t_seqs]
            if delta_t_seqs is not None
            else [[0.0] * len(s) for s in self.token_ids]
        )
        self.cat_ids = (
            [list(s) for s in cat_ids]
            if cat_ids is not None
            else [[0] * len(s) for s in self.token_ids]
        )
        self.rep_seqs = (
            [list(s) for s in rep_seqs]
            if rep_seqs is not None
            else [[1] * len(s) for s in self.token_ids]
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "tokens": self.token_ids[idx],
            "delta_t": self.delta_t_seqs[idx],
            "cat_ids": self.cat_ids[idx],
            "rep": self.rep_seqs[idx],
            "length": len(self.token_ids[idx]),
            "label": float(self.labels[idx]),
        }


def collate_padded_traces(
    batch: Sequence[dict[str, Any]],
    pad_id: int = PAD_ID,
    min_pad_len: int | None = None,
) -> dict[str, torch.Tensor]:
    """Dynamically pad a batch of variable-length traces and build an exact boolean mask.

    ``mask[i, t]`` is ``True`` for real tokens and ``False`` for ``<PAD>`` positions.
    """
    lengths = [max(1, int(item["length"])) for item in batch]
    max_len = max(lengths)
    if min_pad_len is not None:
        max_len = max(max_len, int(min_pad_len))
    bsz = len(batch)

    tokens = torch.full((bsz, max_len), fill_value=pad_id, dtype=torch.long)
    delta_t = torch.zeros((bsz, max_len), dtype=torch.float32)
    cat_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    rep = torch.zeros((bsz, max_len), dtype=torch.float32)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
    length_tensor = torch.tensor(lengths, dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = int(item["length"])
        if seq_len == 0:
            # Safety fallback: single PAD position marked unmasked avoids empty pack_padded
            continue
        tokens[i, :seq_len] = torch.tensor(item["tokens"][:seq_len], dtype=torch.long)
        delta_t[i, :seq_len] = torch.tensor(item["delta_t"][:seq_len], dtype=torch.float32)
        cat_ids[i, :seq_len] = torch.tensor(item["cat_ids"][:seq_len], dtype=torch.long)
        rep[i, :seq_len] = torch.tensor(item["rep"][:seq_len], dtype=torch.float32)
        mask[i, :seq_len] = True

    return {
        "tokens": tokens,
        "delta_t": delta_t,
        "cat_ids": cat_ids,
        "rep": rep,
        "lengths": length_tensor,
        "mask": mask,
        "labels": labels,
    }
