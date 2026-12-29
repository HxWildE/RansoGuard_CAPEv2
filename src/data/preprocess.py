"""Sequence preprocessing utilities: duplicate collapsing and early-prefix truncation."""

from __future__ import annotations

from typing import Sequence


def collapse_consecutive_repeats(
    api_seq: Sequence[str],
    delta_t_seq: Sequence[float] | None = None,
    cat_seq: Sequence[str] | None = None,
    max_repeat_cap: int = 2,
) -> tuple[list[str], list[float], list[str], list[int]]:
    """Collapse runs of consecutive identical API calls while preserving exact repeat counts.

    For a run of length ``r`` of the same API token:
    - If ``r <= max_repeat_cap``: emit all ``r`` tokens, each with ``rep = 1``.
    - If ``r > max_repeat_cap``: emit ``max_repeat_cap`` tokens, where the first
      ``max_repeat_cap - 1`` tokens have ``rep = 1`` and the final emitted token
      absorbs the remainder (``rep = r - (max_repeat_cap - 1)``), and sums the
      collapsed ``delta_t`` values so total elapsed duration is preserved.

    Args:
        api_seq: Ordered list of Windows API names.
        delta_t_seq: Optional per-call time deltas (zero-filled if None).
        cat_seq: Optional per-call API categories (empty-filled if None).
        max_repeat_cap: Maximum consecutive occurrences kept (>= 1).

    Returns:
        Tuple of ``(collapsed_apis, collapsed_delta_t, collapsed_cats, rep_counts)``.
    """
    if max_repeat_cap < 1:
        raise ValueError(f"max_repeat_cap must be >= 1, got {max_repeat_cap}.")

    n = len(api_seq)
    if n == 0:
        return [], [], [], []

    dts = [float(x) for x in delta_t_seq] if delta_t_seq is not None else [0.0] * n
    cats = [str(x) for x in cat_seq] if cat_seq is not None else [""] * n
    if not (len(dts) == n and len(cats) == n):
        raise ValueError(
            f"Input sequence length mismatch: api={n}, delta_t={len(dts)}, cat={len(cats)}"
        )

    out_apis: list[str] = []
    out_dts: list[float] = []
    out_cats: list[str] = []
    out_reps: list[int] = []

    i = 0
    while i < n:
        tok = str(api_seq[i]).strip()
        if not tok:
            i += 1
            continue

        # Scan full consecutive run of identical cleaned token
        j = i + 1
        while j < n and str(api_seq[j]).strip() == tok:
            j += 1

        run_len = j - i
        if run_len <= max_repeat_cap:
            for k in range(i, j):
                out_apis.append(tok)
                out_dts.append(dts[k])
                out_cats.append(cats[k])
                out_reps.append(1)
        else:
            keep_single = max_repeat_cap - 1
            for k in range(i, i + keep_single):
                out_apis.append(tok)
                out_dts.append(dts[k])
                out_cats.append(cats[k])
                out_reps.append(1)

            tail_start = i + keep_single
            out_apis.append(tok)
            out_dts.append(float(sum(dts[tail_start:j])))
            out_cats.append(cats[tail_start])
            out_reps.append(j - tail_start)

        i = j

    return out_apis, out_dts, out_cats, out_reps


def truncate_prefix(
    api_seq: Sequence[str],
    delta_t_seq: Sequence[float],
    cat_seq: Sequence[str],
    rep_seq: Sequence[int],
    max_len: int,
) -> tuple[list[str], list[float], list[str], list[int]]:
    """Slice a unified trace strictly to its first ``max_len`` tokens."""
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}.")
    return (
        list(api_seq[:max_len]),
        list(delta_t_seq[:max_len]),
        list(cat_seq[:max_len]),
        list(rep_seq[:max_len]),
    )
