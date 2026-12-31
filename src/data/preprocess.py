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


# Verified real CAPEv2 WinMET APIs (CP 4 audit across 50M tokens):
# Generic hashing (CryptCreateHash/CryptHashData) is excluded because benign/non-ransomware
# malware calls it >100k times; these APIs specifically mark encryption/mass-file mutation.
STRONG_CRYPTO_APIS: frozenset[str] = frozenset(
    {
        "BCryptEncrypt",
        "CryptEncrypt",
        "CryptGenKey",
    }
)

FILE_MUTATION_APIS: frozenset[str] = frozenset(
    {
        "NtWriteFile",
        "NtSetInformationFile",
        "DeleteFileW",
        "MoveFileWithProgressTransactedW",
        "CopyFileW",
        "CopyFileExW",
        "NtDeleteFile",
    }
)

RENAME_DELETE_APIS: frozenset[str] = frozenset(
    {
        "NtSetInformationFile",
        "DeleteFileW",
        "MoveFileWithProgressTransactedW",
        "CopyFileW",
        "CopyFileExW",
        "NtDeleteFile",
    }
)


def detect_encryption_onset(
    api_seq: Sequence[str],
    window_size: int = 15,
    crypto_burst_threshold: int = 3,
    file_burst_threshold: int = 6,
) -> tuple[int | None, str]:
    """Locate the earliest sustained encryption or mass file-mutation onset index.

    Returns:
        Tuple ``(onset_index, reason)`` where ``onset_index`` is the 0-based index
        of the first offending API call inside the triggering burst (or ``None`` if
        no onset burst appears within the trace). ``reason`` is one of
        ``"crypto_burst"``, ``"file_mutation_burst"``, or ``"none"``.
    """
    n = len(api_seq)
    if n == 0:
        return None, "none"

    for start in range(n):
        end = min(n, start + window_size)
        window = api_seq[start:end]

        if api_seq[start] in STRONG_CRYPTO_APIS:
            crypto_hits = sum(1 for a in window if a in STRONG_CRYPTO_APIS)
            if crypto_hits >= crypto_burst_threshold:
                return start, "crypto_burst"

        if api_seq[start] in FILE_MUTATION_APIS:
            mut_hits = sum(1 for a in window if a in FILE_MUTATION_APIS)
            has_destructive = any(a in RENAME_DELETE_APIS for a in window)
            if mut_hits >= file_burst_threshold and has_destructive:
                return start, "file_mutation_burst"

    return None, "none"


def slice_preattack(
    api_seq: Sequence[str],
    delta_t_seq: Sequence[float],
    cat_seq: Sequence[str],
    rep_seq: Sequence[int],
    window_size: int = 15,
    crypto_burst_threshold: int = 3,
    file_burst_threshold: int = 6,
    fallback_max_len: int = 500,
) -> tuple[list[str], list[float], list[str], list[int], int | None, str]:
    """Slice a trace strictly PRIOR to detected encryption/file-mutation onset.

    If no onset is detected within the trace, returns up to ``fallback_max_len``
    tokens. Note: if onset occurs at index ``0``, returns empty lists so callers
    can explicitly filter or audit zero-prefix traces rather than leaking post-onset
    behavior silently.
    """
    onset_idx, reason = detect_encryption_onset(
        api_seq,
        window_size=window_size,
        crypto_burst_threshold=crypto_burst_threshold,
        file_burst_threshold=file_burst_threshold,
    )
    cut = onset_idx if onset_idx is not None else min(len(api_seq), fallback_max_len)
    return (
        list(api_seq[:cut]),
        list(delta_t_seq[:cut]),
        list(cat_seq[:cut]),
        list(rep_seq[:cut]),
        onset_idx,
        reason,
    )
