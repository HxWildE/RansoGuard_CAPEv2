"""Deterministic Family-Disjoint (Zero-Day) splits and CP 4 audit for WinMET-Lite."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.preprocess import detect_encryption_onset
from src.data.schema import validate_parquet


def build_family_disjoint_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign every row to a fold [0..n_splits-1] with ZERO family overlap across folds.

    Uses greedy largest-family-first balancing separately for ransomware (label=1)
    and non-ransomware (label=0) families so major families like ``stop`` (412) and
    ``virlock`` (329) sit in *different* folds and every fold contains both classes
    and multiple unseen families.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    # Defensive check: if any family name appears in BOTH label=0 and label=1,
    # group strictly by family name (assigning its majority label for balancing).
    fam_counts = df.groupby("family")["label"].agg(["count", "mean"]).reset_index()
    fam_counts["is_pos"] = (fam_counts["mean"] >= 0.5).astype(int)

    rng = np.random.default_rng(seed)
    fam_to_fold: dict[str, int] = {}

    for cls in (1, 0):
        sub = fam_counts[fam_counts["is_pos"] == cls].copy()
        # Deterministic random tie-break for equal-size families
        sub["_tie"] = rng.random(len(sub))
        sub = sub.sort_values(["count", "_tie"], ascending=[False, True])

        fold_totals = np.zeros(n_splits, dtype=np.int64)
        fold_fams = np.zeros(n_splits, dtype=np.int64)

        for _, row in sub.iterrows():
            # Choose fold with fewest samples for this class; tie-break by fewest families
            best_fold = min(range(n_splits), key=lambda f: (fold_totals[f], fold_fams[f], f))
            fam_to_fold[str(row["family"])] = best_fold
            fold_totals[best_fold] += int(row["count"])
            fold_fams[best_fold] += 1

    folds = df["family"].map(fam_to_fold).to_numpy(dtype=np.int64)
    verify_zero_family_overlap(df, folds, n_splits=n_splits)
    return folds


def verify_zero_family_overlap(
    df: pd.DataFrame,
    folds: np.ndarray,
    n_splits: int = 5,
) -> None:
    """Raise AssertionError if any family leaks between train and val on any fold."""
    if len(df) != len(folds):
        raise AssertionError(f"Length mismatch: df={len(df)} vs folds={len(folds)}")
    unique_folds = set(np.unique(folds).tolist())
    if not unique_folds.issubset(set(range(n_splits))):
        raise AssertionError(f"Unexpected fold IDs: {unique_folds}")

    fams = df["family"].to_numpy()
    for f in range(n_splits):
        val_mask = folds == f
        tr_fams = set(fams[~val_mask].tolist())
        va_fams = set(fams[val_mask].tolist())
        overlap = tr_fams & va_fams
        if overlap:
            raise AssertionError(
                f"FAMILY LEAKAGE DETECTED in fold {f}! Overlapping families: {sorted(overlap)[:10]}"
            )


def run_cp4_audit_and_splits(
    cfg: dict[str, Any],
    out_splits: Path,
    out_summary: Path,
) -> dict[str, Any]:
    """Audit WinMET-Lite, measure pre-encryption onset coverage, and persist splits."""
    df = validate_parquet(cfg["data"]["processed_path"])
    n_splits = int(cfg["cv"]["n_splits"])
    seed = int(cfg["project"]["seed"])
    ps = cfg["data"]["preattack_slicing"]
    window_size = int(ps["window_size"])
    crypto_thr = int(ps["crypto_burst_threshold"])

    folds = build_family_disjoint_folds(df, n_splits=n_splits, seed=seed)

    # Compute encryption-onset diagnostics across all 30,603 traces
    onset_pos_reasons: Counter[str] = Counter()
    onset_neg_reasons: Counter[str] = Counter()
    onset_pos_idxs: list[int] = []
    onset_neg_idxs: list[int] = []
    onset_pos_lt20 = 0
    onset_pos_lt50 = 0

    for lbl, seq in zip(df["label"], df["api_seq"]):
        idx, reason = detect_encryption_onset(
            seq,
            window_size=window_size,
            crypto_burst_threshold=crypto_thr,
            file_burst_threshold=6,
        )
        if lbl == 1:
            onset_pos_reasons[reason] += 1
            if idx is not None:
                onset_pos_idxs.append(idx)
                if idx < 20:
                    onset_pos_lt20 += 1
                if idx < 50:
                    onset_pos_lt50 += 1
        else:
            onset_neg_reasons[reason] += 1
            if idx is not None:
                onset_neg_idxs.append(idx)

    # Per-fold summary
    fold_summaries: list[dict[str, Any]] = []
    for f in range(n_splits):
        sub = df[folds == f]
        pos_sub = sub[sub["label"] == 1]
        neg_sub = sub[sub["label"] == 0]
        top_pos_fams = {k: int(v) for k, v in pos_sub["family"].value_counts().head(8).items()}
        fold_summaries.append(
            {
                "fold": f,
                "n_val": int(len(sub)),
                "n_pos": int(len(pos_sub)),
                "n_neg": int(len(neg_sub)),
                "pos_rate": round(float(len(pos_sub) / max(len(sub), 1)), 4),
                "n_pos_families": int(pos_sub["family"].nunique()),
                "n_neg_families": int(neg_sub["family"].nunique()),
                "top_pos_families": top_pos_fams,
            }
        )

    # Category vocabulary (strictly saved with deterministic order)
    cat_counts: Counter[str] = Counter()
    for cats in df["cat_seq"]:
        cat_counts.update(cats)
    lens = df["api_seq"].apply(len).to_numpy()
    raw_est = df["rep_seq"].apply(sum).to_numpy()
    durs = df["delta_t_seq"].apply(lambda s: float(np.sum(s))).to_numpy()
    zero_dt = sum(sum(1 for d in s if d == 0.0) for s in df["delta_t_seq"])
    total_toks = int(lens.sum())

    # Save exact sample_id -> fold mapping (gitignored under data/processed/)
    out_splits.parent.mkdir(parents=True, exist_ok=True)
    split_payload = {
        "strategy": "balanced_family_disjoint_group_kfold",
        "n_splits": n_splits,
        "seed": seed,
        "sample_to_fold": {
            str(sid): int(f) for sid, f in zip(df["sample_id"], folds)
        },
        "preattack_params": {
            "window_size": window_size,
            "crypto_burst_threshold": crypto_thr,
            "file_burst_threshold": 6,
        },
    }
    out_splits.write_text(json.dumps(split_payload), encoding="utf-8")

    # Small summary JSON tracked under findings/
    def _quantiles(arr: list[int]) -> dict[str, float]:
        if not arr:
            return {}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "count": int(len(a)),
            "min": float(np.min(a)),
            "p10": float(np.percentile(a, 10)),
            "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)),
            "p75": float(np.percentile(a, 75)),
            "p95": float(np.percentile(a, 95)),
            "max": float(np.max(a)),
        }

    summary = {
        "dataset": {
            "rows": int(len(df)),
            "n_pos": int((df["label"] == 1).sum()),
            "n_neg": int((df["label"] == 0).sum()),
            "pos_rate": round(float((df["label"] == 1).mean()), 4),
            "n_pos_families": int(df.loc[df["label"] == 1, "family"].nunique()),
            "n_neg_families": int(df.loc[df["label"] == 0, "family"].nunique()),
            "total_collapsed_tokens": total_toks,
            "total_est_raw_tokens": int(raw_est.sum()),
            "collapse_removed_pct": round(100.0 * (1.0 - total_toks / max(float(raw_est.sum()), 1.0)), 2),
            "zero_dt_ratio": round(float(zero_dt / max(total_toks, 1)), 4),
            "duration_p50_s": round(float(np.median(durs)), 2),
            "duration_p95_s": round(float(np.percentile(durs, 95)), 2),
            "duration_max_s": round(float(np.max(durs)), 2),
            "n_categories": len(cat_counts),
            "categories": [k for k, _ in cat_counts.most_common()],
            "len_p5": float(np.percentile(lens, 5)),
            "len_median": float(np.median(lens)),
            "len_p95": float(np.percentile(lens, 95)),
        },
        "preattack_onset": {
            "params": split_payload["preattack_params"],
            "ransomware_reasons": dict(onset_pos_reasons),
            "non_ransomware_reasons": dict(onset_neg_reasons),
            "ransomware_onset_quantiles": _quantiles(onset_pos_idxs),
            "non_ransomware_onset_quantiles": _quantiles(onset_neg_idxs),
            "ransomware_onset_lt20": onset_pos_lt20,
            "ransomware_onset_lt50": onset_pos_lt50,
        },
        "folds": fold_summaries,
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[done] Saved splits -> {out_splits}")
    print(f"[done] Saved audit summary -> {out_summary}")
    print("\n--- Pre-Attack Onset Summary ---")
    print("  Ransomware reasons    :", dict(onset_pos_reasons))
    print("  Non-ransomware reasons:", dict(onset_neg_reasons))
    print("  Ransomware onset idx  :", _quantiles(onset_pos_idxs))
    print(f"  Ransomware onset <20: {onset_pos_lt20} | <50: {onset_pos_lt50}")
    print("\n--- Balanced Family-Disjoint 5-Fold Summary (Zero Overlap Verified!) ---")
    for fs in fold_summaries:
        print(
            f"  Fold {fs['fold']} | val={fs['n_val']:5d} | pos={fs['n_pos']:3d} ({fs['n_pos_families']:2d} fams) "
            f"| neg={fs['n_neg']:4d} ({fs['n_neg_families']:3d} fams) | top_pos={fs['top_pos_families']}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CP4 WinMET audit and family-disjoint splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/winmet_ransoguard.yaml"))
    parser.add_argument("--out-splits", type=Path, default=Path("data/processed/winmet_splits.json"))
    parser.add_argument("--out-summary", type=Path, default=Path("findings/cp4_winmet_audit.json"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_cp4_audit_and_splits(cfg, args.out_splits, args.out_summary)


if __name__ == "__main__":
    main()
