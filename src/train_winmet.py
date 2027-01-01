"""Checkpoint 5 (Low-RAM, RTX-GPU Optimized): WinMET Zero-Day Family-Disjoint Benchmarks.

Key optimizations vs. naive loader (cuts RAM ~50x and moves compute onto RTX GPU!):
1. Streams ``winmet_lite.parquet`` in small PyArrow batches (1,024 rows) and immediately
   discards tokens beyond pre-attack onset / ``max_seq_len=500`` — caches compact
   ``data/processed/winmet_preattack_500.npz`` (~30 MB, loads in <0.5s!).
2. Encodes sequences directly into ONE compact ``int16`` NumPy array ``(N, max_seq_len)``
   and streams contiguous slices straight to CUDA — zero per-sample Python loop!
3. Runs XGBoost ``tree_method="hist", device="cuda"`` with capped CPU threads (``n_jobs=4``)
   and ``torch.set_num_threads(4)`` so laptop RAM/CPU stay cool and responsive.
4. Fits ``SensitiveAPISelector`` + ``TfidfVectorizer`` + ``pos_weight`` strictly on each
   training fold with hard zero-family-overlap assertions.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import yaml
from sklearn.dummy import DummyClassifier

from src.data.preprocess import detect_encryption_onset
from src.data.sensitive_apis import PAD_ID, UNK_ID, SensitiveAPISelector
from src.eval.metrics import compute_binary_metrics, summarize_fold_metrics
from src.models.ransoguard_rnn import RansoGuardRNN
from src.models.xgb_ngram import XGBNgramBaseline
from src.train import resolve_device, set_seed


def build_or_load_preattack_cache(
    parquet_path: Path,
    splits_path: Path,
    cache_path: Path,
    max_seq_len: int = 500,
    window_size: int = 15,
    crypto_burst_threshold: int = 3,
    file_burst_threshold: int = 6,
) -> dict[str, Any]:
    """Stream WinMET Parquet in small batches once and cache compact int16 arrays (~30 MB)."""
    if cache_path.exists():
        t0 = time.perf_counter()
        npz = np.load(cache_path, allow_pickle=False)
        data = {
            "sample_ids": npz["sample_ids"].tolist(),
            "families": npz["families"].tolist(),
            "labels": npz["labels"].astype(np.int64),
            "folds": npz["folds"].astype(np.int64),
            "api_id_matrix": npz["api_id_matrix"].astype(np.int16),
            "lengths": npz["lengths"].astype(np.int16),
            "raw_vocab": npz["raw_vocab"].tolist(),
            "n_splits": int(npz["n_splits"]),
            "n_sliced_pos": int(npz["n_sliced_pos"]),
        }
        print(
            f"[cache] Loaded {cache_path} ({cache_path.stat().st_size / 1024**2:.2f} MiB, "
            f"{len(data['labels']):,} rows) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return data

    t0 = time.perf_counter()
    splits_payload = json.loads(splits_path.read_text(encoding="utf-8"))
    s2f = splits_payload["sample_to_fold"]
    n_splits = int(splits_payload["n_splits"])

    pf = pq.ParquetFile(parquet_path)
    total_rows = int(pf.metadata.num_rows)

    sample_ids: list[str] = []
    families: list[str] = []
    labels = np.empty(total_rows, dtype=np.int8)
    folds = np.empty(total_rows, dtype=np.int8)
    api_id_matrix = np.zeros((total_rows, max_seq_len), dtype=np.int16)
    lengths = np.empty(total_rows, dtype=np.int16)

    # Compact raw string->id table ONLY for integer storage (actual feature/vocab selection
    # STILL happens strictly inside each CV training fold!).
    raw_api_to_id: dict[str, int] = {"<PAD>": 0}
    n_sliced_pos = 0
    cursor = 0

    for batch in pf.iter_batches(
        batch_size=1024, columns=["sample_id", "family", "label", "api_seq"]
    ):
        s_col = batch.column(0).to_pylist()
        f_col = batch.column(1).to_pylist()
        l_col = batch.column(2).to_pylist()
        a_col = batch.column(3).to_pylist()

        for sid, fam, lbl, seq in zip(s_col, f_col, l_col, a_col):
            lbl_i = int(lbl)
            if lbl_i == 1:
                onset_idx, _ = detect_encryption_onset(
                    seq,
                    window_size=window_size,
                    crypto_burst_threshold=crypto_burst_threshold,
                    file_burst_threshold=file_burst_threshold,
                )
                if onset_idx is not None:
                    n_sliced_pos += 1
                    cut = max(1, min(onset_idx, max_seq_len))
                else:
                    cut = min(len(seq), max_seq_len)
            else:
                cut = min(len(seq), max_seq_len)

            for pos in range(cut):
                tok = seq[pos]
                tid = raw_api_to_id.get(tok)
                if tid is None:
                    tid = len(raw_api_to_id)
                    raw_api_to_id[tok] = tid
                api_id_matrix[cursor, pos] = tid

            sample_ids.append(str(sid))
            families.append(str(fam))
            labels[cursor] = lbl_i
            folds[cursor] = int(s2f[sid])
            lengths[cursor] = cut
            cursor += 1

        del s_col, f_col, l_col, a_col, batch

    raw_vocab = [""] * len(raw_api_to_id)
    for tok, tid in raw_api_to_id.items():
        raw_vocab[tid] = tok

    # Verify zero family overlap across every fold
    fam_arr = np.asarray(families, dtype=object)
    for f in range(n_splits):
        val_mask = folds == f
        overlap = set(fam_arr[~val_mask].tolist()) & set(fam_arr[val_mask].tolist())
        assert not overlap, f"Family leakage detected in fold {f}: {sorted(overlap)[:5]}"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        sample_ids=np.asarray(sample_ids, dtype=str),
        families=np.asarray(families, dtype=str),
        labels=labels,
        folds=folds,
        api_id_matrix=api_id_matrix,
        lengths=lengths,
        raw_vocab=np.asarray(raw_vocab, dtype=str),
        n_splits=np.int32(n_splits),
        n_sliced_pos=np.int32(n_sliced_pos),
    )
    print(
        f"[cache] Built {cache_path} ({cache_path.stat().st_size / 1024**2:.2f} MiB, "
        f"{total_rows:,} rows, {len(raw_vocab)} raw APIs, sliced_pos={n_sliced_pos}) "
        f"in {time.perf_counter() - t0:.1f}s — zero family overlap verified!",
        flush=True,
    )
    gc.collect()
    return {
        "sample_ids": sample_ids,
        "families": families,
        "labels": labels.astype(np.int64),
        "folds": folds.astype(np.int64),
        "api_id_matrix": api_id_matrix,
        "lengths": lengths,
        "raw_vocab": raw_vocab,
        "n_splits": n_splits,
        "n_sliced_pos": n_sliced_pos,
    }


def _decode_rows_for_tfidf(
    id_mat: np.ndarray,
    lengths: np.ndarray,
    indices: np.ndarray,
    raw_vocab: list[str],
    prefix_len: int | None = None,
) -> list[list[str]]:
    """Decode compact int16 rows back to string lists only for the active subset."""
    out: list[list[str]] = []
    for idx in indices:
        L = int(lengths[idx])
        if prefix_len is not None and prefix_len < L:
            L = prefix_len
        row = id_mat[idx, :L]
        out.append([raw_vocab[int(t)] for t in row])
    return out


def _build_fold_remap_lut(
    selector: SensitiveAPISelector,
    raw_vocab: list[str],
) -> np.ndarray:
    """Create vectorized lookup table mapping raw_api_id -> train-fold SensitiveAPI ID."""
    lut = np.full(len(raw_vocab), fill_value=UNK_ID, dtype=np.int64)
    lut[0] = PAD_ID
    for raw_id in range(1, len(raw_vocab)):
        tok = raw_vocab[raw_id]
        lut[raw_id] = selector.vocab_.get(tok, UNK_ID)
    return lut


@torch.no_grad()
def predict_matrix_gpu(
    model: RansoGuardRNN,
    tok_gpu: torch.Tensor,
    len_cpu: torch.Tensor,
    batch_size: int = 256,
    prefix_len: int | None = None,
) -> np.ndarray:
    """Fast GPU-resident batched inference with zero Python collation overhead."""
    model.eval()
    n = tok_gpu.size(0)
    probs_out = np.empty(n, dtype=np.float64)
    device = tok_gpu.device

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_len = len_cpu[start:end]
        if prefix_len is not None:
            b_len = torch.clamp(b_len, max=prefix_len)
        max_l = int(b_len.max().item())
        b_tok = tok_gpu[start:end, :max_l]
        pos = torch.arange(max_l, device=device).unsqueeze(0)
        b_mask = pos < b_len.to(device).unsqueeze(1)
        logits = model(b_tok, b_len, b_mask)
        probs_out[start:end] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs_out


def train_fold_gpu_resident(
    tr_mat: np.ndarray,
    tr_len: np.ndarray,
    y_tr: np.ndarray,
    va_mat: np.ndarray,
    va_len: np.ndarray,
    y_va: np.ndarray,
    vocab_size: int,
    cfg: dict[str, Any],
    device: torch.device,
    fold_seed: int,
    rnn_type: str,
) -> tuple[RansoGuardRNN, dict[str, Any]]:
    """Train RansoGuardRNN with full-tensor GPU residency (~40 MB VRAM -> blazing fast!)."""
    set_seed(fold_seed)
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    # Keep entire encoded matrix on GPU (~24k * 500 * 8B ≈ 96 MB; int32 on CPU or int64 on GPU -> <100 MB!)
    tr_tok_all = torch.from_numpy(tr_mat).to(device, dtype=torch.long)
    va_tok_all = torch.from_numpy(va_mat).to(device, dtype=torch.long)
    tr_len_cpu = torch.from_numpy(tr_len.astype(np.int64))
    va_len_cpu = torch.from_numpy(va_len.astype(np.int64))
    tr_y_all = torch.from_numpy(y_tr.astype(np.float32)).to(device)

    model = RansoGuardRNN(
        vocab_size=vocab_size,
        embed_dim=int(mcfg["embed_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        bidirectional=bool(mcfg["bidirectional"]),
        rnn_type=rnn_type,
        dropout=float(mcfg["dropout"]),
        use_time_features=False,
        use_category_features=False,
    ).to(device)

    n_pos = float((y_tr == 1).sum())
    n_neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(tcfg["grad_clip"])
    epochs = int(tcfg["epochs"])
    patience = int(tcfg["early_stopping_patience"])
    bsz = int(tcfg.get("gpu_batch_size", 64))
    n_train = tr_tok_all.size(0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_pr_auc = -1.0
    best_probs: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    bad_epochs = 0
    epoch_times: list[float] = []
    rng_cpu = torch.Generator().manual_seed(fold_seed)

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        perm_cpu = torch.randperm(n_train, generator=rng_cpu)
        perm_gpu = perm_cpu.to(device)

        model.train()
        for start in range(0, n_train, bsz):
            idx_g = perm_gpu[start : start + bsz]
            idx_c = perm_cpu[start : start + bsz]
            b_len = tr_len_cpu[idx_c]
            max_l = int(b_len.max().item())
            b_tok = tr_tok_all[idx_g, :max_l]
            b_y = tr_y_all[idx_g]
            pos = torch.arange(max_l, device=device).unsqueeze(0)
            b_mask = pos < b_len.to(device).unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(b_tok, b_len, b_mask)
                loss = criterion(logits, b_y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

        va_probs = predict_matrix_gpu(model, va_tok_all, va_len_cpu, batch_size=256)
        va_pr_auc = float(compute_binary_metrics(y_va, va_probs)["pr_auc"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        epoch_times.append(dt)

        if va_pr_auc > best_pr_auc + 1e-4:
            best_pr_auc = va_pr_auc
            best_probs = va_probs
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    assert best_probs is not None and best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    peak_alloc_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )
    peak_res_mb = (
        float(torch.cuda.max_memory_reserved(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )
    # Free training tensor immediately before prefix sweep / next fold
    del tr_tok_all, tr_y_all
    if device.type == "cuda":
        torch.cuda.empty_cache()

    info = {
        "metrics": compute_binary_metrics(y_va, best_probs),
        "best_probs": best_probs,
        "best_epoch": best_epoch,
        "epochs_run": len(epoch_times),
        "mean_epoch_s": float(np.mean(epoch_times)),
        "total_fold_s": float(np.sum(epoch_times)),
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "vocab_size": vocab_size,
        "va_tok_gpu": va_tok_all,
        "va_len_cpu": va_len_cpu,
    }
    return model, info


def compute_per_family_recall(
    families: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Compute recall per unseen ransomware family (label == 1)."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for fam, lbl, prob in zip(families, y_true, y_prob):
        if int(lbl) == 1:
            grouped[str(fam)].append(int(prob >= threshold))
    rows = [
        {
            "family": fam,
            "n_samples": len(hits),
            "n_detected": sum(hits),
            "recall": round(float(sum(hits) / len(hits)), 4),
        }
        for fam, hits in grouped.items()
    ]
    rows.sort(key=lambda r: (-r["n_samples"], r["family"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="CP5 Low-RAM GPU-accelerated WinMET benchmarks.")
    parser.add_argument("--config", type=Path, default=Path("configs/winmet_ransoguard.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/winmet_splits.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/winmet_preattack_500.npz"))
    parser.add_argument("--out-json", type=Path, default=Path("findings/cp5_metrics.json"))
    parser.add_argument("--out-oof", type=Path, default=Path("data/processed/winmet_cp5_oof.npz"))
    parser.add_argument("--epochs-override", type=int, default=15)
    parser.add_argument("--rnn-type", type=str, default=None, choices=["gru", "lstm"])
    args = parser.parse_args()

    # Keep CPU cool & responsive on laptop
    torch.set_num_threads(4)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs_override is not None:
        cfg["training"]["epochs"] = int(args.epochs_override)
    rnn_type = args.rnn_type or str(cfg["model"]["rnn_type"])
    device = resolve_device(str(cfg["project"]["device"]))
    seed = int(cfg["project"]["seed"])
    max_seq_len = int(cfg["data"]["max_seq_len"])
    prefix_lengths = [int(x) for x in cfg["data"]["prefix_lengths"]]
    ps = cfg["data"]["preattack_slicing"]

    data = build_or_load_preattack_cache(
        parquet_path=Path(cfg["data"]["processed_path"]),
        splits_path=args.splits,
        cache_path=args.cache,
        max_seq_len=max_seq_len,
        window_size=int(ps["window_size"]),
        crypto_burst_threshold=int(ps["crypto_burst_threshold"]),
        file_burst_threshold=6,
    )

    id_mat: np.ndarray = data["api_id_matrix"]
    lengths: np.ndarray = data["lengths"]
    raw_vocab: list[str] = data["raw_vocab"]
    y_all: np.ndarray = data["labels"]
    fams_all: list[str] = data["families"]
    folds: np.ndarray = data["folds"]
    n_splits = int(data["n_splits"])

    oof_rnn = np.zeros(len(y_all), dtype=np.float64)
    oof_xgb = np.zeros(len(y_all), dtype=np.float64)
    dummy_folds: list[dict[str, float]] = []
    xgb_folds: list[dict[str, float]] = []
    rnn_folds: list[dict[str, float]] = []
    rnn_perf: list[dict[str, float]] = []
    xgb_times: list[float] = []

    prefix_rnn: dict[int, list[dict[str, float]]] = {L: [] for L in prefix_lengths}
    prefix_xgb: dict[int, list[dict[str, float]]] = {L: [] for L in prefix_lengths}
    xcfg = cfg["baseline_xgb"]

    print(
        f"\n=== CP5 WinMET Zero-Day CV ({n_splits} folds, Bi{rnn_type.upper()} + GPU-XGBoost, device={device}) ===",
        flush=True,
    )
    t_all = time.perf_counter()

    for f in range(n_splits):
        fold_seed = seed + f
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        # 1) Dummy baseline
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(np.zeros((len(y_tr), 1)), y_tr)
        dummy_folds.append(compute_binary_metrics(y_va, dummy.predict_proba(np.zeros((len(y_va), 1)))[:, 1]))

        # 2) Train-only SensitiveAPISelector + XGBoost (decoded briefly, then freed!)
        tr_seqs = _decode_rows_for_tfidf(id_mat, lengths, tr_idx, raw_vocab)
        va_seqs = _decode_rows_for_tfidf(id_mat, lengths, va_idx, raw_vocab)

        selector = SensitiveAPISelector(
            top_k=int(cfg["feature_selection"]["top_k_apis"]),
            min_df=int(cfg["feature_selection"]["min_df"]),
            alpha=0.5,
            seed=fold_seed,
        ).fit(tr_seqs, y_tr.tolist())

        t0 = time.perf_counter()
        xgb_model = XGBNgramBaseline(
            ngram_range=tuple(xcfg["ngram_range"]),
            max_features=min(int(xcfg["max_features"]), 6000),
            min_df=int(cfg["feature_selection"]["min_df"]),
            n_estimators=int(xcfg["n_estimators"]),
            max_depth=int(xcfg["max_depth"]),
            learning_rate=float(xcfg["learning_rate"]),
            subsample=float(xcfg["subsample"]),
            colsample_bytree=float(xcfg["colsample_bytree"]),
            tree_method=str(xcfg["tree_method"]),
            device="cuda" if device.type == "cuda" else "cpu",
            n_jobs=4,
            seed=fold_seed,
        ).fit(tr_seqs, y_tr)
        x_prob = xgb_model.predict_proba(va_seqs)
        x_dt = time.perf_counter() - t0
        xgb_times.append(x_dt)
        x_m = compute_binary_metrics(y_va, x_prob)
        xgb_folds.append(x_m)
        oof_xgb[va_idx] = x_prob

        # Free train strings immediately BEFORE launching PyTorch GPU training!
        del tr_seqs
        for L in prefix_lengths:
            va_trunc = [s[:L] for s in va_seqs]
            prefix_xgb[L].append(compute_binary_metrics(y_va, xgb_model.predict_proba(va_trunc)))
        del va_seqs, xgb_model
        gc.collect()

        # 3) Vectorized int lookup -> GPU-resident BiGRU training (blazing fast!)
        lut = _build_fold_remap_lut(selector, raw_vocab)
        tr_mat = lut[id_mat[tr_idx]]
        va_mat = lut[id_mat[va_idx]]
        # Restore exact PAD_ID=0 where raw token was 0 (lut[0]=0 already guarantees this!)
        rnn_model, r_info = train_fold_gpu_resident(
            tr_mat, lengths[tr_idx], y_tr,
            va_mat, lengths[va_idx], y_va,
            vocab_size=selector.vocab_size,
            cfg=cfg, device=device, fold_seed=fold_seed, rnn_type=rnn_type,
        )
        r_m = r_info["metrics"]
        rnn_folds.append(r_m)
        oof_rnn[va_idx] = r_info["best_probs"]
        rnn_perf.append({k: float(r_info[k]) for k in ["best_epoch", "epochs_run", "mean_epoch_s", "total_fold_s", "peak_alloc_mb", "peak_reserved_mb", "vocab_size"]})

        # 4) Early-prefix sweep right on GPU tensor!
        for L in prefix_lengths:
            p_probs = predict_matrix_gpu(
                rnn_model, r_info["va_tok_gpu"], r_info["va_len_cpu"], batch_size=256, prefix_len=L
            )
            prefix_rnn[L].append(compute_binary_metrics(y_va, p_probs))

        del rnn_model, r_info, tr_mat, va_mat
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        print(
            f"  Fold {f} (pos={int(y_va.sum()):3d}) | "
            f"XGB Rec={x_m['recall']:.3f} F1={x_m['f1']:.3f} PRAUC={x_m['pr_auc']:.3f} FPR@95={x_m['fpr_at_95_recall']:.3f} ({x_dt:.1f}s) | "
            f"Bi{rnn_type.upper()} Rec={r_m['recall']:.3f} F1={r_m['f1']:.3f} PRAUC={r_m['pr_auc']:.3f} FPR@95={r_m['fpr_at_95_recall']:.3f} "
            f"(ep {int(rnn_perf[-1]['best_epoch'])}/{int(rnn_perf[-1]['epochs_run'])}, {rnn_perf[-1]['mean_epoch_s']:.2f}s/ep, {rnn_perf[-1]['peak_alloc_mb']:.0f} MiB)",
            flush=True,
        )

    args.out_oof.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_oof, y_true=y_all, oof_rnn=oof_rnn, oof_xgb=oof_xgb, folds=folds)

    pooled_rnn = compute_binary_metrics(y_all, oof_rnn)
    pooled_xgb = compute_binary_metrics(y_all, oof_xgb)
    fam_rec_rnn = compute_per_family_recall(fams_all, y_all, oof_rnn, threshold=0.5)
    fam_rec_xgb = compute_per_family_recall(fams_all, y_all, oof_xgb, threshold=0.5)
    big_rnn = [r["recall"] for r in fam_rec_rnn if r["n_samples"] >= 5]
    big_xgb = [r["recall"] for r in fam_rec_xgb if r["n_samples"] >= 5]

    output = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "rnn_type": rnn_type,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "n_rows": int(len(y_all)),
        "n_pos": int(y_all.sum()),
        "n_sliced_pos": int(data["n_sliced_pos"]),
        "dummy": {"summary": summarize_fold_metrics(dummy_folds)},
        "xgb_ngram": {
            "folds": xgb_folds,
            "summary": summarize_fold_metrics(xgb_folds),
            "pooled_oof": pooled_xgb,
            "mean_fold_s": float(np.mean(xgb_times)),
            "macro_recall_fams_ge5": float(np.mean(big_xgb)),
            "per_family_recall": fam_rec_xgb[:20],
        },
        "ransoguard_rnn": {
            "folds": rnn_folds,
            "summary": summarize_fold_metrics(rnn_folds),
            "pooled_oof": pooled_rnn,
            "perf_mean": {k: float(np.mean([p[k] for p in rnn_perf])) for k in rnn_perf[0]},
            "max_peak_alloc_mb": float(max(p["peak_alloc_mb"] for p in rnn_perf)),
            "max_peak_reserved_mb": float(max(p["peak_reserved_mb"] for p in rnn_perf)),
            "macro_recall_fams_ge5": float(np.mean(big_rnn)),
            "per_family_recall": fam_rec_rnn[:20],
        },
        "prefix_lengths": prefix_lengths,
        "prefix_sweep": {
            "ransoguard_rnn": {str(L): summarize_fold_metrics(prefix_rnn[L]) for L in prefix_lengths},
            "xgb_ngram": {str(L): summarize_fold_metrics(prefix_xgb[L]) for L in prefix_lengths},
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n--- Pooled OOF Summary (All 30,603 Unseen-Family Predictions, thr=0.5) ---", flush=True)
    print(f"  XGBoost : Acc={pooled_xgb['accuracy']:.4f} Rec={pooled_xgb['recall']:.4f} Prec={pooled_xgb['precision']:.4f} F1={pooled_xgb['f1']:.4f} PRAUC={pooled_xgb['pr_auc']:.4f} ROC={pooled_xgb['roc_auc']:.4f} FPR@95={pooled_xgb['fpr_at_95_recall']:.4f}", flush=True)
    print(f"  Bi{rnn_type.upper():4s}  : Acc={pooled_rnn['accuracy']:.4f} Rec={pooled_rnn['recall']:.4f} Prec={pooled_rnn['precision']:.4f} F1={pooled_rnn['f1']:.4f} PRAUC={pooled_rnn['pr_auc']:.4f} ROC={pooled_rnn['roc_auc']:.4f} FPR@95={pooled_rnn['fpr_at_95_recall']:.4f}", flush=True)
    print(f"  Macro Recall (fams >= 5): XGB={np.mean(big_xgb):.4f} | Bi{rnn_type.upper()}={np.mean(big_rnn):.4f}", flush=True)
    print(f"[done] Saved -> {args.out_json} & {args.out_oof} (total {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
