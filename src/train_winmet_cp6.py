"""Checkpoint 6 (Low-RAM / Low-VRAM RTX 2050): Time+Category Fusion, Calibration & Ensemble.

Memory & GPU safety design:
- Streams ``winmet_lite.parquet`` in 1,024-row batches ONCE and caches a compact
  ``data/processed/winmet_preattack_rich_500.npz`` (~15 MB: int16 API IDs, int8
  category IDs, float16 clipped delta_t [0, 3600s]).
- Trains BiGRU + ``log1p(delta_t)`` + 17 CAPEv2 ``category`` embeddings using
  ``batch_size=32``, ``grad_accum_steps=2`` (effective batch 64, ~HALF the VRAM of CP 5!),
  AMP ``fp16``, and ``torch.set_num_threads(4)``.
- Reuses CP 5's saved ``winmet_cp5_oof.npz`` (zero wasted recompute!).
- Runs nested fold-safe Platt & Isotonic calibration + BiGRU+XGBoost ensemble search,
  per-family FN & FP error analysis, and a 10% junk-API robustness stress test!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import yaml

from src.data.preprocess import detect_encryption_onset
from src.data.sensitive_apis import PAD_ID, UNK_ID, SensitiveAPISelector
from src.eval.metrics import compute_binary_metrics, summarize_fold_metrics
from src.models.ensemble import calibrate_and_blend_nested_oof
from src.models.ransoguard_rnn import RansoGuardRNN
from src.train import resolve_device, set_seed

MAX_DELTA_T_SECONDS = 3600.0  # Clips the 308-day CAPEv2 sandbox clock-jump outlier!


def clip_delta_t(val: float, max_dt: float = MAX_DELTA_T_SECONDS) -> float:
    """Safely clamp negative/outlier CAPEv2 delta_t values into [0, max_dt]."""
    return float(min(max(float(val), 0.0), max_dt))


def build_or_load_rich_cache(
    parquet_path: Path,
    splits_path: Path,
    cache_path: Path,
    max_seq_len: int = 500,
    window_size: int = 15,
    crypto_burst_threshold: int = 3,
    file_burst_threshold: int = 6,
) -> dict[str, Any]:
    """Stream WinMET Parquet once and cache compact api_id + cat_id + clipped delta_t."""
    if cache_path.exists():
        t0 = time.perf_counter()
        npz = np.load(cache_path, allow_pickle=False)
        data = {
            "sample_ids": npz["sample_ids"].tolist(),
            "families": npz["families"].tolist(),
            "labels": npz["labels"].astype(np.int64),
            "folds": npz["folds"].astype(np.int64),
            "api_id_matrix": npz["api_id_matrix"].astype(np.int16),
            "cat_id_matrix": npz["cat_id_matrix"].astype(np.int8),
            "dt_matrix": npz["dt_matrix"].astype(np.float16),
            "lengths": npz["lengths"].astype(np.int16),
            "raw_vocab": npz["raw_vocab"].tolist(),
            "cat_vocab": npz["cat_vocab"].tolist(),
            "n_splits": int(npz["n_splits"]),
        }
        print(
            f"[cache] Loaded {cache_path} ({cache_path.stat().st_size / 1024**2:.2f} MiB) "
            f"in {time.perf_counter() - t0:.2f}s",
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
    cat_id_matrix = np.zeros((total_rows, max_seq_len), dtype=np.int8)
    dt_matrix = np.zeros((total_rows, max_seq_len), dtype=np.float16)
    lengths = np.empty(total_rows, dtype=np.int16)

    raw_api_to_id: dict[str, int] = {"<PAD>": 0}
    cat_to_id: dict[str, int] = {"<PAD>": 0}
    cursor = 0

    for batch in pf.iter_batches(
        batch_size=1024,
        columns=["sample_id", "family", "label", "api_seq", "delta_t_seq", "cat_seq"],
    ):
        s_col = batch.column(0).to_pylist()
        f_col = batch.column(1).to_pylist()
        l_col = batch.column(2).to_pylist()
        a_col = batch.column(3).to_pylist()
        d_col = batch.column(4).to_pylist()
        c_col = batch.column(5).to_pylist()

        for sid, fam, lbl, apis, dts, cats in zip(s_col, f_col, l_col, a_col, d_col, c_col):
            lbl_i = int(lbl)
            if lbl_i == 1:
                onset_idx, _ = detect_encryption_onset(
                    apis,
                    window_size=window_size,
                    crypto_burst_threshold=crypto_burst_threshold,
                    file_burst_threshold=file_burst_threshold,
                )
                cut = max(1, min(onset_idx, max_seq_len)) if onset_idx is not None else min(len(apis), max_seq_len)
            else:
                cut = min(len(apis), max_seq_len)

            for pos in range(cut):
                tok = apis[pos]
                tid = raw_api_to_id.get(tok)
                if tid is None:
                    tid = len(raw_api_to_id)
                    raw_api_to_id[tok] = tid
                api_id_matrix[cursor, pos] = tid

                cat = str(cats[pos] or "").strip().lower()
                cid = cat_to_id.get(cat)
                if cid is None:
                    cid = len(cat_to_id)
                    cat_to_id[cat] = cid
                cat_id_matrix[cursor, pos] = cid

                dt_matrix[cursor, pos] = np.float16(clip_delta_t(dts[pos]))

            sample_ids.append(str(sid))
            families.append(str(fam))
            labels[cursor] = lbl_i
            folds[cursor] = int(s2f[sid])
            lengths[cursor] = cut
            cursor += 1

        del s_col, f_col, l_col, a_col, d_col, c_col, batch

    raw_vocab = [""] * len(raw_api_to_id)
    for tok, tid in raw_api_to_id.items():
        raw_vocab[tid] = tok
    cat_vocab = [""] * len(cat_to_id)
    for cat, cid in cat_to_id.items():
        cat_vocab[cid] = cat

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        sample_ids=np.asarray(sample_ids, dtype=str),
        families=np.asarray(families, dtype=str),
        labels=labels,
        folds=folds,
        api_id_matrix=api_id_matrix,
        cat_id_matrix=cat_id_matrix,
        dt_matrix=dt_matrix,
        lengths=lengths,
        raw_vocab=np.asarray(raw_vocab, dtype=str),
        cat_vocab=np.asarray(cat_vocab, dtype=str),
        n_splits=np.int32(n_splits),
    )
    print(
        f"[cache] Built {cache_path} ({cache_path.stat().st_size / 1024**2:.2f} MiB, "
        f"{total_rows:,} rows, {len(raw_vocab)} APIs, {len(cat_vocab)-1} categories) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    gc.collect()
    return {
        "sample_ids": sample_ids,
        "families": families,
        "labels": labels.astype(np.int64),
        "folds": folds.astype(np.int64),
        "api_id_matrix": api_id_matrix,
        "cat_id_matrix": cat_id_matrix,
        "dt_matrix": dt_matrix,
        "lengths": lengths,
        "raw_vocab": raw_vocab,
        "cat_vocab": cat_vocab,
        "n_splits": n_splits,
    }


def _decode_for_selector(id_mat: np.ndarray, lengths: np.ndarray, indices: np.ndarray, raw_vocab: list[str]) -> list[list[str]]:
    return [[raw_vocab[int(t)] for t in id_mat[idx, : int(lengths[idx])]] for idx in indices]


def _build_lut(selector: SensitiveAPISelector, raw_vocab: list[str]) -> np.ndarray:
    lut = np.full(len(raw_vocab), fill_value=UNK_ID, dtype=np.int64)
    lut[0] = PAD_ID
    for raw_id in range(1, len(raw_vocab)):
        lut[raw_id] = selector.vocab_.get(raw_vocab[raw_id], UNK_ID)
    return lut


@torch.no_grad()
def predict_rich_cpu_stream(
    model: RansoGuardRNN,
    tok_np: np.ndarray,
    cat_np: np.ndarray,
    dt_np: np.ndarray,
    len_np: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Memory-frugal inference streaming small batches directly from NumPy to GPU."""
    model.eval()
    n = len(len_np)
    probs = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_len = torch.from_numpy(len_np[start:end].astype(np.int64))
        max_l = int(b_len.max().item())
        b_tok = torch.from_numpy(tok_np[start:end, :max_l].astype(np.int64)).to(device)
        b_cat = torch.from_numpy(cat_np[start:end, :max_l].astype(np.int64)).to(device)
        b_dt = torch.from_numpy(dt_np[start:end, :max_l].astype(np.float32)).to(device)
        pos = torch.arange(max_l, device=device).unsqueeze(0)
        b_mask = pos < b_len.to(device).unsqueeze(1)
        logits = model(b_tok, b_len, b_mask, delta_t=b_dt, cat_ids=b_cat)
        probs[start:end] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs


def inject_junk_numpy(
    tok_np: np.ndarray,
    cat_np: np.ndarray,
    dt_np: np.ndarray,
    len_np: np.ndarray,
    junk_tok_ids: list[int],
    junk_cat_id: int,
    rate: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inject ~10% common non-ransomware APIs into compact NumPy arrays (low RAM!)."""
    rng = np.random.default_rng(seed)
    n, max_w = tok_np.shape
    o_tok = np.zeros_like(tok_np)
    o_cat = np.zeros_like(cat_np)
    o_dt = np.zeros_like(dt_np)
    o_len = np.empty_like(len_np)
    pool = np.asarray(junk_tok_ids, dtype=tok_np.dtype)

    for i in range(n):
        L = int(len_np[i])
        n_inj = max(1, int(round(L * rate)))
        new_L = min(max_w, L + n_inj)
        n_inj = new_L - L
        if n_inj <= 0:
            o_tok[i, :L] = tok_np[i, :L]
            o_cat[i, :L] = cat_np[i, :L]
            o_dt[i, :L] = dt_np[i, :L]
            o_len[i] = L
            continue
        inj_pos = set(rng.choice(new_L, size=n_inj, replace=False).tolist())
        src = 0
        for dst in range(new_L):
            if dst in inj_pos:
                o_tok[i, dst] = pool[int(rng.integers(0, len(pool)))]
                o_cat[i, dst] = junk_cat_id
                o_dt[i, dst] = np.float16(0.0)
            else:
                o_tok[i, dst] = tok_np[i, src]
                o_cat[i, dst] = cat_np[i, src]
                o_dt[i, dst] = dt_np[i, src]
                src += 1
        o_len[i] = new_L
    return o_tok, o_cat, o_dt, o_len


def train_rich_fold_low_vram(
    tr_tok: np.ndarray,
    tr_cat: np.ndarray,
    tr_dt: np.ndarray,
    tr_len: np.ndarray,
    y_tr: np.ndarray,
    va_tok: np.ndarray,
    va_cat: np.ndarray,
    va_dt: np.ndarray,
    va_len: np.ndarray,
    y_va: np.ndarray,
    vocab_size: int,
    num_categories: int,
    cfg: dict[str, Any],
    device: torch.device,
    fold_seed: int,
    pos_weight_mode: str = "raw",
    epochs: int = 10,
    batch_size: int = 32,
    grad_accum: int = 2,
) -> tuple[RansoGuardRNN, dict[str, Any]]:
    """Low-VRAM training streaming batches directly from CPU NumPy -> RTX 2050."""
    set_seed(fold_seed)
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    model = RansoGuardRNN(
        vocab_size=vocab_size,
        embed_dim=int(mcfg["embed_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        bidirectional=bool(mcfg["bidirectional"]),
        rnn_type=str(mcfg["rnn_type"]),
        dropout=float(mcfg["dropout"]),
        use_time_features=True,
        use_category_features=True,
        num_categories=num_categories,
        cat_embed_dim=int(mcfg.get("cat_embed_dim", 16)),
    ).to(device)

    n_pos = float((y_tr == 1).sum())
    n_neg = float((y_tr == 0).sum())
    pw_val = float(np.sqrt(n_neg / max(n_pos, 1.0))) if pos_weight_mode == "sqrt" else float(n_neg / max(n_pos, 1.0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw_val], device=device, dtype=torch.float32))

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(tcfg["grad_clip"])
    patience = 4
    n_train = len(y_tr)
    rng = np.random.default_rng(fold_seed)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_pr_auc = -1.0
    best_probs: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    bad_epochs = 0
    epoch_times: list[float] = []

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        perm = rng.permutation(n_train)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step = 0
        total_steps = (n_train + batch_size - 1) // batch_size

        for start in range(0, n_train, batch_size):
            step += 1
            idx = perm[start : start + batch_size]
            b_len = torch.from_numpy(tr_len[idx].astype(np.int64))
            max_l = int(b_len.max().item())
            b_tok = torch.from_numpy(tr_tok[idx, :max_l].astype(np.int64)).to(device)
            b_cat = torch.from_numpy(tr_cat[idx, :max_l].astype(np.int64)).to(device)
            b_dt = torch.from_numpy(tr_dt[idx, :max_l].astype(np.float32)).to(device)
            b_y = torch.from_numpy(y_tr[idx].astype(np.float32)).to(device)
            pos = torch.arange(max_l, device=device).unsqueeze(0)
            b_mask = pos < b_len.to(device).unsqueeze(1)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(b_tok, b_len, b_mask, delta_t=b_dt, cat_ids=b_cat)
                loss = criterion(logits, b_y) / grad_accum
            scaler.scale(loss).backward()

            if step % grad_accum == 0 or step == total_steps:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        va_probs = predict_rich_cpu_stream(model, va_tok, va_cat, va_dt, va_len, device, batch_size=128)
        va_pr_auc = float(compute_binary_metrics(y_va, va_probs)["pr_auc"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - t0)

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
    peak_alloc = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    peak_res = float(torch.cuda.max_memory_reserved(device) / (1024**2)) if device.type == "cuda" else 0.0
    return model, {
        "metrics": compute_binary_metrics(y_va, best_probs),
        "best_probs": best_probs,
        "best_epoch": best_epoch,
        "epochs_run": len(epoch_times),
        "mean_epoch_s": float(np.mean(epoch_times)),
        "peak_alloc_mb": peak_alloc,
        "peak_reserved_mb": peak_res,
        "pos_weight_used": round(pw_val, 3),
    }


def analyze_family_errors(
    families: list[str],
    y_true: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Summarize missed ransomware families (FN) and top false-alarm families (FP)."""
    fn_by_fam: dict[str, list[int]] = defaultdict(list)
    fp_by_fam: dict[str, list[int]] = defaultdict(list)
    for fam, y, yh in zip(families, y_true, preds):
        if int(y) == 1:
            fn_by_fam[str(fam)].append(int(yh == 1))
        else:
            fp_by_fam[str(fam)].append(int(yh == 1))

    ransom_rows = [
        {"family": f, "n": len(h), "detected": sum(h), "missed": len(h) - sum(h), "recall": round(sum(h) / len(h), 4)}
        for f, h in fn_by_fam.items()
    ]
    ransom_rows.sort(key=lambda r: (-r["n"], r["family"]))

    fp_rows = [
        {"family": f, "n": len(h), "false_alarms": sum(h), "fpr": round(sum(h) / len(h), 4)}
        for f, h in fp_by_fam.items()
        if sum(h) > 0
    ]
    fp_rows.sort(key=lambda r: (-r["false_alarms"], r["family"]))
    return {
        "top_ransomware_recall": ransom_rows[:15],
        "top_false_positive_families": fp_rows[:12],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CP6 Time+Cat BiGRU, Calibration & Ensemble (low VRAM/RAM).")
    parser.add_argument("--config", type=Path, default=Path("configs/winmet_ransoguard.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/winmet_splits.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/winmet_preattack_rich_500.npz"))
    parser.add_argument("--cp5-oof", type=Path, default=Path("data/processed/winmet_cp5_oof.npz"))
    parser.add_argument("--out-json", type=Path, default=Path("findings/cp6_metrics.json"))
    parser.add_argument("--out-oof", type=Path, default=Path("data/processed/winmet_cp6_oof.npz"))
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    # Low-CPU laptop friendliness
    torch.set_num_threads(4)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = resolve_device(str(cfg["project"]["device"]))
    seed = int(cfg["project"]["seed"])
    ps = cfg["data"]["preattack_slicing"]

    data = build_or_load_rich_cache(
        parquet_path=Path(cfg["data"]["processed_path"]),
        splits_path=args.splits,
        cache_path=args.cache,
        max_seq_len=int(cfg["data"]["max_seq_len"]),
        window_size=int(ps["window_size"]),
        crypto_burst_threshold=int(ps["crypto_burst_threshold"]),
        file_burst_threshold=6,
    )
    cp5_oof = np.load(args.cp5_oof)
    oof_xgb = cp5_oof["oof_xgb"].astype(np.float64)
    oof_rnn_cp5 = cp5_oof["oof_rnn"].astype(np.float64)

    id_mat: np.ndarray = data["api_id_matrix"]
    cat_mat: np.ndarray = data["cat_id_matrix"]
    dt_mat: np.ndarray = data["dt_matrix"]
    lengths: np.ndarray = data["lengths"]
    raw_vocab: list[str] = data["raw_vocab"]
    cat_vocab: list[str] = data["cat_vocab"]
    y_all: np.ndarray = data["labels"]
    fams_all: list[str] = data["families"]
    folds: np.ndarray = data["folds"]
    n_splits = int(data["n_splits"])
    sys_cat_id = cat_vocab.index("system") if "system" in cat_vocab else 1

    oof_rich = np.zeros(len(y_all), dtype=np.float64)
    fold_metrics: list[dict[str, float]] = []
    rob_clean_folds: list[dict[str, float]] = []
    rob_inj10_folds: list[dict[str, float]] = []
    perf_list: list[dict[str, float]] = []

    print(
        f"\n=== CP6 Time+Cat BiGRU (batch=32, accum=2, low-VRAM, {n_splits} folds, {len(cat_vocab)-1} cats, device={device}) ===",
        flush=True,
    )
    t_all = time.perf_counter()

    for f in range(n_splits):
        fold_seed = seed + f
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        tr_seqs = _decode_for_selector(id_mat, lengths, tr_idx, raw_vocab)
        selector = SensitiveAPISelector(
            top_k=int(cfg["feature_selection"]["top_k_apis"]),
            min_df=int(cfg["feature_selection"]["min_df"]),
            alpha=0.5,
            seed=fold_seed,
        ).fit(tr_seqs, y_tr.tolist())

        # Train-only top 20 non-ransomware APIs for 10% junk injection robustness test
        neg_cnt: Counter[str] = Counter()
        for seq, lbl in zip(tr_seqs, y_tr):
            if int(lbl) == 0:
                neg_cnt.update(seq[:50])
        junk_ids = [selector.vocab_.get(a, UNK_ID) for a, _ in neg_cnt.most_common(20)]
        del tr_seqs
        gc.collect()

        lut = _build_lut(selector, raw_vocab)
        tr_tok = lut[id_mat[tr_idx]].astype(np.int16)
        va_tok = lut[id_mat[va_idx]].astype(np.int16)

        model, info = train_rich_fold_low_vram(
            tr_tok, cat_mat[tr_idx], dt_mat[tr_idx], lengths[tr_idx], y_tr,
            va_tok, cat_mat[va_idx], dt_mat[va_idx], lengths[va_idx], y_va,
            vocab_size=selector.vocab_size,
            num_categories=len(cat_vocab),
            cfg=cfg, device=device, fold_seed=fold_seed,
            pos_weight_mode="raw", epochs=args.epochs, batch_size=32, grad_accum=2,
        )
        oof_rich[va_idx] = info["best_probs"]
        fold_metrics.append(info["metrics"])
        rob_clean_folds.append(info["metrics"])
        perf_list.append(
            {k: float(info[k]) for k in ["best_epoch", "epochs_run", "mean_epoch_s", "peak_alloc_mb", "peak_reserved_mb"]}
        )

        # 10% junk-API robustness stress test on unseen-family validation fold
        inj_tok, inj_cat, inj_dt, inj_len = inject_junk_numpy(
            va_tok, cat_mat[va_idx], dt_mat[va_idx], lengths[va_idx],
            junk_tok_ids=junk_ids, junk_cat_id=sys_cat_id, rate=0.10, seed=fold_seed,
        )
        inj_probs = predict_rich_cpu_stream(model, inj_tok, inj_cat, inj_dt, inj_len, device, batch_size=128)
        inj_m = compute_binary_metrics(y_va, inj_probs)
        rob_inj10_folds.append(inj_m)

        del model, tr_tok, va_tok, inj_tok, inj_cat, inj_dt, inj_len
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        rm = info["metrics"]
        print(
            f"  Fold {f} | RichBiGRU PR-AUC={rm['pr_auc']:.3f} ROC={rm['roc_auc']:.3f} F1@0.5={rm['f1']:.3f} "
            f"FPR@95={rm['fpr_at_95_recall']:.3f} | Inj10% PR-AUC={inj_m['pr_auc']:.3f} "
            f"(ep {int(info['best_epoch'])}, {info['mean_epoch_s']:.1f}s/ep, peak={info['peak_alloc_mb']:.0f}/{info['peak_reserved_mb']:.0f} MiB)",
            flush=True,
        )

    # Save OOF predictions (gitignored)
    args.out_oof.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_oof,
        y_true=y_all,
        oof_rich=oof_rich,
        oof_cp5_api=oof_rnn_cp5,
        oof_xgb=oof_xgb,
        folds=folds,
    )

    # Nested fold-safe calibration & ensembling (compare Platt vs Isotonic!)
    ens_platt = calibrate_and_blend_nested_oof(y_all, oof_rich, oof_xgb, folds, method="platt")
    ens_iso = calibrate_and_blend_nested_oof(y_all, oof_rich, oof_xgb, folds, method="isotonic")
    best_ens = ens_iso if ens_iso["metrics_blend_tuned"]["pr_auc"] >= ens_platt["metrics_blend_tuned"]["pr_auc"] else ens_platt
    best_method = best_ens["method"]

    # Error analysis using calibrated RichBiGRU tuned predictions
    err_rich = analyze_family_errors(fams_all, y_all, (oof_rich >= 0.5).astype(int), oof_rich)
    err_cal_blend = analyze_family_errors(
        fams_all,
        y_all,
        (best_ens["oof_blend"] >= np.mean([d["thr_blend"] for d in best_ens["fold_params"]])).astype(int),
        best_ens["oof_blend"],
    )

    output = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "n_categories": len(cat_vocab) - 1,
        "max_dt_clip_s": MAX_DELTA_T_SECONDS,
        "cp5_api_only_pooled": compute_binary_metrics(y_all, oof_rnn_cp5, threshold=0.5),
        "cp5_xgb_pooled": compute_binary_metrics(y_all, oof_xgb, threshold=0.5),
        "cp6_rich_bigru_pooled_05": compute_binary_metrics(y_all, oof_rich, threshold=0.5),
        "cp6_rich_bigru_folds": fold_metrics,
        "cp6_rich_bigru_summary": summarize_fold_metrics(fold_metrics),
        "perf_mean": {k: float(np.mean([p[k] for p in perf_list])) for k in perf_list[0]},
        "max_peak_alloc_mb": float(max(p["peak_alloc_mb"] for p in perf_list)),
        "max_peak_reserved_mb": float(max(p["peak_reserved_mb"] for p in perf_list)),
        "robustness_inject_10pct": {
            "clean": summarize_fold_metrics(rob_clean_folds),
            "inject_10pct": summarize_fold_metrics(rob_inj10_folds),
        },
        "calibration_platt": {
            "mean_weight_rnn": ens_platt["mean_weight_rnn"],
            "fold_params": ens_platt["fold_params"],
            "rnn_cal_tuned": ens_platt["metrics_rnn_cal_tuned"],
            "blend_tuned": ens_platt["metrics_blend_tuned"],
            "blend_05": ens_platt["metrics_blend_05"],
        },
        "calibration_isotonic": {
            "mean_weight_rnn": ens_iso["mean_weight_rnn"],
            "fold_params": ens_iso["fold_params"],
            "rnn_cal_tuned": ens_iso["metrics_rnn_cal_tuned"],
            "blend_tuned": ens_iso["metrics_blend_tuned"],
            "blend_05": ens_iso["metrics_blend_05"],
        },
        "best_calibration_method": best_method,
        "error_analysis_raw_05": err_rich,
        "error_analysis_calibrated_blend": err_cal_blend,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n--- CP6 FINAL COMPARISON (Pooled 30,603 Unseen-Family OOF) ---", flush=True)
    for label, m in [
        ("XGBoost 1-3 N-gram (thr=0.5)   ", output["cp5_xgb_pooled"]),
        ("CP5 API-only BiGRU (thr=0.5)   ", output["cp5_api_only_pooled"]),
        ("CP6 Time+Cat BiGRU (thr=0.5)   ", output["cp6_rich_bigru_pooled_05"]),
        (f"CP6 RichBiGRU + {best_method} (tuned) ", best_ens["metrics_rnn_cal_tuned"]),
        (f"CP6 Ensemble + {best_method} (tuned)  ", best_ens["metrics_blend_tuned"]),
    ]:
        print(
            f"  {label} | Acc={m['accuracy']:.4f} Rec={m['recall']:.4f} Prec={m['precision']:.4f} "
            f"F1={m['f1']:.4f} PRAUC={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} FPR@95={m['fpr_at_95_recall']:.4f}",
            flush=True,
        )
    print(f"  Mean learned RNN ensemble weight ({best_method}): {best_ens['mean_weight_rnn']:.3f}", flush=True)
    print(f"[done] Saved -> {args.out_json} (total {time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
