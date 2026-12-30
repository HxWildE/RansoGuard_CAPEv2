"""Reproducible CLI trainer for Checkpoint 2 (Stratified 5-Fold CV + dedup-seq sensitivity)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.data.dataset import APITraceDataset, collate_padded_traces
from src.data.schema import validate_parquet
from src.data.sensitive_apis import SensitiveAPISelector
from src.eval.metrics import compute_binary_metrics, summarize_fold_metrics
from src.models.ransoguard_rnn import RansoGuardRNN
from src.models.xgb_ngram import XGBNgramBaseline


def set_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch seeds for deterministic experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def build_dedup_sequence_df(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Deduplicate exact identical API sequences to measure non-memorized performance.

    Drops any sequence group that has conflicting labels (0 and 1).
    """
    tmp = df.copy()
    tmp["_seq_key"] = tmp["api_seq"].apply(lambda s: "|".join(s))
    label_nunique = tmp.groupby("_seq_key")["label"].nunique()
    ambiguous_keys = set(label_nunique[label_nunique > 1].index.tolist())
    tmp = tmp[~tmp["_seq_key"].isin(ambiguous_keys)]
    dedup = (
        tmp.sort_values("sample_id")
        .drop_duplicates(subset=["_seq_key"], keep="first")
        .drop(columns=["_seq_key"])
        .reset_index(drop=True)
    )
    return dedup, len(ambiguous_keys)


@torch.no_grad()
def predict_rnn(
    model: RansoGuardRNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run inference and return ``(y_true, y_prob, mean_bce_loss)``."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0
    criterion = nn.BCEWithLogitsLoss(reduction="sum")

    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=True)
        lengths = batch["lengths"]
        mask = batch["mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        delta_t = batch["delta_t"].to(device, non_blocking=True)
        cat_ids = batch["cat_ids"].to(device, non_blocking=True)

        logits = model(tokens, lengths, mask, delta_t=delta_t, cat_ids=cat_ids)
        loss = criterion(logits.float(), labels.float())
        probs = torch.sigmoid(logits.float())

        total_loss += float(loss.item())
        total_n += len(labels)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_true = np.concatenate(all_labels).astype(np.int64)
    y_prob = np.concatenate(all_probs).astype(np.float64)
    return y_true, y_prob, total_loss / max(total_n, 1)


def train_rnn_fold(
    train_seqs: list[list[str]],
    train_labels: np.ndarray,
    val_seqs: list[list[str]],
    val_labels: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
    fold_seed: int,
    rnn_type_override: str | None = None,
) -> dict[str, Any]:
    """Train one fold of RansoGuardRNN strictly with train-only vocab and pos_weight."""
    set_seed(fold_seed)

    # Fit SensitiveAPISelector STRICTLY on training fold
    selector = SensitiveAPISelector(
        top_k=int(cfg["feature_selection"]["top_k_apis"]),
        min_df=int(cfg["feature_selection"]["min_df"]),
        alpha=0.5,
        seed=fold_seed,
    ).fit(train_seqs, train_labels.tolist())

    max_seq_len = int(cfg["data"]["max_seq_len"])
    train_ids = selector.encode_batch(train_seqs, max_len=max_seq_len)
    val_ids = selector.encode_batch(val_seqs, max_len=max_seq_len)

    bsz = int(cfg["training"]["batch_size"])
    gen = torch.Generator().manual_seed(fold_seed)
    train_loader = DataLoader(
        APITraceDataset(train_ids, train_labels),
        batch_size=bsz,
        shuffle=True,
        collate_fn=collate_padded_traces,
        num_workers=int(cfg["training"]["num_workers"]),
        generator=gen,
    )
    val_loader = DataLoader(
        APITraceDataset(val_ids, val_labels),
        batch_size=bsz * 2,
        shuffle=False,
        collate_fn=collate_padded_traces,
        num_workers=int(cfg["training"]["num_workers"]),
    )

    mcfg = cfg["model"]
    tcfg = cfg["training"]
    rnn_type = rnn_type_override or str(mcfg["rnn_type"])
    model = RansoGuardRNN(
        vocab_size=selector.vocab_size,
        embed_dim=int(mcfg["embed_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        bidirectional=bool(mcfg["bidirectional"]),
        rnn_type=rnn_type,
        dropout=float(mcfg["dropout"]),
        use_time_features=bool(cfg["data"].get("use_time_features", False)),
        use_category_features=bool(cfg["data"].get("use_category_features", False)),
    ).to(device)

    n_pos = float((train_labels == 1).sum())
    n_neg = float((train_labels == 0).sum())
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

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    best_probs: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    bad_epochs = 0
    epoch_times: list[float] = []

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        model.train()
        for batch in train_loader:
            tokens = batch["tokens"].to(device, non_blocking=True)
            lengths = batch["lengths"]
            mask = batch["mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(tokens, lengths, mask)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

        _, val_probs, val_loss = predict_rnn(model, val_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - t0)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_probs = val_probs
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    assert best_probs is not None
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
    metrics = compute_binary_metrics(val_labels, best_probs)
    return {
        "metrics": metrics,
        "best_probs": best_probs,
        "best_epoch": best_epoch,
        "epochs_run": len(epoch_times),
        "mean_epoch_s": float(np.mean(epoch_times)),
        "total_fold_s": float(np.sum(epoch_times)),
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "vocab_size": selector.vocab_size,
        "best_state": best_state,
    }


def run_cv_suite(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    device: torch.device,
    suite_name: str,
    save_oof: bool = False,
) -> dict[str, Any]:
    """Run Dummy, XGBoost N-gram, and RansoGuard BiGRU on identical Stratified 5-Fold splits."""
    seed = int(cfg["project"]["seed"])
    n_splits = int(cfg["cv"]["n_splits"])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=bool(cfg["cv"]["shuffle"]), random_state=seed)

    seqs_all = df["api_seq"].tolist()
    y_all = df["label"].to_numpy(dtype=np.int64)

    dummy_folds: list[dict[str, float]] = []
    xgb_folds: list[dict[str, float]] = []
    rnn_folds: list[dict[str, float]] = []
    rnn_stats: list[dict[str, float]] = []
    xgb_times: list[float] = []

    oof_rnn = np.zeros(len(df), dtype=np.float64)
    oof_xgb = np.zeros(len(df), dtype=np.float64)

    xcfg = cfg["baseline_xgb"]
    rnn_type = str(cfg["model"]["rnn_type"])
    print(f"\n=== Running {suite_name} ({len(df)} rows, {n_splits}-Fold Stratified CV, device={device}) ===")

    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, y_all)):
        fold_seed = seed + fold
        tr_seqs = [seqs_all[i] for i in tr_idx]
        va_seqs = [seqs_all[i] for i in va_idx]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        # 1) Majority / Dummy baseline
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(np.zeros((len(y_tr), 1)), y_tr)
        d_prob = dummy.predict_proba(np.zeros((len(y_va), 1)))[:, 1]
        d_m = compute_binary_metrics(y_va, d_prob)
        dummy_folds.append(d_m)

        # 2) XGBoost API 1-3 n-gram baseline
        t0 = time.perf_counter()
        xgb_model = XGBNgramBaseline(
            ngram_range=tuple(xcfg["ngram_range"]),
            max_features=int(xcfg["max_features"]),
            min_df=int(cfg["feature_selection"]["min_df"]),
            n_estimators=int(xcfg["n_estimators"]),
            max_depth=int(xcfg["max_depth"]),
            learning_rate=float(xcfg["learning_rate"]),
            subsample=float(xcfg["subsample"]),
            colsample_bytree=float(xcfg["colsample_bytree"]),
            tree_method=str(xcfg["tree_method"]),
            seed=fold_seed,
        ).fit(tr_seqs, y_tr)
        x_prob = xgb_model.predict_proba(va_seqs)
        xgb_dt = time.perf_counter() - t0
        xgb_times.append(xgb_dt)
        x_m = compute_binary_metrics(y_va, x_prob)
        xgb_folds.append(x_m)
        oof_xgb[va_idx] = x_prob

        # 3) RansoGuard BiGRU + Masked Self-Attention
        rnn_res = train_rnn_fold(
            tr_seqs, y_tr, va_seqs, y_va, cfg=cfg, device=device, fold_seed=fold_seed
        )
        r_m = rnn_res["metrics"]
        rnn_folds.append(r_m)
        oof_rnn[va_idx] = rnn_res["best_probs"]
        rnn_stats.append(
            {
                "best_epoch": float(rnn_res["best_epoch"]),
                "epochs_run": float(rnn_res["epochs_run"]),
                "mean_epoch_s": rnn_res["mean_epoch_s"],
                "total_fold_s": rnn_res["total_fold_s"],
                "peak_alloc_mb": rnn_res["peak_alloc_mb"],
                "peak_reserved_mb": rnn_res["peak_reserved_mb"],
                "vocab_size": float(rnn_res["vocab_size"]),
            }
        )

        print(
            f"  Fold {fold} | Dummy Acc={d_m['accuracy']:.4f} | "
            f"XGB Acc={x_m['accuracy']:.4f} F1={x_m['f1']:.4f} PRAUC={x_m['pr_auc']:.4f} FPR@95={x_m['fpr_at_95_recall']:.4f} ({xgb_dt:.2f}s) | "
            f"Bi{rnn_type.upper()} Acc={r_m['accuracy']:.4f} F1={r_m['f1']:.4f} PRAUC={r_m['pr_auc']:.4f} FPR@95={r_m['fpr_at_95_recall']:.4f} "
            f"(ep {rnn_res['best_epoch']}/{rnn_res['epochs_run']}, {rnn_res['mean_epoch_s']:.3f}s/ep, {rnn_res['peak_alloc_mb']:.1f} MiB)"
        )

    result: dict[str, Any] = {
        "suite": suite_name,
        "n_rows": len(df),
        "n_pos": int((y_all == 1).sum()),
        "n_neg": int((y_all == 0).sum()),
        "n_splits": n_splits,
        "dummy": {"folds": dummy_folds, "summary": summarize_fold_metrics(dummy_folds)},
        "xgb_ngram": {
            "folds": xgb_folds,
            "summary": summarize_fold_metrics(xgb_folds),
            "mean_fold_s": float(np.mean(xgb_times)),
        },
        "ransoguard_rnn": {
            "rnn_type": rnn_type,
            "folds": rnn_folds,
            "summary": summarize_fold_metrics(rnn_folds),
            "perf": {
                k: float(np.mean([s[k] for s in rnn_stats]))
                for k in ["best_epoch", "epochs_run", "mean_epoch_s", "total_fold_s", "peak_alloc_mb", "peak_reserved_mb", "vocab_size"]
            },
            "max_peak_alloc_mb": float(max(s["peak_alloc_mb"] for s in rnn_stats)),
            "max_peak_reserved_mb": float(max(s["peak_reserved_mb"] for s in rnn_stats)),
        },
    }

    if save_oof:
        # Failure analysis summary on OOF predictions
        r_pred = (oof_rnn >= 0.5).astype(int)
        x_pred = (oof_xgb >= 0.5).astype(int)
        result["oof_analysis"] = {
            "rnn_fp": int(((r_pred == 1) & (y_all == 0)).sum()),
            "rnn_fn": int(((r_pred == 0) & (y_all == 1)).sum()),
            "xgb_fp": int(((x_pred == 1) & (y_all == 0)).sum()),
            "xgb_fn": int(((x_pred == 0) & (y_all == 1)).sum()),
            "both_wrong": int(((r_pred != y_all) & (x_pred != y_all)).sum()),
            "rnn_only_right": int(((r_pred == y_all) & (x_pred != y_all)).sum()),
            "xgb_only_right": int(((x_pred == y_all) & (r_pred != y_all)).sum()),
            "rnn_wrong_mean_len": float(np.mean([len(seqs_all[i]) for i in np.where(r_pred != y_all)[0]])) if (r_pred != y_all).any() else 0.0,
            "rnn_right_mean_len": float(np.mean([len(seqs_all[i]) for i in np.where(r_pred == y_all)[0]])),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark RansoGuard models.")
    parser.add_argument("--config", type=Path, default=Path("configs/prototype_malbehavd.yaml"))
    parser.add_argument("--out-json", type=Path, default=Path("findings/cp2_metrics.json"))
    parser.add_argument("--skip-dedup-check", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = resolve_device(str(cfg["project"]["device"]))
    df = validate_parquet(cfg["data"]["processed_path"])

    output: dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": int(cfg["project"]["seed"]),
        "full_cv": run_cv_suite(df, cfg, device, suite_name="full_malbehavd", save_oof=True),
    }

    if not args.skip_dedup_check:
        dedup_df, n_ambiguous = build_dedup_sequence_df(df)
        res = run_cv_suite(dedup_df, cfg, device, suite_name="dedup_seq_malbehavd", save_oof=True)
        res["dropped_ambiguous_groups"] = n_ambiguous
        output["dedup_seq_cv"] = res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n[done] Saved metrics JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
