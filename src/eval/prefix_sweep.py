"""Early-prefix sweep and noise robustness evaluation suite (Checkpoint 3)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedKFold

from src.data.schema import validate_parquet
from src.data.sensitive_apis import SensitiveAPISelector
from src.eval.metrics import summarize_fold_metrics
from src.eval.robustness import (
    eval_rnn_on_seqs,
    eval_xgb_on_seqs,
    extract_benign_api_pool,
    perturb_inject_benign,
    perturb_window_swaps,
)
from src.models.ransoguard_rnn import RansoGuardRNN
from src.models.xgb_ngram import XGBNgramBaseline
from src.train import resolve_device, set_seed, train_rnn_fold


def run_cp3_evaluation(
    cfg: dict[str, Any],
    device: torch.device,
    save_fold0_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Train 5-fold full models once, then run early-prefix sweep & robustness tests."""
    df = validate_parquet(cfg["data"]["processed_path"])
    seqs_all = df["api_seq"].tolist()
    y_all = df["label"].to_numpy(dtype=np.int64)

    seed = int(cfg["project"]["seed"])
    n_splits = int(cfg["cv"]["n_splits"])
    prefix_lengths = [int(x) for x in cfg["data"]["prefix_lengths"]]
    max_seq_len = int(cfg["data"]["max_seq_len"])
    bsz = int(cfg["training"]["batch_size"]) * 2

    skf = StratifiedKFold(n_splits=n_splits, shuffle=bool(cfg["cv"]["shuffle"]), random_state=seed)
    xcfg = cfg["baseline_xgb"]
    mcfg = cfg["model"]

    prefix_rnn: dict[int, list[dict[str, float]]] = {L: [] for L in prefix_lengths}
    prefix_xgb: dict[int, list[dict[str, float]]] = {L: [] for L in prefix_lengths}

    rob_conditions = ["clean", "inject_5pct", "inject_10pct", "inject_15pct", "swap_w3", "inject10_swap_w3"]
    rob_rnn: dict[str, list[dict[str, float]]] = {c: [] for c in rob_conditions}
    rob_xgb: dict[str, list[dict[str, float]]] = {c: [] for c in rob_conditions}

    t_start = time.perf_counter()
    print(f"=== CP3 Early-Prefix Sweep & Robustness ({len(df)} rows, {n_splits}-Fold, device={device}) ===")

    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, y_all)):
        fold_seed = seed + fold
        set_seed(fold_seed)
        tr_seqs = [seqs_all[i] for i in tr_idx]
        va_seqs = [seqs_all[i] for i in va_idx]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        # Fit train-only selector + BiGRU
        rnn_res = train_rnn_fold(tr_seqs, y_tr, va_seqs, y_va, cfg=cfg, device=device, fold_seed=fold_seed)
        selector = SensitiveAPISelector(
            top_k=int(cfg["feature_selection"]["top_k_apis"]),
            min_df=int(cfg["feature_selection"]["min_df"]),
            alpha=0.5,
            seed=fold_seed,
        ).fit(tr_seqs, y_tr.tolist())

        rnn_model = RansoGuardRNN(
            vocab_size=selector.vocab_size,
            embed_dim=int(mcfg["embed_dim"]),
            hidden_dim=int(mcfg["hidden_dim"]),
            num_layers=int(mcfg["num_layers"]),
            bidirectional=bool(mcfg["bidirectional"]),
            rnn_type=str(mcfg["rnn_type"]),
            dropout=float(mcfg["dropout"]),
        ).to(device)
        rnn_model.load_state_dict(rnn_res["best_state"])
        rnn_model.eval()

        # Fit train-only XGBoost N-gram baseline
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

        # Save Fold 0 checkpoint locally (gitignored *.pt) for replay.py demo
        if fold == 0 and save_fold0_ckpt is not None:
            save_fold0_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": rnn_res["best_state"],
                    "vocab": selector.vocab_,
                    "model_cfg": {
                        "vocab_size": selector.vocab_size,
                        "embed_dim": int(mcfg["embed_dim"]),
                        "hidden_dim": int(mcfg["hidden_dim"]),
                        "num_layers": int(mcfg["num_layers"]),
                        "bidirectional": bool(mcfg["bidirectional"]),
                        "rnn_type": str(mcfg["rnn_type"]),
                        "dropout": float(mcfg["dropout"]),
                    },
                    "max_seq_len": max_seq_len,
                    "val_indices": va_idx.tolist(),
                },
                save_fold0_ckpt,
            )

        # 1) Early-prefix sweep (streaming truncation on validation fold)
        for L in prefix_lengths:
            va_trunc = [s[:L] for s in va_seqs]
            prefix_rnn[L].append(
                eval_rnn_on_seqs(rnn_model, selector, va_trunc, y_va, max_seq_len, bsz, device)
            )
            prefix_xgb[L].append(eval_xgb_on_seqs(xgb_model, va_trunc, y_va))

        # 2) Noise / evasion robustness (benign pool built strictly from train fold!)
        benign_pool = extract_benign_api_pool(tr_seqs, y_tr, top_n=30)
        perturbed_sets = {
            "clean": va_seqs,
            "inject_5pct": perturb_inject_benign(va_seqs, benign_pool, rate=0.05, seed=fold_seed),
            "inject_10pct": perturb_inject_benign(va_seqs, benign_pool, rate=0.10, seed=fold_seed),
            "inject_15pct": perturb_inject_benign(va_seqs, benign_pool, rate=0.15, seed=fold_seed),
            "swap_w3": perturb_window_swaps(va_seqs, window_size=3, seed=fold_seed),
            "inject10_swap_w3": perturb_window_swaps(
                perturb_inject_benign(va_seqs, benign_pool, rate=0.10, seed=fold_seed),
                window_size=3,
                seed=fold_seed + 100,
            ),
        }
        for cond, p_seqs in perturbed_sets.items():
            rob_rnn[cond].append(
                eval_rnn_on_seqs(rnn_model, selector, p_seqs, y_va, max_seq_len, bsz, device)
            )
            rob_xgb[cond].append(eval_xgb_on_seqs(xgb_model, p_seqs, y_va))

        print(
            f"  Fold {fold} done | Prefix L=20 BiGRU F1={prefix_rnn[20][-1]['f1']:.4f} "
            f"| L=150 BiGRU F1={prefix_rnn[150][-1]['f1']:.4f} "
            f"| Inject15% BiGRU F1={rob_rnn['inject_15pct'][-1]['f1']:.4f}"
        )

    elapsed_s = time.perf_counter() - t_start
    result = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_s": elapsed_s,
        "prefix_lengths": prefix_lengths,
        "prefix_sweep": {
            "ransoguard_rnn": {str(L): summarize_fold_metrics(prefix_rnn[L]) for L in prefix_lengths},
            "xgb_ngram": {str(L): summarize_fold_metrics(prefix_xgb[L]) for L in prefix_lengths},
        },
        "robustness": {
            "ransoguard_rnn": {c: summarize_fold_metrics(rob_rnn[c]) for c in rob_conditions},
            "xgb_ngram": {c: summarize_fold_metrics(rob_xgb[c]) for c in rob_conditions},
        },
    }

    print("\n--- Prefix Sweep Summary (Mean across 5 folds) ---")
    for L in prefix_lengths:
        rm = result["prefix_sweep"]["ransoguard_rnn"][str(L)]
        xm = result["prefix_sweep"]["xgb_ngram"][str(L)]
        print(
            f"  L={L:3d} | BiGRU Acc={rm['accuracy']['mean']:.4f} Rec={rm['recall']['mean']:.4f} F1={rm['f1']['mean']:.4f} FPR@95={rm['fpr_at_95_recall']['mean']:.4f} | "
            f"XGB Acc={xm['accuracy']['mean']:.4f} Rec={xm['recall']['mean']:.4f} F1={xm['f1']['mean']:.4f} FPR@95={xm['fpr_at_95_recall']['mean']:.4f}"
        )

    print("\n--- Robustness Summary (Mean across 5 folds) ---")
    for c in rob_conditions:
        rm = result["robustness"]["ransoguard_rnn"][c]
        xm = result["robustness"]["xgb_ngram"][c]
        print(
            f"  {c:17s} | BiGRU Acc={rm['accuracy']['mean']:.4f} F1={rm['f1']['mean']:.4f} PRAUC={rm['pr_auc']['mean']:.4f} | "
            f"XGB Acc={xm['accuracy']['mean']:.4f} F1={xm['f1']['mean']:.4f} PRAUC={xm['pr_auc']['mean']:.4f}"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CP3 prefix sweep & robustness suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/prototype_malbehavd.yaml"))
    parser.add_argument("--out-json", type=Path, default=Path("findings/cp3_eval_results.json"))
    parser.add_argument("--save-ckpt", type=Path, default=Path("checkpoints/bigru_fold0.pt"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = resolve_device(str(cfg["project"]["device"]))
    result = run_cp3_evaluation(cfg, device, save_fold0_ckpt=args.save_ckpt)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[done] Saved CP3 metrics -> {args.out_json}")


if __name__ == "__main__":
    main()
