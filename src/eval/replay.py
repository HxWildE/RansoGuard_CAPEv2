"""Call-by-call streaming early-alarm replay CLI using a trained RansoGuardRNN."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch

from src.data.schema import validate_parquet
from src.data.sensitive_apis import UNK_ID
from src.models.ransoguard_rnn import RansoGuardRNN


@torch.no_grad()
def compute_alarm_trajectory(
    model: RansoGuardRNN,
    vocab: dict[str, int],
    api_seq: Sequence[str],
    threshold: float = 0.5,
    confirm_steps: int = 1,
    max_seq_len: int = 150,
    top_k_attn: int = 5,
    device: torch.device | str = "cpu",
) -> dict[str, object]:
    """Stream one API trace token-by-token and record exact alarm trigger & attention.

    Args:
        model: Trained ``RansoGuardRNN`` in eval mode.
        vocab: Train-only token-to-ID dictionary.
        api_seq: Ordered API call names for one sample.
        threshold: Probability threshold for raising an alarm.
        confirm_steps: Number of consecutive steps >= threshold needed to trigger.
        max_seq_len: Maximum prefix length inspected.
        top_k_attn: Number of highest-attended API calls returned at trigger (or end).
        device: Torch device.

    Returns:
        Dictionary containing ``trajectory``, ``trigger_index`` (1-based or None),
        ``trigger_prob``, and ``top_attended`` API calls.
    """
    dev = torch.device(device)
    model.eval()
    seq = [str(tok) for tok in api_seq[:max_seq_len]]
    if not seq:
        raise ValueError("Cannot replay an empty API sequence.")

    ids = [vocab.get(tok, UNK_ID) for tok in seq]
    trajectory: list[dict[str, object]] = []
    trigger_idx: int | None = None
    trigger_prob: float | None = None
    trigger_attn: list[float] | None = None
    streak = 0

    for t in range(1, len(seq) + 1):
        tok_t = torch.tensor([ids[:t]], dtype=torch.long, device=dev)
        len_t = torch.tensor([t], dtype=torch.long)
        mask_t = torch.ones((1, t), dtype=torch.bool, device=dev)

        logit, attn = model(tok_t, len_t, mask_t, return_attention=True)
        prob = float(torch.sigmoid(logit.float()).item())
        attn_list = attn[0].cpu().tolist()
        trajectory.append({"step": t, "api": seq[t - 1], "prob": prob})

        if prob >= threshold:
            streak += 1
            if trigger_idx is None and streak >= confirm_steps:
                trigger_idx = t
                trigger_prob = prob
                trigger_attn = attn_list
        else:
            streak = 0

    # Explain using attention weights at alarm trigger (or final step if never triggered)
    explain_step = trigger_idx if trigger_idx is not None else len(seq)
    if trigger_attn is None:
        tok_t = torch.tensor([ids], dtype=torch.long, device=dev)
        len_t = torch.tensor([len(seq)], dtype=torch.long)
        mask_t = torch.ones((1, len(seq)), dtype=torch.bool, device=dev)
        _, attn = model(tok_t, len_t, mask_t, return_attention=True)
        trigger_attn = attn[0].cpu().tolist()

    ranked = sorted(
        [(idx + 1, seq[idx], float(w)) for idx, w in enumerate(trigger_attn[:explain_step])],
        key=lambda x: (-x[2], x[0]),
    )[:top_k_attn]

    return {
        "total_calls": len(seq),
        "threshold": threshold,
        "confirm_steps": confirm_steps,
        "trigger_index": trigger_idx,
        "trigger_prob": trigger_prob,
        "final_prob": trajectory[-1]["prob"],
        "trajectory": trajectory,
        "top_attended": [
            {"pos": pos, "api": api, "weight": weight} for pos, api, weight in ranked
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay one API trace step-by-step.")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/bigru_fold0.pt"))
    parser.add_argument("--parquet", type=Path, default=Path("data/sample/malbehavd_sample.parquet"))
    parser.add_argument("--row-idx", type=int, default=None)
    parser.add_argument("--sample-id", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--confirm-steps", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RansoGuardRNN(**ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    df = validate_parquet(args.parquet)
    if args.sample_id is not None:
        match = df[df["sample_id"] == args.sample_id]
        if match.empty:
            raise ValueError(f"sample_id not found: {args.sample_id}")
        row = match.iloc[0]
    elif args.row_idx is not None:
        row = df.iloc[args.row_idx]
    else:
        # Pick first malware row in sample for an illustrative demo
        mal = df[df["label"] == 1]
        row = mal.iloc[0] if not mal.empty else df.iloc[0]

    res = compute_alarm_trajectory(
        model=model,
        vocab=ckpt["vocab"],
        api_seq=row["api_seq"],
        threshold=args.threshold,
        confirm_steps=args.confirm_steps,
        max_seq_len=int(ckpt["max_seq_len"]),
        top_k_attn=args.top_k,
        device=device,
    )

    print(f"Sample ID : {row['sample_id']}")
    print(f"Family    : {row['family']} | True Label: {int(row['label'])}")
    print(f"Total APIs: {res['total_calls']} | Threshold: {res['threshold']} (confirm={res['confirm_steps']})")
    if res["trigger_index"] is not None:
        pct = 100.0 * int(res["trigger_index"]) / max(int(res["total_calls"]), 1)
        print(
            f"ALARM     : TRIGGERED at call #{res['trigger_index']} ({pct:.1f}% of trace) "
            f"| prob={res['trigger_prob']:.4f} | final_prob={res['final_prob']:.4f}"
        )
    else:
        print(f"ALARM     : NOT TRIGGERED | final_prob={res['final_prob']:.4f}")

    print("\nStreaming trace preview (every step until trigger + final):")
    traj = res["trajectory"]
    assert isinstance(traj, list)
    limit = min(len(traj), int(res["trigger_index"]) + 3 if res["trigger_index"] else 15)
    for item in traj[:limit]:
        assert isinstance(item, dict)
        flag = "  <-- ALARM" if item["step"] == res["trigger_index"] else ""
        print(f"  [{item['step']:3d}] p={item['prob']:.4f} | {item['api']}{flag}")

    print("\nTop attended API calls (explainability snapshot):")
    top_attn = res["top_attended"]
    assert isinstance(top_attn, list)
    for item in top_attn:
        assert isinstance(item, dict)
        print(f"  pos={item['pos']:3d} | weight={item['weight']:.4f} | {item['api']}")


if __name__ == "__main__":
    main()
