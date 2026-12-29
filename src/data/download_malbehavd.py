"""Download MalBehavD-V1 and convert it into the unified RansoGuard Parquet schema."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests
import yaml

from src.data.preprocess import collapse_consecutive_repeats
from src.data.schema import (
    UNIFIED_COLUMNS,
    make_default_metadata,
    write_unified_parquet,
)

MALBEHAVD_URL = (
    "https://github.com/mpasco/MalbehavD-V1/raw/main/MalBehavD-V1-dataset.csv"
)


def download_csv(out_path: Path, url: str = MALBEHAVD_URL, force: bool = False) -> Path:
    """Download the raw MalBehavD-V1 CSV if missing (or when force=True)."""
    if out_path.exists() and not force:
        print(f"[download] Using existing raw CSV: {out_path}")
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching {url} -> {out_path} ...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    print(f"[download] Saved {len(resp.content):,} bytes.")
    return out_path


def convert_malbehavd_csv(
    csv_path: Path,
    max_repeat_cap: int = 2,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Convert raw MalBehavD-V1 CSV to a deduplicated unified-schema DataFrame."""
    raw = pd.read_csv(csv_path, dtype=str)
    id_col = raw.columns[0]
    label_col = raw.columns[1]
    api_cols = list(raw.columns[2:])

    total_raw_rows = len(raw)
    raw["_orig_idx"] = range(total_raw_rows)

    parsed_rows: list[dict[str, object]] = []
    raw_lengths: list[int] = []
    collapsed_lengths: list[int] = []

    for _, row in raw.iterrows():
        sample_id = str(row[id_col]).strip()
        label = int(float(row[label_col]))
        if label not in (0, 1):
            raise ValueError(f"Unexpected label {label} for {sample_id}")

        apis = [
            str(v).strip()
            for v in row[api_cols].tolist()
            if pd.notna(v) and str(v).strip() != ""
        ]
        if not apis:
            continue

        parsed_rows.append(
            {
                "sample_id": sample_id,
                "label": label,
                "raw_apis": apis,
                "raw_len": len(apis),
                "orig_idx": int(row["_orig_idx"]),
            }
        )

    # Deduplicate by sha256: keep the longest trace (tie-break by earliest original row)
    parsed_rows.sort(key=lambda r: (str(r["sample_id"]), -int(r["raw_len"]), int(r["orig_idx"])))
    deduped: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for item in parsed_rows:
        sid = str(item["sample_id"])
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        deduped.append(item)

    # Restore deterministic original ordering
    deduped.sort(key=lambda r: int(r["orig_idx"]))

    records: list[dict[str, object]] = []
    total_raw_tokens = 0
    total_collapsed_tokens = 0
    for item in deduped:
        raw_apis = item["raw_apis"]
        assert isinstance(raw_apis, list)
        c_apis, c_dts, c_cats, c_reps = collapse_consecutive_repeats(
            raw_apis,
            max_repeat_cap=max_repeat_cap,
        )
        # Ensure zero/empty metadata contract for MalBehavD-V1
        c_dts, c_cats, c_reps = make_default_metadata(
            len(c_apis), delta_t_seq=c_dts, cat_seq=c_cats, rep_seq=c_reps
        )
        label = int(item["label"])
        family = "benign" if label == 0 else "malbehavd_unknown"
        records.append(
            {
                "sample_id": str(item["sample_id"]),
                "family": family,
                "label": label,
                "api_seq": c_apis,
                "delta_t_seq": c_dts,
                "cat_seq": c_cats,
                "rep_seq": c_reps,
            }
        )
        raw_lengths.append(len(raw_apis))
        collapsed_lengths.append(len(c_apis))
        total_raw_tokens += len(raw_apis)
        total_collapsed_tokens += len(c_apis)

    df = pd.DataFrame(records, columns=list(UNIFIED_COLUMNS))
    dup_seq_rows = int(df["api_seq"].apply(lambda s: "|".join(s)).duplicated().sum())
    stats: dict[str, int | float] = {
        "raw_rows": total_raw_rows,
        "dropped_duplicate_sha256": total_raw_rows - len(df),
        "final_rows": len(df),
        "n_benign": int((df["label"] == 0).sum()),
        "n_malware": int((df["label"] == 1).sum()),
        "total_raw_tokens": total_raw_tokens,
        "total_collapsed_tokens": total_collapsed_tokens,
        "collapsed_tokens_removed": total_raw_tokens - total_collapsed_tokens,
        "collapse_reduction_pct": round(
            100.0 * (1.0 - total_collapsed_tokens / max(total_raw_tokens, 1)), 2
        ),
        "exact_duplicate_api_seq_rows": dup_seq_rows,
        "max_repeat_cap": max_repeat_cap,
    }
    return df, stats


def build_balanced_sample(
    df: pd.DataFrame,
    n_rows: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a deterministic balanced sample for Git/CI demos."""
    n_per_class = n_rows // 2
    benign = df[df["label"] == 0].sample(n=n_per_class, random_state=seed)
    malware = df[df["label"] == 1].sample(n=n_rows - n_per_class, random_state=seed)
    sample = (
        pd.concat([benign, malware], ignore_index=True)
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified MalBehavD-V1 Parquet.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/prototype_malbehavd.yaml"),
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_path = Path(cfg["data"]["raw_path"])
    processed_path = Path(cfg["data"]["processed_path"])
    sample_path = Path(cfg["data"]["sample_path"])
    sample_rows = int(cfg["data"]["sample_rows"])
    max_repeat_cap = int(cfg["data"]["max_repeat_cap"])
    seed = int(cfg["project"]["seed"])

    download_csv(raw_path, force=args.force_download)
    df, stats = convert_malbehavd_csv(raw_path, max_repeat_cap=max_repeat_cap)
    write_unified_parquet(df, processed_path, compression="zstd")

    sample_df = build_balanced_sample(df, n_rows=sample_rows, seed=seed)
    write_unified_parquet(sample_df, sample_path, compression="zstd")

    print("[done] Stats:", stats)
    print(f"[done] Wrote {processed_path} ({processed_path.stat().st_size:,} bytes)")
    print(f"[done] Wrote {sample_path} ({sample_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
