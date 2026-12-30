"""Kaggle CPU Step 3: Merge Volumes 1-5, verify schema/quality, and generate DATASET_CARD.md."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

UNIFIED_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("family", pa.string(), nullable=False),
        pa.field("label", pa.int8(), nullable=False),
        pa.field("api_seq", pa.list_(pa.string()), nullable=False),
        pa.field("delta_t_seq", pa.list_(pa.float32()), nullable=False),
        pa.field("cat_seq", pa.list_(pa.string()), nullable=False),
        pa.field("rep_seq", pa.list_(pa.int32()), nullable=False),
    ]
)


def merge_and_verify(shard_paths: list[Path], out_parquet: Path, out_card: Path) -> None:
    """Merge Parquet shards, deduplicate sample_id, verify invariants, write card."""
    tables: list[pa.Table] = []
    for p in shard_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing shard: {p}")
        t = pq.read_table(p)
        if not t.schema.equals(UNIFIED_ARROW_SCHEMA, check_metadata=False):
            raise ValueError(f"Schema mismatch in {p}:\n{t.schema}")
        print(f"[load] {p}: {t.num_rows:,} rows ({p.stat().st_size / 1024**2:.2f} MiB)")
        tables.append(t)

    merged = pa.concat_tables(tables)
    df = merged.to_pandas()
    raw_rows = len(df)

    # Deduplicate by sample_id (keep longest API trace)
    df["_len"] = df["api_seq"].apply(len)
    df = (
        df.sort_values(["sample_id", "_len"], ascending=[True, False])
        .drop_duplicates(subset=["sample_id"], keep="first")
        .drop(columns=["_len"])
        .reset_index(drop=True)
    )

    # Strict domain & alignment checks
    assert set(df["label"].unique()).issubset({0, 1}), "Invalid labels found!"
    assert not df.isna().any().any(), "Null values found!"
    bad_align = sum(
        not (len(a) == len(d) == len(c) == len(r) >= 1)
        for a, d, c, r in zip(df["api_seq"], df["delta_t_seq"], df["cat_seq"], df["rep_seq"])
    )
    if bad_align > 0:
        raise ValueError(f"Found {bad_align} rows with misaligned sequences!")

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_arrays = [
        pa.array(df["sample_id"].astype(str).tolist(), type=pa.string()),
        pa.array(df["family"].astype(str).tolist(), type=pa.string()),
        pa.array(df["label"].astype("int8").tolist(), type=pa.int8()),
        pa.array([list(x) for x in df["api_seq"]], type=pa.list_(pa.string())),
        pa.array([[float(v) for v in x] for x in df["delta_t_seq"]], type=pa.list_(pa.float32())),
        pa.array([list(x) for x in df["cat_seq"]], type=pa.list_(pa.string())),
        pa.array([[int(v) for v in x] for x in df["rep_seq"]], type=pa.list_(pa.int32())),
    ]
    pq.write_table(pa.Table.from_arrays(out_arrays, schema=UNIFIED_ARROW_SCHEMA), out_parquet, compression="zstd")

    size_mb = out_parquet.stat().st_size / (1024**2)
    lens = df["api_seq"].apply(len).to_numpy()
    durs = df["delta_t_seq"].apply(lambda s: float(np.sum(s))).to_numpy()
    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    ransom_fams = df.loc[df["label"] == 1, "family"].value_counts()
    other_fams = df.loc[df["label"] == 0, "family"].value_counts()

    if size_mb > 400.0:
        print(f"[WARNING] Output size {size_mb:.1f} MiB exceeds 400 MiB target!")

    card = f"""# WinMET-Lite Compressed CAPEv2 API-Trace Dataset

**License:** GNU GPL-3.0 (`gpl-3.0-or-later`) — derivative preprocessing of the **WinMET Dataset** (Zenodo `16414116`).  
**Source Citation:**  
> Raducu, R., Villagrasa-Labrador, A., Rodríguez, R. J., & Álvarez, P. (2025). *WinMET Dataset*. Zenodo. https://doi.org/10.5281/zenodo.16414116

---

## Dataset Summary

| Metric | Value |
| :--- | :---: |
| Total rows (post-dedup) | `{len(df):,}` (from `{raw_rows:,}` merged) |
| Ransomware (`label = 1`) | `{n_pos:,}` (`{len(ransom_fams):,}` families) |
| Non-ransomware (`label = 0`) | `{n_neg:,}` (`{len(other_fams):,}` families) |
| Parquet file size (`zstd`) | `{size_mb:.2f} MiB` |
| Sequence length (median / P95 / max) | `{np.median(lens):.0f}` / `{np.percentile(lens, 95):.0f}` / `{np.max(lens):.0f}` |
| Trace duration in sec (median / P95) | `{np.median(durs):.2f} s` / `{np.percentile(durs, 95):.2f} s` |

## Unified Schema Contract

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `sample_id` | `string` | CAPEv2 report ID (unique) |
| `family` | `string` | Normalized family name (for zero-day `GroupKFold` splits) |
| `label` | `int8` | `1` = ransomware, `0` = non-ransomware |
| `api_seq` | `list<string>` | Chronologically ordered API calls (repeat-collapsed, `cap=2`) |
| `delta_t_seq` | `list<float32>` | Elapsed time delta (seconds) between consecutive kept calls |
| `cat_seq` | `list<string>` | Lowercase CAPEv2 API subsystem category |
| `rep_seq` | `list<int32>` | Lossless consecutive repeat count absorbed by each token |

## Top 15 Ransomware Families (`label = 1`)

| Family | Samples |
| :--- | :---: |
""" + "\n".join(f"| `{k}` | `{int(v):,}` |" for k, v in ransom_fams.head(15).items()) + """

## Top 10 Non-Ransomware Families (`label = 0`)

| Family | Samples |
| :--- | :---: |
""" + "\n".join(f"| `{k}` | `{int(v):,}` |" for k, v in other_fams.head(10).items()) + """

## Preprocessing Notes
- Raw 750 GB archives were streamed directly inside Kaggle CPU (`7z e -so -pinfected` + `orjson`) and immediately deleted from `/tmp/`.
- Consecutive identical API calls were collapsed with `max_repeat_cap = 2` while preserving exact repeat counts (`rep_seq`) and elapsed duration (`delta_t_seq`).
- Generated by `RansoGuard_CAPEv2` (`kaggle_etl/01..03`).
"""
    out_card.write_text(card, encoding="utf-8")
    print(f"[done] Merged {len(df):,} rows -> {out_parquet} ({size_mb:.2f} MiB)")
    print(f"[done] Generated dataset card -> {out_card}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge WinMET Parquet shards 1-5 and verify.")
    parser.add_argument(
        "--shards",
        type=Path,
        nargs="+",
        default=[Path(f"winmet_vol{i}.parquet") for i in range(1, 6)],
    )
    parser.add_argument("--out-parquet", type=Path, default=Path("winmet_lite.parquet"))
    parser.add_argument("--out-card", type=Path, default=Path("DATASET_CARD.md"))
    args = parser.parse_args()
    merge_and_verify(args.shards, args.out_parquet, args.out_card)


if __name__ == "__main__":
    main()
