"""Unified Parquet schema contract shared by MalBehavD-V1 and WinMET CAPEv2 datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

UNIFIED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "family",
    "label",
    "api_seq",
    "delta_t_seq",
    "cat_seq",
    "rep_seq",
)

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


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate that a DataFrame conforms strictly to the unified RansoGuard schema.

    Raises:
        ValueError: If any column, nullability, label domain, or per-row sequence
            alignment constraint is violated.
    """
    if tuple(df.columns) != UNIFIED_COLUMNS:
        raise ValueError(
            f"Schema column mismatch.\nExpected: {UNIFIED_COLUMNS}\nGot:      {tuple(df.columns)}"
        )

    if len(df) == 0:
        raise ValueError("DataFrame is empty; expected at least one row.")

    for col in ("sample_id", "family", "label", "api_seq", "delta_t_seq", "cat_seq", "rep_seq"):
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains null values.")

    if df["sample_id"].duplicated().any():
        n_dups = int(df["sample_id"].duplicated().sum())
        raise ValueError(f"Column 'sample_id' contains {n_dups} duplicate IDs.")

    labels = set(pd.Series(df["label"]).astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Column 'label' must only contain {{0, 1}}, got {labels}.")

    for row_idx, (apis, dts, cats, reps) in enumerate(
        zip(df["api_seq"], df["delta_t_seq"], df["cat_seq"], df["rep_seq"])
    ):
        n = len(apis)
        if not (len(dts) == n and len(cats) == n and len(reps) == n):
            raise ValueError(
                f"Row {row_idx} sequence length mismatch: "
                f"api={n}, delta_t={len(dts)}, cat={len(cats)}, rep={len(reps)}"
            )
        if n == 0:
            raise ValueError(f"Row {row_idx} has an empty api_seq.")
        if any((not isinstance(tok, str) or tok.strip() == "") for tok in apis):
            raise ValueError(f"Row {row_idx} contains an empty or non-string API token.")
        if any(float(dt) < 0.0 for dt in dts):
            raise ValueError(f"Row {row_idx} contains a negative delta_t value.")
        if any(int(rep) < 1 for rep in reps):
            raise ValueError(f"Row {row_idx} contains a rep_seq count < 1.")


def dataframe_to_arrow_table(df: pd.DataFrame) -> pa.Table:
    """Validate and convert a DataFrame to a strictly typed PyArrow Table."""
    validate_dataframe(df)
    arrays = [
        pa.array(df["sample_id"].astype(str).tolist(), type=pa.string()),
        pa.array(df["family"].astype(str).tolist(), type=pa.string()),
        pa.array(df["label"].astype("int8").tolist(), type=pa.int8()),
        pa.array([[str(x) for x in seq] for seq in df["api_seq"]], type=pa.list_(pa.string())),
        pa.array(
            [[float(x) for x in seq] for seq in df["delta_t_seq"]],
            type=pa.list_(pa.float32()),
        ),
        pa.array([[str(x) for x in seq] for seq in df["cat_seq"]], type=pa.list_(pa.string())),
        pa.array([[int(x) for x in seq] for seq in df["rep_seq"]], type=pa.list_(pa.int32())),
    ]
    table = pa.Table.from_arrays(arrays, schema=UNIFIED_ARROW_SCHEMA)
    return table


def write_unified_parquet(
    df: pd.DataFrame,
    path: str | Path,
    compression: str = "zstd",
) -> Path:
    """Validate and persist a DataFrame as a unified-schema Parquet file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = dataframe_to_arrow_table(df)
    pq.write_table(table, out_path, compression=compression)
    return out_path


def validate_parquet(path: str | Path) -> pd.DataFrame:
    """Load and strictly validate a Parquet file against the unified schema contract."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {in_path}")
    table = pq.read_table(in_path)
    if not table.schema.equals(UNIFIED_ARROW_SCHEMA, check_metadata=False):
        raise ValueError(
            f"Parquet Arrow schema mismatch in {in_path}.\n"
            f"Expected:\n{UNIFIED_ARROW_SCHEMA}\nGot:\n{table.schema}"
        )
    df = table.to_pandas()
    validate_dataframe(df)
    return df


def make_default_metadata(
    seq_len: int,
    delta_t_seq: Iterable[float] | None = None,
    cat_seq: Iterable[str] | None = None,
    rep_seq: Iterable[int] | None = None,
) -> tuple[list[float], list[str], list[int]]:
    """Fill optional WinMET-only fields safely for datasets like MalBehavD-V1."""
    dts = [float(x) for x in delta_t_seq] if delta_t_seq is not None else [0.0] * seq_len
    cats = [str(x) for x in cat_seq] if cat_seq is not None else [""] * seq_len
    reps = [int(x) for x in rep_seq] if rep_seq is not None else [1] * seq_len
    return dts, cats, reps
