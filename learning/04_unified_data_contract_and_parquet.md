# 04 — Unified Data Contract & Apache Parquet From First Principles

One of the best architecture decisions in **RansoGuard_CAPEv2** is separating *dataset formats* from *models* using one strict **Unified Schema Contract** in [src/data/schema.py](../src/data/schema.py).

---

## 1. Why CSV Breaks Down for ML Sequence Datasets

`MalBehavD-V1-dataset.csv` was **2.35 MB** as a raw wide CSV (`2,570 rows × 177 columns`). When we converted it to `data/processed/malbehavd.parquet` with `zstd` compression, it shrank to **195 KB** — **12× smaller**!

Here is why CSV is painful for API-trace ML:

| Problem With CSV | How Parquet + PyArrow Solves It |
| :--- | :--- |
| **No real list type** — variable-length sequences require ugly wide columns (`0..152`, `Unnamed: 155..176`) filled with `NaN` | Native nested **`list<string>`**, **`list<float32>`**, **`list<int32>`** columns! |
| **No strict types** — Pandas silently guesses `labels` as `float64` or `object` if a single blank exists | Exact enforced binary schema (`int8`, `float32`, `string`, `nullable=False`) |
| **Row-oriented plain text** — slow to read, huge on disk | **Columnar binary storage** + `zstd` compression — reads *only* the columns you ask for (e.g., load just `label` + `family` to build splits in milliseconds!) |
| **Silent corruption** — truncated files or extra whitespace sneak past | Footer metadata + strict validator catches mismatches immediately |

---

## 2. Dissecting Our Unified Schema Contract (`UNIFIED_ARROW_SCHEMA`)

Every dataset we ever touch (`MalBehavD-V1` today, `WinMET` at CP 4, or any future sandbox) **must** match this exact PyArrow schema:

```python
UNIFIED_ARROW_SCHEMA = pa.schema([
    pa.field("sample_id", pa.string(), nullable=False),
    pa.field("family", pa.string(), nullable=False),
    pa.field("label", pa.int8(), nullable=False),
    pa.field("api_seq", pa.list_(pa.string()), nullable=False),
    pa.field("delta_t_seq", pa.list_(pa.float32()), nullable=False),
    pa.field("cat_seq", pa.list_(pa.string()), nullable=False),
    pa.field("rep_seq", pa.list_(pa.int32()), nullable=False),
])
```

### Why each field exists (and why data types are chosen carefully)
- `sample_id` (`string`, unique): SHA-256 hash in `MalBehavD-V1`, CAPEv2 report ID in `WinMET`. Used for deduplication and error-analysis tracing.
- `family` (`string`): `"benign"` or `"malbehavd_unknown"` for `MalBehavD-V1`; real family name (`"lockbit"`, `"conti"`, …) for `WinMET`. Enables `GroupKFold` zero-day splits!
- `label` (`int8`): Binary `{0, 1}`. `int8` takes **1 byte** per row instead of 8 bytes (`int64`).
- `api_seq` (`list<string>`): Ordered sequence of Windows API names after repeat collapsing.
- `delta_t_seq` (`list<float32>`): Elapsed time gap between consecutive kept calls. Zero-filled (`0.0`) on `MalBehavD-V1`; real CAPEv2 timestamps on `WinMET`.
- `cat_seq` (`list<string>`): Subsystem category (`crypto`, `file`, `registry`, …). Empty-filled (`""`) on `MalBehavD-V1`; real CAPEv2 categories on `WinMET`.
- `rep_seq` (`list<int32>`): How many consecutive raw API calls were collapsed into this token (`>= 1`).

> **The Plug-and-Play Payoff:**  
> At Checkpoint 4, you drop `winmet_lite.parquet` into `data/processed/`. You change **one config file path**, flip `use_time_features: true` and `use_category_features: true` at CP 6, and *every* model, dataset loader, prefix sweep, and test works unchanged!

---

## 3. Walking Through `validate_dataframe()` — Our Safety Net

Even with PyArrow types, Arrow cannot know our *domain rules* (like *"label must be 0 or 1"* or *"all 4 sequence lists must have the exact same length"*). That's why [src/data/schema.py](../src/data/schema.py) checks **7 invariants** before writing or after reading:

1. **Exact column names & order:** `tuple(df.columns) == UNIFIED_COLUMNS`
2. **Non-empty table:** `len(df) > 0`
3. **Zero nulls** in all 7 columns
4. **Zero duplicate `sample_id`s** (prevents the same binary leaking across train/val!)
5. **Label domain:** strictly `{0, 1}`
6. **Per-row sequence alignment:** `len(api_seq) == len(delta_t_seq) == len(cat_seq) == len(rep_seq) >= 1`
7. **Value sanity:** no blank/non-string API names, no `delta_t < 0.0`, no `rep_seq < 1`

### Think about the subtle bug Rule #6 prevents
Imagine row #842 dropped one malformed timestamp during ETL, leaving `len(api_seq) = 120` and `len(delta_t_seq) = 119`. Without Rule #6, every API call after the missing entry gets paired with the *wrong* time delta — silent garbage!

---

## 4. Why We Track a 50-Row Balanced Sample in Git

- Full processed Parquet (`data/processed/malbehavd.parquet`, `195 KB`, and later `winmet_lite.parquet`, `~300–400 MB`) is **gitignored** so Git never bloats.
- `data/sample/malbehavd_sample.parquet` (`8.6 KB`, **25 benign + 25 malware**, deterministic `seed=42`) **is tracked in Git**.
- Why? Anyone cloning the repo (or a CI server) can immediately run `pytest`, inspect the exact unified schema, and demo scripts without downloading any external dataset!
