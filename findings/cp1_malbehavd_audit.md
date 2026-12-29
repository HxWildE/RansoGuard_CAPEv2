# Checkpoint 1 — MalBehavD-V1 Data Audit & Sensitive API Analysis

**Date:** 2026-12-30  
**Raw Source:** `https://github.com/mpasco/MalbehavD-V1/raw/main/MalBehavD-V1-dataset.csv` (`2,345,393` bytes, gitignored)  
**Outputs:** `data/processed/malbehavd.parquet` (`195,443` bytes, gitignored) & `data/sample/malbehavd_sample.parquet` (`8,640` bytes, tracked in Git)

---

## 1. Ingestion & Deduplication Summary

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Raw CSV rows | `2,570` | `177` columns (`sha256`, `labels`, `0..152`, plus `Unnamed: 155..176`) |
| Non-null tokens in `Unnamed: 155..176` | `22` | Retained cleanly by reading all `df.columns[2:]` |
| Duplicate `sha256` rows dropped | `27` | `53` rows across `26` duplicate hashes (`0` label conflicts; `11` hashes had differing re-run traces — kept longest) |
| Final unique-binary rows | **`2,543`** | `1,276` benign (`50.2%`) / `1,267` malware (`49.8%`) |
| Raw / collapsed total tokens | `109,910` / `109,910` | `0.0%` reduction (`max rep_seq = 1`) — confirms `MalBehavD-V1` was pre-collapsed upstream |
| Unique API vocabulary (raw audit) | `291` | `0` malformed / punctuation-only tokens |
| Unique `api_seq` strings | **`1,594`** | `949` duplicate-sequence rows (`1,128` rows in `179` groups; `1` label-ambiguous group!) |

> [!WARNING]
> **Two Critical Prototype Caveats**
> 1. **General malware vs. ransomware:** In `MalBehavD-V1`, `label=1` represents general Windows malware (`family="malbehavd_unknown"`), *not* strictly ransomware families. Treat CP 1–3 as a rigorous pipeline/architecture prototype; true ransomware & zero-day validation starts at **CP 4 (WinMET)**.
> 2. **Exact duplicate `api_seq` overlap:** Only `1,594` of `2,543` unique binaries have distinct API sequences. Standard Stratified 5-Fold CV allows identical sequences across train and validation folds, which can inflate apparent accuracy. In CP 2 we should report standard Stratified 5-Fold *and* note/measure duplicate-sequence sensitivity.

---

## 2. Sequence Length Distribution (After Collapsing, `max_repeat_cap=2`)

| Subset | Count | Mean | Median | Min | P95 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall | `2,543` | `43.22` | `37.0` | `2` | `101.0` | `175` |
| Benign (`label=0`) | `1,276` | `43.53` | `38.5` | `4` | `110.0` | `153` |
| Malware (`label=1`) | `1,267` | `42.91` | `32.0` | `2` | `96.0` | `175` |

*Full percentiles overall: 5% = `10`, 25% = `20`, 50% = `37`, 75% = `58`, 95% = `101`, 99% = `126`, max = `175`.*  
*(Note: `configs/prototype_malbehavd.yaml` sets `max_seq_len: 150`, covering >99% of traces; we'll test prefixes `L ∈ [20, 40, 60, 80, 100, 150]` at CP 3.)*

---

## 3. Top 25 Discriminative APIs (Fold 0 Train Split Only — `n = 2,034`, `vocab_size = 258`)

Computed strictly via `SensitiveAPISelector(top_k=256, min_df=2, alpha=0.5, seed=42)` on Fold 0 training rows (`val = 509` untouched).

| Rank | API Call | Combined Score | Signed TF-IDF Diff (`pos - neg`) | MI Score | DF (Malware) | DF (Benign) | Skew |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `CreateProcessInternalW` | `1.000` | `+0.126` | `0.252` | `785` | `106` | Malware |
| 2 | `NtWriteFile` | `0.916` | `+0.112` | `0.238` | `907` | `248` | Malware |
| 3 | `CopyFileA` | `0.888` | `+0.125` | `0.197` | `487` | `3` | Malware |
| 4 | `RegSetValueExA` | `0.875` | `+0.119` | `0.204` | `617` | `47` | Malware |
| 5 | `SetUnhandledExceptionFilter` | `0.718` | `-0.114` | `0.135` | `237` | `756` | Benign |
| 6 | `RegCreateKeyExA` | `0.674` | `+0.109` | `0.123` | `517` | `79` | Malware |
| 7 | `GetSystemDirectoryA` | `0.599` | `+0.104` | `0.095` | `410` | `56` | Malware |
| 8 | `GetFileSize` | `0.598` | `+0.104` | `0.095` | `684` | `253` | Malware |
| 9 | `NtProtectVirtualMemory` | `0.565` | `+0.095` | `0.096` | `739` | `305` | Malware |
| 10 | `GetSystemTimeAsFileTime` | `0.553` | `-0.081` | `0.118` | `495` | `933` | Benign |
| 11 | `LdrGetDllHandle` | `0.539` | `-0.070` | `0.131` | `544` | `975` | Benign |
| 12 | `NtReadFile` | `0.396` | `+0.070` | `0.059` | `797` | `465` | Malware |
| 13 | `CoInitializeEx` | `0.379` | `-0.057` | `0.076` | `295` | `690` | Benign |
| 14 | `IsDebuggerPresent` | `0.354` | `-0.054` | `0.070` | `87` | `404` | Benign |
| 15 | `DrawTextExW` | `0.337` | `-0.052` | `0.067` | `162` | `507` | Benign |
| 16 | `NtEnumerateValueKey` | `0.321` | `-0.048` | `0.065` | `47` | `316` | Benign |
| 17 | `NtOpenSection` | `0.319` | `-0.050` | `0.062` | `199` | `540` | Benign |
| 18 | `CreateActCtxW` | `0.311` | `-0.048` | `0.060` | `195` | `531` | Benign |
| 19 | `NtUnmapViewOfSection` | `0.306` | `-0.053` | `0.048` | `312` | `625` | Benign |
| 20 | `__exception__` | `0.256` | `+0.044` | `0.042` | `280` | `67` | Malware |
| 21 | `GetForegroundWindow` | `0.253` | `-0.044` | `0.040` | `173` | `434` | Benign |
| 22 | `NtCreateFile` | `0.237` | `+0.037` | `0.046` | `969` | `765` | Malware |
| 23 | `NtMapViewOfSection` | `0.219` | `-0.039` | `0.032` | `495` | `748` | Benign |
| 24 | `GetCursorPos` | `0.219` | `-0.040` | `0.031` | `168` | `394` | Benign |
| 25 | `FindResourceExW` | `0.217` | `-0.038` | `0.033` | `307` | `566` | Benign |

---

## 4. Schema & Zero-Leakage Verification

- `data/processed/malbehavd.parquet` and `data/sample/malbehavd_sample.parquet` validated against `UNIFIED_ARROW_SCHEMA` (`sample_id, family, label, api_seq, delta_t_seq, cat_seq, rep_seq`) with zero nulls, zero duplicate IDs, and exact per-row sequence alignment.
- `tests/test_data_pipeline.py` confirms malformed schema rejection, exact repeat-count & elapsed-time preservation under collapsing, deterministic `SensitiveAPISelector` rankings, and strict zero-leakage isolation (unseen validation tokens map to `<UNK>` and never enter `vocab_`).
