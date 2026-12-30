# Checkpoint 3 — Early-Prefix Sweep, Noise Robustness, Replay & Kaggle WinMET ETL Kit

**Date:** 2026-12-30  
**Hardware:** Acer Aspire 7 A715-79G — `NVIDIA GeForce RTX 2050` (AMP `fp16`, post-run `53 °C`, `5.19 W`, `3,831 MiB` free)  
**Raw Results JSON:** [cp3_eval_results.json](cp3_eval_results.json)  
**Dataset:** `data/processed/malbehavd.parquet` (`2,543` rows, 5-Fold Stratified CV, zero-leakage train-only vocab & benign-API injection pool)

---

## 1. Early-Prefix Sweep (Mean Across 5 Folds)

Models trained on full traces and evaluated on strictly truncated validation prefixes `L ∈ [20, 40, 60, 80, 100, 150]` (simulating streaming real-time cutoff):

| Prefix `L` | BiGRU Acc | BiGRU Rec | BiGRU F1 | BiGRU FPR@95 | XGB Acc | XGB Rec | XGB F1 | XGB FPR@95 | F1 Edge (BiGRU - XGB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`20`** | **`0.8891`** | `0.8232` | **`0.8802`** | **`0.2892`** | `0.8423` | `0.8524` | `0.8437` | `0.4061` | **`+0.0365`** |
| **`40`** | **`0.9312`** | `0.9132` | **`0.9297`** | **`0.1552`** | `0.9139` | `0.9085` | `0.9132` | `0.1873` | **`+0.0165`** |
| **`60`** | **`0.9442`** | `0.9321` | **`0.9433`** | **`0.1074`** | `0.9355` | `0.9140` | `0.9339` | `0.1333` | **`+0.0094`** |
| **`80`** | **`0.9587`** | `0.9534` | **`0.9584`** | **`0.0369`** | `0.9544` | `0.9527` | `0.9542` | `0.0517` | `+0.0042` |
| **`100`** | **`0.9619`** | `0.9527` | **`0.9614`** | **`0.0321`** | `0.9591` | `0.9534` | `0.9588` | `0.0408` | `+0.0026` |
| **`150`** | **`0.9630`** | `0.9550` | **`0.9626`** | **`0.0306`** | `0.9622` | `0.9534` | `0.9618` | `0.0408` | `+0.0008` |

> [!TIP]
> **Biggest takeaway:** BiGRU beats XGBoost at **every single prefix length**, and the gap widens dramatically at the earliest cutoffs: at **`L=20`**, BiGRU delivers **`+4.68 pp` Accuracy**, **`+3.65 pp` F1**, and **`-11.69 pp` lower `FPR@95%Recall`**! By `L=80`, BiGRU already hits `95.8%` F1 and `3.69%` `FPR@95%Recall`.

---

## 2. Adversarial / Noise Robustness Stress Test (Mean Across 5 Folds)

Benign API pool (`top 30`) extracted **strictly from each training fold** (`label == 0`):

| Condition | BiGRU Acc | BiGRU F1 | Δ F1 | BiGRU PR-AUC | XGB Acc | XGB F1 | Δ F1 | XGB PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | `0.9630` | `0.9626` | `0.0000` | `0.9907` | `0.9622` | `0.9618` | `0.0000` | `0.9912` |
| `inject_5pct` | `0.9607` | `0.9599` | `-0.0027` | `0.9908` | `0.9567` | `0.9558` | `-0.0060` | `0.9908` |
| `inject_10pct` | `0.9607` | `0.9598` | `-0.0028` | `0.9904` | `0.9567` | `0.9555` | `-0.0063` | `0.9906` |
| `inject_15pct` | `0.9540` | `0.9525` | `-0.0101` | `0.9893` | **`0.9583`** | **`0.9570`** | **`-0.0048`** | `0.9899` |
| **`swap_w3`** | **`0.9579`** | **`0.9573`** | **`-0.0053`** | **`0.9893`** | `0.9390` | `0.9374` | **`-0.0244`** | `0.9833` |
| **`inject10_swap_w3`** | **`0.9560`** | **`0.9546`** | **`-0.0080`** | **`0.9892`** | `0.9387` | `0.9364` | **`-0.0254`** | `0.9831` |

**Why this matters:**
- **Local reordering (`swap_w3`):** XGBoost suffers **`4.6×` larger F1 degradation** (`-0.0244` vs `-0.0053`) because exact 2- and 3-gram keys (`A->B->C`) break when neighboring calls swap! BiGRU's recurrent state + attention absorbs local jitter gracefully.
- **High benign junk (`inject_15pct`):** XGBoost slightly edges BiGRU (`-0.0048` vs `-0.0101`) because TF-IDF naturally down-weights high-DF benign APIs — another strong motivation for the **BiGRU + XGBoost ensemble at CP 6**.

---

## 3. Streaming Early-Alarm Replay Demo (`src/eval/replay.py`)

Sample `00b6eef6c5fe93102ae3d630f2ae4a842725b0c5dd051ec778bc89a2936bc2f5` (`label=1`, `24` APIs, `threshold=0.5`, `confirm=2`):

```text
ALARM     : TRIGGERED at call #8 (33.3% of trace) | prob=0.9901 | final_prob=0.9995

  [  1] p=0.2162 | LdrUnloadDll
  [  2] p=0.1430 | GetSystemInfo
  [  3] p=0.0393 | NtTerminateProcess
  [  4] p=0.0358 | NtClose
  [  5] p=0.0274 | GetFileAttributesW
  [  6] p=0.0559 | NtFreeVirtualMemory
  [  7] p=0.9873 | GetFileSize
  [  8] p=0.9901 | SetErrorMode  <-- ALARM
  [  9] p=0.9987 | NtAllocateVirtualMemory
  [ 10] p=0.9998 | NtWriteFile

Top attended API calls:
  pos=  7 | weight=0.3561 | GetFileSize
  pos=  8 | weight=0.2977 | SetErrorMode
  pos=  6 | weight=0.0942 | NtFreeVirtualMemory
  pos=  3 | weight=0.0876 | NtTerminateProcess
  pos=  2 | weight=0.0495 | GetSystemInfo
```

*(Note: this replay demo used the tracked 50-row sample with Fold-0 checkpoint for quick reproducibility. On WinMET at CP 4–6, we will run replay strictly on unseen-family test binaries!)*

---

## 4. Kaggle CPU WinMET ETL Kit Ready (`kaggle_etl/`)

Verified directly against Zenodo REST API (`10.5281/zenodo.16414116`, License `gpl-3.0-or-later`, Creators: Raducu, Villagrasa-Labrador, Rodríguez & Álvarez 2025):
- `01_build_winmet_manifest.py` — downloads the 3 small JSONs (`55.48 MiB` total), classifies ransomware vs. non-ransomware families, drops generic noise.
- `02_crush_winmet_volume.py` — streams one `.7z` (`~2.4–2.5 GiB`, password `infected`) via `7z e -so` + `orjson` into RAM, sorts `(timestamp, pid, api, category)`, collapses polling loops (`cap=2`, `rep_seq` + summed `delta_t_seq`), deletes `.7z` in `finally:`, supports `--dry-run 20`.
- `03_merge_and_verify_parquet.py` — merges Volumes 1–5, validates unified schema, generates `DATASET_CARD.md` with GNU GPL-3.0 + Raducu et al. (2025) citation.
- `README_KAGGLE_ETL.md` — Kaggle CPU step-by-step guide obeying Kaggle GPU quota rules.
- Mock multi-process CAPEv2 JSON & manifest classifier **unit-tested and passing** in `tests/test_eval_harness.py`.
