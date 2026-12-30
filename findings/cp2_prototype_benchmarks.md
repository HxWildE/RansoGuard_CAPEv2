# Checkpoint 2 — RansoGuard BiGRU vs. XGBoost N-gram Prototype Benchmarks

**Date:** 2026-12-30  
**Hardware:** Acer Aspire 7 A715-79G — `NVIDIA GeForce RTX 2050` (`4,096 MiB` VRAM, AMP `fp16`, `seed=42`)  
**Dataset:** `data/processed/malbehavd.parquet` (`2,543` unique `sha256` binaries; `1,593` unique non-ambiguous sequences in sensitivity suite)  
**Raw Metrics JSON:** [cp2_metrics.json](cp2_metrics.json)  
**Zero-Leakage Guarantee:** `SensitiveAPISelector`, `TfidfVectorizer` (1–3 grams), and `pos_weight` / `scale_pos_weight` were ALL fit *strictly* on each training fold.

---

## 1. Full Stratified 5-Fold CV (`n = 2,543`: `1,267` malware / `1,276` benign)

| Model | Accuracy | Recall | Precision | F1 | PR-AUC | ROC-AUC | FPR@95%Recall | Mean Fold Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority) | `0.5018 ± 0.0008` | `0.0000` | `0.0000` | `0.0000` | `0.4982 ± 0.0008` | `0.5000` | `1.0000` | — |
| **XGBoost API 1–3 N-gram** | `0.9622 ± 0.0085` | `0.9534 ± 0.0123` | `0.9704 ± 0.0118` | `0.9618 ± 0.0086` | **`0.9912 ± 0.0035`** | **`0.9882 ± 0.0053`** | `0.0416 ± 0.0325` | `8.26 s` |
| **RansoGuard BiGRU + Masked Attn** | **`0.9630 ± 0.0113`** | **`0.9550 ± 0.0149`** | **`0.9705 ± 0.0150`** | **`0.9626 ± 0.0113`** | `0.9907 ± 0.0044` | `0.9876 ± 0.0067` | **`0.0306 ± 0.0250`** | `54.24 s` |

---

## 2. Deduplicated-Sequence Sensitivity Check (`n = 1,593`: `474` malware / `1,119` benign)

Dropped exact duplicate `api_seq` strings (plus `1` label-ambiguous sequence group) so **no identical API trace ever appears in both train and validation**.

| Model | Accuracy | Recall | Precision | F1 | PR-AUC | ROC-AUC | FPR@95%Recall | Mean Fold Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority) | `0.7024 ± 0.0012` | `0.0000` | `0.0000` | `0.0000` | `0.2976 ± 0.0012` | `0.5000` | `1.0000` | — |
| **XGBoost API 1–3 N-gram** | **`0.9403 ± 0.0219`** | **`0.8670 ± 0.0419`** | **`0.9278 ± 0.0398`** | **`0.8962 ± 0.0386`** | **`0.9554 ± 0.0167`** | **`0.9676 ± 0.0146`** | **`0.2244 ± 0.0945`** | `5.91 s` |
| **RansoGuard BiGRU + Masked Attn** | `0.9253 ± 0.0099` | `0.8417 ± 0.0393` | `0.9028 ± 0.0407` | `0.8701 ± 0.0182` | `0.9457 ± 0.0164` | `0.9635 ± 0.0143` | `0.3005 ± 0.1773` | `26.18 s` |

> [!IMPORTANT]
> **Key Scientific Finding — Why Option A Was Worth Its Weight in Gold!**
> - Removing duplicate `api_seq` traces collapsed malware from **`1,267` → `474`** (`-62.6%`!), while benign only dropped **`1,276` → `1,119`** (`-12.3%`). **Over 80% of duplicate sequences in `MalBehavD-V1` are malware clones.**
> - Once clones stop leaking across folds, **`F1` drops from `0.963 → 0.870` (BiGRU)** and **`FPR@95%Recall` jumps nearly 10× (`3.1% → 30.1%` BiGRU, `4.2% → 22.4%` XGBoost)!**
> - On this small deduplicated dataset (`~1,274` train rows/fold), **XGBoost N-gram beats BiGRU** (`+2.6%` F1, `+1.0%` PR-AUC) — classic bias/variance behavior in small-data regimes. We should expect the BiGRU + time/category fusion to shine much more strongly on **WinMET** (much larger, longer traces, rich timestamps/categories).

---

## 3. Out-of-Fold Error & Complementarity Analysis

| Suite | BiGRU FP / FN | XGB FP / FN | Both Wrong | BiGRU Only Right | XGB Only Right | Mean Len (Wrong vs. Right, BiGRU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full (`2,543`) | `37 / 57` | `37 / 59` | `63` | **`33`** | **`31`** | `53.2` vs. `42.8` |
| Dedup-Seq (`1,593`) | `44 / 75` | `32 / 63` | `72` | **`23`** | **`47`** | `56.6` vs. `50.6` |

- **Strong ensemble motivation:** On full CV, the two models make *almost the exact same total errors* (`94` vs `96`) yet **disagree on `64` samples** (`33` BiGRU-only wins + `31` XGB-only wins!).
- **Harder traces are longer:** Misclassified binaries average `~6–10` tokens longer than correctly classified ones (`53.2` vs `42.8`), reflecting noisy/evasive or multi-stage behaviors rather than short boilerplate clones.

---

## 4. Compute, Latency & VRAM Cost (Acer RTX 2050, AMP `fp16`)

| Suite | Mean Best Epoch | Mean Epochs Run | Mean Epoch Time | Mean Fold Time | Peak VRAM Alloc / Reserved (Max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full (`2,543`, `batch=64`) | `13.4` | `19.4` | `2.73 s/ep` | `54.24 s` | **`101.5 MiB / 298.0 MiB`** (`7.3%` of 4 GB) |
| Dedup-Seq (`1,593`, `batch=64`) | `10.8` | `16.8` | `1.56 s/ep` | `26.18 s` | **`107.0 MiB / 368.0 MiB`** (`9.0%` of 4 GB) |

- Post-run GPU check: **`64 °C`**, **`8.48 W`**, **`3,925 MiB` free VRAM**. Totally cool, quiet, and safe on laptop hardware.
- Note: Fold 4 on dedup-seq had high `FPR@95%Recall` (`0.587`) simply because with only `~95` positive validation samples per fold, pushing recall from `94% → 95%` depends on just `1–2` hard tail malware traces!

---

## 5. Verification

`tests/test_models.py` (`7/7` passed):
- Exact `0.0` `<PAD>` attention weights + padding-length logit invariance (`gru` and `lstm`)
- Forward/backward shapes + `delta_t` & `category` fusion hook gradients (`gru` and `lstm`)
- 1-batch synthetic overfit (`loss < 0.05`, 100% accuracy in 40 steps)
- Bit-for-bit `seed=42` validation logit determinism across two runs
- XGBoost n-gram train-only vocabulary isolation & metric sanity checks
