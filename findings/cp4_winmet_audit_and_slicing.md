# Checkpoint 4 — WinMET-Lite Audit, Pre-Attack Onset Slicing & Zero-Day Splits

**Date:** 2026-12-31  
**Dataset:** `data/processed/winmet_lite.parquet` (`34.38 MiB`, `30,603` unique reports, exact unified schema match, gitignored)  
**Split Artifact:** `data/processed/winmet_splits.json` (gitignored) | Summary JSON: [cp4_winmet_audit.json](cp4_winmet_audit.json)  
**Source:** Raducu et al. (2025), WinMET Dataset (`DOI: 10.5281/zenodo.16414116`, GNU GPL-3.0)

---

## 1. Full 30,603-Row Dataset Audit

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Total unique reports (`sample_id`) | **`30,603`** | `0` nulls, `0` duplicates, `0` misaligned rows |
| Ransomware (`label = 1`) | **`926`** (`3.03%`) | `38` distinct families (`stop=412`, `virlock=329` = **`80%`** of positives!) |
| Non-ransomware malware (`label = 0`) | **`29,677`** (`96.97%`) | `1,132` families (`redline=4,457`, `vbclone=4,023`, `berbew=2,794`, `agenttesla=1,206`, …) |
| Total collapsed tokens | `50,031,914` | From `64,867,914` est. raw calls (`22.87%` polling-loop reduction at `cap=2`!) |
| Collapsed length (`P5` / `median` / `P95` / `max`) | `159` / `2,000` / `2,000` / `2,000` | `min = 14` |
| Unique full sequences vs. first-200 prefixes | `29,390` vs. `11,016` | Heavy early-prefix boilerplate across same-family runs! |
| Unique API vocabulary | **`385`** | Compact & fast for RTX 2050 / Kaggle T4 embeddings |
| Empty `cat_seq` tokens | **`0`** | `17` clean CAPEv2 categories (`system`, `process`, `misc`, `registry`, `filesystem`, `threading`, `synchronization`, `network`, `crypto`, `device`, `__notification__`, `windows`, `com`, `hooking`, `services`, `script`, `browser`) |
| `delta_t_seq` zero ratio | **`0.946`** | `94.6%` occur in same millisecond tick; `duration`: `P5=1.28 s`, `median=10.08 s`, `P95=140.72 s` |
| **Outlier caught:** max trace duration | **`26,682,826 s`** (~308 days!) | Must clip `delta_t` before `log1p()` in CP 6 (e.g. `clip(dt, 0, 3600)`) |

### Key Real Crypto & File-Mutation Signals (Calls Across Dataset)
*Reminder: base sample ratio is `1 : 32` (`pos : neg`).*
- **`BCryptEncrypt`:** `484` ransomware vs. **`11`** non-ransomware (**`>1,400×` enriched per sample!**)
- **`CryptGenKey`:** `24` vs. **`5`** (`~154×` enriched)
- **`CopyFileW`:** `365` vs. **`266`** (`~44×` enriched)
- **`CryptEncrypt`:** `49` vs. **`203`** (`~8×` enriched)
- **`MoveFileWithProgressTransactedW`:** `473` vs. **`2,455`** (`~6×` enriched)
- **Noisy generic hashing (excluded from onset trigger):** `CryptCreateHash` (`1,075` pos vs. **`109,237`** neg!)

---

## 2. Pre-Attack Encryption-Onset Slicing Audit

Detector (`src/data/preprocess.py::detect_encryption_onset`, `window_size=15`, `crypto_burst_threshold=3`, `file_burst_threshold=6`):

| Class | `none` (No Onset in First 2,000) | `file_mutation_burst` | `crypto_burst` |
| :--- | :---: | :---: | :---: |
| **Ransomware (`926`)** | **`835` (`90.2%`)** | `86` (`9.3%`) | **`5` (`0.54%`)** |
| **Non-ransomware (`29,677`)** | `18,795` (`63.3%`) | `10,881` (`36.7%`) | **`1` (`0.003%`)** |

**Ransomware Onset Index Quantiles (`n = 91` triggered traces):**
- `min = 13` | `P10 = 96` | `P25 = 233` | **`median = 441`** | `P75 = 849` | `P95 = 1,433` | `max = 1,693`
- Only **`1`** ransomware trace triggers before call `20`, and only **`3`** before call `50`!

> [!IMPORTANT]
> **What This Proves About Pre-Attack Coverage**
> 1. **`crypto_burst` is ultra-specific** (`5` ransomware vs. `1` out of `29,677` non-ransomware — **`>160×` precision ratio**!).
> 2. **Most ransomware in the first 2,000 calls (`90.2%`) hasn't even hit its encryption burst yet** (median `10.08 s` execution window), and for the `91` that *do*, slicing strictly prior to onset (`[:onset_idx]`) keeps median **`441`** clean pre-attack calls!
> 3. **Caution on `file_mutation_burst`:** `36.7%` of non-ransomware malware (droppers/installers) also triggers rapid write/delete bursts — so for CP 5–6, we slice strictly prior to onset **for ransomware** (and compare cleanly against fixed early prefixes `L ∈ [50, 100, 200, 300, 500]`).

---

## 3. Balanced Family-Disjoint 5-Fold Zero-Day Splits (`GroupKFold`)

Verified **`train_families ∩ val_families == ∅`** for **every fold** across both ransomware and non-ransomware (`seed=42`, `tests/test_winmet_cp4.py`):

| Fold | Total Val | Ransomware (`pos`) | Unseen Pos Fams | Non-Ransom (`neg`) | Unseen Neg Fams | Top Unseen Ransomware Families in Val |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | `6,348` | `412` (`6.49%`) | `1` | `5,936` | `221` | `stop (412)` |
| **1** | `6,265` | `329` (`5.25%`) | `1` | `5,936` | `224` | `virlock (329)` |
| **2** | `5,997` | `62` (`1.03%`) | `12` | `5,935` | `227` | `lockbit (37), phobos (7), cryptolocker (5), babuk (3), cerber (2), dcryptor (2), ...` |
| **3** | `5,997` | `62` (`1.03%`) | `12` | `5,935` | `230` | `wannacry (26), petya (15), matrix (7), teslacrypt (3), crysis (2), hive (2), ...` |
| **4** | `5,996` | `61` (`1.02%`) | `12` | `5,935` | `230` | `stopcrypt (23), gandcrab (21), avaddon (3), satan (3), mallox (3), shade (2), ...` |

*Note for CP 5 evaluation:* Because Folds 0 and 1 each hold out one dominant family (`stop` = 412, `virlock` = 329), we **must** report **per-fold metrics AND macro/per-family recall** across all 38 families (especially Folds 2–4 where 36 distinct named zero-day families live!).

---

## 4. Verification

`pytest -v`: **`25 passed in 92.76s`** (`4/4` new CP 4 tests: harmless hash non-trigger, `BCryptEncrypt` pre-onset strict slicing, mass file-mutation burst, synthetic + real `30,603`-row zero family-overlap checks).
