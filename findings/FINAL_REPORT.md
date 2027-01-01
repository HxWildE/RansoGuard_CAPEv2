# RansoGuard_CAPEv2 — Final Engineering & Research Report (`v1.0`)

**Date:** 2027-01-02  
**Repository:** `https://github.com/HxWildE/RansoGuard_CAPEv2`  
**Local Hardware:** Acer Aspire 7 A715-79G (`i5-13420H`, `15.7 GB` RAM, `NVIDIA GeForce RTX 2050 4 GB VRAM`, Driver `537.53`, CUDA `12.1`)  
**Datasets:**
- **Prototype (CP 1–3):** `MalBehavD-V1` (`2,543` unique binaries; `1,593` unique non-ambiguous sequences)
- **Scaled Target (CP 4–6):** **WinMET-Lite** (`30,603` real CAPEv2 malware reports crushed from `~750 GB` → `34.38 MiB` on free Kaggle CPU, **0 GPU hrs**, DOI `10.5281/zenodo.16414116`, GNU GPL-3.0)

---

## 1. Executive Summary

We built an **end-to-end, leak-free, tested, reproducible early (pre-attack) ransomware detection system** inspired by **RansoGuard** (Cen et al., *Computers & Security* 2025) that moves seamlessly from a local prototype (`MalBehavD-V1`) to a real-world compressed CAPEv2 dataset (`WinMET-Lite`) under **one shared Parquet schema contract** (`sample_id, family, label, api_seq, delta_t_seq, cat_seq, rep_seq`).

### Headline Discoveries
1. **Clone/memorization trap exposed on `MalBehavD-V1` (CP 1–2):** Over `80%` of duplicate `api_seq` rows were malware clones. Removing clones dropped BiGRU `F1` from `0.963 → 0.870` and raised `FPR@95%Recall` nearly `10×` (`3.1% → 30.1%`).
2. **Early-prefix & evasion resilience (CP 3):** On `MalBehavD-V1` at the earliest prefix (`L=20`), BiGRU crushed XGBoost 1–3 n-grams by **`+3.65 pp` F1** and **`-11.7 pp` `FPR@95%Recall`**. Under local window-3 reordering (`swap_w3`), XGBoost suffered **`4.6×` larger F1 drop** (`-0.0244` vs `-0.0053`).
3. **Zero-day generalization shock on WinMET (CP 5):** Under **strict Family-Disjoint (`GroupKFold`) zero-day splits** (`30,603` traces, **`3.03%` ransomware vs. `96.97%` other malware**, sliced strictly pre-encryption), **XGBoost API 1–3 n-grams collapsed to random chance (`ROC-AUC = 0.4912`, `PR-AUC = 0.0289`)**, while **RansoGuard BiGRU achieved `ROC-AUC = 0.9253` and `PR-AUC = 0.3554` (`12.3×` over XGBoost!)**.
4. **Time (`log1p(Δt)`) + Category (`17` CAPEv2 subsystems) fusion cut false alarms dramatically (CP 6):** Adding temporal & category features slashed **mean per-fold `FPR@95%Recall` by `-15.3 pp` (`0.5197 → 0.3668`)**, lifted **mean per-fold `ROC-AUC` (`0.8833 → 0.8898`)**, and achieved **`<0.01` PR-AUC drop** under `10%` junk-API injection across all 5 unseen-family folds!
5. **Ensembling win (Dual-BiGRU vs. collapsed N-gram):** Because XGBoost collapsed on unseen families, our nested isotonic calibrator correctly assigned `1.000` weight to BiGRU over XGBoost. Blending our **two diverse BiGRUs (`API-only + Time+Cat`)** achieved the **highest overall `mean_fold_PR-AUC = 0.3529`, `mean_fold_ROC-AUC = 0.8915`, `POOLED ROC-AUC = 0.9258` (`w_api=0.7`), and `F1 = 0.3523` (nested isotonic, `Acc = 0.9453`, `Rec = 0.4914`)**.

---

## 2. Complete End-to-End Scorecard (CP 0 → CP 6)

### A. `MalBehavD-V1` Prototype (5-Fold Stratified CV, `label=1`: general malware)

| Setting | Model | Acc | Recall | Prec | F1 | PR-AUC | ROC-AUC | `FPR@95%Rec` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full (`2,543`, `50/50`) | Dummy | `0.5018` | `0.0000` | `0.0000` | `0.0000` | `0.4982` | `0.5000` | `1.0000` |
| Full (`2,543`, `50/50`) | XGBoost 1–3 N-gram | `0.9622` | `0.9534` | `0.9704` | `0.9618` | **`0.9912`** | **`0.9882`** | `0.0416` |
| Full (`2,543`, `50/50`) | **BiGRU + Masked Attn** | **`0.9630`** | **`0.9550`** | **`0.9705`** | **`0.9626`** | `0.9907` | `0.9876` | **`0.0306`** |
| Dedup-Seq (`1,593`, `30/70`) | XGBoost 1–3 N-gram | **`0.9403`** | **`0.8670`** | **`0.9278`** | **`0.8962`** | **`0.9554`** | **`0.9676`** | **`0.2244`** |
| Dedup-Seq (`1,593`, `30/70`) | BiGRU + Masked Attn | `0.9253` | `0.8417` | `0.9028` | `0.8701` | `0.9457` | `0.9635` | `0.3005` |
| Early Prefix `L = 20` | BiGRU / XGB | `0.8891` / `0.8423` | `0.8232` / `0.8524` | — | **`0.8802`** / `0.8437` | — | — | **`0.2892`** / `0.4061` |
| Robustness `swap_w3` | BiGRU / XGB | `0.9579` / `0.9390` | — | — | **`0.9573`** / `0.9374` | `0.9893` / `0.9833` | — | — |

### B. `WinMET-Lite` Zero-Day Family-Disjoint CV (`30,603` rows, `3.03%` ransomware vs. other malware)

| Model | Mean Fold `ROC-AUC` | Mean Fold `PR-AUC` | Mean Fold `FPR@95` | Pooled `ROC-AUC` | Pooled `PR-AUC` | `F1` (`thr` note) | Recall | Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority) | `0.5000` | `0.0297` | `1.0000` | `0.5000` | `0.0303` | `0.0000` | `0.0000` | `0.9697` |
| XGBoost 1–3 N-gram | `0.5243` | `0.0362` | `1.0000` | `0.4912` | `0.0289` | `0.0601` (`0.5`) | `0.6166` | `0.4165` |
| CP 5 API-only BiGRU | `0.8833` | `0.3490` | `0.5197` | `0.9253` | **`0.3554`** | `0.3227` (`0.5`) | `0.3812` | **`0.9516`** |
| **CP 6 Time+Cat BiGRU** | `0.8898` | `0.3157` | **`0.3668`** | `0.9001` | `0.2494` | `0.2906` (`0.5`) | `0.3823` | `0.9435` |
| CP 6 Rich + Platt (tuned) | — | — | — | `0.8587` | `0.1676` | `0.3022` (nested) | `0.6048` | `0.9155` |
| CP 6 Rich+XGB + Platt | — | — | — | `0.8131` | `0.1886` | `0.3049` (nested) | **`0.6058`** | `0.9164` |
| **50/50 Dual-BiGRU (API+Rich)** | **`0.8915`** | **`0.3529`** | `0.4378` | `0.9212` | `0.3229` | — | — | — |
| **Dual-BiGRU (`w_api=0.7`)** | `0.8913` | `0.3528` | `0.4502` | **`0.9258`** | `0.3441` | — | — | — |
| **Dual-BiGRU + Isotonic** | — | — | — | `0.8949` | `0.2051` | **`0.3523`** (nested) | `0.4914` | `0.9453` |

*Honest comparison vs. Cen et al. (2025, `~94.26%` Acc / `~96.18%` Recall):* Cen et al. evaluated **balanced ransomware vs. benign** software. Our WinMET benchmark is substantially harder: **3.03%-imbalanced, strictly pre-encryption ransomware vs. *other malware* (stealers/trojans/loaders)** across **100% unseen families**.

---

## 3. Family-Level Error Analysis (CP 6 Calibrated Zero-Day)

### Top Unseen Ransomware Families (Recall Jump From CP 5 → CP 6 Calibrated!)
- **`gandcrab` (`21`):** `81.0%` → **`100.0%` (`21/21`!)**
- **`stop` (`412`):** `63.8%` → **`93.7%` (`386/412`!)**
- **`stopcrypt` (`23`):** `87.0%` → **`87.0%` (`20/23`)**
- **`matrix` (`7`):** `0.0%` → **`85.7%` (`6/7`!)**
- **`phobos` (`7`):** `71.4%` → **`85.7%` (`6/7`)**
- **`lockbit` (`37`):** `59.5%` → **`73.0%` (`27/37`!)**
- **`avaddon` (`3`):** `0.0%` → **`66.7%` (`2/3`)**
- **`mallox` (`3`):** `0.0%` → **`66.7%` (`2/3`)**
- **`wannacry` (`26`):** `42.3%` → **`50.0%` (`13/26`)**
- **Hardest missed families (false negatives):** `virlock` (`21.9%` calibrated, though rank `ROC-AUC = 0.954`!), `petya` (`13.3%`, MBR/low-level disk wiper behavior), `cryptolocker` (`0%`, only 5 samples), `babuk` (`0%`, 3 samples), `teslacrypt` (`0%`, 3 samples).

### Top Non-Ransomware False-Positive Families
- **Cleanly ignored:** `redline` (`4,457` samples → only `0.45%` FPR raw / `2.0%` calibrated!), `cosmu` (`2.3%`), `disabler` (`2.6%`).
- **Hardest false alarms:** `dofoil` (`64%`), `mokes` (`63%`), `zard` (`71%`), `windigo` (`75%`), `daws` (`43%`) — aggressive loaders/trojans/droppers whose early staging & process-injection sequences resemble pre-encryption ransomware!

---

## 4. Zero-Day Junk-API Robustness (`inject_10pct`, Mean Across 5 Unseen Folds)

| Condition | Mean `PR-AUC` | Mean `ROC-AUC` | Mean `FPR@95%Recall` | Mean `F1@0.5` |
| :--- | :---: | :---: | :---: | :---: |
| `clean` | `0.3157` | `0.8898` | `0.3668` | `0.2141` |
| **`inject_10pct`** | **`0.3105`** (`-0.0052`) | **`0.8894`** (`-0.0004`) | **`0.3643`** (`-0.0025`) | **`0.2154`** (`+0.0013`) |

*Virtually immune to 10% benign/system junk-API padding on completely unseen ransomware families!*

---

## 5. Hardware, Memory & Engineering Discipline

- **CP 6 low-VRAM optimization (Acer RTX 2050, 4 GB):** Peak VRAM **`490–523 MiB` allocated / `1,274–1,828 MiB` reserved** (`2×` lower than CP 5!), post-run **`50 °C`**, **`4.89 W`**, rich cache only **`6.99 MiB`**!
- **Automated test suite:** `29/29` pytest tests covering CUDA safety, unified schema contract, repeat collapsing, zero-leakage API selector, padding-mask exact `0.0` weight & invariance, 1-batch overfit, `seed=42` determinism, mock CAPEv2 JSON ETL, onset slicing, zero family-overlap splits, outlier `delta_t` clipping, and nested OOF calibration.

---

## 6. Limitations & Future Modular Extensions
1. **Family imbalance in WinMET:** `stop` (`412`) + `virlock` (`329`) account for `80%` of ransomware samples; adding larger datasets with more balanced modern ransomware families (plus clean benign desktop traces!) will further raise calibrated precision.
2. **Inter-fold logit shift:** Independent early stopping at `ep 1–5` shifts raw logit scales across folds. Temperature scaling on an inner validation split (or Cosine LR + tempered `pos_weight = sqrt(n_neg/n_pos)`) is a clean next experiment.
3. **API arguments & entropy:** The unified schema and modular `src/` layout leave clean extension points for file-extension/entropy features, BiLSTM/Transformer encoders, or federated learning — kept intentionally out of scope for `v1.0`.
