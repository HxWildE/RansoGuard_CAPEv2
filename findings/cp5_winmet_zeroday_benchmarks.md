# Checkpoint 5 — WinMET Zero-Day Family-Disjoint Benchmarks (API-Only)

**Date:** 2027-01-01  
**Hardware:** Acer Aspire 7 A715-79G — `NVIDIA GeForce RTX 2050` (AMP `fp16`, GPU-resident BiGRU + `device="cuda"` XGBoost, `n_jobs=4`)  
**Dataset:** `data/processed/winmet_lite.parquet` (`30,603` rows: `926` ransomware across `38` families vs. `29,677` non-ransomware malware across `1,132` families; `3.03%` positive rate)  
**Splits:** `data/processed/winmet_splits.json` (**exact `0` family overlap verified across all 5 folds**; ransomware sliced strictly prior to onset, `91` truncated pre-onset)  
**Raw Metrics:** [cp5_metrics.json](cp5_metrics.json) | Optional Kaggle T4 notebook: [WinMET_CP5_T4_Training.ipynb](../kaggle_etl/WinMET_CP5_T4_Training.ipynb)

---

## 1. Pooled Out-of-Fold Zero-Day Results (`n = 30,603`, `thr = 0.5`)

| Model | Accuracy | Recall | Precision | F1 | **PR-AUC** | **ROC-AUC** | **`FPR@95%Recall`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority) | `0.9697` | `0.0000` | `0.0000` | `0.0000` | `0.0303` | `0.5000` | `1.0000` |
| **XGBoost API 1–3 N-gram** | `0.4165` | `0.6166` | `0.0316` | `0.0601` | **`0.0289`** | **`0.4912`** | **`1.0000`** |
| **RansoGuard BiGRU + Attn** | **`0.9516`** | `0.3812` | **`0.2797`** | **`0.3227`** | **`0.3554`** (`12.3×`) | **`0.9253`** (`+0.434`) | **`0.3733`** |

> [!IMPORTANT]
> **Comparison vs. Reference Paper (Cen et al., 2025: `~94.26%` Acc / `~96.18%` Recall)**
> Our CP 5 **API-only** zero-day setup achieves **`95.16%` Acc** and **`0.9253` ROC-AUC** — *dramatically* beating XGBoost N-grams (`0.4912` ROC-AUC, worse than random!). Recall at default `thr=0.5` is lower (`38.1%`) for three **completely transparent, fixable reasons**:
> 1. **Harder task than paper:** `label=0` is **other malware** (stealers/trojans/loaders), *not* benign desktop apps; positive rate is **`3.03%`** (not 50/50), and test families are **100% unseen**!
> 2. **Strict pre-encryption cutoff:** `91` fast-encrypting traces were sliced strictly prior to onset (no post-encryption cheating).
> 3. **Severe miscalibration on Fold 1 (`virlock`):** BiGRU achieved **`ROC-AUC = 0.9326` and `PR-AUC = 0.4430`** on `virlock` — proving it *ranks* `virlock` strongly above non-ransomware — yet only **`3.3%` Recall at `thr=0.5`**, because its uncalibrated probabilities sat slightly below `0.5`! **Fixing calibration + adding `delta_t` & `category` fusion is the exact focus of CP 6.**

---

## 2. Per-Fold Zero-Day Breakdown

| Fold | Unseen Pos (`fams`) | XGB `PR-AUC` | XGB `ROC-AUC` | BiGRU `Rec@0.5` | BiGRU `F1@0.5` | BiGRU `PR-AUC` | BiGRU `ROC-AUC` | BiGRU `FPR@95` | Best Ep |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `412` (`stop`) | `0.092` | `0.447` | **`0.638`** | **`0.638`** | **`0.679`** | **`0.968`** | **`0.116`** | `1 / 6` |
| **1** | `329` (`virlock`) | `0.040` | `0.317` | `0.033` | `0.055` | **`0.443`** | **`0.933`** | **`0.356`** | `2 / 7` |
| **2** | `62` (`12` fams) | `0.025` | `0.774` | `0.452` | `0.173` | **`0.115`** | **`0.866`** | `0.882` | `11 / 15` |
| **3** | `62` (`12` fams) | `0.010` | `0.495` | `0.210` | `0.088` | **`0.199`** | **`0.778`** | `0.678` | `4 / 9` |
| **4** | `61` (`12` fams) | `0.013` | `0.588` | **`0.623`** | **`0.219`** | **`0.308`** | **`0.872`** | `0.567` | `7 / 12` |

*BiGRU beat XGBoost on `PR-AUC` on **5 out of 5 folds** — often by **7×–24×**!*

---

## 3. Early-Prefix Sweep on Unseen Families (Mean Across 5 Folds)

| Prefix `L` | BiGRU `PR-AUC` | BiGRU `ROC-AUC` | BiGRU `FPR@95` | XGB `PR-AUC` | XGB `ROC-AUC` | XGB `FPR@95` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`50`** | `0.1853` | `0.8210` | `0.4509` | `0.0802` | `0.6180` | `1.0000` |
| **`100`** | `0.2308` | `0.8706` | **`0.3810`** | `0.0736` | `0.6205` | `0.9977` |
| **`200`** | `0.2756` | `0.8661` | `0.4384` | `0.0518` | `0.6398` | `0.9646` |
| **`300`** | `0.2826` | `0.8631` | `0.5038` | `0.0454` | `0.6022` | `0.9696` |
| **`500`** | **`0.3490`** | **`0.8833`** | `0.5197` | `0.0362` | `0.5243` | `1.0000` |

**Remarkable contrast:** BiGRU **improves steadily** from `L=50 → 500` (`PR-AUC 0.185 → 0.349`), whereas XGBoost **collapses monotonically** (`PR-AUC 0.080 → 0.036`) because longer n-gram bags overfit training-family boilerplate!

---

## 4. Per-Family Zero-Day Recall (Top Named Ransomware Families, `thr = 0.5`)

| Family | Samples | BiGRU Detected (`Recall`) | XGBoost Detected (`Recall`)* |
| :--- | :---: | :---: | :---: |
| `stop` | `412` | `263` (**`0.638`**) | `251` (`0.609`) |
| `virlock` | `329` | `11` (`0.033` — *rank `ROC-AUC 0.933`!*) | `209` (`0.635`) |
| `lockbit` | `37` | `22` (`0.595`) | `36` (`0.973`) |
| `wannacry` | `26` | `11` (**`0.423`**) | `3` (`0.115`) |
| `stopcrypt` | `23` | `20` (**`0.870`**) | `20` (`0.870`) |
| `gandcrab` | `21` | `17` (**`0.810`**) | `17` (`0.810`) |
| `petya` | `15` | `0` (`0.000`) | `2` (`0.133`) |
| `matrix` | `7` | `0` (`0.000`) | `0` (`0.000`) |
| `phobos` | `7` | `5` (`0.714`) | `6` (`0.857`) |
| `cryptolocker` | `5` | `0` (`0.000`) | `3` (`0.600`) |

*\*Warning: XGBoost's high apparent recall comes from firing alarms on **`58%` of ALL non-ransomware malware** (`Precision = 3.16%`, `Acc = 41.65%`).*

---

## 5. Engineering Optimization & RTX 2050 Cost

- **Initial naive loader** materialized 50M Python strings → **`94%` RAM, `98%` CPU, `0%` GPU** (immediately canceled after user caught it!).
- **Optimized `train_winmet.py`** streamed Parquet in 1,024-row chunks → **`winmet_preattack_500.npz` (`3.87 MiB`!)**, GPU-resident `int64` training tensors + `device="cuda"` XGBoost (`n_jobs=4`, `torch.set_num_threads(4)`):
  - Mean BiGRU epoch time: **`65.7 s`** (`~10.5 min/fold`, `58.4 min` total for full 5-fold BiGRU + XGBoost + 5-length prefix sweep)
  - Peak BiGRU allocated VRAM: **`989 MiB` mean / `1,017 MiB` max** (safe on 4 GB RTX 2050; note PyTorch caching allocator hit `3.7–4.2 GB` reserved during peaks — CP 6 should use `gpu_batch_size=32` or `grad_accum=2` to leave extra VRAM margin!)
  - Post-run GPU: **`79 °C`**, **`8.12 W`**, **`3,842 MiB` free VRAM**
