# 13 — CP 5 Zero-Day Results & Fixing the 98% CPU / 94% RAM Bottleneck

Checkpoint 5 was our **moment of truth** — testing **RansoGuard BiGRU** vs. **XGBoost API 1–3 n-grams** on **30,603 completely unseen-family WinMET traces**!

---

## 1. The Shocking Zero-Day Result (`3.03%` Ransomware vs. `96.97%` Other Malware)

| Model | Accuracy | Recall (`0.5`) | Prec (`0.5`) | F1 (`0.5`) | **PR-AUC** | **ROC-AUC** | **`FPR@95%Rec`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority) | `0.9697` | `0.0000` | `0.0000` | `0.0000` | `0.0303` | `0.5000` | `1.0000` |
| **XGBoost 1–3 N-gram** | `0.4165` | `0.6166` | `0.0316` | `0.0601` | **`0.0289`** | **`0.4912`** | **`1.0000`** |
| **RansoGuard BiGRU + Attn** | **`0.9516`** | `0.3812` | **`0.2797`** | **`0.3227`** | **`0.3554` (`12.3×`)** | **`0.9253`** | **`0.3733`** |

### Why Did XGBoost Collapse to Worse Than a Coin Flip (`ROC = 0.491`)?
- On `MalBehavD-V1` (same-distribution prototype), XGBoost looked great (`96.2%` Acc).
- On **WinMET unseen families**, exact 1–3 n-grams **memorized training-family boilerplate**! Combined with `scale_pos_weight = 32`, it fired false alarms on **`58%` of ALL non-ransomware malware** (`Acc = 41.7%`, `PR-AUC = 0.0289` < base rate `0.0303`!).
- **Look at the prefix sweep proof:**
  - **BiGRU improved** monotonically as it saw more early calls: `L=50 → 500`, `PR-AUC`: **`0.185 → 0.349`**.
  - **XGBoost got *worse*** monotonically as it saw more calls: `L=50 → 500`, `PR-AUC`: **`0.080 → 0.036`**! (More n-grams = more family-specific noise to overfit!)

### Why Are Our Numbers Different From Cen et al. (2025) (`94.26%` Acc / `96.18%` Recall)?
**Never hide this in an interview — OWN it!**
- The reference paper compared **balanced ransomware vs. *benign* desktop software**.
- Our WinMET benchmark is **far harder and more realistic**: **3.03%-imbalanced, strictly pre-encryption ransomware vs. *other malware* (stealers/trojans/loaders)** across **100% unseen families**!
- Even under that extreme constraint, API-only BiGRU reached **`0.9253` ROC-AUC** and **`12.3×` higher PR-AUC** than XGBoost across **5/5 folds**.

---

## 2. The Debugging Story Interviewers *Love* (`98% CPU / 94% RAM / 0% GPU`)

During CP 5, Task Manager exposed a classic ML systems bottleneck: **`98% CPU`, `94% RAM (14.7/15.7 GB)`, `0% GPU`!**

| Root Cause | What Was Wrong | Exact Fix | Impact |
| :--- | :--- | :--- | :--- |
| **1. String-list explosion** | `.to_pylist()` loaded all **50M** Python string objects at once (~5–6 GB RAM!) | Stream Parquet in 1,024-row batches → immediately slice `[:500]` → cache compact `int16` matrix (`winmet_preattack_500.npz`) | **`~5.5 GB → 3.87 MiB` cache!** |
| **2. CPU-bound XGBoost** | `n_jobs=-1` pegged all 12 threads; defaulted to `device="cpu"` | `device="cuda", tree_method="hist", n_jobs=4` + `torch.set_num_threads(4)` | GPU active, laptop responsive! |
| **3. Per-sample DataLoader loop** | Re-created `torch.tensor()` on CPU for every sample every epoch | Contiguous GPU-resident tensors + dynamic batch trimming (`:batch_max_len`) | Smooth GPU utilization, zero Python bottleneck! |

---

## 3. Why We Built (and Didn't Need) the Kaggle T4 Notebook

We created [WinMET_CP5_T4_Training.ipynb](../kaggle_etl/WinMET_CP5_T4_Training.ipynb) purely as an **optional cloud backup** in case we wanted long multi-seed runs later without heating the laptop. In practice, our RAM/VRAM optimizations let the entire CP 5 and CP 6 suites run right on the local **RTX 2050**!
