# 14 — Time & Category Fusion, Calibration, Ensembling & Error Analysis (Checkpoint 6)

Checkpoint 6 turned a strong prototype into **`RansoGuard_CAPEv2 v1.0`** — cutting VRAM in half, adding timing + category signals, fixing probability calibration without leakage, stress-testing against junk APIs, and uncovering exactly *which* families still fool the model.

---

## 1. Adding Timing (`delta_t`) & Subsystem `category` Embeddings

At each API call `t`, the BiGRU now sees **three** aligned signals concatenated together:

$$\mathbf{x}_t = \big[\,\text{Emb}_{\text{api}}(a_t) \;\|\; \text{Emb}_{\text{cat}}(c_t) \;\|\; \text{GELU}(W_t \cdot \log(1 + \text{clip}(\Delta t_t, 0, 3600)) + b_t)\,\big]$$

- **Why `clip(dt, 0, 3600)`?** Fixes the 308-day sandbox clock-jump outlier caught in CP 4!
- **Why `log1p(dt)`?** Smoothly separates `0.0 s` tight bursts (`94.6%` of calls) from `0.5 s–60 s` pauses/sleep evasion.
- **Why `17` CAPEv2 `category` embeddings?** Even when a zero-day ransomware family calls a rare API mapped to `<UNK>`, its **`category="crypto"`** or **`"filesystem"`** embedding still fires!

**Measured Gain (within-fold unseen-family ranking):**
- Mean per-fold **`FPR@95%Recall`:** `0.5197 →` **`0.3668`** (**`-15.3 percentage points` fewer false alarms!**)
- Mean per-fold **`ROC-AUC`:** `0.8833 →` **`0.8898`**

---

## 2. Cutting RTX 2050 VRAM in Half (`1,017 MiB → 523 MiB`)

- **CP 5** kept the entire `(24480, 500)` tensor pinned on GPU at `batch_size=64` → `1,017 MiB` allocated / `4,236 MiB` reserved (`79 °C`).
- **CP 6** streamed compact NumPy slices (`winmet_preattack_rich_500.npz` = **`6.99 MiB`**) with **`batch_size=32` + `grad_accum_steps=2`** (exact same effective batch size `64`!) → **`523 MiB` allocated / `1,828 MiB` reserved (`50 °C`, `4.89 W`, `3,823 MiB` free VRAM!)**.

---

## 3. The `virlock` Paradox & Nested Probability Calibration

Look at Fold 1 (`329` unseen `virlock` samples):
- **`ROC-AUC = 0.954`** (near-perfect ranking!)
- **`Recall@0.5 = 0.006`** (missed 327 of 329 at the default `0.5` cutoff!)

**Why?** With extreme imbalance (`3.03%`), independent early stopping at `ep 1–5` shifts each fold's raw probability scale. All those `virlock` scores were ranked above non-ransomware — they just sat between `0.05` and `0.45`!

**The leak-free fix (`src/models/ensemble.py`):**
- For each held-out fold `f`, fit **Platt** or **Isotonic** calibration, blend weight `w`, and F1 threshold **strictly on `folds != f`**, then apply to fold `f`!
- **Result on unit test:** Our test caught a subtle tie-breaking bug (`PR-AUC = 1.0` plateau picked smallest `w`!), so we added **negative Brier score** as tie-breaker!
- **Result on real WinMET:** Recall jumped **`38.2% → 60.6%`** (`Platt`), and **Dual-BiGRU + Isotonic** hit the best **`F1 = 0.3523`** (`Acc = 0.9453`, `Rec = 0.4914`)!

---

## 4. Two Subtle Research Lessons (Interview Gold!)

### A. Why Pooled vs. Mean-Fold Metrics Disagreed
`CP6 Time+Cat BiGRU` **beat** `CP5 API-only BiGRU` on `mean_fold_ROC` (`0.890` vs `0.883`) and `mean_fold_FPR@95` (`0.367` vs `0.520`), yet slightly trailed on **pooled** `ROC-AUC` (`0.900` vs `0.925`)!  
**Why?** Fold 0 stopped at `ep 1` with higher raw probabilities while Fold 1 stopped at `ep 2` with lower raw probabilities. Pooling uncalibrated probabilities across folds shifts one fold's ranks underneath another! **Always report both per-fold AND pooled metrics.**

### B. Honest Ensembling (Don't Force a Bad Model Into the Blend!)
- Nested Isotonic automatically assigned **XGBoost weight `0.000`** (`w_rnn = 1.000`) because XGBoost had collapsed to `ROC 0.491`!
- Blending our **two *strong*, diverse BiGRUs (`API-only` + `Time+Cat`)** won across the board:
  - **`50/50` Dual-BiGRU:** best `mean_fold_ROC` (**`0.8915`**) & best `mean_fold_PR-AUC` (**`0.3529`**)
  - **`70/30` Dual-BiGRU (`w_api=0.7`):** best `POOLED ROC-AUC` (**`0.9258`**)
  - **Nested Isotonic Dual-BiGRU:** best **`F1` (`0.3523`)**

---

## 5. Family-Level Error Analysis & Junk-API Robustness

- **Huge unseen-family wins (calibrated):** `gandcrab` **`100%` (`21/21`)**, `stop` **`93.7%`**, `stopcrypt` **`87.0%`**, `matrix` **`85.7%`** (was `0%` in CP 5!), `phobos` **`85.7%`**, `lockbit` **`73.0%`**, `avaddon`/`mallox` **`66.7%`**, `wannacry` **`50.0%`**.
- **False-positive insight:** `redline` (`4,457` samples) had only **`0.45%` FPR raw** (`2.0%` calibrated)! The toughest false alarms were **aggressive loaders/droppers** (`dofoil` `64%`, `mokes` `63%`, `zard` `71%`, `windigo` `75%`) because their early staging/injection mimics ransomware pre-encryption.
- **Hardest misses (FN):** `virlock` (`21.9%` cal, rank `ROC 0.954`), `petya` (`13.3%`, low-level MBR/disk wiper behavior), tiny-sample families (`cryptolocker`, `babuk`, `teslacrypt`).
- **10% junk-API stress test on unseen families:** Only **`-0.0052` PR-AUC** (`0.3157 → 0.3105`) and **`-0.0004` ROC-AUC** (`0.8898 → 0.8894`)! Virtually immune to trivial API padding.
