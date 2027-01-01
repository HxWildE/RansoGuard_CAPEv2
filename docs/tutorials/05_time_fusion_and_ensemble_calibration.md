# Tutorial 05 — Time & Category Fusion, Probability Calibration & Ensembling

Welcome to the final core tutorial of **RansoGuard_CAPEv2 `v1.0`**! Let's explain three simple ideas clearly:
1. **How we added timing (`delta_t`) + API `category` to the BiGRU (and why VRAM dropped in half!)**
2. **Why we trained XGBoost and checked ensembling honestly (never assuming a blend wins!)**
3. **Why calibration matters so much when a model has `ROC-AUC = 0.954` yet `Recall@0.5 = 0.006`!**

---

## 1. Fusing `log1p(delta_t)` + `category` Embeddings

Inside [src/models/ransoguard_rnn.py](../../src/models/ransoguard_rnn.py), each timestep `t` concatenates **three** aligned signals before entering the 2-layer BiGRU:

$$\mathbf{x}_t = \big[\,\text{Emb}_{\text{api}}(a_t) \;\|\; \text{Emb}_{\text{cat}}(c_t) \;\|\; \text{GELU}(W_t \cdot \log(1 + \text{clip}(\Delta t_t, 0, 3600)) + b_t)\,\big]$$

- **Why `clip(..., 0, 3600)`?** Our CP 4 audit caught a **308-day (`26,682,826 s`) sandbox clock spike**! Without clipping, even `log1p()` would inject a huge outlier spike.
- **Why `log1p(Δt)`?** `94.6%` of calls sit in tight `0.0 s` bursts inside the same millisecond tick; `log(1 + Δt)` smoothly distinguishes instant bursts from `0.5 s` / `5 s` / `60 s` sleep-evasion pauses!
- **Why `17` CAPEv2 `category` embeddings?** Even if an unseen zero-day ransomware family calls a rare `crypto` API that mapped to `<UNK>`, its **`category = "crypto"`** embedding still tells the BiGRU *"a cryptographic operation just happened!"*

**Proof it worked:** On unseen families, **mean per-fold `FPR@95%Recall` dropped by `-15.3 pp` (`0.520 → 0.367`)** and **mean per-fold `ROC-AUC` rose (`0.883 → 0.890`)**!

---

## 2. Why Did We Train XGBoost (and Keep It Honest)?

Two plain-English reasons:
1. **Scientific proof:** Without a baseline, you never know if your neural network is actually doing something smart. On WinMET unseen families, **XGBoost API 1–3 n-grams collapsed to `ROC-AUC = 0.491` (worse than a coin flip!)**, while **BiGRU hit `ROC-AUC = 0.925`**. That proves long-range sequence modeling generalizes to zero-day families where n-gram memorization fails!
2. **Ensembling discipline:** Never *assume* blending two models helps. In nested CV, **Isotonic calibration automatically gave XGBoost weight `0.000`** (`w_rnn = 1.000`) because XGBoost added noise! Instead, blending **two strong, diverse BiGRUs (`API-only` + `Time+Cat`)** beat either one alone (`mean_fold_ROC = 0.8915`, `mean_fold_PR-AUC = 0.3529`, `F1 = 0.3523`)!

---

## 3. Why `ROC-AUC = 0.954` Had `Recall@0.5 = 0.006` (Calibration!)

On Fold 1 (`virlock`, `329` unseen samples):
- **`ROC-AUC = 0.954`** means *"95.4% of the time, the BiGRU ranked a random `virlock` trace HIGHER than a random non-ransomware trace!"*
- **`Recall@0.5 = 0.006`** meant *"almost all of those `virlock` scores landed between `0.05` and `0.45` — just below our arbitrary `0.5` cutoff!"*

**The leak-free fix ([src/models/ensemble.py](../../src/models/ensemble.py)):**
- For each held-out fold `f`, fit **Platt scaling** (logistic regression on logits) or **Isotonic regression** **strictly on the other 4 folds (`folds != f`)**, tune the F1 threshold strictly on those 4 folds, and apply to fold `f`.
- **Result:** Recall jumped from **`38.2% → 60.6%`**, pushing `stop` to **`93.7%`**, `gandcrab` to **`100%`**, `lockbit` to **`73.0%`**, and `matrix` from **`0% → 85.7%`**!

---

## 4. Subtle Lesson: Pooled vs. Mean-Fold Metrics

Notice in CP 6: `Time+Cat BiGRU` **beat** `API-only BiGRU` on `mean_fold_ROC` (`0.890` vs `0.883`) and `mean_fold_FPR@95` (`0.367` vs `0.520`), yet slightly *trailed* on **pooled** `ROC-AUC` (`0.900` vs `0.925`)!  
**Why?** Fold 0 stopped at `ep 1` with high raw scores while Fold 1 stopped at `ep 2` with low raw scores — mixing uncalibrated fold outputs shifts one fold's ranks beneath another! Always inspect **both** per-fold metrics *and* pooled metrics.

---

## 5. Cutting Laptop VRAM in Half (CP 5 → CP 6)

- **CP 5** kept the entire `(24480, 500)` tensor pinned on GPU at `batch_size=64` → `1,017 MiB` allocated / `4,236 MiB` reserved (`79 °C`).
- **CP 6** streamed compact `int16`/`int8`/`float16` NumPy slices (`6.99 MiB` cache!) using **`batch_size=32` + `grad_accum=2`** → **`523 MiB` allocated / `1,828 MiB` reserved (`50 °C`, `4.89 W`)** — **half the VRAM, rock-solid cool laptop!**
