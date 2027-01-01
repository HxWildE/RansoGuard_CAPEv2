# 15 — Interview Playbook & Cheat Sheet (`RansoGuard_CAPEv2 v1.0`)

Keep this open for 10 minutes before any ML, Deep Learning, Data Engineering, or Cybersecurity interview. Everything here is **100% true, verified by `29/29` unit tests, and backed by exact logs in `findings/`**.

---

## 1. 30-Second Elevator Pitch (Memorize This!)

> *"I built **RansoGuard_CAPEv2**, an end-to-end early (pre-attack) ransomware detector inspired by Cen et al. (2025). I prototyped it on `MalBehavD-V1`, then built a streaming cloud ETL pipeline that crushed **~750 GB of raw CAPEv2 JSON archives down to `34.38 MiB` Parquet** on free Kaggle CPU with zero GPU hours. Under strict **family-disjoint zero-day evaluation** on `30,603` real malware traces — where ransomware is only `3.03%` against other malware — an **XGBoost 1–3 n-gram baseline collapsed to `0.491` ROC-AUC**, while my **BiGRU + Masked Attention with time/category fusion achieved `0.9258` pooled ROC-AUC**, cut mean-fold `FPR@95%Recall` by **`-15.3 pp`**, stayed within **`0.005` PR-AUC** under `10%` junk-API injection, and ran in **`523 MiB` VRAM** on a 4 GB laptop GPU."*

---

## 2. Numbers Flashcard (Exact Facts!)

| Fact | Exact Number |
| :--- | :--- |
| WinMET compression | `~750 GB` raw → **`34.38 MiB`** Parquet (`>21,000×`, `30,603` rows, `0` corrupt, `0` GPU hrs) |
| WinMET class balance | **`926` ransomware (`38` fams, `3.03%`)** vs. **`29,677` non-ransomware *malware* (`1,132` fams)** |
| Polling-loop collapse (`cap=2`) | `64.9M → 50.0M` tokens (**`-22.87%`**) on WinMET; `0%` on pre-collapsed `MalBehavD-V1` |
| `MalBehavD-V1` clone trap | `949` dup `api_seq` rows (`>80%` malware); removing clones jumped `FPR@95` from **`3.1% → 30.1%`** |
| `MalBehavD-V1` early prefix `L=20` | BiGRU beat XGBoost by **`+3.65 pp` F1** and **`-11.7 pp` `FPR@95`** |
| `MalBehavD-V1` `swap_w3` evasion | XGBoost lost **`4.6×` more F1** (`-0.0244` vs `-0.0053`) |
| WinMET zero-day: **XGBoost** | `ROC-AUC = 0.4912`, `PR-AUC = 0.0289` (worse than `0.0303` base rate!) |
| WinMET zero-day: **CP5 API BiGRU** | Pooled **`ROC-AUC = 0.9253`**, **`PR-AUC = 0.3554` (`12.3×` XGB!)** |
| WinMET zero-day: **CP6 Time+Cat BiGRU** | Mean-fold `FPR@95`: **`0.5197 → 0.3668` (`-15.3 pp`!)** |
| WinMET zero-day: **Dual-BiGRU blend** | Pooled **`ROC = 0.9258`** (`w_api=0.7`), mean-fold **`PR-AUC = 0.3529`**, Isotonic **`F1 = 0.3523`** |
| WinMET top unseen-family recall | `gandcrab` **`100%`**, `stop` **`93.7%`**, `stopcrypt` **`87.0%`**, `matrix` **`85.7%`**, `lockbit` **`73.0%`** |
| WinMET `inject_10pct` robustness | **`-0.0052` PR-AUC** (`0.3157 → 0.3105`), **`-0.0004` ROC-AUC** |
| Local laptop VRAM optimization | CP 5 **`1,017 MiB`** (`79 °C`) → CP 6 **`523 MiB`** (`50 °C`, **`2×` less VRAM!**) |
| Test suite | **`29 / 29` pytest tests passing** (schema, leakage, mask, determinism, ETL, calibration) |

---

## 3. 12 Toughest Interview Q&As (Simple, Honest, Crisp!)

### Q1. "Why did you start on `MalBehavD-V1` instead of going straight to WinMET?"
To debug fast! Debugging neural net bugs on 750 GB wastes days. One **unified Parquet schema** (`sample_id, family, label, api_seq, delta_t_seq, cat_seq, rep_seq`) meant WinMET plugged straight in at CP 4 with **zero model rewrites**.

### Q2. "How did you handle 750 GB of data on a 512 GB laptop SSD?"
Never unpacked it locally. I ran a one-click **Kaggle CPU** notebook (`0` GPU quota!) that downloaded one `~2.5 GiB` `.7z` at a time, extracted matched JSONs in batches of `200` (avoiding `O(N²)` solid-`.7z` decompression!), parsed in RAM with `orjson`, immediately `unlink()`ed every JSON, collapsed loops, wrote `zstd` Parquet (`34.38 MiB`), and deleted the `.7z` in a `finally:` block.

### Q3. "Tell me about a real data bug you caught that could have ruined your project."
I caught **three** huge ones:
1. Substring keyword matching on WinMET labels would have mislabeled **`1,206 Agenttesla` stealers** and **`515 Snakelogger/Snake` keyloggers** as ransomware — switched to an exact verified allowlist!
2. In `MalBehavD-V1`, `27` rows were duplicate `sha256`s and **`949` rows were duplicate `api_seq` clones** (`>80%` malware) — exposing an almost `10×` `FPR@95` inflation!
3. One WinMET VM sandbox had a **308-day (`26.7M s`) clock-jump outlier** — clipped `delta_t` to `[0, 3600]` before `log1p()`.

### Q4. "How do you prove there is zero data leakage in your pipeline?"
Three enforced tests in `pytest`:
1. `SensitiveAPISelector` (TF-IDF + Mutual Information) and `TfidfVectorizer` fit **strictly inside each training fold**; a unit test inserts `ZERO_DAY_TOKEN_X` into validation and asserts it maps to `<UNK>` and never enters `vocab_`.
2. **Balanced family-disjoint `GroupKFold`** asserts `train_families ∩ val_families == ∅` across all 5 folds on all `30,603` rows.
3. Calibration (Platt/Isotonic), blend weight `w`, and threshold tuning run **nested out-of-fold** (`folds != f`).

### Q5. "Why is `pack_padded_sequence` AND masked attention needed?"
Without packing, a backward GRU reads fake trailing `<PAD>` tokens *first*, corrupting its hidden state. Without masking energies to `-inf` (in **`float32`**, not `fp16`!) before `softmax`, `<PAD>` steals attention weight. My unit test asserts exact `0.0` weight on `<PAD>` and identical logits across different padding lengths.

### Q6. "Why did you still report XGBoost if it collapsed to `0.491` ROC-AUC?"
Because **a collapsed baseline IS the scientific proof!** On `MalBehavD-V1`, XGBoost matched BiGRU (`96.2%`). On unseen WinMET families, XGBoost collapsed to random chance because exact 1–3 n-grams memorized training-family boilerplate, while BiGRU hit **`0.9253` ROC-AUC**. And when ensembling, our nested isotonic calibrator *automatically* gave XGBoost weight `0.000` instead of blindly trusting a blend!

### Q7. "Why did your `virlock` fold have `0.954` ROC-AUC yet `0.006` Recall at threshold `0.5`?"
Classic **probability miscalibration** under `3.03%` class imbalance and early stopping (`ep 2`). The model *ranked* `virlock` far above non-ransomware (`95.4%` pairwise ordering accuracy!), but its raw sigmoid scores sat just under `0.5`. Nested Platt/Isotonic calibration + threshold tuning jumped overall recall from **`38.2% → 60.6%`**.

### Q8. "Why did your `Time+Cat BiGRU` improve mean-fold `ROC-AUC` & `FPR@95`, yet trail slightly on pooled `ROC-AUC`?"
Because each fold stopped independently (`ep 1, 2, 5, 2, 1`), shifting each fold's raw logit scale differently. Mixing *uncalibrated* probabilities across folds puts one fold's ranks underneath another. That's why reporting **both** per-fold and pooled metrics is essential — and why temperature scaling inside each fold is a great `v1.1` upgrade!

### Q9. "Why is Accuracy meaningless on your WinMET dataset?"
Only **`3.03%`** of WinMET is ransomware. A useless dummy classifier guessing `0` forever gets **`96.97%` Accuracy** and **`0%` Recall**! We evaluate with **PR-AUC, ROC-AUC, F1, Recall, per-family Recall, and `FPR@95%Recall`**.

### Q10. "Why isn't your WinMET score `96%` Recall like Cen et al. (2025)?"
Apples to oranges — Cen et al. separated **balanced ransomware vs. *benign* desktop apps**. I evaluated **3.03%-imbalanced, strictly pre-encryption ransomware vs. *other malware* (stealers, trojans, loaders)** on **100% unseen families** — much closer to real SOC threat hunting!

### Q11. "How did you solve the laptop RAM/VRAM bottleneck?"
Replaced 50M Python string lists (`~5.5 GB`) with a streaming Parquet reader producing compact `int16`/`int8`/`float16` `.npz` caches (`3.87–6.99 MiB`). Switched XGBoost to `device="cuda"` with `n_jobs=4`, and switched BiGRU to `batch_size=32` + `grad_accum_steps=2` streaming CPU→GPU — cutting peak VRAM from **`1,017 → 523 MiB`** (`50 °C` cool laptop!).

### Q12. "What would you improve next in `v1.1`?"
1. **Add clean benign desktop traces** so the model learns all three regimes (benign vs. other malware vs. ransomware).
2. **Temperature scaling / cosine LR + tempered `pos_weight = sqrt(n_neg/n_pos) ≈ 5.7`** to eliminate inter-fold logit shift and push `virlock` + precision much higher.
3. **Rich arguments & file entropy** (e.g., extension rename patterns) to separate aggressive droppers (`dofoil`, `mokes`, `zard`) from real ransomware (`petya`, `cryptolocker`).
4. **Compare BiLSTM / lightweight Transformer** and modular federated learning.

---

## 4. "What NOT to Overclaim" (Instant Credibility!)
- Do **not** call `MalBehavD-V1` "ransomware-only" — `label=1` is general Windows malware.
- Do **not** call WinMET `label=0` "benign software" — it is **non-ransomware malware** (`redline`, `vbclone`, `berbew`, …).
- Always mention that **`stop` + `virlock` = `80%` of WinMET ransomware**, which is why you held them out separately and reported per-family recall across all 38 families!
