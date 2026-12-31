# Tutorial 04 — WinMET Pre-Attack Onset Slicing & Zero-Day Family-Disjoint Splits

In Checkpoint 4, we plugged **`data/processed/winmet_lite.parquet`** (`30,603` real CAPEv2 malware execution traces, `50M` tokens) straight into our existing schema — **zero model code changed!** — and prepared leak-free, honest **pre-attack** and **zero-day** evaluation splits.

---

## 1. What Surprised Us in the Real 50-Million-Token Audit

1. **Real polling-loop compression paid off:** Our `collapse_consecutive_repeats(cap=2)` actually removed **`22.87%`** of tokens (`64.9M → 50.0M` tokens) inside the first 2,000 calls — unlike `MalBehavD-V1` which was pre-collapsed upstream (`0%`).
2. **All `17` CAPEv2 categories are 100% populated (`0` empty tokens!)** across only **`385` unique APIs** — tiny enough for fast, compact embeddings on a laptop RTX 2050!
3. **Classic sandbox clock outlier:** Max duration was **`26,682,826 s` (~308 days!)** because one VM sandbox clock jumped! At CP 6 we **must** clip `delta_t` (e.g., `[0, 3600]`) before applying `log1p(delta_t)`.
4. **Why `94.6%` of `delta_t` values are `0.0`:** Windows logs bursts of ~20–50 fast API calls within the same ~10–15 ms timer tick. So `log1p(delta_t)` naturally highlights **pauses, sleep evasion, and phase transitions** between tight bursts!
5. **Same-family prefix boilerplate:** All `30,603` rows have `29,390` unique 2,000-token traces — yet only **`11,016` unique first-200-token prefixes**! That proves random splits would leak boilerplate heavily.

---

## 2. Designing a Real-Data-Grounded Encryption-Onset Detector

We inspected **every** crypto and file-mutation API inside WinMET before writing a single rule:

- **Harmless boilerplate (do NOT trigger!):** `CryptCreateHash` (`1,075` pos vs. **`109,237`** neg!). Nearly every malware loader computes MD5/SHA hashes.
- **True encryption burst (`STRONG_CRYPTO_APIS`):** `BCryptEncrypt` (`484` pos vs. **`11`** neg — **`>1,400×` enriched!**), `CryptGenKey` (`24` vs. `5`), `CryptEncrypt` (`49` vs. `203`). Triggered `5` ransomware vs. only **`1`** out of `29,677` non-ransomware!
- **Mass file-mutation burst (`FILE_MUTATION_APIS` + destructive op):** `≥ 6` calls of write/rename/delete within `15` calls. Caught `86` ransomware traces (and `36.7%` of non-ransomware droppers/installers).

**Key insight:** `90.2%` of ransomware traces (`835 / 926`) hadn't even entered their encryption burst inside the first 2,000 calls (median `10.08 s`), and the `91` that *did* had a **median onset at call `#441`** (only `3` before call `#50`!). Slicing strictly prior to onset guarantees we evaluate **genuine pre-encryption detection**.

---

## 3. Why Standard `GroupKFold` Wasn't Enough (Balanced Family-Disjoint Splits)

In `winmet_lite.parquet`, **`stop` (`412`) + `virlock` (`329`) = `80%` of all `926` ransomware samples**, while the other `36` families have `1–37` samples each!

Our greedy largest-family-first splitter (`src/data/winmet_splits.py`):
- Places `stop` (`412`) in **Fold 0** and `virlock` (`329`) in **Fold 1** — **never together**!
- Balances the remaining `36` ransomware families **12 per fold** across **Folds 2, 3, and 4** (`lockbit`, `wannacry`, `gandcrab`, `petya`, `phobos`, `babuk`, `cerber`, `mallox`, …)!
- Balances all `1,132` non-ransomware families evenly (`221–230` unseen families per fold!).
- Runs `verify_zero_family_overlap()` asserting **`train_families ∩ val_families == ∅`** across **all 5 folds**.

**Why report per-fold + per-family metrics in CP 5?**  
In Fold 0, accuracy is dominated by `stop`; in Folds 2–4, we see true **cross-family zero-day generalization** across 36 distinct named ransomware families (`~1%` positive rate — brutally honest!).
