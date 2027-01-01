# 12 — WinMET Audit, Pre-Attack Slicing & Zero-Day Splits (Checkpoint 4)

In Checkpoint 4, we plugged **`data/processed/winmet_lite.parquet`** (`30,603` real CAPEv2 execution traces, `50M` tokens) straight into the exact same schema we built on `MalBehavD-V1` — **zero model code rewrites!**

Here is everything we discovered and why every decision matters.

---

## 1. What We Found Inside 50 Million Real Tokens

| Discovery | Exact Number | Plain-English Meaning |
| :--- | :---: | :--- |
| Polling-loop collapse worked! | `64.9M → 50.0M` (**`-22.87%`**) | Real sandboxes spam identical calls in loops; our `max_repeat_cap=2` removed almost 1/4 of the noise *without* losing exact counts (`rep_seq`). |
| Categories populated | **`0` empty** (`17` categories) | Every single API call has a clean subsystem label (`filesystem`, `registry`, `crypto`, `network`, …). |
| Unique APIs | **`385`** | Compact vocabulary — super fast embeddings on a 4 GB laptop GPU. |
| Clock-jump outlier! | **`26,682,826 s` (~308 days)** | One VM sandbox clock jumped! Always check `max()` before normalizing features — we clipped `delta_t` to `[0, 3600]` in CP 6. |
| Zero-`delta_t` ratio | **`94.6%`** | Windows logs ~20–50 calls inside the same ~10–15 ms timer tick. So `log1p(delta_t)` spotlights **pauses, sleep evasion, and phase transitions**! |
| Early boilerplate overlap | `29,390` unique 2,000-tok traces vs **`11,016` unique 200-tok prefixes** | Different binaries from the same family start almost identically — proving **random splits would massively leak!** |

---

## 2. How We Built a Smart Pre-Encryption Onset Detector

Before slicing, we checked *actual* WinMET counts instead of guessing:
- **Trap we avoided:** `CryptCreateHash` / `CryptHashData` appeared **`109,237` times** in *non-ransomware* malware! Every normal dropper hashes strings/files. Putting hashing APIs in our onset trigger would have falsely sliced thousands of traces!
- **Real encryption burst (`STRONG_CRYPTO_APIS`):** `BCryptEncrypt` (`484` ransomware calls vs. only **`11`** non-ransomware — **`>1,400×` enriched per sample!**), `CryptGenKey` (`~154×`), `CryptEncrypt` (`~8×`).
  - Triggered **`5` ransomware vs. only `1` out of `29,677` non-ransomware** (**`>160×` precision!**).
- **Mass file-mutation burst (`FILE_MUTATION_APIS` + destructive op):** `≥ 6` write/rename/delete calls inside `15` calls. Caught `86` ransomware traces (and `36.7%` of non-ransomware droppers/installers).

**The Honest Result:**
- **`835 / 926` (`90.2%`)** of ransomware traces hadn't even entered an encryption burst inside the first `2,000` calls (median `10.08 s`!).
- For the **`91`** that *did*, **median onset was call `#441`** (only `1` before call `#20`, and only `3` before call `#50`).
- **Slicing rule:** Always cut **strictly BEFORE `onset_idx`** (`api_seq[:onset_idx]`) — so the model never peeks at post-encryption behavior!

---

## 3. Balanced Family-Disjoint Zero-Day Splits (`src/data/winmet_splits.py`)

**The problem:** `stop` (`412`) + `virlock` (`329`) = **`80%` of all `926` ransomware samples**, while the remaining `36` families have `1–37` samples each!

If you used naive random splits, `stop` and `virlock` would leak into every train *and* test fold.  
If you used naive `GroupKFold`, both huge families might land together in one fold, leaving other folds empty!

**Our greedy largest-family-first fix:**
- **Fold 0:** holds out **`stop` (`412`)** vs. `5,936` unseen non-ransomware (`221` fams)
- **Fold 1:** holds out **`virlock` (`329`)** vs. `5,936` unseen non-ransomware (`224` fams)
- **Folds 2–4:** hold out **`12` unseen ransomware families each** (`lockbit`, `wannacry`, `gandcrab`, `petya`, `phobos`, `babuk`, `cerber`, `mallox`, …) vs. `5,935` unseen non-ransomware (`227–230` fams)
- **Automated unit test (`tests/test_winmet_cp4.py`):** asserts **`train_families ∩ val_families == ∅`** on **every single fold**!

> **One-line interview summary:**  
> *"Instead of random splits that leak family boilerplate, I built a deterministic balanced family-disjoint 5-fold split verified by unit test to have zero family overlap across all 30,603 traces, and sliced every ransomware trace strictly prior to encryption onset."*
