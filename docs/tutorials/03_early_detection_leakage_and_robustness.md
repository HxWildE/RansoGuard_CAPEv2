# Tutorial 03 — Early-Detection Curves, Robustness Testing & Zero-Unpack Cloud ETL

In Checkpoint 3, we moved beyond static "whole-trace accuracy" to answer three real-world security questions:
1. **How early can we raise an alarm?** (`prefix_sweep.py` & `replay.py`)
2. **Does trivial API evasion break the detector?** (`robustness.py`)
3. **How do we crush 750 GB of raw WinMET sandboxes into `<400 MB` without touching our laptop SSD or burning Kaggle GPU hours?** (`kaggle_etl/`)

---

## 1. Early-Prefix Evaluation: Why BiGRU Pulled Away From XGBoost

In Checkpoint 2, full-trace `BiGRU` and `XGBoost` tied around `96.2–96.3%` accuracy. Why keep the neural network?

**Look at `L = 20` (the very first 20 API calls):**

| Prefix | BiGRU F1 | XGBoost F1 | BiGRU `FPR@95` | XGBoost `FPR@95` |
| :---: | :---: | :---: | :---: | :---: |
| `L = 20` | **`0.8802`** | `0.8437` | **`0.2892`** | `0.4061` |
| `L = 40` | **`0.9297`** | `0.9132` | **`0.1552`** | `0.1873` |
| `L = 80` | **`0.9584`** | `0.9542` | **`0.0369`** | `0.0517` |

**Intuition:** When only 20 calls have happened, there aren't many exact 2- and 3-grams to match yet. A bag-of-n-grams model starves for exact keys. Our **BiGRU** maps each API into a shared 64-D embedding space and accumulates running behavioral state step by step — recovering **`+3.65 pp` F1** and **`-11.7 pp` fewer false alarms** at `L=20`!

---

## 2. Adversarial Robustness: Junk Injection vs. Local Swaps

Real malware authors try cheap evasion tricks:
1. **Benign API Injection (`5% / 10% / 15%`):** Sprinkling harmless APIs (`NtClose`, `GetSystemTimeAsFileTime`, …) inside the malicious trace to dilute the signal.
   - *Anti-leakage detail:* Our benign junk pool is drawn **strictly from training-fold benign samples (`label == 0`)**.
2. **Window-3 Local Swaps:** Reordering neighboring calls inside 3-call windows (keeps the exact same API counts, breaks exact local order!).

**Why did XGBoost collapse `4.6×` harder on `swap_w3` (`-0.0244` vs `-0.0053` F1)?**  
Swap `A, B, C` → `A, C, B`, and exact bigram/trigram keys (`A_B`, `B_C`, `A_B_C`) vanish completely! BiGRU + Attention handles local order jitter effortlessly because it encodes semantic neighborhoods and pools across the full context.

**And why did XGBoost resist `inject_15pct` slightly better (`-0.0048` vs `-0.0101`)?**  
TF-IDF's inverse document frequency (`IDF`) automatically shrinks common benign junk APIs toward zero! That complementary behavior is *why* ensembling **BiGRU + XGBoost** at CP 6 is so promising.

---

## 3. Streaming Replay & `confirm_steps` (Cutting False Alarms)

In production, you don't feed a finished log — you watch API #1, #2, #3, … live.  
In `src/eval/replay.py`:
- At each call `t`, we feed `api_seq[:t]` and record `p_t = sigmoid(logit)`.
- **Why `confirm_steps = 2`?** A single noisy spike shouldn't kill a legitimate process! Requiring `p_t >= 0.5` for **2 consecutive calls** stabilizes early alarms while still firing at **call #8 (33% of trace)** on our demo malware sample.
- The **attention weights** at trigger time tell the analyst *which exact APIs* drove the alert (`GetFileSize` `0.356`, `SetErrorMode` `0.298`).

---

## 4. How Zero-Unpack Streaming ETL Works (`kaggle_etl/`)

Unpacking all 5 WinMET `.7z` archives (`~12.3 GiB` compressed → `~750 GB` raw JSON!) would crash both your Acer SSD and Kaggle's scratch disk!

Instead, `02_crush_winmet_volume.py` runs this pipeline **one volume at a time on Kaggle CPU**:

```mermaid
flowchart LR
    Z["Zenodo 16414116\nWinMET_volume_N.7z\n(~2.4 GiB)"] --> T["/tmp/ (deleted in finally!)"]
    T --> P["7z e -so -pinfected\n(stdout pipe → RAM)"]
    P --> O["orjson.loads()\n(fast Rust parser)"]
    O --> S["Sort (ts, pid, api, cat)\n+ collapse repeats (cap=2)"]
    S --> Q["winmet_volN.parquet\n(zstd, unified schema)"]
```

- **Zero disk unpacking:** only one JSON report sits in RAM at a time!
- **Guaranteed cleanup:** `try ... finally: archive_path.unlink()` deletes the `.7z` even if an error occurs.
- **Dry-run first:** `--dry-run 20` lets you verify everything in seconds before committing a full background run.
- **Kaggle GPU quota saved:** all 3 scripts run with **Accelerator: None (CPU)** so your 30 hrs/week GPU quota stays 100% intact for CP 5–6 training!
