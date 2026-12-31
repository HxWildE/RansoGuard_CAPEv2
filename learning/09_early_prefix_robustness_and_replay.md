# 09 — Early-Prefix Sweeps, Adversarial Robustness & Streaming Replay (Checkpoint 3)

In Checkpoint 2, BiGRU (`F1 0.9626`) and XGBoost (`F1 0.9618`) looked practically tied on full traces. In **Checkpoint 3**, we tested what actually matters in **real-world early detection** — and suddenly the BiGRU pulled cleanly ahead!

---

## 1. Early-Prefix Sweep: Why Sequence Models Win Early

Instead of waiting for a whole trace to finish, `src/eval/prefix_sweep.py` truncates validation traces at **`L ∈ [20, 40, 60, 80, 100, 150]`** API calls:

| Prefix `L` | BiGRU F1 | XGBoost F1 | BiGRU `FPR@95` | XGBoost `FPR@95` | BiGRU Advantage |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`20`** | **`0.8802`** | `0.8437` | **`0.2892`** | `0.4061` | **`+3.65 pp` F1, `-11.7 pp` FPR@95!** |
| **`40`** | **`0.9297`** | `0.9132` | **`0.1552`** | `0.1873` | **`+1.65 pp` F1** |
| **`60`** | **`0.9433`** | `0.9339` | **`0.1074`** | `0.1333` | **`+0.94 pp` F1** |
| **`80`** | **`0.9584`** | `0.9542` | **`0.0369`** | `0.0517` | `+0.42 pp` F1 |
| **`150`** | **`0.9626`** | `0.9618` | **`0.0306`** | `0.0408` | `+0.08 pp` F1 |

**Why does XGBoost struggle at `L = 20`?**  
With only 20 API calls, there are very few exact bigrams/trigrams present, so a sparse TF-IDF n-gram table runs out of exact matches. **BiGRU** maps every API into a smooth 64-D embedding space and updates a continuous state — extracting strong signal immediately!

*(Also note the real-world tradeoff: cutting `L` from `150 → 20` gives much earlier warning, yet pushes `FPR@95%Recall` from `3.1% → 28.9%`. Every security detector lives on this **earliness vs. false-alarm curve**!)*

---

## 2. Adversarial / Evasion Robustness (`src/eval/robustness.py`)

Attackers don't sit still. We tested two realistic evasion tricks (drawing benign junk APIs **strictly from the training fold** to prevent leakage!):

| Perturbation | What It Simulates | BiGRU F1 (Δ) | XGBoost F1 (Δ) | Winner |
| :--- | :--- | :---: | :---: | :---: |
| `clean` | Normal trace | `0.9626` | `0.9618` | Tie |
| `inject_5pct` | Sprinkling 5% harmless calls | `0.9599` (`-0.0027`) | `0.9558` (`-0.0060`) | **BiGRU** |
| `inject_10pct` | Sprinkling 10% harmless calls | `0.9598` (`-0.0028`) | `0.9555` (`-0.0063`) | **BiGRU** |
| `inject_15pct` | Heavy 15% junk padding | `0.9525` (`-0.0101`) | **`0.9570` (`-0.0048`)** | **XGBoost** |
| **`swap_w3`** | Reordering pairs inside 3-call windows | **`0.9573` (`-0.0053`)** | `0.9374` (`-0.0244`) | **BiGRU (4.6× tougher!)** |
| **`inject10_swap_w3`** | Both tricks combined | **`0.9546` (`-0.0080`)** | `0.9364` (`-0.0254`) | **BiGRU (3.2× tougher!)** |

### Why Each Model Lost Where It Did
1. **Why XGBoost shattered on `swap_w3` (`-0.0244` vs `-0.0053`):** Swap `B` and `C` inside `A → B → C`, and the exact keys `A_B`, `B_C`, `A_B_C` vanish completely! BiGRU smooths over local jitter effortlessly.
2. **Why XGBoost resisted `inject_15pct` slightly better (`-0.0048` vs `-0.0101`):** High-frequency benign APIs (`NtClose`, `GetSystemTimeAsFileTime`) have tiny **IDF weights** in TF-IDF, so injecting them barely shifts the vector! This opposite strength/weakness profile is *textbook* motivation for **ensembling BiGRU + XGBoost in CP 6**.

---

## 3. Streaming Replay & `confirm_steps` (`src/eval/replay.py`)

Real detectors watch a live stream: `seq[:1]`, `seq[:2]`, `seq[:3]`, …
- **`confirm_steps = 2`:** Requires `prob >= threshold` for **2 consecutive API calls** before raising an alarm (prevents a single twitchy API call from killing a legitimate app!).
- **Our demo trace (`24` total APIs):** Quiet at calls `#1–#6` (`p = 0.03–0.22`), spiked to `0.9873` at call `#7` (`GetFileSize`, attention weight `0.3561`), **fired ALARM at call `#8` (`33.3%` of trace!, `p = 0.9901`, `SetErrorMode`, weight `0.2977`)** — *before* `NtAllocateVirtualMemory` and `NtWriteFile`!
- **Explainability win:** Unlike a black-box classifier, `MaskedAdditiveAttention` hands an analyst the exact top-5 API calls that triggered the alert.
