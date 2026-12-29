# Tutorial 00 — Project Blueprint & Hardware Strategy

Welcome to **RansoGuard_CAPEv2**. Before writing a single neural network layer, let's understand *what* problem we are solving, *how* the full system fits together, and *why* our hardware and engineering rules are set up the way they are.

---

## 1. The Core Idea: Early (Pre-Attack) Ransomware Detection

Most naive malware detectors look at a *complete* sandbox report after a binary has already encrypted hundreds of files, deleted shadow copies (`vssadmin`), and dropped a ransom note. That achieves great accuracy on paper — **but it is too late in the real world**.

**RansoGuard** (Cen et al., *Computers & Security* 2025) flips the question:

> *Can we detect ransomware from its **early sequence of Windows API calls** — **before** encryption finishes (ideally before it even begins)?*

To answer that honestly without fooling ourselves, we need:
1. **A fast local prototype (`MalBehavD-V1`)** to build, test, and debug the entire pipeline in minutes instead of hours.
2. **A strict real-world benchmark (`WinMET` CAPEv2 traces)** with timestamps, API categories, and *unseen ransomware families* (zero-day evaluation).
3. **One unified data contract** so the exact same models, tests, and evaluation scripts run on both datasets without rewriting anything.

```mermaid
flowchart LR
    A["MalBehavD-V1 CSV\n(Local, tiny)"] --> C["Unified Parquet Schema\nsample_id, family, label,\napi_seq, delta_t_seq,\ncat_seq, rep_seq"]
    B["WinMET 750 GB .7z\n(Kaggle CPU streaming ETL)"] --> C
    C --> D["Train-Only Sensitive\nAPI Selection\n(TF-IDF + MI)"]
    D --> E["RansoGuard BiGRU/BiLSTM\n+ Masked Self-Attention"]
    D --> F["Baseline: XGBoost\nAPI 1-3 N-grams"]
    E --> G["Calibrated Ensemble\n+ Early-Prefix / Robustness"]
    F --> G
```

---

## 2. Why We Use a Unified Schema Contract

Both datasets store Windows API call traces, but WinMET carries extra metadata that `MalBehavD-V1` lacks:
- `sample_id` (`str`): unique sample identifier
- `family` (`str`): malware family name (`"benign"` for label `0`, `"unknown"` for `MalBehavD-V1` malware if unlabeled)
- `label` (`int`): `0` = benign / non-ransomware, `1` = ransomware
- `api_seq` (`list[str]`): ordered Windows API names (after consecutive repeat collapsing)
- `delta_t_seq` (`list[float]`): time gap in seconds/ms between consecutive kept calls (zero-filled for `MalBehavD-V1`)
- `cat_seq` (`list[str]`): CAPEv2 API category like `crypto`, `file`, `registry` (empty-filled for `MalBehavD-V1`)
- `rep_seq` (`list[int]`): how many consecutive raw calls collapsed into this token (captures polling loops!)

**Why this matters:** When you drop `winmet_lite.parquet` into `data/processed/` at Checkpoint 4, every PyTorch Dataset, RNN, XGBoost baseline, prefix sweep, and test suite already knows how to read it. Zero rewrite bugs.

---

## 3. Hardware Reality Check & Why We Split Local vs. Cloud

Here are the exact specs measured on this **Acer Aspire 7 A715-79G** at Checkpoint 0:
- **CPU:** 13th Gen Intel Core i5-13420H (8 physical cores / 12 logical threads)
- **RAM:** 15.7 GB
- **GPU:** NVIDIA GeForce RTX 2050 (**4,096 MiB = 4 GB VRAM**, ~3.7 GB free idle)
- **NVIDIA Driver:** `537.53` (supports up to **CUDA 12.2**)
- **Free SSD space:** ~63.5 GiB free on `C:`

### Why we created a dedicated Python 3.11 `.venv` with `torch==2.5.1+cu121`
During Checkpoint 0, we caught a classic subtle trap:
- Your system default `python` was **Python 3.14.5** with **CPU-only PyTorch (`2.13.0+cpu`)** and no `xgboost`.
- On PyPI's PyTorch index, Python 3.14 only ships `cu126` wheels, which expect a newer NVIDIA driver (`>= 560`). Your current Driver `537.53` caps out at CUDA `12.2`.
- **Python 3.11** (already installed locally) has official **`torch==2.5.1+cu121`** wheels that match Driver `537.53` natively — zero driver update needed, zero system-wide pollution, and fully isolated in `.venv/`.

### Staying safely within laptop limits (4 GB VRAM, 16 GB RAM, ~63 GB SSD)
1. **Never download raw WinMET locally:** The raw `.7z` archives are ~750 GB — more than 10× your free SSD space. Kaggle CPU streams one archive at a time into RAM, extracts only the API calls, saves a `<400 MB` Parquet file, and deletes the temporary `.7z`.
2. **Use Mixed Precision (`amp: true`) and modest batch sizes (`64` on MalBehavD, `32` with `grad_accum_steps: 2` on WinMET):** A 2-layer BiGRU with `embed_dim=64..96`, `hidden_dim=128` uses well under **500 MB VRAM** — plenty of breathing room on a 4 GB RTX 2050 so Windows desktop apps and GPU thermals stay completely comfortable.
3. **Keep `num_workers: 0` on Windows:** Avoids multi-process memory duplication and Windows spawn overhead for small in-memory Parquet datasets.
4. **Always install with `--no-cache-dir`:** Prevents pip from hoarding gigabytes of wheel caches on your C: drive.

---

## 4. Non-Negotiable ML Hygiene (Why Most Student Papers Leak)

Three quiet bugs destroy malware ML benchmarks:
1. **Vocabulary / Feature-Selection Leakage:** If you compute TF-IDF or Mutual Information on the *entire* dataset before splitting, the model peeks at which APIs separate test ransomware from test benign samples. We write an automated test asserting strict fit-on-train-only behavior.
2. **Padding-Mask Bugs:** Variable-length traces are padded with `<PAD>` tokens to form rectangular batches. If your attention layer forgets to mask `<PAD>` to `-inf` before `softmax`, longer padding changes predictions! We test exact `0.0` attention weight on `<PAD>` tokens and invariance to extra padding.
3. **Random Splits on Malware Families:** If LockBit appears in both train and test, a model just memorizes LockBit's boilerplate. On WinMET, we enforce **Family-Disjoint (`GroupKFold`)** splits so test families are completely unseen during training.

---

## 5. Checkpoint Roadmap

| Checkpoint | Goal | Stops For |
| :--- | :--- | :--- |
| **CP 0** | Repo cleanup, remote link, Python 3.11 CUDA `.venv`, scaffold, env & GPU safety test | Env sign-off |
| **CP 1** | `MalBehavD-V1` -> unified Parquet, duplicate collapsing, train-only sensitive API selector | Data audit review |
| **CP 2** | RansoGuard BiGRU/BiLSTM vs. XGBoost N-gram (5-fold CV) + mask & determinism tests | Benchmark review |
| **CP 3** | Early-prefix sweep, noise robustness, streaming replay CLI, **Kaggle WinMET ETL kit** | Wait for WinMET Parquet |
| **CP 4** | WinMET audit, pre-encryption onset slicing, family-disjoint `GroupKFold` splits | Split/leakage sign-off |
| **CP 5** | WinMET zero-day BiGRU/BiLSTM vs. XGBoost benchmarks + Kaggle T4 notebook script | Zero-day metric review |
| **CP 6** | Time (`log1p(delta_t)`) + category fusion, calibrated BiGRU+XGB ensemble, final report | Project completion |
