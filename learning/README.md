# RansoGuard_CAPEv2 — Deep Learning Hub (CP 0 & CP 1 Edition)

Welcome! This folder is a complete, beginner-to-mid-level ML study guide covering **every single concept, engineering decision, bug caught, math formula, and Windows/CUDA detail** from **Checkpoints 0 and 1**.

Unlike short project notes, these chapters teach *why* things work from first principles, walk through our **actual code and real numbers**, explain jargon in plain English, and flag the exact mistakes most student ML projects fall into.

---

## Suggested Reading Order (~60–90 minutes total)

| # | Chapter | What You Will Master | Est. Time |
| :---: | :--- | :--- | :---: |
| **01** | [01_ransomware_ml_and_ransoguard_concepts.md](01_ransomware_ml_and_ransoguard_concepts.md) | Dynamic malware analysis, Windows API traces, pre-attack detection vs. post-attack accuracy theater, RansoGuard, `MalBehavD-V1` vs. `WinMET`, zero-day splits | 10 min |
| **02** | [02_environment_cuda_hardware_and_kaggle_strategy.md](02_environment_cuda_hardware_and_kaggle_strategy.md) | Virtual envs, NVIDIA Driver vs. CUDA toolkit (`cu121` vs `cu126`), RTX 2050 VRAM anatomy, AMP `fp16`, NumPy/PyArrow ABI bugs, OneDrive traps, Kaggle CPU vs. GPU quota | 12 min |
| **03** | [03_git_testing_and_ml_repo_hygiene.md](03_git_testing_and_ml_repo_hygiene.md) | Safe Git remotes/branches, `.gitignore` negations, `pyproject.toml` `pythonpath`, conventional commits, and writing invariant `pytest` tests | 10 min |
| **04** | [04_unified_data_contract_and_parquet.md](04_unified_data_contract_and_parquet.md) | CSV pitfalls vs. Parquet + `zstd`, strict PyArrow schemas, schema alignment invariants, `src/data/schema.py` walkthrough, tracked 50-row CI samples | 10 min |
| **05** | [05_malbehavd_audit_and_preprocessing_deep_dive.md](05_malbehavd_audit_and_preprocessing_deep_dive.md) | Real EDA surprises (duplicate `sha256`, duplicate `api_seq`, `Unnamed:` cols), length quantiles, lossless repeat collapsing (`rep_seq` + `delta_t_seq`), PyTorch dynamic padding | 15 min |
| **06** | [06_zero_leakage_tfidf_and_mutual_information.md](06_zero_leakage_tfidf_and_mutual_information.md) | Data leakage deep dive, worked **TF-IDF** math example, **Entropy & Mutual Information** from scratch, Top 25 API interpretation (`IsDebuggerPresent` surprise!), `<PAD>`/`<UNK>` | 18 min |
| **07** | [07_self_check_quiz_and_tomorrow_prep.md](07_self_check_quiz_and_tomorrow_prep.md) | 12 conceptual + practical self-check questions with hidden answers, 3 tiny hands-on terminal exercises, and preview of Checkpoint 2 | 12 min |

---

## Mini Glossary (Quick Reference)

| Term | Plain-English Meaning |
| :--- | :--- |
| **API call** | A function a Windows program asks the operating system to run (e.g., `NtCreateFile`, `RegSetValueExA`, `CryptEncrypt`). |
| **Dynamic analysis / Sandbox** | Running a suspicious file inside an isolated virtual machine (like CAPEv2) and logging what it actually *does* at runtime. |
| **Pre-attack / Early detection** | Catching ransomware from the *beginning* of its trace — before it finishes encrypting user files. |
| **Zero-day / Family-disjoint split** | Holding out entire ransomware *families* (e.g., never putting LockBit in training) so we measure whether the model detects genuinely *new* ransomware. |
| **Data leakage** | Any accidental leak of validation/test information into training, feature selection, vocabulary building, or normalization — makes metrics look falsely great. |
| **Parquet + `zstd`** | A fast, compressed, strictly typed columnar file format that shrinks data drastically and enforces column types on disk. |
| **ABI mismatch** | Two compiled C/C++ Python extensions (like `pyarrow` and `numpy`) built against incompatible binary layouts — crashes on `import` even when both install cleanly. |
| **VRAM** | Your GPU's own high-speed memory (`4,096 MiB` on this laptop's RTX 2050). Separate from system RAM (`15.7 GB`). |
| **AMP (`fp16`)** | Automatic Mixed Precision — runs safe ops in 16-bit floats instead of 32-bit, roughly halving VRAM and speeding up Tensor Core GPUs. |
| **TF-IDF** | A classic weighting score that boosts terms frequent in a document while down-weighting terms ubiquitous across all documents. |
| **Mutual Information (MI)** | An information-theory score measuring how strongly knowing feature $X$ reduces uncertainty about label $Y$ (works for non-linear relationships too). |
| **Duplicate `sha256` vs. duplicate `api_seq`** | Two rows with the same `sha256` are the *exact same binary*; two rows with the same `api_seq` are different binaries producing the *exact same API trace*. |

---

## Where We Paused (Picking Up Tomorrow)

- **Last pushed commit:** `df596b4` on `https://github.com/HxWildE/RansoGuard_CAPEv2.git` (`main`)
- **Tests passing:** `9 passed` (`pytest -v` inside `.venv`)
- **Data ready locally:** `data/processed/malbehavd.parquet` (`2,543` rows, gitignored) + `data/sample/malbehavd_sample.parquet` (`50` rows, tracked)
- **Next checkpoint:** **Checkpoint 2** — build `src/models/ransoguard_rnn.py` (BiGRU/BiLSTM + Masked Self-Attention) and `src/models/xgb_ngram.py` (TF-IDF API 1–3 grams + XGBoost), benchmark on Stratified 5-Fold CV (+ optional dedup-sequence sensitivity check).
- **Recommended prompt tomorrow:** *"Let's start Checkpoint 2 — Option A (BiGRU + Masked Self-Attention vs. Majority & XGBoost N-gram baselines on Stratified 5-Fold CV, plus the dedup-sequence sensitivity check)."*

> [!TIP]
> **Quick security reminder:** Before pushing or sharing screenshots anywhere, double-check you never paste your Kaggle API token into any repo file, notebook output, or commit. Store it only in `~/.kaggle/kaggle.json` or Kaggle/env secrets.
