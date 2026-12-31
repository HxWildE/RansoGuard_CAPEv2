# RansoGuard_CAPEv2 — Deep Learning Hub (CP 0 → CP 3 + WinMET ETL)

Welcome! This folder is a complete, beginner-to-mid-level ML study guide covering **every single concept, engineering decision, bug caught, math formula, real benchmark result, and cloud ETL war story** from **Checkpoints 0 through 3 + WinMET-Lite compression**.

Unlike short project notes, these chapters teach *why* things work from first principles, walk through our **actual code and real numbers**, explain jargon in plain English, and flag the exact mistakes most student ML projects fall into.

---

## Suggested Reading Order

| # | Chapter | What You Will Master | Est. Time |
| :---: | :--- | :--- | :---: |
| **01** | [01_ransomware_ml_and_ransoguard_concepts.md](01_ransomware_ml_and_ransoguard_concepts.md) | Dynamic malware analysis, Windows API traces, pre-attack detection vs. post-attack accuracy theater, RansoGuard, `MalBehavD-V1` vs. `WinMET`, zero-day splits | 10 min |
| **02** | [02_environment_cuda_hardware_and_kaggle_strategy.md](02_environment_cuda_hardware_and_kaggle_strategy.md) | Virtual envs, NVIDIA Driver vs. CUDA toolkit (`cu121` vs `cu126`), RTX 2050 VRAM anatomy, AMP `fp16`, NumPy/PyArrow ABI bugs, OneDrive traps, Kaggle CPU vs. GPU quota | 12 min |
| **03** | [03_git_testing_and_ml_repo_hygiene.md](03_git_testing_and_ml_repo_hygiene.md) | Safe Git remotes/branches, `.gitignore` negations, `pyproject.toml` `pythonpath`, conventional commits, and writing invariant `pytest` tests | 10 min |
| **04** | [04_unified_data_contract_and_parquet.md](04_unified_data_contract_and_parquet.md) | CSV pitfalls vs. Parquet + `zstd`, strict PyArrow schemas, schema alignment invariants, `src/data/schema.py` walkthrough, tracked 50-row CI samples | 10 min |
| **05** | [05_malbehavd_audit_and_preprocessing_deep_dive.md](05_malbehavd_audit_and_preprocessing_deep_dive.md) | Real EDA surprises (duplicate `sha256`, duplicate `api_seq`, `Unnamed:` cols), length quantiles, lossless repeat collapsing (`rep_seq` + `delta_t_seq`), PyTorch dynamic padding | 15 min |
| **06** | [06_zero_leakage_tfidf_and_mutual_information.md](06_zero_leakage_tfidf_and_mutual_information.md) | Data leakage deep dive, worked **TF-IDF** math example, **Entropy & Mutual Information** from scratch, Top 25 API interpretation (`IsDebuggerPresent` surprise!), `<PAD>`/`<UNK>` | 18 min |
| **07** | [07_self_check_quiz_and_tomorrow_prep.md](07_self_check_quiz_and_tomorrow_prep.md) | 12 CP 0–1 self-check questions with hidden answers & 3 hands-on terminal exercises | 10 min |
| **08** | [08_bigru_attention_and_baselines_deep_dive.md](08_bigru_attention_and_baselines_deep_dive.md) | **CP 2:** Embeddings, `pack_padded_sequence`, BiGRU, `float32`-safe `MaskedAdditiveAttention`, `pos_weight` BCE, XGBoost 1–3 n-grams, PR-AUC / `FPR@95%Recall`, dedup-seq clone discovery | 15 min |
| **09** | [09_early_prefix_robustness_and_replay.md](09_early_prefix_robustness_and_replay.md) | **CP 3:** Early-prefix sweep (`L=20..150`), junk injection vs. `swap_w3` evasion (`4.6×` XGB drop!), streaming `replay.py` + `confirm_steps=2` | 12 min |
| **10** | [10_winmet_kaggle_etl_and_real_world_debugging.md](10_winmet_kaggle_etl_and_real_world_debugging.md) | **WinMET Cloud ETL:** Crushing **750 GB → `34.38 MiB`**, schema crash fix, catching `Agenttesla`/`Snakelogger` false positives, solid `.7z` `O(N²)` batch fix, `3.03%` imbalance caveat | 15 min |
| **11** | [11_cp2_cp3_quiz_and_roadmap_to_v1.md](11_cp2_cp3_quiz_and_roadmap_to_v1.md) | 10 new CP 2–3/ETL quiz Q&As + full roadmap from **CP 4 → CP 5 → CP 6 (v1.0!)** | 10 min |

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

## Where We Are Now (Ready for Checkpoint 4!)

- **Last pushed commit:** `3d7659f` on `https://github.com/HxWildE/RansoGuard_CAPEv2.git` (`main`)
- **Tests passing:** `21 passed` (`pytest -v` inside `.venv`)
- **Datasets ready locally:**
  - `data/processed/malbehavd.parquet` (`2,543` rows, `195 KB`, gitignored) + `data/sample/malbehavd_sample.parquet` (`50` rows, tracked)
  - **`data/processed/winmet_lite.parquet` (`30,603` rows, `34.38 MiB`, exact schema match, gitignored!)**
- **Finished:** **CP 0 ✅ → CP 1 ✅ → CP 2 ✅ → CP 3 ✅ → Kaggle WinMET ETL ✅**
- **Next checkpoint:** **Checkpoint 4** — WinMET audit, pre-encryption onset slicing, and balanced **Family-Disjoint (`StratifiedGroupKFold` + unseen-family holdout)** zero-day splits!
- **Then:** **CP 5** (WinMET zero-day BiGRU vs. XGBoost + Kaggle T4 notebook) → **CP 6** (`log1p(delta_t)` + `category` fusion, calibrated ensemble, family error analysis, `FINAL_REPORT.md` — **v1.0!**)

> [!TIP]
> **Quick security reminder:** Before pushing or sharing screenshots anywhere, double-check you never paste your Kaggle API token into any repo file, notebook output, or commit. Store it only in `~/.kaggle/kaggle.json` or Kaggle/env secrets.
