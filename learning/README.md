# RansoGuard_CAPEv2 — Study Guide Hub (`v1.0` Complete)

A structured, plain-English guide to every concept, bug, math formula, benchmark, **and interview Q&A** in **RansoGuard_CAPEv2**.  
Every chapter follows the same clean layout: **Big Idea → Core Concepts (visuals + tables) → Key Numbers / Takeaways**.

---

## Chapter Map (Recommended Order)

| # | Chapter | Focus | Time |
| :---: | :--- | :--- | :---: |
| **01** | [01_ransomware_ml_and_ransoguard_concepts.md](01_ransomware_ml_and_ransoguard_concepts.md) | Dynamic analysis, Windows APIs, early detection, zero-day splits | 7 min |
| **02** | [02_environment_cuda_hardware_and_kaggle_strategy.md](02_environment_cuda_hardware_and_kaggle_strategy.md) | GPUs, CUDA kernels, cuDNN, AMP/VRAM, ABI, `.venv`, Kaggle quota | 15 min |
| **03** | [03_git_testing_and_ml_repo_hygiene.md](03_git_testing_and_ml_repo_hygiene.md) | Safe Git, `.gitignore` rules, `pyproject.toml`, invariant unit tests | 6 min |
| **04** | [04_unified_data_contract_and_parquet.md](04_unified_data_contract_and_parquet.md) | CSV vs. Parquet, PyArrow schema contract, 7 validation rules | 6 min |
| **05** | [05_malbehavd_audit_and_preprocessing_deep_dive.md](05_malbehavd_audit_and_preprocessing_deep_dive.md) | Data audit surprises, repeat collapsing, dynamic batch padding | 8 min |
| **06** | [06_zero_leakage_tfidf_and_mutual_information.md](06_zero_leakage_tfidf_and_mutual_information.md) | Zero leakage, TF-IDF & Mutual Information math, top APIs | 10 min |
| **07** | [07_self_check_quiz_and_tomorrow_prep.md](07_self_check_quiz_and_tomorrow_prep.md) | Quick quiz for CP 0–1 + 3 tiny terminal exercises | 8 min |
| **08** | [08_bigru_attention_and_baselines_deep_dive.md](08_bigru_attention_and_baselines_deep_dive.md) | BiGRU, masked attention, XGBoost n-grams, security metrics, dedup-seq twist | 9 min |
| **09** | [09_early_prefix_robustness_and_replay.md](09_early_prefix_robustness_and_replay.md) | Prefix sweep (`L=20..150`), junk vs. swap evasion, live replay | 7 min |
| **10** | [10_winmet_kaggle_etl_and_real_world_debugging.md](10_winmet_kaggle_etl_and_real_world_debugging.md) | Crushing `750 GB → 34.38 MiB` on Kaggle CPU + 4 real bugs caught | 8 min |
| **11** | [11_cp2_cp3_quiz_and_roadmap_to_v1.md](11_cp2_cp3_quiz_and_roadmap_to_v1.md) | Quick quiz for CP 2–3/ETL | 8 min |
| **12** | [12_winmet_audit_onset_slicing_and_zeroday_splits.md](12_winmet_audit_onset_slicing_and_zeroday_splits.md) | **CP 4:** `50M`-token audit, `BCryptEncrypt` enrichment, clock outlier, onset slicer, balanced zero-day `GroupKFold` | 8 min |
| **13** | [13_cp5_zeroday_results_and_gpu_ram_optimization.md](13_cp5_zeroday_results_and_gpu_ram_optimization.md) | **CP 5:** XGBoost collapse (`ROC 0.491`) vs. BiGRU (`0.9253`), fixing `98% CPU / 94% RAM / 0% GPU` | 8 min |
| **14** | [14_cp6_time_fusion_calibration_and_ensembles.md](14_cp6_time_fusion_calibration_and_ensembles.md) | **CP 6:** `log1p(Δt)` + `17` categories, halving VRAM (`523 MiB`), `virlock` calibration paradox, Dual-BiGRU, FN/FP & junk robustness | 10 min |
| **15** | [**15_interview_playbook_and_elevator_pitch.md**](15_interview_playbook_and_elevator_pitch.md) | **START HERE FOR INTERVIEWS:** 30-sec pitch, numbers flashcard, **12 toughest Q&As**, honesty checklist | 10 min |

---

## Project Progress Snapshot (`v1.0` COMPLETE!)

```mermaid
flowchart LR
    C0["CP 0 ✅\nEnv & CUDA"] --> C1["CP 1 ✅\nSchema & APIs"]
    C1 --> C2["CP 2 ✅\nBiGRU vs XGB"]
    C2 --> C3["CP 3 ✅\nPrefix & ETL"]
    C3 --> C4["CP 4 ✅\nWinMET Audit\n& Splits"]
    C4 --> C5["CP 5 ✅\nZero-Day\nBenchmarks"]
    C5 --> C6["CP 6 ✅\nFusion, Ensemble\n& Report (v1.0)"]
    style C0 fill:#d4edda,stroke:#155724
    style C1 fill:#d4edda,stroke:#155724
    style C2 fill:#d4edda,stroke:#155724
    style C3 fill:#d4edda,stroke:#155724
    style C4 fill:#d4edda,stroke:#155724
    style C5 fill:#d4edda,stroke:#155724
    style C6 fill:#d4edda,stroke:#155724
```

- **Final test suite:** **`29 / 29` passed** (`pytest -v` inside `.venv`)
- **Final report:** [../findings/FINAL_REPORT.md](../findings/FINAL_REPORT.md)
- **Interview playbook:** [15_interview_playbook_and_elevator_pitch.md](15_interview_playbook_and_elevator_pitch.md)
- **Core commit:** `f710a69` (`main`)

---

## 10-Second Master Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **API call** | A request a Windows app sends to the OS (e.g., `NtWriteFile`, `CryptEncrypt`). |
| **Sandbox (CAPEv2)** | An isolated VM that runs a suspicious file and logs every API call it makes. |
| **Early / Pre-attack** | Detecting ransomware from the *start* of its trace — before files get encrypted. |
| **Zero-day split** | Holding out whole ransomware *families* from training so tests mimic brand-new threats. |
| **Data leakage** | Validation/test info sneaking into training, vocab, or scaling (creates fake-high scores). |
| **Parquet + `zstd`** | Fast, compressed, strictly typed column-based data file. |
| **VRAM** | The GPU's own high-speed memory (`4,096 MiB` on your RTX 2050). Separate from system RAM. |
| **AMP (`fp16`)** | Uses 16-bit floats where safe to cut VRAM nearly in half and speed up Tensor Cores. |
| **TF-IDF / MI** | Feature scorers ranking APIs high when strongly predictive of class in the *train fold only*. |
| **PR-AUC / `FPR@95`** | Security metrics focusing on rare-threat precision/recall and false alarms at 95% catch rate. |
| **Calibration (Platt/Iso)** | Remapping raw model scores into honest probabilities so thresholds like `0.5` work properly. |

> [!TIP]
> **Security habit:** Never paste a Kaggle API token into Git commits, `.py` files, or notebook outputs. Keep it only in `~/.kaggle/kaggle.json` or Kaggle Secrets.
