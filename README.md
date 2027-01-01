# RansoGuard_CAPEv2

Early (pre-attack) ransomware detection system modeled on **RansoGuard** (Cen et al., *Computers & Security* 2025), prototyped locally on **MalBehavD-V1** and scaled seamlessly to a compressed **WinMET** CAPEv2 dynamic API-trace dataset via one unified Parquet schema.

## Project Philosophy
- **One unified schema contract** (`sample_id, family, label, api_seq, delta_t_seq, cat_seq, rep_seq`) across both datasets — zero model rewrites when moving from prototype to WinMET.
- **Zero data leakage**: vocabulary, sensitive API selection (TF-IDF / Mutual Information), scalers, and `pos_weight` are fit *strictly* on the training fold.
- **Hardware-safe workflow**: local RTX 2050 (4 GB VRAM, ~63 GB free SSD) runs fast prototypes and inference; raw 750 GB WinMET `.7z` archives are crushed on **Kaggle CPU** into a `<400 MB` Parquet file.
- **Zero-day discipline**: WinMET evaluation enforces **Family-Disjoint (`GroupKFold` / unseen-family holdout)** splits.

## Benchmark Scorecard

| Checkpoint | Stage | Dataset | Split | Model | Accuracy | Recall | Precision | F1 | PR-AUC | FPR@95%Rec | Status |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CP 0 | Repo Bootstrap & Env Audit | — | — | Hardware/CUDA check | — | — | — | — | — | — | Done |
| CP 1 | Schema & Sensitive APIs | MalBehavD-V1 (`2,543` rows) | Fold-0 Train | Data Pipeline | — | — | — | — | — | — | Done |
| CP 2 | Prototype Benchmark | MalBehavD-V1 (`2,543` full) | Stratified 5-Fold | BiGRU + Masked Attn | `0.9630` | `0.9550` | `0.9705` | `0.9626` | `0.9907` | `0.0306` | Done |
| CP 2 | Prototype Baseline | MalBehavD-V1 (`2,543` full) | Stratified 5-Fold | XGBoost 1–3 N-gram | `0.9622` | `0.9534` | `0.9704` | `0.9618` | `0.9912` | `0.0416` | Done |
| CP 2 | Dedup-Seq Sensitivity | MalBehavD-V1 (`1,593` uniq) | Stratified 5-Fold | BiGRU / XGB N-gram | `0.9253` / `0.9403` | `0.8417` / `0.8670` | `0.9028` / `0.9278` | `0.8701` / `0.8962` | `0.9457` / `0.9554` | `0.3005` / `0.2244` | Done |
| CP 3 | Prefix Sweep & Robustness | MalBehavD-V1 (`2,543`) | Prefix `L=20..150` | BiGRU / XGB N-gram | `L=20`: `0.8891` / `0.8423` | `0.8232` / `0.8524` | — | `0.8802` / `0.8437` | — | `0.2892` / `0.4061` | Done |
| CP 4 | WinMET Pre-Attack Audit | WinMET-Lite (`30,603` rows) | Family-Disjoint 5-Fold | Slicing & Splits | — | — | — | — | — | — | Done |
| CP 5 | Zero-Day Benchmarks | WinMET-Lite (`30,603`, `3.03%` pos) | Family-Disjoint 5-Fold | BiGRU / XGB N-gram | `0.9516` / `0.4165` | `0.3812` / `0.6166` | `0.2797` / `0.0316` | `0.3227` / `0.0601` | **`0.3554`** / `0.0289` | `0.3733` / `1.0000` | Done |
| CP 6 | Time/Cat Fusion & Ensemble | WinMET-Lite (`30,603`, `3.03%` pos) | Family-Disjoint 5-Fold | Rich BiGRU / Dual-BiGRU+Iso | `0.9435` / `0.9453` | `0.3823` / **`0.4914`** | `0.2344` / `0.2746` | `0.2906` / **`0.3523`** | `0.3157`* / **`0.3529`**\* | **`0.3668`*** / `0.4378`\* | Done (`v1.0`) |

*Reference paper target (Cen et al., 2025): ~94.26% Accuracy / ~96.18% Recall.*

## Repository Layout
```text
RansoGuard_CAPEv2/
├── configs/        # YAML experiment configs (prototype_malbehavd, winmet_ransoguard)
├── data/           # raw/ & processed/ (gitignored), sample/ (tracked 50-row demo)
├── docs/tutorials/ # Step-by-step plain-English learning guides (00-05)
├── findings/       # Experiment logs, audits, and final report
├── kaggle_etl/     # Ready-to-run Kaggle CPU scripts for crushing WinMET .7z -> Parquet
├── src/            # data/, models/, eval/, train.py
└── tests/          # CUDA, zero-leakage, mask-integrity, determinism, and ETL tests
```

## Quickstart (Local Windows PowerShell)
```powershell
# Activate the Python 3.11 CUDA environment
.\.venv\Scripts\Activate.ps1

# Run full verification suite
pytest -v
```

## Documentation
- **Deep Learning Library (Novice → Mid-Level ML, CP 0–1):** [learning/README.md](learning/README.md)
- Tutorial 00 (Blueprint & Hardware): [docs/tutorials/00_project_blueprint_and_hardware_strategy.md](docs/tutorials/00_project_blueprint_and_hardware_strategy.md)
- Tutorial 01 (Schema & Sensitive APIs): [docs/tutorials/01_data_contract_and_sensitive_apis.md](docs/tutorials/01_data_contract_and_sensitive_apis.md)
- Tutorial 02 (BiGRU, Attention & Baselines): [docs/tutorials/02_ransoguard_rnn_attention_and_baselines.md](docs/tutorials/02_ransoguard_rnn_attention_and_baselines.md)
- Tutorial 03 (Early Detection, Robustness & Kaggle ETL): [docs/tutorials/03_early_detection_leakage_and_robustness.md](docs/tutorials/03_early_detection_leakage_and_robustness.md)
- Tutorial 04 (WinMET Pre-Attack Slicing & Zero-Day Splits): [docs/tutorials/04_winmet_preattack_slicing_and_zeroday_splits.md](docs/tutorials/04_winmet_preattack_slicing_and_zeroday_splits.md)
- Kaggle CPU WinMET ETL Guide: [kaggle_etl/README_KAGGLE_ETL.md](kaggle_etl/README_KAGGLE_ETL.md)
- Experiment Changelog: [findings/CHANGELOG_EXPERIMENTS.md](findings/CHANGELOG_EXPERIMENTS.md)
- Environment Audit (CP 0): [findings/cp0_env_baseline.md](findings/cp0_env_baseline.md)
- MalBehavD-V1 Audit (CP 1): [findings/cp1_malbehavd_audit.md](findings/cp1_malbehavd_audit.md)
- Prototype Benchmarks (CP 2): [findings/cp2_prototype_benchmarks.md](findings/cp2_prototype_benchmarks.md)
- Prefix Sweep & Robustness (CP 3): [findings/cp3_prefix_sweep_and_robustness.md](findings/cp3_prefix_sweep_and_robustness.md)
- WinMET Audit & Zero-Day Splits (CP 4): [findings/cp4_winmet_audit_and_slicing.md](findings/cp4_winmet_audit_and_slicing.md)
- WinMET Zero-Day Benchmarks (CP 5): [findings/cp5_winmet_zeroday_benchmarks.md](findings/cp5_winmet_zeroday_benchmarks.md)
- **Final Report (`v1.0`, CP 0–6):** [findings/FINAL_REPORT.md](findings/FINAL_REPORT.md)
- Tutorial 05 (Time/Cat Fusion & Calibration): [docs/tutorials/05_time_fusion_and_ensemble_calibration.md](docs/tutorials/05_time_fusion_and_ensemble_calibration.md)
- Optional Kaggle T4 GPU Notebook (CP 5): [kaggle_etl/WinMET_CP5_T4_Training.ipynb](kaggle_etl/WinMET_CP5_T4_Training.ipynb)

## Citations & License
- RansoGuard methodology inspired by Cen et al., *Computers & Security* (2025).
- WinMET dataset (Raducu et al., 2025, Zenodo `16414116`, GNU GPL-3.0) — raw archives are never stored in this repository.
