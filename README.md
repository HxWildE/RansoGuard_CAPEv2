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
| CP 2 | Prototype Benchmark | MalBehavD-V1 | Stratified 5-Fold | BiGRU / XGB N-gram | — | — | — | — | — | — | Pending |
| CP 3 | Prefix Sweep & Kaggle ETL | MalBehavD-V1 | Prefix `L=[20..150]` | BiGRU + Robustness | — | — | — | — | — | — | Pending |
| CP 4 | WinMET Pre-Attack Audit | WinMET-Lite | Family-Disjoint | Slicing & Splits | — | — | — | — | — | — | Pending |
| CP 5 | Zero-Day Benchmarks | WinMET-Lite | GroupKFold | BiGRU / XGB N-gram | — | — | — | — | — | — | Pending |
| CP 6 | Time/Cat Fusion & Ensemble | WinMET-Lite | GroupKFold | BiGRU+Time+Cat + XGB | — | — | — | — | — | — | Pending |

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
- Experiment Changelog: [findings/CHANGELOG_EXPERIMENTS.md](findings/CHANGELOG_EXPERIMENTS.md)
- Environment Audit (CP 0): [findings/cp0_env_baseline.md](findings/cp0_env_baseline.md)
- MalBehavD-V1 Audit (CP 1): [findings/cp1_malbehavd_audit.md](findings/cp1_malbehavd_audit.md)

## Citations & License
- RansoGuard methodology inspired by Cen et al., *Computers & Security* (2025).
- WinMET dataset (Raducu et al., 2025, Zenodo `16414116`, GNU GPL-3.0) — raw archives are never stored in this repository.
