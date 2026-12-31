# Experiment Changelog

Chronological log of every checkpoint run, dataset version, hardware footprint, and key quantitative metric.

| Date | Checkpoint | Change / Experiment | Dataset | Key Result | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-30 | CP 0 | Repo bootstrap, legacy `Ranso_Work_RanDS` cleanup on `main`, Python 3.11 `torch==2.5.1+cu121` `.venv`, directory scaffold, YAML configs | — | `pytest 5/5 passed`; BiGRU AMP peak `199.9 MiB` alloc / `288.0 MiB` reserved, post-probe `62 °C` | Pinned `pyarrow<21` for NumPy `1.26.4` ABI; `51.08 GiB` free on `C:` |
| 2026-12-30 | CP 1 | MalBehavD-V1 download, SHA-256 dedup, unified Parquet (`195 KB`) + 50-row sample (`8.6 KB`), repeat collapsing, train-only TF-IDF+MI selector | MalBehavD-V1 (`2,543` rows) | `1,276` benign / `1,267` malware; `291` unique APIs; `vocab=258` (Fold 0 train) | Caught `27` dup `sha256` rows & `949` dup `api_seq` rows; pre-collapsed upstream (`0%` reduction) |
| 2026-12-30 | CP 2 | BiGRU + Masked Attention vs. Dummy & XGBoost 1–3 n-gram (Stratified 5-Fold + dedup-seq sensitivity) | MalBehavD-V1 (`2,543` / `1,593`) | Full: BiGRU Acc `0.9630`, F1 `0.9626`, FPR@95 `0.0306` vs XGB F1 `0.9618`, FPR@95 `0.0416`; Dedup: XGB F1 `0.8962` vs BiGRU `0.8701` | Peak VRAM `107 MiB` alloc / `368 MiB` res, `64 °C`; >80% of dup seqs were malware clones |
| 2026-12-30 | CP 3 | Early-prefix sweep (`L=20..150`), robustness (`5/10/15%` inject + `swap_w3`), replay CLI & Kaggle CPU WinMET ETL kit | MalBehavD-V1 (`2,543`) + mock CAPEv2 | `L=20`: BiGRU F1 `0.8802` vs XGB `0.8437` (`-11.7pp` FPR@95); `swap_w3`: BiGRU `-0.0053` F1 vs XGB `-0.0244` | Replay triggered at call `#8/24` (`33.3%`, `p=0.9901`); GPU `53 °C`, `5.19 W` |
| 2026-12-31 | CP 4 | WinMET-Lite full audit (`30,603` rows, `50M` tokens), pre-encryption onset slicer & balanced family-disjoint 5-fold splits | WinMET-Lite (`34.38 MiB`) | `926` pos (`38` fams) / `29,677` neg (`1,132` fams); `22.87%` loop collapse; `0` family overlap verified; `pytest 25/25` | `BCryptEncrypt` >1,400× enriched; max `dt` outlier `26.7M s` caught; `90.2%` pre-onset in first `2,000` calls |
