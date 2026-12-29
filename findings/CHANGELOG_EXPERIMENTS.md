# Experiment Changelog

Chronological log of every checkpoint run, dataset version, hardware footprint, and key quantitative metric.

| Date | Checkpoint | Change / Experiment | Dataset | Key Result | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-30 | CP 0 | Repo bootstrap, legacy `Ranso_Work_RanDS` cleanup on `main`, Python 3.11 `torch==2.5.1+cu121` `.venv`, directory scaffold, YAML configs | — | `pytest 5/5 passed`; BiGRU AMP peak `199.9 MiB` alloc / `288.0 MiB` reserved, post-probe `62 °C` | Pinned `pyarrow<21` for NumPy `1.26.4` ABI; `51.08 GiB` free on `C:` |
| 2026-12-30 | CP 1 | MalBehavD-V1 download, SHA-256 dedup, unified Parquet (`195 KB`) + 50-row sample (`8.6 KB`), repeat collapsing, train-only TF-IDF+MI selector | MalBehavD-V1 (`2,543` rows) | `1,276` benign / `1,267` malware; `291` unique APIs; `vocab=258` (Fold 0 train) | Caught `27` dup `sha256` rows & `949` dup `api_seq` rows; pre-collapsed upstream (`0%` reduction) |
