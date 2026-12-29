# Checkpoint 0 — Hardware, Environment & Safety Baseline Audit

**Date:** 2026-12-30  
**Host:** Acer Aspire 7 A715-79G  
**Repo / Branch:** `https://github.com/HxWildE/RansoGuard_CAPEv2.git` (`main`, linked cleanly after removing legacy `Ranso_Work_RanDS` working-tree files)

---

## 1. Hardware & Headroom Audit

| Component | Measured Value | Safety Assessment |
| :--- | :--- | :--- |
| CPU | 13th Gen Intel Core i5-13420H (8 cores / 12 threads) | Strong for preprocessing & XGBoost `hist` |
| System RAM | 15.7 GB | Plenty for MalBehavD-V1 & `<400 MB` WinMET Parquet |
| GPU | NVIDIA GeForce RTX 2050 (`CC 8.6`, Ampere) | Supported natively by `torch 2.5.1+cu121` |
| GPU VRAM | 4,096 MiB total (`3,714 MiB` free idle) | Safe with `batch_size=32–64` + AMP (`fp16`) |
| NVIDIA Driver | `537.53` (max CUDA `12.2`) | Exact match for `cu121` wheels (no driver update needed) |
| Disk (`C:`) | `51.08 GiB` free / `475.67 GiB` total | **Raw 750 GB WinMET must NEVER be downloaded locally** |
| `.venv` footprint | `5.00 GiB` (Python 3.11.7 + CUDA PyTorch + deps) | Installed with `--no-cache-dir` |

---

## 2. Verified `.venv` Software Stack

| Package | Version | Notes |
| :--- | :--- | :--- |
| Python | `3.11.7` | Isolated `.venv` (avoided default Python 3.14 CPU-only torch) |
| `torch` | `2.5.1+cu121` | `torch.cuda.is_available() == True`, CUDA `12.1` |
| `numpy` | `1.26.4` | Pinned `<2.0` for `torch 2.5.1` ABI compatibility |
| `pyarrow` | `20.0.0` | Pinned `<21.0` after catching `pyarrow 27` NumPy 2.0 requirement |
| `pandas` | `3.0.6` | Verified importable |
| `scikit-learn` | `1.9.1` | Verified importable |
| `xgboost` | `3.2.0` | Verified importable |
| `pyyaml` | `6.0.5` | Verified importable |
| `orjson` | `3.13.0` | Verified importable |
| `pytest` | `9.2.0` | `5/5` tests passing |

---

## 3. RTX 2050 BiGRU AMP Safety Probe

Probe configuration matching `configs/prototype_malbehavd.yaml`: 2-layer BiGRU (`embed_dim=64`, `hidden_dim=128`, `dropout=0.3`), `batch_size=64`, `seq_len=150`, `torch.amp.autocast('cuda')` + `GradScaler`, 10 forward+backward steps (no warmup):

| Metric | Measured Value | Limit / Headroom |
| :--- | :--- | :--- |
| Peak Allocated VRAM | `199.9 MiB` | `4.9%` of 4,096 MiB |
| Peak Reserved VRAM | `288.0 MiB` | `7.0%` of 4,096 MiB |
| Total Time (10 cold steps) | `12,255.9 ms` (`1,225.6 ms/step` incl. first cuDNN compile) | Steady-state measured at CP 2 |
| Idle / Post-Probe GPU Temp | `50 °C` -> `62 °C` | Safe laptop thermal range |
| Idle / Post-Probe GPU Power | `9.52 W` -> `9.35 W` | Well within laptop TDP |

---

## 4. Issues Caught & Risks Identified

1. **System Python 3.14 Trap:** Default `python` (`3.14.5`) had CPU-only `torch 2.13.0+cpu`, no `xgboost`, and no `cu121`/`cu124` wheels matching Driver `537.53`. Resolved cleanly with a dedicated Python 3.11 `.venv` using `torch==2.5.1+cu121`.
2. **PyArrow / NumPy ABI Clash:** `pip` initially pulled `pyarrow 27.0.0`, which raises `ImportError: pyarrow requires NumPy 2.0 or newer` against `numpy 1.26.4`. Caught by `tests/test_env_cuda.py::test_core_packages_importable` and fixed by pinning `pyarrow>=16.0,<21.0` (`20.0.0`) in `requirements.txt`.
3. **OneDrive Sync Risk:** This workspace sits inside `OneDrive\Documents\Desktop\...`. While `.venv/` is gitignored, OneDrive still indexes/syncs `.venv/` (`5.00 GiB` of DLLs/small files), which slowed `pip` extraction and uses cloud quota. Moving the repo outside OneDrive (e.g., `C:\dev\RansoGuard_CAPEv2`) or pausing OneDrive sync on `.venv/` is strongly recommended before heavy dataset work.
4. **Global Git Config Typo:** `~/.gitconfig` contains a duplicate `user.name==` entry overriding `HarshB`. Overridden locally via `git config --local user.name "HarshB"`.
5. **Cold Test Import Time:** `pytest` took `46.29s` mainly due to cold imports of `torch` + `xgboost` + `pyarrow` from OneDrive-backed `.venv`.

---

## 5. Verification

```text
pytest -v
tests/test_env_cuda.py::test_python_version PASSED                       [ 20%]
tests/test_env_cuda.py::test_core_packages_importable PASSED             [ 40%]
tests/test_env_cuda.py::test_cuda_available_and_safe_matmul PASSED       [ 60%]
tests/test_env_cuda.py::test_disk_headroom PASSED                        [ 80%]
tests/test_env_cuda.py::test_repo_scaffold_and_configs_valid PASSED      [100%]
5 passed in 46.29s
```
