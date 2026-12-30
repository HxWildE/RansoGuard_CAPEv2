# 3-Step Kaggle CPU Quickstart (Zero Copy-Paste Scripts!)

You only need **ONE file**: [WinMET_OneClick_CPU_ETL.ipynb](WinMET_OneClick_CPU_ETL.ipynb).

1. **Import notebook on Kaggle:** Create New Notebook → **File → Import Notebook** → upload `kaggle_etl/WinMET_OneClick_CPU_ETL.ipynb`.
2. **Click Run:** Right sidebar → **Accelerator: `None` (CPU)**, **Internet: `ON`** → **Save Version → Save & Run All (Commit)**. Close your laptop!  
   *(Optional sanity check: change `DRY_RUN = 20` and `VOLUMES = [1]` first if you want to peek at 20 rows in ~2 minutes.)*
3. **Hand back to Antigravity:** Download **`winmet_lite.parquet`** from the finished notebook's **Output** tab, put it at `data/processed/winmet_lite.parquet`, and just type **`CP 4`**.

*(Advanced: each underlying `.py` script can still be run standalone via CLI — `02_crush_winmet_volume.py` now defaults to fast `--batch-size 200` with immediate per-file deletion and automatic resume if a shard already exists.)*
