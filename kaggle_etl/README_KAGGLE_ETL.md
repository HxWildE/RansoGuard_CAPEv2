# Kaggle CPU WinMET ETL Guide (`<400 MB` Parquet from ~750 GB Raw Archives)

> [!IMPORTANT]
> **Kaggle Quota Rule (Official GPU Tips & Tricks):**  
> Set **Accelerator = `None` (CPU)** and **Internet = `ON`** for ALL three scripts below!  
> Downloading, `7z` streaming, `orjson` parsing, and Parquet compression do **not** use GPUs — running them on CPU preserves 100% of your 30 hrs/week GPU quota for Checkpoint 5–6 training.
> - Use **Quick Save** while editing code.
> - Only use **Save & Run All** once your `--dry-run 20` test passes.
> - Stop idle interactive notebooks from **Active Events** before closing your browser tab.
> - Never hardcode your Kaggle API token inside notebooks or Git files!

---

## Step 1 — Build `winmet_manifest.csv` (~1 minute, ~56 MiB download)

In a Kaggle CPU notebook cell:
```bash
!pip install -q orjson pyarrow requests
!python 01_build_winmet_manifest.py --out-csv winmet_manifest.csv
```
Inspect the printed top ransomware & non-ransomware families, confirm label counts look clean, then save `winmet_manifest.csv` as a Kaggle Dataset (e.g. `winmet-manifest`).

---

## Step 2 — Dry-Run Test on 20 Reports First!

Install `p7zip-full`, then run a tiny dry-run on Volume 1 to verify JSON parsing & schema before committing hours of background CPU time:
```bash
!apt-get -qq update && apt-get -qq install -y p7zip-full
!python 02_crush_winmet_volume.py --volume 1 --manifest /kaggle/input/winmet-manifest/winmet_manifest.csv --dry-run 20 --out-parquet test_vol1.parquet
```
Verify `test_vol1.parquet` opens cleanly in PyArrow/Pandas and prints valid `api_seq`, `delta_t_seq`, `cat_seq`, and `rep_seq` arrays!

---

## Step 3 — Crush Volumes 1–5 in Background (`Save & Run All`)

Run ONE notebook (or 5 parallel **CPU** notebooks — 1 per volume!) using **Save & Run All** so you can close your laptop:
```bash
!python 02_crush_winmet_volume.py --volume 1 --manifest /kaggle/input/winmet-manifest/winmet_manifest.csv --out-parquet winmet_vol1.parquet
```
Repeat with `--volume 2`, `3`, `4`, `5`. Each script:
1. Downloads one `~2.4–2.5 GiB` `.7z` archive into `/tmp/`
2. Streams JSON members **one-by-one into RAM** (`7z e -so -pinfected` + `orjson`) — never unpacks the ~150 GB JSONs to disk!
3. Extracts sorted `(timestamp, pid, api, category)` from `behavior.processes[].calls[]`
4. Collapses tight polling loops (`max_repeat_cap=2`, lossless `rep_seq` + summed `delta_t_seq`)
5. Writes `winmet_vol{N}.parquet` (`zstd`) and **deletes the `.7z` immediately in `finally:`**

---

## Step 4 — Merge, Verify & Publish Dataset

Attach all 5 shards, then run:
```bash
!python 03_merge_and_verify_parquet.py \
  --shards winmet_vol1.parquet winmet_vol2.parquet winmet_vol3.parquet winmet_vol4.parquet winmet_vol5.parquet \
  --out-parquet winmet_lite.parquet \
  --out-card DATASET_CARD.md
```
Publish `winmet_lite.parquet` + `DATASET_CARD.md` as a **Public Kaggle Dataset** under **GNU GPL-3.0 (`gpl-3.0-or-later`)** citing Raducu et al. (2025, DOI `10.5281/zenodo.16414116`).

---

## Step 5 — Hand Off to Checkpoint 4

Download `winmet_lite.parquet` (`<400 MB`) and place it locally at:
```text
data/processed/winmet_lite.parquet
```
(Git ignores `data/processed/*` automatically.) Then tell Antigravity you're ready for **Checkpoint 4**!
