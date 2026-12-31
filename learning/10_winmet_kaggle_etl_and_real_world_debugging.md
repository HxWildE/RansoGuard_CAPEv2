# 10 — Crushing 750 GB WinMET on Free Cloud CPU (Real-World Debugging War Story!)

Between Checkpoint 3 and Checkpoint 4, we engineered a production cloud ETL pipeline (`kaggle_etl/`) that compressed **~750 GB of raw CAPEv2 JSON archives down to `34.38 MiB` (`>21,000×` smaller!)** — with **`30,603 / 30,603` rows recovered, `0` corrupt reports, and `0.0` GPU hours used**.

Along the way, we hit **four real-world data engineering lessons** you will encounter again and again in industry!

---

## 1. Lesson #1 — Never Trust Assumed JSON Schemas (`0 rows` Crash)

Our first Kaggle run downloaded `WinMET_volume_1.7z` for **55 minutes** and then crashed with:
```text
Wrote /kaggle/working/winmet_manifest.csv (0 rows)
Matched 0 labeled reports (skipped 6,369 unlabeled).
```

**Why?** We assumed `{report_id: "lockbit"}`. In reality, the three Zenodo JSONs had *different* shapes:
- `avclass_report_to_label_mapping.json`: **inverted** `{family: {"n_reports": ..., "reports": [...]}}`
- `reports_consensus_label.json` (only `4.12 MiB`!): **exact flat map** with 3 integer summary keys + `{"<sha256>": {"avclass": ..., "cape": ...}}`!

**Two fixes we baked in:**
1. **Always inspect real metadata / tiny files directly** before launching multi-hour jobs. Downloading just the `4.12 MiB` consensus JSON took 5 seconds and gave us 100% certainty.
2. **Fail-fast guards everywhere:** `01_build_winmet_manifest.py` crashes if `len(rows) == 0`, `02_crush_winmet_volume.py` refuses to download any `.7z` if the manifest is empty, *and* prints `[cape-schema]` from the very first parsed report and aborts after batch 0 if `0` reports parse!

---

## 2. Lesson #2 — Substring Keywords Would Have Poisoned Our Dataset!

When we audited **every single label** inside the real `reports_consensus_label.json`, look at the false-positive disasters our old substring keyword matcher (`"tesla"`, `"snake"`, `"sage"`, `"cry"`) *would* have mislabeled as **ransomware (`label=1`)**:

| Real Family Name | Count | Actually Is… | False Substring That Would Have Matched |
| :--- | :---: | :--- | :--- |
| `Agenttesla` | **`1,206`** | Info-stealer! | `"tesla"` (from TeslaCrypt) |
| `Snakelogger` / `Snake` | **`365` / `150`** | Keylogger / stealer! | `"snake"` (from EKANS/Snake) |
| `Sagent` | `89` | Agent / downloader! | `"sage"` |
| `Cryxos` / `Crysan` / `Crypterx` | `100+` | Scamware / packers! | `"cry"` / `"crypt"` |

**If we hadn't audited the real label counts, over HALF of our `label=1` "ransomware" dataset would actually have been stealers and keyloggers!**  
Switching to an **exact verified ransomware allowlist** (`EXACT_RANSOMWARE_FAMILIES`) kept all stealers cleanly in `label=0`!

---

## 3. Lesson #3 — The Hidden `O(N²)` Trap Inside Solid `.7z` Archives

Originally, `02_crush_winmet_volume.py` ran `7z e -so archive member` **once per JSON file**.
- On a **non-solid** archive, jumping to 1 file is instant.
- On a **solid** LZMA2 `.7z` archive (which WinMET uses for maximum compression!), extracting 1 file requires decompressing the entire solid block from byte 0 — doing that 6,000 times turns minutes into **days (`O(N²)`)**!

**The fix:** `extract_batch_and_parse(..., batch_size=200)` extracts 200 matched JSONs in **one** sequential `7z` pass, reads each into RAM with `orjson`, **immediately calls `fpath.unlink()`**, and wipes the batch directory in `finally:` — **100× faster** while keeping peak scratch disk tiny!

*(Plus: because `WinMET_OneClick_CPU_ETL.ipynb` auto-fetches `01`, `02`, `03` straight from GitHub `main` on every run, you never even had to re-upload the notebook when we pushed fixes!)*

---

## 4. Lesson #4 — Understanding Your Real `winmet_lite.parquet` (`34.38 MiB`)

| Metric | Value | Why It Matters for CP 4–6 |
| :--- | :---: | :--- |
| Total rows (`sample_id` unique) | **`30,603`** | **`100%` recovery** across Vols 1–5 (`0` corrupt in Vol 5, `0` dups!) |
| Raw → Compressed size | `~750 GB` → **`34.38 MiB`** | **>21,000× compression** — fits comfortably in laptop RAM & Git/Kaggle! |
| **`label = 1` (Ransomware)** | **`926` (`38` families)** | **`stop` (`412`) + `virlock` (`329`) = `80%` of all positives!** |
| **`label = 0` (Non-Ransomware)** | **`29,677` (`1,132` families)** | These are **non-ransomware *malware*** (`redline`, `vbclone`, `berbew`, `agenttesla`, …), *not* benign desktop apps! |
| Positive class rate | **`3.03%` (`1 : 32`)** | Extreme realistic imbalance — **`PR-AUC`, `F1`, and `pos_weight` are mandatory!** Accuracy alone hits `97%` by guessing `0` forever! |
| Sequence length (median / P95 / max) | `2000 / 2000 / 2000` | Most raw WinMET traces exceed 2,000 calls — plenty of room to detect encryption onset in CP 4! |
| Trace duration (median / P95) | `10.08 s / 140.72 s` | Rich real `delta_t_seq` timing signal ready for CP 6 fusion! |

> [!WARNING]
> **Two Important Research Framing Points for Your Final Report**
> 1. **WinMET `label=0` is non-ransomware malware** (stealers/trojans/loaders), which is actually a *harder, cleaner* behavioral distinction than ransomware vs. Notepad — state this clearly so readers know you're separating **ransomware vs. other malware**!
> 2. **Family skew (`stop` + `virlock` = 80%):** In CP 4 we will design balanced **Family-Disjoint (`StratifiedGroupKFold`)** splits and track **both** overall metrics *and* **per-family recall** across unseen families!
