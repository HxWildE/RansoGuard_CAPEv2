# 11 — Self-Check Quiz (CP 2, CP 3 & WinMET ETL) + Roadmap to v1.0

Test yourself on everything new from **Checkpoints 2, 3, and the WinMET Cloud ETL** — then see exactly what remains to finish **RansoGuard_CAPEv2 v1.0**!

---

## Part 1 — 10 Self-Check Questions

### Q1. Why does a backward GRU produce wrong hidden states if you skip `pack_padded_sequence`?
<details><summary>Show Answer</summary>
Because `<PAD>` tokens sit at the end of shorter sequences, a backward GRU without packing reads fake `<PAD>` tokens *first* before seeing the real end of the sequence, polluting its hidden state and wasting GPU compute.
</details>

### Q2. Why does `MaskedAdditiveAttention` cast attention energies to `float32` before applying `-inf` and `softmax`?
<details><summary>Show Answer</summary>
Under AMP (`fp16`), huge negative numbers like `-1e9` overflow to `-inf` or cause `NaN` gradients. Casting to `float32`, masking with `torch.finfo(float32).min`, running `softmax`, and multiplying by `mask.float()` guarantees numerically stable gradients and **exact `0.0`** weight on every `<PAD>` token.
</details>

### Q3. Why did `FPR@95%Recall` jump from `3.1%` to `30.1%` on our `dedup-seq` check?
<details><summary>Show Answer</summary>
Over 80% of duplicate `api_seq` rows in `MalBehavD-V1` were **malware clones** (`1,267 → 474` unique malware vs. `1,276 → 1,119` unique benign). Once clones could no longer sit in both train and validation, the model had to generalize to genuinely unseen traces instead of memorizing repeated strings.
</details>

### Q4. On `MalBehavD-V1` full traces, BiGRU and XGBoost tied (`0.9626` vs `0.9618` F1). So why did Checkpoint 3 prove the BiGRU still adds huge value?
<details><summary>Show Answer</summary>
Two reasons: (1) At early prefix `L = 20`, BiGRU beat XGBoost by **`+3.65 pp` F1** and **`-11.7 pp` lower `FPR@95%Recall`** because dense embeddings generalize better when exact bigrams/trigrams are scarce; (2) Under local reordering (`swap_w3`), XGBoost lost **`4.6×` more F1** (`-0.0244` vs `-0.0053`)!
</details>

### Q5. Why did XGBoost slightly beat BiGRU under heavy `15%` benign junk injection?
<details><summary>Show Answer</summary>
TF-IDF automatically assigns very low IDF weights to common benign APIs (`NtClose`, etc.), dampening their effect naturally. That complementarity (BiGRU beats swaps & early prefixes; XGBoost dampens common junk) is why ensembling both at CP 6 is so effective.
</details>

### Q6. In `replay.py`, why use `confirm_steps = 2` instead of triggering on the first step with `p >= 0.5`?
<details><summary>Show Answer</summary>
Requiring 2 consecutive steps above threshold suppresses single-call false spikes on benign programs while adding only 1 API call of latency.
</details>

### Q7. Why did `01_build_winmet_manifest.py` originally output `0 rows` — and what false-positive disaster did our real JSON audit prevent?
<details><summary>Show Answer</summary>
The real `reports_consensus_label.json` contains 3 integer summary keys + `{sha256: {"avclass": ..., "cape": ...}}` dicts (not flat `{id: "family"}` strings). Auditing the real labels also caught substring false positives like `Agenttesla` (`1,206`), `Snakelogger` (`365`), `Snake` (`150`), `Sagent`, and `Cryxos` that would have wrongly landed in `label = 1`!
</details>

### Q8. Why is spawning `7z e -so` once per file terrible on a solid `.7z` archive, and how did we fix it?
<details><summary>Show Answer</summary>
Decompressing individual files out of a solid LZMA2 `.7z` block restarts from byte 0 each time (`O(N²)`). Extracting matched files in batches of `200`, parsing into RAM with `orjson`, and calling `unlink()` immediately reduces passes by `200×` while keeping scratch disk tiny.
</details>

### Q9. On `winmet_lite.parquet`, why is Accuracy a *terrible* primary metric?
<details><summary>Show Answer</summary>
Only **`926 / 30,603` (`3.03%`)** rows are ransomware! A completely useless model that predicts `0` for every single sample gets **`96.97%` Accuracy** and **`0%` Recall**. We must rely on **PR-AUC, F1, Recall, per-family Recall, and `FPR@95%Recall`**.
</details>

### Q10. Why didn't you have to re-upload `WinMET_OneClick_CPU_ETL.ipynb` after we fixed `01_build_winmet_manifest.py`?
<details><summary>Show Answer</summary>
Because Cell 1 of the notebook dynamically downloads the latest `01`, `02`, and `03` `.py` files straight from your GitHub `main` branch via `raw.githubusercontent.com` at runtime!
</details>

---

## Part 2 — Where We Are & Remaining Roadmap to v1.0

```mermaid
flowchart LR
    C0["CP 0 ✅\nEnv & CUDA"] --> C1["CP 1 ✅\nSchema & APIs"]
    C1 --> C2["CP 2 ✅\nBiGRU vs XGB"]
    C2 --> C3["CP 3 ✅\nPrefix, Robust &\nKaggle ETL"]
    C3 --> C4["CP 4 ⏭ NEXT\nWinMET Audit,\nPre-Attack Slice &\nZero-Day Splits"]
    C4 --> C5["CP 5\nWinMET Zero-Day\nBenchmarks\n(+ Kaggle T4)"]
    C5 --> C6["CP 6\nTime+Cat Fusion,\nEnsemble & Final\nReport (v1.0!)"]
    style C0 fill:#d4edda,stroke:#155724
    style C1 fill:#d4edda,stroke:#155724
    style C2 fill:#d4edda,stroke:#155724
    style C3 fill:#d4edda,stroke:#155724
    style C4 fill:#fff3cd,stroke:#856404
    style C5 fill:#e2e3e5,stroke:#6c757d
    style C6 fill:#e2e3e5,stroke:#6c757d
```

- **What's left is the exciting payoff (only 3 checkpoints!):**
  - **CP 4:** Audit all `30,603` real WinMET traces (crypto/file/shadow-copy API prevalence, category vocabulary, `delta_t` distributions), build the **pre-encryption onset slicer** (strictly before crypto/mass-write bursts!), and lock deterministic **Family-Disjoint `GroupKFold` + unseen-family holdout** splits (verified zero overlap in `tests/`!).
  - **CP 5:** Benchmark RansoGuard BiGRU/BiLSTM vs. Dummy & XGBoost on **real WinMET zero-day splits** across `L ∈ [50, 100, 200, 300, 500]` (plus generate a clean **Kaggle T4 GPU** notebook script for multi-seed sweeps so your laptop stays cool!).
  - **CP 6:** Turn ON `log1p(delta_t)` temporal encoding + API `category` embeddings, build the **calibrated BiGRU + XGBoost ensemble**, run family-level FN/FP error analysis & junk-API robustness stress tests, and write `findings/FINAL_REPORT.md` + `docs/tutorials/05_time_fusion_and_ensemble_calibration.md`!
