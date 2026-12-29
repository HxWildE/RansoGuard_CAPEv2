# 07 — Self-Check Quiz, Mini Lab & Checkpoint 2 Preview

Take 10 minutes to test your understanding before jumping into **Checkpoint 2** tomorrow. Try answering each question in your head before clicking to expand!

---

## Part 1 — 12 Self-Check Questions

### Q1. Why can a 99.5% accuracy malware detector on full sandbox logs still be useless in production?
<details><summary>Show Answer</summary>
Because full logs include post-encryption actions (mass encryption, deleting shadow copies, dropping the ransom note). By the time the model fires, the user's files are already encrypted. Early/pre-attack detection forces the model to act on only the beginning of the trace.
</details>

### Q2. Why shouldn't we claim "95% ransomware detection" on `MalBehavD-V1`?
<details><summary>Show Answer</summary>
Two reasons: (1) In `MalBehavD-V1`, `label=1` is general Windows malware (not strictly ransomware families), and (2) it lacks family labels, timestamps, and API categories. It is our fast engineering prototype; real ransomware zero-day claims wait for **WinMET** (CP 4–6).
</details>

### Q3. Default Python `3.14.5` was installed on this Acer. Why did we create a Python `3.11.7` `.venv` instead?
<details><summary>Show Answer</summary>
Default Python 3.14 had CPU-only `torch 2.13.0+cpu` and only offered `cu126` wheels (requiring a newer NVIDIA driver than our `537.53`, which supports up to CUDA `12.2`). Python `3.11.7` provides official `torch==2.5.1+cu121` wheels matching Driver `537.53` natively with zero driver changes.
</details>

### Q4. `pip install` exited with code `0`, yet `import pyarrow` crashed. Why?
<details><summary>Show Answer</summary>
A **NumPy C-ABI mismatch**: we pinned `numpy<2.0` (`1.26.4`) for `torch 2.5.1`, while unpinned `pyarrow` resolved to `27.0.0` (compiled against NumPy `2.0+`). Pinning `pyarrow>=16.0,<21.0` (`20.0.0`) fixed it cleanly.
</details>

### Q5. In PyTorch CUDA profiling, what is the difference between `memory_allocated` and `memory_reserved` — and why call `torch.cuda.synchronize()` before stopping a timer?
<details><summary>Show Answer</summary>
`memory_allocated` is memory currently holding live tensors; `memory_reserved` is total memory held by PyTorch's caching allocator (always ≥ allocated). `torch.cuda.synchronize()` forces the CPU to wait until queued asynchronous GPU kernels actually finish, otherwise timers severely under-report runtime.
</details>

### Q6. Why should `data/raw/*` be in `.gitignore` instead of `data/raw/`?
<details><summary>Show Answer</summary>
If you ignore the parent directory `data/raw/`, Git skips traversing into it, so `!data/raw/.gitkeep` cannot un-ignore the placeholder file. `data/raw/*` ignores all contents while keeping negation rules working.
</details>

### Q7. Why did `collapse_consecutive_repeats` remove `0.0%` of tokens on `MalBehavD-V1`, and why do we still keep it?
<details><summary>Show Answer</summary>
`MalBehavD-V1` was already pre-collapsed upstream (`max rep_seq == 1`). We keep the collapser (and `rep_seq` + summed `delta_t_seq`) because raw **WinMET** CAPEv2 traces contain long repetitive polling loops that would otherwise flood a 500-token RNN window.
</details>

### Q8. What is the difference between the `27` duplicate `sha256` rows and the `949` duplicate `api_seq` rows we found?
<details><summary>Show Answer</summary>
Duplicate `sha256` rows are the **exact same executable binary** logged twice (we removed the 27 extras). Duplicate `api_seq` rows are **different binaries** that happened to produce the **exact same sequence of API names** — meaning standard Stratified CV can still place identical sequences in both train and validation, inflating apparent scores!
</details>

### Q9. Why does `SensitiveAPISelector` use `sublinear_tf=True` and `norm="l2"`?
<details><summary>Show Answer</summary>
`sublinear_tf=True` replaces raw count `tf` with `1 + ln(tf)` so repetitive calls don't linearly dominate. `norm="l2"` scales every trace vector to unit length so a long 150-call trace doesn't automatically outweigh a short 15-call trace.
</details>

### Q10. What are the minimum and maximum possible Mutual Information scores on a balanced 50/50 binary classification dataset (using natural log `ln`)?
<details><summary>Show Answer</summary>
Minimum is `0.0` nats (API occurrence tells you nothing about the label). Maximum is `ln(2) ≈ 0.693` nats (API occurrence perfectly predicts the label with zero remaining uncertainty).
</details>

### Q11. Why did `IsDebuggerPresent` rank as **benign-skewed** (`404` benign vs `87` malware) on `MalBehavD-V1`?
<details><summary>Show Answer</summary>
Legitimate desktop applications compiled with Visual Studio's standard C/C++ runtime (CRT) routinely call `IsDebuggerPresent` during startup boilerplate. Empirical counts beat guessing from API names alone!
</details>

### Q12. Why must `SensitiveAPISelector.fit()` run *inside* each CV fold instead of once before splitting?
<details><summary>Show Answer</summary>
Fitting TF-IDF, MI, and vocabulary on the full dataset leaks information about which APIs distinguish the validation/test split into the model's feature selection and vocabulary. Inside each fold, unseen validation tokens must map strictly to `<UNK>` (`id=1`).
</details>

---

## Part 2 — 3 Tiny Optional Hands-On Exercises (5 min each)

Run these from the repo root using `.venv\Scripts\python.exe`:

1. **Peek inside the tracked 50-row Parquet sample:**
   ```powershell
   .\.venv\Scripts\python.exe -c "import pandas as pd; df = pd.read_parquet('data/sample/malbehavd_sample.parquet'); print(df.dtypes); print(df[['sample_id','family','label']].head(5)); print('First trace len:', len(df['api_seq'].iloc[0]), df['api_seq'].iloc[0][:8])"
   ```
2. **Test the repeat collapser yourself:**
   ```powershell
   .\.venv\Scripts\python.exe -c "from src.data.preprocess import collapse_consecutive_repeats; print(collapse_consecutive_repeats(['NtOpenKey','NtWriteFile','NtWriteFile','NtWriteFile','NtWriteFile','NtClose'], max_repeat_cap=2))"
   ```
3. **Check live GPU memory & temperature anytime:**
   ```powershell
   nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu,power.draw --format=csv
   ```

---

## Part 3 — Preview of Tomorrow: Checkpoint 2

Tomorrow when we kick off **Checkpoint 2**, you will learn and build:

1. **Embeddings (`nn.Embedding`, `padding_idx=0`):** Turning integer API IDs (`2..257`) into dense learnable vectors where APIs with similar roles sit near each other.
2. **2-layer BiGRU / BiLSTM + `pack_padded_sequence`:** Reading a trace forward *and* backward while completely skipping `<PAD>` tokens.
3. **Masked Self-Attention:** Letting the model assign learned importance weights (exact `0.0` on `<PAD>`!) so critical calls like `CopyFileA` or `NtWriteFile` stand out — and later visualizing *why* an alarm fired!
4. **Class-weighted `BCEWithLogitsLoss(pos_weight=...)`:** Numerically stable binary loss ready for imbalanced WinMET families.
5. **Baselines:** Majority Dummy + **XGBoost on TF-IDF API 1–3 n-grams** (proving whether long-range sequence order beats short n-gram counts!).
6. **Security-first metrics:** Why **Accuracy** alone isn't enough — **Recall**, **Precision**, **F1**, **PR-AUC**, and **FPR@95%Recall** (how many benign apps trigger a false alarm when you demand catching 95% of threats!).
7. **Three new unit tests:** Exact `0.0` `<PAD>` attention weight & padding-length invariance, 1-batch overfit sanity test, and `seed=42` bit-for-bit determinism test!

Rest up — see you tomorrow for Checkpoint 2!
