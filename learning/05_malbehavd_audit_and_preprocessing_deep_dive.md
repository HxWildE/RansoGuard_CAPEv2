# 05 — MalBehavD-V1 Real Data Audit, Repeat Collapsing & Dynamic Padding

Never feed a downloaded dataset straight into `model.fit()`! Every real dataset hides quirks. In **Checkpoint 1**, spending 5 minutes inspecting `MalBehavD-V1-dataset.csv` uncovered **four major discoveries** that directly shaped our pipeline.

---

## 1. Four Real-World Surprises Inside `MalBehavD-V1-dataset.csv`

### Surprise #1: Hidden API Calls in `Unnamed: 155..176`
The CSV header counts APIs from `'0'` up to `'152'`, then abruptly shows `Unnamed: 155` through `Unnamed: 176`.
- A naive script selecting columns `['0'..'152']` would silently chop off **22 real API tokens** (and skew max trace length from `175` down to `153`)!
- Fix: read **all** columns `raw.columns[2:]` and filter out `NaN`/blank cells.

### Surprise #2: Duplicate `sha256` Hashes (`27` Extra Rows!)
- Raw CSV rows: **`2,570`**
- Unique `sha256` binary hashes: **`2,543`** (`53` rows share `26` hashes; `0` label conflicts)
- **Wildest detail:** Of those `26` duplicate binaries, **`11` produced slightly *different* API sequences across sandbox re-runs!** (Real sandboxes are slightly non-deterministic due to OS thread scheduling, network timing, and timers.)
- **Why we dropped them:** If the exact same malware binary sits in *both* train and validation folds, the model gets free points for recognizing it — classic **train-val leakage**.
- **Our tie-breaking rule in [download_malbehavd.py](../src/data/download_malbehavd.py):** Keep the **longest** trace for each duplicate `sha256` (maximizes behavioral signal), breaking ties deterministically by earliest original row index.

### Surprise #3: `949` Exact Duplicate `api_seq` Rows!
After deduplicating by `sha256`, we checked how many *unique API sequences* actually exist:
- Total unique binaries: **`2,543`**
- Unique `api_seq` strings: **`1,594`**
- Duplicate-sequence groups (`count > 1`): **`179` groups**, containing **`1,128` rows** (`949` extra duplicate traces!)
- Label-ambiguous groups (same exact trace labeled `0` AND `1`!): **`1` group**

**What does this mean for a mid-level ML engineer?**  
Different binaries (e.g., two packed droppers or two standard C++ installers) sometimes emit the *exact same* short startup sequence inside a sandbox!
- In standard **Stratified 5-Fold CV**, two *different* `sha256`s with the *exact same* `api_seq` can land in train and val.
- **Result:** Any model can memorize that exact trace string and look slightly *more* accurate than it truly is on unseen traces!
- That is why for Checkpoint 2 we recommended adding a **deduplicated-sequence sensitivity check** alongside standard Stratified 5-Fold CV.

### Surprise #4: Pre-Collapsed Upstream (`0.0%` Reduction)
When we ran `collapse_consecutive_repeats(..., max_repeat_cap=2)` on `MalBehavD-V1`:
- `total_raw_tokens = 109,910`
- `total_collapsed_tokens = 109,910` (`0.0%` removed, `max rep_seq = 1`)

That wasn't a bug — it **proved** the `MalBehavD-V1` authors already removed consecutive duplicates before publishing! On raw **WinMET** CAPEv2 traces (CP 3–4), tight loops like 200 back-to-back `NtReadFile` calls *are* still present, and our collapser will compress them dramatically.

---

## 2. Reading Sequence Length Quantiles (Mean vs. Median vs. P95)

| Subset | Count | Mean | Median (P50) | Min | P95 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall | `2,543` | `43.22` | `37.0` | `2` | `101.0` | `175` |
| Benign (`0`) | `1,276` | `43.53` | `38.5` | `4` | `110.0` | `153` |
| Malware (`1`) | `1,267` | `42.91` | `32.0` | `2` | `96.0` | `175` |

**Why check *quantiles* instead of just mean?**
1. **Right skew:** Mean (`43.2`) > Median (`37.0`) because a few long traces (`126..175`) pull the mean up.
2. **Choosing `max_seq_len=150`:** Setting `max_seq_len` to `150` covers **>99%** of traces without padding every batch of typical length-37 traces out to 175!
3. **Checking length as a shortcut leak:** Notice benign (`43.5`) and malware (`42.9`) have almost *identical* mean lengths (malware median is slightly *shorter* — `32` vs `38.5`, often because malware crashes or exits early in sandboxes!). Checking class-wise length prevents fooling yourself with a model that just classifies *"short = malware"*.

---

## 3. Lossless Consecutive Repeat Collapsing (Worked Example)

Suppose raw WinMET gives this trace (with `max_repeat_cap = 2`):

```text
api_seq:     [A,   B,   B,   B,   B,   C,   C,   A  ]
delta_t_seq: [0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 0.5]   (total time = 5.0 s)
cat_seq:     [file,reg, reg, reg, reg, net, net, file]
```

Walk through [src/data/preprocess.py](../src/data/preprocess.py) step by step:
1. Run `A` (`len=1 <= 2`): emit `A`, `dt=0.1`, `cat=file`, `rep=1`.
2. Run `B` (`len=4 > 2`): keep first `cap - 1 = 1` normally (`B`, `dt=0.2`, `rep=1`), then merge the remaining `3` calls into the 2nd token: `B`, `dt=0.3+0.4+0.5 = 1.2`, `cat=reg`, `rep=3`!
3. Run `C` (`len=2 <= 2`): emit both normally (`rep=1`, `rep=1`).
4. Run `A` (`len=1 <= 2`): emit normally (`rep=1`).

Output:
```text
api_seq:     [A,   B,   B,   C,   C,   A  ]   (8 -> 6 tokens)
delta_t_seq: [0.1, 0.2, 1.2, 1.0, 2.0, 0.5]   (sum = 5.0 s  — EXACT!)
rep_seq:     [1,   1,   3,   1,   1,   1  ]   (sum = 8      — EXACT!)
```

**Why keep `max_repeat_cap=2` instead of `1`?**  
Seeing `B, B` preserves the *transition signal* ("this API repeated consecutively") for the RNN, while capping prevents 500 identical `NtReadFile` calls from drowning out the rest of the sequence.

---

## 4. Dynamic Batch Padding & Boolean Masks (`src/data/dataset.py`)

Neural networks run on **rectangular tensors** of shape `(batch_size, seq_len)`, yet API traces vary from length `2` to `175`!

**Bad approach:** Pad *every* sample in the entire dataset to `max_seq_len = 150`. Wastes ~70% of GPU compute running RNN steps on fake `<PAD>` tokens!

**Good approach (`collate_padded_traces`):** Pad each mini-batch **only to the longest sequence in that batch** (dynamic padding):

```text
Batch of 3 traces (lengths 5, 3, 2) -> padded to width 5:
tokens: [[42, 19,  7, 88, 12],     mask: [[T, T, T, T, T],
         [15, 22,  9,  0,  0],            [T, T, T, F, F],
         [ 4, 11,  0,  0,  0]]            [T, T, F, F, F]]
                      ^ ^
                   PAD_ID = 0             mask = False!
```

In Checkpoint 2, our BiGRU uses `pack_padded_sequence` (skips fake `<PAD>` steps entirely) and our Masked Self-Attention sets attention logits where `mask == False` to `-inf`, forcing exact **`0.0` attention weight** on `<PAD>` tokens!
