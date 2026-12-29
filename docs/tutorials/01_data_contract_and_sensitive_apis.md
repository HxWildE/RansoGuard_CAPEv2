# Tutorial 01 — Unified Data Contract, Repeat Collapsing & Zero-Leakage Sensitive APIs

In Checkpoint 1, we built the entire data backbone that lets us develop quickly on `MalBehavD-V1` today and drop in compressed **WinMET** CAPEv2 traces at Checkpoint 4 with **zero model rewrites**.

---

## 1. Why One Strict Parquet Schema Matters

We enforce a single PyArrow contract in `src/data/schema.py`:

| Column | Arrow Type | Meaning | `MalBehavD-V1` Value | `WinMET` Value |
| :--- | :--- | :--- | :--- | :--- |
| `sample_id` | `string` (non-null, unique) | Binary SHA-256 or report ID | SHA-256 hash | CAPEv2 report ID |
| `family` | `string` (non-null) | Family name for zero-day splits | `"benign"` / `"malbehavd_unknown"` | `"lockbit"`, `"conti"`, `"benign"`, … |
| `label` | `int8` (`0` or `1`) | Binary target | `0` benign, `1` malware | `0` non-ransomware, `1` ransomware |
| `api_seq` | `list<string>` | Ordered Windows API calls | Cleaned, deduplicated trace | Pre-attack API trace |
| `delta_t_seq` | `list<float32>` | Elapsed time since previous kept call | Zero-filled (`0.0`) | Real CAPEv2 delta-time |
| `cat_seq` | `list<string>` | API subsystem category | Empty-filled (`""`) | `crypto`, `file`, `registry`, … |
| `rep_seq` | `list<int32>` | Consecutive repeat count absorbed | `>= 1` (`1` on pre-collapsed CSV) | True polling-loop count |

**Why Parquet with `zstd`?**  
It stores column types strictly (no silent CSV float-to-string bugs), compresses `MalBehavD-V1` from `2.35 MB` CSV down to **`195 KB`**, and reads nested `list<...>` columns straight into PyArrow/Pandas in milliseconds.

**Why validate per-row alignment?**  
If `len(api_seq) != len(delta_t_seq)` for even a single corrupted row, your temporal encoder silently shifts timestamps onto the wrong API call! `validate_dataframe()` and `validate_parquet()` fail loudly immediately.

---

## 2. Consecutive Duplicate Collapsing (and Why We Keep `rep_seq`)

In real CAPEv2 sandboxes (**WinMET**), malware often polls a handle or reads chunks in tight loops:

```text
Raw:  NtWriteFile, NtWriteFile, NtWriteFile, NtWriteFile, NtWriteFile
```

Without collapsing, a 500-token RNN window gets completely flooded by one repetitive loop and never sees the interesting behavior that happened *before* or *after*.

With `collapse_consecutive_repeats(..., max_repeat_cap=2)`:
- Keep at most **`2`** consecutive occurrences of the same API.
- Emit `rep_seq = [1, 4]` so `sum(rep_seq) == 5` (**lossless loop count**!).
- Sum the collapsed `delta_t_seq` values onto the final kept token (**lossless elapsed time**!).

**Interesting CP 1 finding:** On `MalBehavD-V1`, `collapse_reduction_pct` was **`0.0%`** (`max rep_seq == 1`). That proves `MalBehavD-V1`'s authors already stripped consecutive duplicates before publishing the CSV — and our test suite still guarantees the logic works when raw WinMET polling loops arrive!

---

## 3. Pre-Attack Sensitive API Selection (Zero Data Leakage!)

Inspired by **RansoGuard** (Cen et al., 2025), we don't blindly throw every noisy API token into the neural network. Inside `src/data/sensitive_apis.py`, we rank APIs using two complementary signals:

1. **Class-contrast TF-IDF** (`|mean_tfidf(label=1) - mean_tfidf(label=0)|`):
   - *TF* measures how prominent an API is inside a trace (`sublinear_tf=True` uses `1 + log(tf)` so repeated calls don't dominate).
   - *IDF* down-weights ubiquitous boilerplate like `NtClose` that appears in almost every Windows process.
2. **Mutual Information (`mutual_info_classif`)** on binary API presence:
   - Measures how much knowing *"did this API appear at least once?"* reduces uncertainty about whether the binary is malicious.

We normalize both to `[0, 1]` and combine them with `alpha = 0.5`:

$$\text{score}(\text{api}) = \alpha \cdot \widehat{|\mu_1(\text{api}) - \mu_0(\text{api})|} + (1 - \alpha) \cdot \widehat{\text{MI}}(\text{api}; y)$$

**The Golden Anti-Leakage Rule:**  
`SensitiveAPISelector.fit()` MUST be called **strictly on the training fold** of each CV split. Any unseen API appearing only in validation/test maps to `<UNK>` (`id=1`), and padding uses `<PAD>` (`id=0`). Our unit test `test_sensitive_api_selector_zero_leakage_and_determinism` proves unseen validation tokens never enter `vocab_`.

---

## 4. Two Subtle Real-World Quirks We Caught by Auditing Raw Data

1. **Duplicate `sha256` hashes (`27` extra rows):** Without deduplicating by binary hash (`2,570 -> 2,543`), the exact same malware sample can appear in both train and validation folds!
2. **Duplicate `api_seq` traces (`1,594` unique sequences across `2,543` binaries):** Almost 38% of rows share an exact identical API trace with another binary. We will keep this front-and-center during CP 2 benchmarking so we never confuse memorization with generalization.
3. **Why `IsDebuggerPresent` skewed *benign* (`404` vs `87`):** Standard Visual C++/CRT startup code calls `IsDebuggerPresent` on nearly every normal desktop executable! Never assume an API's *name* alone tells you its class — always inspect the actual empirical counts (`df_pos` vs `df_neg`).
