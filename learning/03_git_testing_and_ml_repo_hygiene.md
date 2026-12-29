# 03 — Git Workflows, `.gitignore`, `pyproject.toml` & ML Testing Hygiene

Good research code is reproducible, clean, and hard to break by accident. This chapter explains every engineering safeguard we set up across Checkpoints 0 and 1.

---

## 1. Git History Safety (No Force-Push Cleanup!)

At the start of Checkpoint 0, we discovered two surprises:
1. Local `origin` still pointed at the old URL `Ranso_Work_RanDS.git`.
2. The target repo `HxWildE/RansoGuard_CAPEv2.git` **already had commits on `origin/main`** (earlier `RansomSet` experiments, ending at `b2cfbc6`).

**How we handled it cleanly (instead of destructive `git push --force`):**
1. Updated the URL with `git remote set-url origin https://github.com/HxWildE/RansoGuard_CAPEv2.git`.
2. Fetched remote history safely with `git fetch origin`.
3. Checked out `main` tracking `origin/main` (`git checkout -B main origin/main`).
4. Removed the old folders with `git rm -rf ...` and committed the new layout as a normal forward commit (`352edd8`).

**Why this beats `git push --force`:**  
`main`'s working tree is 100% clean, **and** if you ever want to recover an old script from commit `b2cfbc6`, Git still has it safely in history!

### Bonus Catch: Duplicate `user.name` in `~/.gitconfig`
Your global Git config had *both* `user.name=HarshB` and a stray `user.name==`, so Git printed `=` as your author name! Because Git reads configs in priority order (`system` → `global` → `local`), we fixed it safely for this repo with:
```powershell
git config --local user.name "HarshB"
```
*(You can also clean up the stray `=` line in `C:\Users\harsh\.gitconfig` anytime.)*

---

## 2. How `.gitignore` Negation Rules Work

Look at these lines in [.gitignore](../.gitignore):

```gitignore
# Ignore raw & processed datasets, keep empty folder markers
data/raw/*
!data/raw/.gitkeep
data/processed/*
!data/processed/.gitkeep

# Explicitly keep the tiny 50-row CI/demo sample tracked
!data/sample/
!data/sample/**
```

- Why `data/raw/*` instead of `data/raw/`?  
  In Git, once you ignore a parent *directory* (`data/raw/`), Git stops looking inside it — so `!data/raw/.gitkeep` wouldn't work! Using `data/raw/*` ignores everything *inside* the folder while still allowing `!data/raw/.gitkeep` to keep the empty folder in GitHub.
- **How to verify `.gitignore` actually works before committing:**
  ```powershell
  git check-ignore -v data/raw/MalBehavD-V1-dataset.csv data/processed/malbehavd.parquet
  ```
  It prints the *exact* `.gitignore` line number matching each file!

---

## 3. Why `pytest.exe` Failed With `ModuleNotFoundError: No module named 'src'`

In CP 1, running `.venv\Scripts\pytest.exe -v` gave:
```text
ModuleNotFoundError: No module named 'src'
```
while `python -m pytest -v` would have worked!

**Why?**  
- `python -m pytest` automatically adds your current working directory (`.`) to `sys.path`.
- Standalone `pytest.exe` does **not** add `.` to `sys.path` unless configured.

**The clean, permanent fix — [pyproject.toml](../pyproject.toml):**
```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```
Now *every* test runner (`pytest`, `python -m pytest`, VS Code Test Explorer) finds `src.*` automatically.

---

## 4. What Makes a Good ML Unit Test (Invariant Testing)

Beginners write tests like *"check that function returns something without crashing."* In ML, silent bugs are far more dangerous than crashes — a model with a leaked vocabulary or shifted mask **runs happily and outputs 99% accuracy!**

Here are the **invariants** our CP 0 + CP 1 tests enforce (`9/9 passing`):

| Test File | Test Name | Silent Bug It Prevents |
| :--- | :--- | :--- |
| `test_env_cuda.py` | `test_core_packages_importable` | ABI mismatches (caught `pyarrow 27` vs. `numpy 1.26.4` immediately!) |
| `test_env_cuda.py` | `test_cuda_available_and_safe_matmul` | Silent CPU fallback, NaN/Inf GPU outputs, runaway VRAM allocation |
| `test_env_cuda.py` | `test_disk_headroom` | Running out of SSD space before realizing raw data grew huge |
| `test_data_pipeline.py` | `test_unified_parquet_and_sample_conform_to_schema` | Column drift, unexpected nulls, wrong label values, missing metadata fills |
| `test_data_pipeline.py` | `test_schema_rejects_misaligned_and_invalid_rows` | Proves our validator *actually catches* bad data instead of silently passing |
| `test_data_pipeline.py` | `test_collapse_consecutive_repeats_preserves_counts_and_time` | Losing loop counts (`sum(rep_seq) != len(raw)`) or elapsed duration (`sum(delta_t)`) |
| `test_data_pipeline.py` | `test_sensitive_api_selector_zero_leakage_and_determinism` | Validation/test tokens leaking into `vocab_`, or non-reproducible rankings |

**Notice the pattern:** Always test *negative cases* too (`pytest.raises(ValueError)`). If you never verify that a guard raises an error on bad input, you don't know if the guard works!
