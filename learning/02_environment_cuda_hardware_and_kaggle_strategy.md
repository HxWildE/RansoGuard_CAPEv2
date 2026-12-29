# 02 — Python Environments, CUDA, Laptop GPU Safety & Kaggle Quota Strategy

Half of real ML engineering isn't math — it's fighting Python versions, CUDA drivers, GPU memory, and disk space without breaking your machine. In **Checkpoint 0**, our audit caught **four** real systems traps that trip up even experienced developers. Let's unpack every single one.

---

## 1. The System Python 3.14 Trap (and Why Virtual Environments Exist)

On your Acer Aspire 7 A715-79G, we found **four** different Python installs sitting around at the same time:
- `C:\Python314\python.exe` (Python `3.14.5` — default in PATH)
- `C:\Users\harsh\AppData\Local\Programs\Python\Python311\python.exe` (Python `3.11.7`)
- `C:\Users\harsh\anaconda3\python.exe` (Anaconda base)
- `C:\Users\harsh\Dropbox\pymain\python.exe` (incomplete/broken `enum` import)

If you just run `pip install torch` globally, you pollute whichever Python happens to be first in `PATH` and break other projects. A **virtual environment (`.venv`)** creates a self-contained folder with its own Python executable and `site-packages/`.

### The CUDA Wheel Matching Triangle
Every GPU PyTorch install requires **three versions** to agree:

```mermaid
flowchart TD
    A["NVIDIA Driver\n(Installed in Windows)\n537.53 → max CUDA 12.2"] --> B["PyTorch CUDA Wheel\n(Built inside .venv)\ntorch 2.5.1+cu121"]
    C["Python Version\n(Inside .venv)\nPython 3.11.7"] --> B
    D["GPU Architecture\nRTX 2050\nCompute Capability 8.6"] --> B
```

Here is what we caught on Day 1:
- **Default Python 3.14** had `torch 2.13.0+cpu` (`cuda=False` — it would silently train on CPU 10× slower!).
- When we checked PyTorch's wheel index for **Python 3.14**, *only* `cu126` existed — **no `cu121` or `cu124`!**
- **Why `cu126` wouldn't work safely here:** Your NVIDIA Driver `537.53` supports up to CUDA `12.2`.
- **The clean fix:** Build `.venv` using **Python 3.11.7**, which has official **`torch==2.5.1+cu121`** wheels matching Driver `537.53` natively — **zero Windows driver update needed!**

---

## 2. Understanding the ABI Mismatch (`pyarrow 27` vs. `numpy 1.26.4`)

During Checkpoint 0, `pip install` succeeded with **zero errors**, yet `pytest` immediately failed:

```text
ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4
```

**What happened?**  
Python packages like `numpy`, `pyarrow`, and `torch` are really fast **C/C++ libraries** wrapped in thin Python code. Those C/C++ binaries agree on an exact memory layout called an **ABI (Application Binary Interface)**.
- NumPy `2.0` changed parts of that binary layout compared to NumPy `1.x`.
- We pinned `numpy<2.0` (`1.26.4`) to stay rock-solid with `torch 2.5.1+cu121`.
- Unpinned `pyarrow` pulled `27.0.0`, which was compiled for NumPy `2.x`!
- Pinning `pyarrow>=16.0,<21.0` installed **`pyarrow 20.0.0`**, which speaks the NumPy `1.26.4` ABI cleanly.

**Lesson:** Always write an automated import smoke test (`test_core_packages_importable`)! `pip install` exiting `0` does *not* prove packages can import together.

---

## 3. RTX 2050 VRAM & Thermal Safety Anatomy

Here are your laptop's measured limits from Checkpoint 0:

| Resource | Total | Measured Usage (CP 0 Probe) | Safe Budget |
| :--- | :---: | :---: | :--- |
| CPU | Intel i5-13420H (8C / 12T) | Light | Strong for preprocessing & XGBoost `hist` |
| System RAM | `15.7 GB` | Light | Plenty for `<400 MB` Parquet |
| **GPU VRAM** | **`4,096 MiB`** (`3,714 MiB` free idle) | **`199.9 MiB` alloc / `288.0 MiB` reserved** | **Only 7.0% of VRAM!** |
| GPU Temp | Thermal cap ~87 °C | `50 °C` idle → **`62 °C`** after probe | Very cool & safe |
| GPU Power | Laptop TDP (~50 W) | `9.52 W` idle → `9.35 W` post-probe | Minimal draw |
| Disk `C:` | `475.67 GiB` | `51.08 GiB` free (`.venv` is `5.00 GiB`) | **Keep raw 750 GB WinMET off laptop!** |

### Three PyTorch Concepts Every Mid-Level ML Engineer Should Know
1. **`memory_allocated` vs. `memory_reserved`:**
   - *Allocated* (`199.9 MiB`) = bytes currently holding your model weights, gradients, and tensors.
   - *Reserved* (`288.0 MiB`) = bytes PyTorch's caching allocator requested from CUDA so it doesn't keep calling slow OS `cudaMalloc` every batch.
2. **Mixed Precision (`torch.amp.autocast('cuda')` + `GradScaler`):**
   - Runs matrix multiplications/RNN ops in **`fp16`** (2 bytes per number instead of 4 bytes in `fp32`), cutting VRAM nearly in half and tapping the RTX 2050's **Ampere Tensor Cores** (`CC 8.6`).
   - Why `GradScaler`? Tiny `fp16` gradients (like `1e-7`) can underflow to exact `0.0`. `GradScaler` multiplies the loss by a large scale factor before `.backward()`, then unscales gradients before `optimizer.step()`.
3. **Why `batch_size=32` + `grad_accum_steps=2` on WinMET?**
   - Longer sequences (`L=500`) increase activation memory linearly. Running two micro-batches of 32 and stepping the optimizer every 2nd micro-batch gives the **exact same effective batch size of 64** while cutting peak activation VRAM in half!
4. **Why the 10-step probe showed `1,225 ms/step`:**
   - The *first* forward/backward pass triggers **cuDNN kernel compilation & autotuning** (seconds of one-time overhead). Never time Step 0! Always run 1–2 warmup iterations before calling `time.perf_counter()` + `torch.cuda.synchronize()`.
   - Also why `torch.cuda.synchronize()`? CUDA launches GPU kernels **asynchronously** — without `synchronize()`, Python timers measure only how fast you *queued* the work, not how fast the GPU *finished* it!

---

## 4. Disk Space, `--no-cache-dir` & The OneDrive Trap

- **`pip install --no-cache-dir`:** `torch-2.5.1+cu121` alone is a **2.45 GB** `.whl` file. Without `--no-cache-dir`, `pip` keeps a duplicate copy inside `%LOCALAPPDATA%\pip\cache`, wasting 2.5–3 GB on a 512 GB SSD with ~51 GB free.
- **OneDrive Sync Trap:** Our repo lives under `OneDrive\Documents\Desktop\...`. Even though `.venv/` is in `.gitignore`, **Git ≠ OneDrive**! OneDrive still tries to scan, index, and upload the **5.00 GiB** of thousands of DLLs and `.pyc` files inside `.venv/`. That is why `pytest` took ~35–46 seconds cold.
  - **Best practice:** Between checkpoints, move the repo to a non-OneDrive path like `C:\dev\RansoGuard_CAPEv2` (or pause OneDrive syncing on that folder).

---

## 5. Kaggle CPU vs. GPU Quota Strategy (Official Best Practices)

From Kaggle's GPU Tips & Tricks guide, here are the exact rules we follow for WinMET (CP 3–6):

1. **Keep Accelerator = `None (CPU)` for ETL, EDA, and debugging.** Downloading Zenodo `.7z` archives, parsing JSON with `orjson`, writing Parquet, `pandas`, and `scikit-learn` do **NOT** use GPUs. Turning GPU ON during ETL burns your ~30 hrs/week quota for zero speedup!
2. **Use `"Quick Save"` for intermediate notebook saves.** Don't run `"Save & Run All"` just to checkpoint your code edits.
3. **Only enable GPU selectively for batch training.** Write/debug interactively on CPU, then choose **Save & Run All → Advanced Options → Run with GPU for this session** for multi-seed WinMET sweeps (CP 5).
4. **Cancel superseded commits immediately.** Launching a second `"Save & Run All"` while an older one runs burns **2× GPU quota simultaneously**.
5. **Explicitly stop interactive sessions** via the *Active Events* panel before closing your browser tab (otherwise idle sessions can stay alive up to 60 minutes).
6. **Token security:** NEVER put a Kaggle API token inside Git commits, `.py` files, or notebook cells. Use `~/.kaggle/kaggle.json` locally or **Kaggle Secrets** in the cloud.
