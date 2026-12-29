# 01 — Ransomware Detection, Dynamic Analysis & The RansoGuard Idea

If you already know basic ML (`train/test split`, classification, accuracy, neural nets), this chapter bridges the gap into **cybersecurity ML** — specifically *why* ransomware detection is harder (and more interesting) than classifying cats vs. dogs or spam emails.

---

## 1. Static vs. Dynamic Analysis

Security systems inspect suspicious Windows executables (`.exe` / `.dll`) in two main ways:

| Approach | What It Looks At | Strengths | Fatal Weakness Against Modern Ransomware |
| :--- | :--- | :--- | :--- |
| **Static analysis** | Bytes, strings, PE headers, imported DLL table *without running the file* | Milliseconds; safe (never executes malware) | Easily fooled by **packers, encryption, and obfuscation** — the file hides its real code until runtime |
| **Dynamic analysis** | Runs the file inside an isolated VM (**sandbox**, e.g. CAPEv2) and records every OS call it makes | Sees the **true behavior** even if the binary was packed or obfuscated | Slower (seconds to minutes) and produces noisy, variable-length event logs |

**RansoGuard_CAPEv2 is a dynamic behavioral detector.** It watches what a program *asks Windows to do* — creating files, changing registry keys, allocating executable memory, encrypting buffers, spawning child processes.

---

## 2. What Is a Windows API Call Sequence?

Programs on Windows cannot directly touch your SSD, network card, or registry. They have to politely ask the operating system kernel via **Windows APIs** (functions in DLLs like `ntdll.dll`, `kernel32.dll`, `advapi32.dll`, `user32.dll`):

```text
Benign Notepad-like app:
  GetSystemTimeAsFileTime -> CoInitializeEx -> DrawTextExW -> GetCursorPos -> ...

Ransomware-like app:
  CreateProcessInternalW -> RegCreateKeyExA -> RegSetValueExA -> NtCreateFile
  -> NtWriteFile -> CopyFileA -> CryptEncrypt -> NtDeleteFile -> ...
```

Think of an API sequence like **a sentence where each Windows API name is a word**.
- **Word presence** matters (`CopyFileA`, `CryptEncrypt`).
- **Word order** matters (`NtCreateFile` → `NtReadFile` → `CryptEncrypt` → `NtWriteFile` → `NtDeleteFile` looks completely different from a normal backup tool!).
- **Timing** matters (in WinMET: encrypting 200 files in 0.4 seconds vs. a human saving 2 docs in 30 seconds).
- **Repetition / bursts** matter (calling `NtReadFile` 500 times in a tight loop).

---

## 3. Why "Pre-Attack" (Early) Detection Matters

Here is the trap in half of published malware papers:

> A paper feeds a **100% completed** sandbox log into a deep learning model and brags about **99.5% accuracy**.  
> **Wait:** by the end of that log, the ransomware already encrypted the user's documents, deleted Volume Shadow Copies (`vssadmin delete shadows`), and opened `README_DECRYPT.txt`!

Detecting a fire *after* the house burned down is useless.

**RansoGuard** (Cen et al., *Computers & Security* 2025) asks the much harder, practically useful question:

> *Using only the **early prefix** of API calls (before encryption completes — ideally before the encryption burst even begins), how reliably can we raise an alarm without flooding analysts with false positives?*

```mermaid
flowchart LR
    A["Process Starts\n(Loader / DLLs)"] --> B["Pre-Attack Prep\n(Recon, Registry,\nProcess Spawning)"]
    B --> C["Encryption Onset!\n(Crypto burst /\nMass Write+Delete)"]
    C --> D["Damage Done\n(Ransom Note)"]
    style A fill:#e6f4ea,stroke:#2e7d32
    style B fill:#fff8e1,stroke:#f9a825
    style C fill:#fdecea,stroke:#c62828
    style D fill:#f3e5f5,stroke:#6a1b9a
```

- **CP 1–3 (`MalBehavD-V1`):** We test early-prefix curves at `L = [20, 40, 60, 80, 100, 150]` API calls.
- **CP 4–6 (`WinMET`):** We explicitly detect the **encryption-onset boundary** and slice ransomware traces *strictly prior* to encryption onset!

---

## 4. `MalBehavD-V1` vs. `WinMET` (Honest Comparison)

Why are we starting on a tiny 2.35 MB CSV instead of jumping straight into the 750 GB WinMET dataset? Because **debugging ML pipelines on 750 GB is painful and slow.** You validate every bug on a fast, clean prototype first, *then* scale.

| Property | `MalBehavD-V1` (CP 1–3 Prototype) | `WinMET` CAPEv2 (CP 4–6 Real Target) |
| :--- | :--- | :--- |
| Raw size | **2.35 MB** CSV | **~750 GB** unpacked `.7z` archives (crushed to `<400 MB` Parquet on Kaggle CPU) |
| Sample count (cleaned) | `2,543` unique binaries (`1,276` benign / `1,267` malware) | Tens of thousands of labeled sandbox reports (exact count audited at CP 4) |
| What is `label = 1`? | **General Windows malware** (trojans, droppers, ransomware mixed — *not* ransomware-only!) | **Explicitly labeled ransomware families** (via AVClass + CAPEv2 + consensus JSONs) |
| Has malware family labels? | No (`family = "malbehavd_unknown"`) | **Yes** — enables true **zero-day family-disjoint** evaluation |
| Has timestamps (`delta_t_seq`)? | No (zero-filled `0.0`) | **Yes** — enables temporal encoding `log(1 + delta_t)` |
| Has API categories (`cat_seq`)? | No (empty-filled `""`) | **Yes** (`crypto`, `file`, `registry`, `network`, …) |
| Consecutive repeats intact? | **No** (pre-collapsed upstream!) | **Yes** (real polling loops — our collapser saves huge space) |

> [!IMPORTANT]
> **Research honesty rule:** Never claim *"our model detects 95% of ransomware"* based on `MalBehavD-V1` alone! It is a **general-malware prototype** whose job is to prove our schema, anti-leakage tests, RNN attention mask, and evaluation harness are rock-solid before WinMET arrives.

---

## 5. Why Random Splits Lie About Malware (Zero-Day Discipline)

Suppose your training set contains 500 samples of **LockBit** and 500 samples of **Conti**.
- **Random 80/20 split:** Train gets 400 LockBit + 400 Conti; Test gets 100 LockBit + 100 Conti. A neural net can score 99% simply by memorizing LockBit's boilerplate startup string!
- **Family-Disjoint (`GroupKFold`) split:** Train sees Conti, Ryuk, WannaCry, etc. Test sees **only LockBit** — a family the model has *literally never seen*. That measures true **zero-day generalization** (detecting tomorrow's new ransomware gang).

Even on `MalBehavD-V1` (without family names), we already spotted a related trap: **`949` duplicate `api_seq` rows** across `2,543` unique binaries (covered in Chapter 05)!

---

## 6. Key Mental Model: Model Comparisons & Baselines

Before trusting a fancy deep learning model (BiGRU + Attention), a disciplined ML engineer always builds:
1. **Majority / Dummy Baseline:** Always predicts the most frequent class (~50% accuracy on balanced `MalBehavD-V1`). Sanity floor!
2. **Tabular / Bag-of-N-grams Baseline (XGBoost + TF-IDF 1–3 grams):** Knows *which* APIs and short 2–3 API pairs occur, but *not* long-range order across the whole trace.
3. **Sequence Model (RansoGuard BiGRU/BiLSTM + Masked Self-Attention):** Reads the entire ordered sequence and assigns learned importance weights to suspicious API calls.

If the BiGRU beats XGBoost (especially on early prefixes and unseen families), we have *scientific proof* that long-range sequence order adds real signal. If XGBoost ties or beats it, we learn something equally valuable — and ensembling both often wins!
