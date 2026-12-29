# 06 — Zero-Leakage Feature Selection, TF-IDF Math & Mutual Information

This chapter teaches the core **ML math** behind [src/data/sensitive_apis.py](../src/data/sensitive_apis.py) from scratch, using worked numbers and our **actual Top 25 MalBehavD-V1 APIs**.

---

## 1. What Data Leakage Actually Is (and Why It's So Sneaky)

Most beginners only know the *obvious* leak: putting test rows inside `X_train`.  
In real ML projects, **subtle preprocessing leaks** are way more common:

```text
WRONG (Leaks!):
  1. Fit TF-IDF + Mutual Information + vocab on ALL 2,543 rows
  2. Split into 5 folds
  3. Train model on Fold 0 train, score on Fold 0 val
     -> The feature rankings ALREADY peeked at which APIs separate Fold 0 val!

RIGHT (Zero Leakage — What We Do):
  1. Split into 5 folds FIRST
  2. Inside Fold 0: fit SensitiveAPISelector strictly on train_idx (2,034 rows)
  3. Transform val_idx (509 rows) using ONLY that fitted vocab (unseen APIs -> <UNK>)
```

**Why does `test_sensitive_api_selector_zero_leakage_and_determinism` put `ZERO_DAY_TOKEN_X` in validation?**  
To mathematically *prove* that unseen validation tokens **never** enter `vocab_` and always map to `UNK_ID = 1`.

---

## 2. TF-IDF Derived Step by Step (With a Worked Example)

Normally `TfidfVectorizer` splits English text on spaces and lowercases words. For Windows API sequences:
- `CreateProcessInternalW` has exact case (`W` = wide Unicode, `A` = ANSI) — so `lowercase=False`!
- Our input is already a Python `list[str]`, not a sentence — so we pass `tokenizer=_identity_tokenizer`, `preprocessor=None`, `token_pattern=None`!

### Step A: Sublinear Term Frequency (`sublinear_tf=True`)
Suppose a trace calls `NtWriteFile` **10 times** (`tf = 10`). Raw `tf` would count it 10× louder than a trace that called it once. Sublinear TF dampens bursts:

$$\text{tf}_{\text{sub}}(t, d) = 1 + \ln(\text{count}(t, d)) \quad (\text{if count} > 0, \text{ else } 0)$$

- `count = 1` → $1 + \ln(1) = 1.00$
- `count = 10` → $1 + \ln(10) \approx 3.30$ (stronger, *not* 10× overwhelming!)

### Step B: Inverse Document Frequency (`IDF`)
Suppose there are $N = 100$ training traces:
- `NtClose` appears in `98` traces (`df = 98`): it's boilerplate!
- `CopyFileA` appears in `20` traces (`df = 20`): much more specific!

Using scikit-learn's smooth IDF:

$$\text{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$

- `NtClose`: $\ln(101 / 99) + 1 \approx \mathbf{1.02}$ (low weight — almost everyone calls it)
- `CopyFileA`: $\ln(101 / 21) + 1 \approx \mathbf{2.57}$ (high weight — selective!)

### Step C: L2 Row Normalization (`norm="l2"`)
Multiply $\text{tf}_{\text{sub}} \times \text{idf}$ for every API in trace $d$, then divide the vector by its Euclidean length $\|v\|_2 = \sqrt{\sum_i v_i^2}$.  
**Why?** So a long 150-API trace doesn't automatically have bigger TF-IDF numbers than a short 15-API trace!

### Step D: Class-Contrast TF-IDF Score
We compute the average L2-normalized TF-IDF vector across malware (`y=1`) and benign (`y=0`) **training** rows:

$$\Delta_{\text{signed}}(t) = \mu_1(t) - \mu_0(t)$$

- **Positive (`> 0`)** → skews **malware** (e.g. `CopyFileA`: `+0.125`)
- **Negative (`< 0`)** → skews **benign** (e.g. `SetUnhandledExceptionFilter`: `-0.114`)
- We rank by **$|\Delta_{\text{signed}}(t)|$** because *both* strong malware indicators **and** strong benign indicators help the classifier decide!

*(Also note `min_df=2`: ignores ultra-rare 1-off APIs that only occurred in a single training trace — prevents overfitting noise.)*

---

## 3. Mutual Information (MI) From Entropy — Plain English & Math

TF-IDF compares *average* weights. **Mutual Information** comes from information theory and asks:

> *"If I tell you whether a program called `CopyFileA` at least once (`X ∈ {0, 1}`), how many bits/nats of uncertainty about `is_malware` (`Y ∈ {0, 1}`) disappear?"*

Start with **Entropy** $H(Y)$ — a measure of uncertainty (in nats using $\ln$):
- On a balanced 50/50 dataset ($p_0 = 0.5, p_1 = 0.5$):
  $$H(Y) = -(0.5\ln 0.5 + 0.5\ln 0.5) = \ln 2 \approx \mathbf{0.693\text{ nats}}$$
- **If an API is useless** (called equally by 50% of benign and 50% of malware), knowing $X$ teaches you nothing → $H(Y|X) = 0.693$ → **$\text{MI} = 0.000$**.
- **If an API were a perfect oracle** (100% of malware calls it, 0% of benign), knowing $X$ kills *all* uncertainty → $H(Y|X) = 0$ → **$\text{MI} = 0.693$**!

Formally:

$$\text{MI}(X; Y) = H(Y) - H(Y \mid X) = \sum_{x \in \{0,1\}} \sum_{y \in \{0,1\}} P(x, y) \ln\!\left(\frac{P(x, y)}{P(x) P(y)}\right)$$

**Why pass binary presence `X_bin = (X_tfidf > 0)` with `discrete_features=True`?**  
Because discrete MI is **exact** (closed-form counts — no noisy k-NN estimation!), completely deterministic (`random_state=42`), and immune to trace-length distortion!

### Why Combine Normalized TF-IDF + Normalized MI (`alpha = 0.5`)?
Both metrics live on different numerical scales (`tfidf_abs_diff` peaks around `0.126`, while `mi_score` peaks around `0.252`). Dividing each by its own maximum puts both in `[0, 1]`, then:

$$\text{combined\_score}(t) = 0.5 \cdot \widehat{|\Delta_{\text{TF-IDF}}(t)|} + 0.5 \cdot \widehat{\text{MI}(t; Y)}$$

An API gets Rank #1 (`CreateProcessInternalW`, score `1.000`) when it ranks highest on **both** class contrast *and* mutual information!

---

## 4. Reading Our Actual Top 25 APIs Like a Security Engineer

Look closely at Fold 0's train-only table (`n = 2,034`, `vocab_size = 258` = `<PAD>` + `<UNK>` + top `256` APIs):

| API | DF (Malware) | DF (Benign) | Signed Diff | What It Means in Real Windows |
| :--- | :---: | :---: | :---: | :--- |
| `CreateProcessInternalW` | **`785`** | `106` | **`+0.126`** | Malware spawns child processes / shells / payloads |
| `NtWriteFile` | **`907`** | `248` | **`+0.112`** | Writing dropped payloads or overwritten/encrypted files |
| `CopyFileA` | **`487`** | **`3`** | **`+0.125`** | **162× more common in malware!** Classic dropper/self-replication behavior |
| `RegSetValueExA` / `RegCreateKeyExA` | `617` / `517` | `47` / `79` | `+0.119` / `+0.109` | Persistence (Run keys) & system config tampering |
| `NtProtectVirtualMemory` | `739` | `305` | `+0.095` | Changing memory permissions (`RW` → `RWX`/`RX`) — unpacking & shellcode injection! |
| `__exception__` | `280` | `67` | `+0.044` | Anti-analysis / intentional crashes / unhandled faults in packed malware |
| `SetUnhandledExceptionFilter` | `237` | **`756`** | **`-0.114`** | Standard C/C++ runtime (CRT) startup handler on normal GUI/desktop apps |
| `DrawTextExW` / `GetCursorPos` / `GetForegroundWindow` | low | high | negative | Normal user-facing desktop GUI programs (sandbox malware rarely renders UI!) |
| **`IsDebuggerPresent`** | `87` | **`404`** | **`-0.054`** | **WAIT — HUGE LESSON!** Sounds "malicious," yet **skews strongly benign** because Visual Studio's standard CRT startup calls it on almost every legitimate Windows app! |

> [!TIP]
> **Notice the `A` vs. `W` suffix clue too!**  
> Many malware APIs here end in `A` (`CopyFileA`, `RegSetValueExA`, `RegCreateKeyExA`, `GetSystemDirectoryA` — older ANSI APIs common in C/C++ malware stubs), while modern benign Windows desktop apps often call `W` (Unicode) APIs (`DrawTextExW`, `CreateActCtxW`, `FindResourceExW`). **Watch out in CP 4–6** whether real modern WinMET ransomware still follows that pattern!

---

## 5. Special Vocabulary IDs (`<PAD> = 0`, `<UNK> = 1`)

- **`PAD_ID = 0` (`<PAD>`):** Reserved exclusively for fake trailing positions added during batch padding. `nn.Embedding(..., padding_idx=0)` freezes its vector at all zeros.
- **`UNK_ID = 1` (`<UNK>`):** Used for any rare API dropped by `min_df` / `top_k` **or** any brand-new API seen only in validation/test (never seen during training).
- **IDs `2 .. K+1`:** The ranked sensitive APIs, sorted by `(-combined_score, api_name)` so ties break deterministically across every OS and run.
