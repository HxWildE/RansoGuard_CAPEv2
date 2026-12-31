# 08 — BiGRU, Masked Attention, Baselines & The Dedup-Seq Twist (Checkpoint 2)

In Checkpoint 2, we built our first real neural detector (`src/models/ransoguard_rnn.py`) and benchmarked it honestly against **Dummy** and **XGBoost API 1–3 n-gram** baselines (`src/models/xgb_ngram.py`) on your RTX 2050.

---

## 1. Why Every Layer in `RansoGuardRNN` Exists

```mermaid
flowchart LR
    X["Token IDs\n(B, T)"] --> E["nn.Embedding\npadding_idx=0"]
    E --> D1["Dropout"]
    D1 --> P["pack_padded_sequence\n(skips PAD tokens)"]
    P --> R["2-Layer BiGRU\n(forward + backward)"]
    R --> U["pad_packed_sequence\n(total_length=T)"]
    U --> A["MaskedAdditiveAttention\n(PAD → exact 0.0)"]
    A --> D2["Dropout → Linear(2H, 1)"]
    D2 --> O["Raw Logit\n(BCEWithLogitsLoss)"]
```

### A. Embeddings (`nn.Embedding(vocab_size, embed_dim, padding_idx=0)`)
Each API ID (`2..257`) becomes a learnable `64`-float vector (just like word embeddings in NLP!). APIs that behave similarly in malware (`RegCreateKeyExA`, `RegSetValueExA`) naturally drift closer together in vector space. Setting `padding_idx=0` freezes `<PAD>` at all zeros forever.

### B. `pack_padded_sequence` (Why Naive RNNs Leak Padding!)
Imagine a length-3 trace padded to length 10: `[A, B, C, <PAD>, <PAD>, ..., <PAD>]`.
- Without packing, a **backward GRU** reads **7 fake `<PAD>` tokens first** before ever reaching `C`! Those dummy steps corrupt its hidden state *and* waste GPU time.
- `pack_padded_sequence` tells PyTorch's cuDNN kernel the exact true lengths (`lengths.cpu()`), skipping every `<PAD>` completely!
- Afterward, `pad_packed_sequence(..., total_length=max_len)` restores the rectangular `(B, T, 2H)` tensor so attention works cleanly.

### C. Why **BiGRU** Instead of Vanilla RNN or BiLSTM?
- **Vanilla RNN:** Forgets early calls quickly (vanishing gradients).
- **GRU vs. LSTM:** Both use gating to remember long-range signals. GRU has **2 gates** (reset & update) instead of LSTM's 3 — fewer parameters, faster on small/medium datasets, less overfitting, and our class supports `rnn_type="lstm"` too so we can compare both anytime!
- **Bidirectional (`bidirectional=True`):** At call `t`, the representation combines what happened *before* `t` (setup) and *after* `t` (payoff) — doubling hidden width to `2H` (`256`).

### D. `MaskedAdditiveAttention` — Exact `0.0` Padding & `float32` Safety
$$e_t = v^\top \tanh(W h_t + b), \qquad \alpha_t = \frac{\exp(e_t^{\text{masked}})}{\sum_j \exp(e_j^{\text{masked}})}, \qquad c = \sum_t \alpha_t h_t$$

**Subtle AMP (`fp16`) bug we avoided:**  
In `fp16`, masking with `-1e9` overflows! So we cast `energy` to **`float32`**, mask `~mask` with `torch.finfo(float32).min`, compute `F.softmax(..., dim=1)`, and multiply by `mask.to(float32)`. Result: **exact `0.0`** weight on every `<PAD>` token — verified by `test_padding_mask_zero_weight_and_length_invariance`!

### E. `BCEWithLogitsLoss(pos_weight = n_neg / n_pos)`
Never apply `torch.sigmoid` followed by `BCELoss` — raw `log(0)` can explode to `NaN`. `BCEWithLogitsLoss` fuses both into one stable kernel, and computing `pos_weight` *strictly inside each training fold* automatically balances skewed classes (crucial for dedup-seq `29.8%` positive and **even more crucial** for WinMET's `3.03%` positive!).

---

## 2. Why We Always Benchmark XGBoost API 1–3 N-grams

`XGBNgramBaseline` converts each trace into TF-IDF counts of unigrams (`A`), bigrams (`A B`), and trigrams (`A B C`), then trains gradient-boosted trees (`tree_method="hist"`).
- **Strength:** Blazing fast (`6–8 s/fold` on CPU), strong regularization on small datasets, catches exact short API motifs.
- **Weakness:** Cannot see long-range order, continuous timestamps, or graceful fuzzy matches when calls reorder or traces are super short.

---

## 3. Security Metrics Explained (`src/eval/metrics.py`)

| Metric | Question It Answers | Why Accuracy Alone Fails |
| :--- | :--- | :--- |
| **Accuracy** | What % overall were right? | On dedup-seq (`70.2%` benign), predicting "benign" for *everything* gets `70.2%` Acc and **`0%` Recall**! |
| **Recall** | What % of real threats did we catch? | Missing ransomware costs encrypted files |
| **Precision** | When we fire an alarm, how often is it real? | Low precision causes alert fatigue |
| **F1** | Harmonic mean of Precision & Recall | Balanced single score under imbalance |
| **PR-AUC** | Area under Precision–Recall curve across all thresholds | Strictly focuses on the rare positive class (unlike ROC-AUC!) |
| **`FPR@95%Recall`** | When forced to catch **95%** of threats, what % of benign apps trigger false alarms? | The real-world SOC analyst pain metric (lower = dramatically better!) |

---

## 4. The Biggest Discovery of Checkpoint 2 (Our Actual Numbers!)

| Suite | Model | Acc | F1 | PR-AUC | `FPR@95%Recall` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Full (`2,543`, `50/50`) | Dummy | `0.5018` | `0.0000` | `0.4982` | `1.0000` |
| Full (`2,543`, `50/50`) | XGBoost 1–3 gram | `0.9622` | `0.9618` | **`0.9912`** | `0.0416` |
| Full (`2,543`, `50/50`) | **BiGRU + Attn** | **`0.9630`** | **`0.9626`** | `0.9907` | **`0.0306`** |
| Dedup-Seq (`1,593`, `30/70`) | Dummy | `0.7024` | `0.0000` | `0.2976` | `1.0000` |
| Dedup-Seq (`1,593`, `30/70`) | **XGBoost 1–3 gram** | **`0.9403`** | **`0.8962`** | **`0.9554`** | **`0.2244`** |
| Dedup-Seq (`1,593`, `30/70`) | BiGRU + Attn | `0.9253` | `0.8701` | `0.9457` | `0.3005` |

### Three Lessons Worth Remembering Forever
1. **Malware clones inflated apparent scores:** Dropping exact duplicate `api_seq` strings cut malware **`1,267 → 474` (`-62.6%`!)** while benign barely moved (`1,276 → 1,119`). Without clone overlap, **`FPR@95%Recall` jumped almost 10× (`3.1% → 30.1%`)!**
2. **Small-data bias/variance:** On `~1,274` unique train traces/fold, lower-variance **XGBoost beat BiGRU** (`+2.6 pp` F1). Deep RNNs shine when given more data, early prefixes, or rich timestamps!
3. **Ensemble diversity is real:** On full CV, BiGRU (`94` errors) and XGBoost (`96` errors) **disagreed on `64` samples** (`33` BiGRU-only wins + `31` XGB-only wins) — textbook signal that blending both at CP 6 will outperform either alone!
4. **RTX 2050 efficiency:** Peak VRAM was just **`107 MiB` allocated / `368 MiB` reserved** (`9%` of 4 GB), **`64 °C`**, **`1.56–2.73 s/epoch`**.
