# Tutorial 02 — RansoGuard BiGRU, Masked Attention, Baselines & Why Dedup-Seq Matters

In Checkpoint 2, we built our first real neural detector (**RansoGuard BiGRU + Masked Self-Attention**) and tested it honestly against **Dummy** and **XGBoost API 1–3 N-gram** baselines on your RTX 2050.

---

## 1. Architecture Walkthrough (`src/models/ransoguard_rnn.py`)

```mermaid
flowchart LR
    T["API Token IDs\n(B, T)"] --> E["nn.Embedding\npadding_idx=0"]
    E --> D1["Dropout"]
    D1 --> P["pack_padded_sequence\n(skips PAD steps)"]
    P --> G["2-Layer BiGRU\n(forward + backward)"]
    G --> U["pad_packed_sequence\n(total_length=T)"]
    U --> A["Masked Additive Attention\n(PAD → -inf → exact 0.0)"]
    A --> D2["Dropout → Linear(2H, 1)"]
    D2 --> L["Raw Logit\n(BCEWithLogitsLoss)"]
```

### Why each layer is there
1. **`nn.Embedding(vocab_size, embed_dim, padding_idx=0)`:** Maps each integer API ID (`2..257`) to a dense learnable vector (`64` floats). `padding_idx=0` freezes `<PAD>` at all zeros so padding carries zero signal.
2. **Optional WinMET fusion hooks (ready for CP 6!):**
   - `delta_t` → `log1p(clamp(delta_t, min=0))` → `Linear(1, 8) + GELU`. Using `log(1 + Δt)` compresses huge gaps (`0.001 s` vs. `60 s`) into a smooth scale so gradients don't explode.
   - `cat_ids` → `nn.Embedding(num_categories, 16, padding_idx=0)`.
3. **`pack_padded_sequence` → 2-layer BiGRU → `pad_packed_sequence(..., total_length=max_len)`:**
   - Reading **bidirectionally** lets step $t$ see *both* what set up the call (e.g., `NtOpenFile` before `NtWriteFile`) and what happened next (e.g., `NtDeleteFile` after).
   - Packing ensures the backward GRU **never** reads fake `<PAD>` tokens into its hidden state!
4. **Masked Additive Attention (`MaskedAdditiveAttention`):**
   $$e_t = v^\top \tanh(W h_t + b), \qquad \alpha_t = \frac{\exp(e_t^{\text{masked}})}{\sum_j \exp(e_j^{\text{masked}})}, \qquad c = \sum_t \alpha_t h_t$$
   - Positions where `mask == False` get replaced with `torch.finfo(float32).min` (`≈ -3.4e38`) **in `float32`** (even under AMP `fp16`!) before `softmax`, then multiplied by `mask.float()` so `<PAD>` weight is **literally `0.0`**, never `1e-9` or `NaN`!
   - Bonus: $\alpha_t$ is **interpretable** — at Checkpoint 3 (`replay.py`), we'll print the exact API calls that triggered the alarm!
5. **`BCEWithLogitsLoss(pos_weight=n_neg / n_pos)`:**
   - Computes sigmoid + binary cross-entropy in one numerically stable log-sum-exp kernel (never do `sigmoid` → `BCELoss` manually!).
   - Computing `pos_weight` strictly from the **training fold** keeps the model calibrated under class imbalance (crucial for dedup-seq `29.8%` positive and for WinMET!).

---

## 2. Why We Benchmarked Against XGBoost API 1–3 N-grams

`src/models/xgb_ngram.py` turns each trace into a TF-IDF vector of unigrams (`A`), bigrams (`A -> B`), and trigrams (`A -> B -> C`), then trains gradient-boosted trees (`tree_method="hist"`).

Think about the tradeoff:
- **XGBoost N-grams:** Strong sample efficiency on **small datasets**, captures *exact* short local motifs (`CreateProcessInternalW -> NtWriteFile`), trains in `6–8 s/fold` on CPU, *cannot* model long-range dependencies or continuous timestamps cleanly.
- **RansoGuard BiGRU:** Captures arbitrary-distance context across the whole trace, natively fuses `log1p(Δt)` + `category` embeddings, yields per-call attention explanations — *but* needs more unique training traces to beat regularized trees!

---

## 3. Reading Security Metrics (Beyond Accuracy!)

- **Accuracy:** Can fool you on imbalanced data (on dedup-seq, a dumb model predicting "benign" for *everything* gets **`70.2%` accuracy** and `0%` recall!).
- **PR-AUC (Average Precision):** Much more informative than ROC-AUC when ransomware is rare — focuses strictly on precision vs. recall of the *positive* class.
- **`FPR@95%Recall`:** The SOC analyst metric. *"If I force the detector to catch 95% of all malware, what fraction of benign apps trigger a false alarm?"* Lower is dramatically better!

---

## 4. The Big Lesson From CP 2 Numbers

Look at what happened when we removed duplicate `api_seq` clones:

| Metric (BiGRU) | Full CV (`2,543`) | Dedup-Seq CV (`1,593`) | Change |
| :--- | :---: | :---: | :---: |
| F1 | `0.9626` | `0.8701` | **`-0.0925`** |
| PR-AUC | `0.9907` | `0.9457` | **`-0.0450`** |
| `FPR@95%Recall` | `0.0306` | `0.3005` | **`×9.8 worse!`** |

And notice who won each round:
- **Full (`2,543`):** BiGRU slightly edged XGBoost (`FPR@95`: **`3.1%`** vs `4.2%`).
- **Dedup-Seq (`1,593`):** XGBoost beat BiGRU (**`F1 0.896`** vs `0.870`, **`PR-AUC 0.955`** vs `0.946`) because `1,274` unique training traces is a small-data regime — *and* their errors differed on `64–70` samples, proving **both models see complementary signal!**

*(Bonus hardware win: your RTX 2050 peaked at only **`107 MiB` allocated VRAM** and **`64 °C`**, finishing each epoch in **`1.56–2.73 s`**.)*
