# Structural Math Retrieval

Comparing SSMs (Mamba-2) vs. Transformers (RoBERTa, DeBERTa) as dense retrievers for mathematical content.

Core question: do SSMs encode mathematical *operation structure* better than transformer models?

---

## Table of Contents

1. [Models](#models)
2. [Step 1 - Data Processing](#step-1--data-processing)
   - [1.1 Parse ARQMath](#11-parse-arqmath)
   - [1.2 Tag frequency analysis](#12-tag-frequency-analysis)
   - [1.3 Build training triplets](#13-build-training-triplets)
   - [1.4 Tokenization analysis](#14-tokenization-analysis)
   - [1.5 Build Phase 2 diagnostic sets](#15-build-phase-2-diagnostic-sets)
3. [Step 2 - Training](#step-2--training)
   - [Pooling strategies](#pooling-strategies)
   - [2.1 RoBERTa](#21-roberta)
   - [2.2 DeBERTa](#22-deberta)
   - [2.3 Mamba-2](#23-mamba-2)
4. [Step 3 - Phase 1 Evaluation: Standard Retrieval Metrics](#step-3--phase-1-evaluation-standard-retrieval-metrics)
   - [3.1 Metrics](#31-metrics)
   - [3.2 RoBERTa](#32-roberta)
   - [3.3 DeBERTa](#33-deberta)
   - [3.4 Mamba-2](#34-mamba-2)
5. [Step 4 - Phase 2: Operation Clustering](#step-4--phase-2-evaluation-operational-similarity-analysis)
6. [Step 5 - Cross-model Comparison](#step-5--cross-model-comparison)
Numerical results, tables, and analysis are reported in the accompanying paper.

---

## Models

| Model | Params | Type | Pooling strategies |
|---|---|---|---|
| `roberta-base` | ~125M | Transformer encoder | cls, mean, last_token |
| `roberta-large` | ~304M | Transformer encoder | cls, mean, last_token |
| `microsoft/deberta-v3-large` | ~418M | Transformer encoder | cls, mean, last_token |
| `microsoft/deberta-v2-xxlarge` | ~1.5B | Transformer encoder | cls, mean, last_token |
| `state-spaces/mamba2-130m` | ~130M | State Space Model | mean, last_token |
| `state-spaces/mamba2-370m` | ~370M | State Space Model | mean, last_token |
| `state-spaces/mamba2-1.3b` | ~1.3B | State Space Model | mean, last_token |

Each pooling strategy is a separate training run for clean ablation. All models share the same InfoNCE contrastive loss, data pipeline, and evaluation metrics. RoBERTa and DeBERTa load tokenizer and weights from the same checkpoint; Mamba-2 checkpoints ship no tokenizer, so we pair them with `EleutherAI/gpt-neox-20b` (the tokenizer used to train Mamba on the Pile).

---

## Step 1 - Data Processing

The ARQMath-3 corpus (`Posts.V1.3.zip`) is downloaded directly from rit.edu, then five sub-steps run sequentially:

```bash
mkdir -p data/raw/arqmath data/processed results
wget https://www.cs.rit.edu/~dprl/ARQMath-backup/Collection/Posts.V1.3.zip -P data/raw/arqmath/
unzip -o data/raw/arqmath/Posts.V1.3.zip -d data/raw/arqmath/

python src/parse_arqmath.py
python src/inspect_data.py
python src/build_triplets.py
python src/tokenization_check.py
python src/build_diagnostic_set.py
```

---

### 1.1 Parse ARQMath

**Script:** `src/parse_arqmath.py`

Downloads `Posts.V1.3.xml` (~2.47M posts) from the ARQMath-3 collection and streams it through three filters:

- Score ≥ 0
- At least one LaTeX expression (detected from `<span class="math-container">`)
- Plain text length ≥ 50 characters

**Outputs:**

| File | Records |
|---|---|
| `data/raw/arqmath/arqmath_questions.parquet` | 849,781 questions |
| `data/raw/arqmath/arqmath_answers.parquet` | 1,294,372 answers |

---

### 1.2 Tag frequency analysis

**Script:** `src/inspect_data.py`

Counts every Math SE tag across all questions and writes `results/tag_counts.json` sorted by frequency. Used to decide which tags to include in the topic normalization map (`TOPIC_NORMALIZATION` in `src/constants.py`).

- 1,797 unique tags in the corpus
- 266 tags appear ≥ 1,000 times
- 230 of those are mapped to 9 topics; 36 had no clear topic fit and were excluded

**9 topics:** `calculus`, `linear_algebra`, `probability`, `statistics`, `algebra`, `number_theory`, `analysis`, `geometry_topology`, `discrete_math`

**Output:** `results/tag_counts.json`

---

### 1.3 Build training triplets

**Script:** `src/build_triplets.py`

Constructs `(anchor, positive, hard-negative)` triplets from the parsed data.

**Operation labeling:** Each question is assigned one operation label by counting regex matches on title + body + LaTeX. Seven operations: `differentiation`, `integration`, `limit`, `summation`, `matrix`, `statistics`, `probability`. Ties are broken by fixed priority: `differentiation > integration > limit > summation > matrix > statistics > probability`.

**Hard negative selection:** For each `(question, accepted-answer)` pair, the negative is drawn from a *different* question in the **same topic but different operation**. This forces the model to distinguish operation structure, not just subject area.

**Splitting:** At the question level (no question appears in two splits), stratified by `topic x operation`.

**Dataset funnel:**

| Stage | Questions |
|---|---|
| Loaded from Parquet | 849,781 |
| With operation label | 401,722 |
| After topic matching | 314,448 |
| After dropping missing/mismatched answers | 231,278 |

**Final splits:**

| Split | Triplets | File |
|---|---|---|
| Train | 251,558 | `data/processed/triplets_train.jsonl` |
| Val | 31,445 | `data/processed/triplets_val.jsonl` |
| Test | 31,445 | `data/processed/triplets_test.jsonl` |

Each JSONL record contains: `anchor`, `positive`, `negative` (text fields) and `anchor_qid`, `topic`, `anchor_op`, `negative_op` (metadata).

---

### 1.4 Tokenization analysis

**Script:** `src/tokenization_check.py`

Samples 500 LaTeX expressions from the ARQMath corpus and tokenizes each with all three model tokenizers. Reports token/character ratios.

**Output:** `results/tokenization_check.json`

---

### 1.5 Build Phase 2 diagnostic sets

**Script:** `src/build_diagnostic_set.py`

Builds two controlled datasets for the Phase 2 operation clustering analysis.

**Broad set** (`data/processed/diagnostic_set.jsonl`) - 120 real MSE questions sampled from the test set. 15 samples per `(topic, operation)` cell across 2 topics x 4 operations. Each record: `text`, `topic`, `operation`, `qid`. Tests operation clustering in naturally-occurring math text.

**Tight synthetic set** (`data/processed/diagnostic_set_tight_synthetic.jsonl`) - 120 synthetic problems. 30 expression groups (e.g. `x²`, `sin(x)`, `e^x`, `ln(x)`) x 4 operations. Within each group, only the operation changes - the expression and template are identical (e.g. `Compute $\frac{d}{dx}[x^2]$` vs `Compute $\int x^2\,dx$`). Each record: `text`, `operation`, `group_id`, `expression`. The strictest possible test: if a model can't separate these, it cannot capture operation structure at all.

---

## Step 2 - Training

All three models are trained under identical conditions.

| | |
|---|---|
| **Dataset** | 314K triplets from ARQMath-3 - `src/triplet_dataset.py` (shared; only tokenizer differs per model) |
| **Loss** | InfoNCE contrastive loss, temperature τ=0.07, in-batch + explicit hard negatives |
| **Hard negatives** | Same topic, different operation - forces operation discrimination, not just subject matching |
| **Optimizer** | AdamW, lr=2e-5, weight_decay=0.01, gradient clip norm 1.0 |
| **Schedule** | Linear warmup (10% of steps) + cosine decay to 0 |
| **Effective batch** | 64 (batch size 16 x gradient accumulation 4) |
| **Precision** | bf16 |
| **Sequence length** | 512 tokens |
| **Max epochs** | 15 with early stopping - halts if val loss does not improve for 3 consecutive epochs |

Checkpoints saved to `results/<model>-<pooling>/best_model/` whenever val loss improves. Training logs (step-level loss, lr, elapsed time) written to `logs/<run>_train.jsonl`.

### Pooling strategies

A model forward pass produces one vector per token - `[batch, seq_len, hidden_dim]`. Pooling collapses this to a single sentence embedding `[batch, hidden_dim]` used for similarity search. 

**`cls`** - takes the vector at position 0 (`[CLS]` token for RoBERTa/DeBERTa):
```
[CLS]  find  the  derivative  of  x²  [SEP]
  ^--- use this, discard the rest
```
Pre-trained for masked language modeling, not retrieval, so CLS starts worse than random before fine-tuning. Not available for Mamba-2 (no `[CLS]` token).

**`mean`** - averages the vectors of all real (non-padding) tokens:
```
embedding = sum(token_vectors) / num_real_tokens
```
No single position is privileged. Works best for bidirectional encoders (RoBERTa, DeBERTa) because every token already encodes full-context information via self-attention - averaging blends rich representations from all positions. 

**`last_token`** - takes the vector at the final non-padding position:
```
[CLS]  find  the  derivative  of  x²  [SEP]  PAD  PAD
                                         ^--- use this
```
The natural pooling for SSMs like Mamba-2: the model processes tokens left-to-right and the final hidden state has compressed the entire sequence via recurrence. For bidirectional models (RoBERTa, DeBERTa), this position has no architectural significance - included only for cross-model ablation comparability.

---

### 2.1 RoBERTa

Run each pooling as a separate fine-tune. For `roberta-large`, drop the per-step batch to 8 and bump `--grad-accum` to 8 so the effective batch stays 64:

```bash
for POOLING in cls mean last_token; do
  python src/roberta_finetune.py --model roberta-base  --pooling $POOLING
  python src/roberta_finetune.py --model roberta-large --pooling $POOLING --batch-size 8 --grad-accum 8
done
```

Outputs to `results/<model>-<pooling>/`.

---

### 2.2 DeBERTa

```bash
for POOLING in cls mean last_token; do
  python src/deberta_finetune.py --model microsoft/deberta-v3-large   --pooling $POOLING
  python src/deberta_finetune.py --model microsoft/deberta-v2-xxlarge --pooling $POOLING \
      --batch-size 8 --grad-accum 8 --gradient-checkpointing
done
```

Outputs to `results/<model-slug>-<pooling>/`. The `--gradient-checkpointing` flag is required for `deberta-v2-xxlarge` to fit in 80GB.

---

### 2.3 Mamba-2

```bash
for POOLING in mean last_token; do
  python src/mamba_finetune.py --model state-spaces/mamba2-130m --pooling $POOLING
  python src/mamba_finetune.py --model state-spaces/mamba2-370m --pooling $POOLING
  python src/mamba_finetune.py --model state-spaces/mamba2-1.3b --pooling $POOLING --batch-size 8 --grad-accum 8
done
```

Outputs to `results/<model-slug>-<pooling>/`. For 1.3B we drop per-step batch to 8 and bump `--grad-accum` to 8 so activations fit in 80GB; effective batch stays 64.

---

## Step 3 - Phase 1 Evaluation: Standard Retrieval Metrics

All eval scripts run against `data/processed/triplets_test.jsonl` (31,445 triplets). Each script evaluates both the zero-shot baseline (pre-trained weights, no fine-tuning) and the fine-tuned `best_model/` checkpoint.

---

### 3.1 Metrics

| Metric | Description | Random baseline |
|---|---|---|
| Pairwise accuracy | Fraction of triplets where `sim(anchor, pos) > sim(anchor, neg)` | 0.50 |
| Mean margin | Mean of `sim_pos − sim_neg` accuracy says whether positive wins; margin says by how much | ~0 |
| Mean pos sim / Mean neg sim | Absolute cosine similarities | - |
| NDCG@10 | Positive ranked in top 10 against ~31,445-candidate corpus | ~0 |
| MRR | Mean reciprocal rank against the same corpus | ~0 |
| Tokens/sec | Anchor embedding throughput (GPU-synced) - used to plot O(n) Mamba vs O(n²) Transformer latency curve | - |

The NDCG/MRR corpus is built from all unique positive texts in the test set. For each anchor, only its own positive is relevant; all others are distractors.

---

### 3.2 RoBERTa

```bash
python src/roberta_eval.py
```

Auto-discovers fine-tuned checkpoints under `results/` and also runs zero-shot baselines. Writes `eval_results.json` into each result directory.

---

### 3.3 DeBERTa

```bash
python src/deberta_eval.py
```

---

### 3.4 Mamba-2

```bash
python src/mamba_eval.py
```

---

## Step 4 - Phase 2 Evaluation: Operational Similarity Analysis

**Script:** `src/phase2_eval.py`

```bash
python src/phase2_eval.py
```

For each available checkpoint and each diagnostic set, the script embeds every text, runs k-means against the ground-truth operation labels (and topic labels on the broad set), and reports ARI and silhouette. Auto-discovers checkpoints in `results/`; skips any missing.

**Outputs:** `results/phase2_results_broad.json`, `results/phase2_results_tight_synthetic.json`.

---

## Step 5 - Cross-model Comparison

**Script:** `src/compare_results.py`

```bash
python src/compare_results.py
```

Reads `eval_results.json` from all model directories and prints three side-by-side tables: pairwise metrics, NDCG@10/MRR, and latency. 

---

