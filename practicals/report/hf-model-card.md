---
language: en
library_name: pytorch
tags:
  - causal-lm
  - gpt
  - from-scratch
  - educational
  - depth-ablation
  - bits-per-byte
license: mit
---

# Small decoder-only language models — depth ablation (Assignment 1, v2)

Two from-scratch decoder-only Transformer language models pre-trained on **500,006,912 tokens**
of English web text for **Assignment 1 of the *Fundamentals of LLMs* course** (University of Graz).
Both share an identical architecture, data, tokenizer, seed and training schedule, and differ in
**exactly one feature: the number of layers**.

| Subdirectory | Layers | Parameters | FLOPs/token | Best validation bits per byte |
|---|---|---|---|---|
| `baseline/` | 8 | 27,795,968 | 191.9 M | **1.3453** |
| `variant/` | **12** | **40,645,120** (+46.2 %) | 281.6 M (+46.7 %) | **1.3231** |

The 12-layer model is **−0.0222 bpb (−1.65 %)** better than the 8-layer baseline at the same token
budget, at 1.46× the wall-clock time. Each subdirectory contains the checkpoint, tokenizer, training
logs, settings and the exact Python source used to produce it.

## Author

- **Olaniyi Moluga** — matriculation number 12340366
- Course: **Fundamentals of LLMs**, University of Graz
- Code and report: <https://github.com/niyimoluga/Pretraining_LLM_v2>

## Architecture

A pre-norm, RoPE-based decoder-only Transformer in the style of GPT / nanoGPT. The two models differ
only in `layers` (8 vs 12); every other dimension is shared.

| Component | Setting |
|---|---|
| Layers | **8 (baseline) / 12 (variant)** |
| Model width (`d_model`) | 512 |
| Attention heads | 8 (head width 64) |
| Context length | 512 tokens |
| Vocabulary | 4,096 (byte-level BPE) |
| Parameters | 27,795,968 / 40,645,120 |
| FFN | gated / SwiGLU-style, hidden width 1,408 |
| Positional encoding | Rotary (RoPE) on Q and K only |
| Normalization | RMSNorm (pre-norm, both sublayers) |
| Output projection | **tied** to the input embedding matrix |
| Activation | SiLU (both models) |
| Dropout | none |

Block computation:

```text
x = x + attention(attn_norm(x))
h = ffn_norm(x)
x = x + down(activation(gate(h)) * up(h))
```

> Note on initialisation: the provided initialiser scales residual projections by
> `0.02/sqrt(2·layers)`, so changing depth also changes that constant. Unchanged parts therefore do
> not have bit-identical initial weights across the two models; the seed and all other settings are
> held fixed.

## Training

| Setting | Value |
|---|---|
| Dataset | [`idealab-cs2/fundamentals-of-llms-training-data`](https://huggingface.co/datasets/idealab-cs2/fundamentals-of-llms-training-data) (English FineWeb subset, ~1.5 GiB), revision `9624da98…` |
| Documents | 541,041 total; split with **val fraction 0.01, seed 0** → **535,601 train / 5,440 validation** (whole documents, disjoint) |
| Tokenizer | one byte-level BPE, vocab **4,096**, end-of-text token id 0, shared by both runs |
| Encoded tokens | 456,968,855 train / 4,507,188 validation |
| Token length | 4.448 bytes averaged over token **types**; **3.49** bytes weighted by token **occurrences** (3.4901 train / 3.4907 validation) — the evaluator counts the latter, so all bpb↔PPL conversions use 3.49 |
| Optimizer | AdamW (β = 0.9, 0.95), weight decay 0.1 on 2-D parameters |
| Learning rate | peak 1e-3, 500-step warmup, cosine decay to 10 % |
| Batch size | 32 sequences × 512 tokens = 16,384 tokens/step |
| Steps | 30,518 |
| Training budget | **500,006,912 tokens** (≈1.09 passes over the training split) |
| Precision | float32 |
| Gradient clipping | global norm 1.0 |
| Seed | 0 |
| Hardware | 1× NVIDIA **A100-SXM4-80GB**, sequential runs, 2.50 h (8L) and 3.65 h (12L) |

**Recorded deviation:** the course default is one RTX 2080 Ti (11 GB) on IT010146. The 12-layer model
does not fit that card at batch 32 × context 512 (measured `torch.OutOfMemoryError`, 10.05 GiB of
10.57 GiB). Both runs therefore used the same A100-SXM4-80GB, sequentially, so the hardware is
identical for both models. Grading is bits per byte, which is hardware-independent.

## Results

Validation loss and **bits per byte** (bpb) at selected checkpoints:

| Step | Tokens | 8L val loss | 8L bpb | 12L val loss | 12L bpb | delta bpb |
|---|---|---|---|---|---|---|
| 0 | 0 | 8.4175 | 3.4789 | 8.4174 | 3.4787 | −0.0002 |
| 1,000 | 16,384,000 | — | 1.8219 | — | 1.8523 | +0.0304 |
| 4,000 | 65,536,000 | — | 1.5708 | — | 1.5699 | −0.0009 |
| 12,000 | 196,608,000 | 3.5192 | 1.4545 | 3.5048 | 1.4409 | −0.0136 |
| 24,000 | 393,216,000 | 3.3091 | 1.3676 | 3.2888 | 1.3472 | −0.0205 |
| 30,518 | 500,006,912 | **3.2551** | **1.3453** | **3.2014** | **1.3231** | **−0.0222** |

- The 12-layer model is behind early (more parameters take longer to optimise), **crosses over at
  about step 4,000** (~65 M tokens, 13 % of the budget), and its lead widens steadily to −1.65 % bpb.
- **Determinism verified:** the 8-layer configuration was run twice on different A100s; the two
  checkpoints have bit-identical weights (all 58 tensors element-wise equal, max difference 0.0) and
  identical validation loss at all 32 evaluation points, so the comparison is a clean single-variable
  ablation.
- Gradient norms exceed the 1.0 clipping threshold mainly in the first ~100 M tokens (87 logged steps
  for 8 layers, 120 for 12 layers), with one isolated late spike at ~335 M tokens for the 12-layer
  model; clipping is intermittent.
- Per-token perplexity (exp of the mean loss in nats) is **≈25.9** (8 layers) and **≈24.6** (12 layers).
- For reference, a uniform guess over 4,096 tokens scores ≈3.44 bpb on this data (12 bits/token ÷ 3.49
  bytes per token, the corpus average the evaluator counts); both models are far below that.
- Because the budget is only ≈1.09 token views per training token, roughly a third of the corpus
  (e^−1.09 ≈ 33 %) is never seen, so the model is not yet strongly data-limited — consistent with the
  observed gain. Limitations: a single seed (0) was used and depth was varied at one token budget
  only, so the result does not establish where the capacity gain saturates.

## Files

```
baseline/
  best.pt          checkpoint with the lowest validation loss (the reported model)
  tokenizer.json   the 4,096-token BPE tokenizer
  metrics.jsonl    per-step and validation metrics
  run.json         model, training and environment settings
  source/          exact Python source used for the run (model.py, train.py, tools.py, helpers/)
  data-meta.json   dataset counts and checksums
  environment.txt  package versions
variant/           same layout, 12 layers
manifest.json      package checksums
tests/             the three student tests
```

## Usage

These are custom PyTorch models, so use the **saved source** in each subdirectory rather than a
standard Hugging Face class. Install PyTorch and `tokenizers==0.22.2`, then:

```python
import sys, torch
sys.path.insert(0, "variant/source")          # or "baseline/source"
from model import Config, GPT

ckpt = torch.load("variant/best.pt", map_location="cpu", weights_only=True)
model = GPT(Config(**ckpt["model_config"]))   # model_config records layers=12
model.load_state_dict(ckpt["model"])
model.eval()

out = model.generate([ckpt["eot_id"]], count=40, temperature=0.8, top_k=40)
print(out)
```

The package also ships command-line helpers:

```sh
python variant/source/tools.py generate variant/best.pt --prompt "The purpose of a library is" --tokens 40 --device cpu
python variant/source/tools.py evaluate variant/best.pt --text eval.txt --device cpu
```

`evaluate` reports `bits_per_byte` using the course protocol (`packed-nonoverlapping-v1`):

```text
bits per byte = (total cross-entropy in nats) / (number of UTF-8 text bytes) / ln(2)
```

## Intended use and limitations

- **Intended for** coursework, evaluation and research on small-model pre-training. Not for
  production, factual question answering, or any high-stakes use.
- Trained on ~500M tokens (~1 pass over a 457M-token corpus); generated text is locally plausible but
  often incoherent, and factual accuracy is not expected.
- English web text only. No instruction tuning, no RLHF, no safety alignment; outputs may reproduce
  biases or harmful patterns present in the training data.
- Maximum context is 512 tokens; the tokenizer is fixed at 4,096 tokens and must match the checkpoint.
- The 12-layer variant needs more GPU memory than the 11 GB card used as the course default.

## Acknowledgements

Assignment and evaluation protocol by the *Fundamentals of LLMs* course, University of Graz
(instructors Lorenz Prattes and Ruggero Lazzaroni). Architecture inspired by Karpathy's nanoGPT and
the Stanford CS336 component-based approach. Training data from the course
`idealab-cs2/fundamentals-of-llms-training-data` dataset.
