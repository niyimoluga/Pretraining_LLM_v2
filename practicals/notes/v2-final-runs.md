# v2 final GPU runs — depth ablation (2026-12-11)

The required experiment is two runs of ~500M tokens each on one GPU: a baseline and one
modification. Here the modification is **depth**: 8 layers → 12 layers. Everything else is fixed.

## Runs

| Run | Job | Layers | Parameters | Device | Runtime | W&B |
|---|---|---|---|---|---|---|
| `runs/a1-baseline` | 5883085 | 8 | 27,795,968 | A100-SXM4-80GB | 2.50 h | `v2-baseline-8L-rerun` |
| `runs/a1-deep12` | 5882875 | 12 | 40,645,120 | A100-SXM4-80GB | 3.65 h | `v2-deep12` |

Both `COMPLETED` with exit code `0:0` and ended at exactly `step: 30518`,
`tokens: 500006912`, float32, seed 0, identical data/tokenizer/batch/schedule.
The first baseline attempt (job 5882874) died at step 25,999 on a transient BeeGFS write error;
it was requeued unchanged. See "Robustness patch" below.

## Results

| Step | Tokens | 8 layers bpb | 12 layers bpb | delta |
|---|---|---|---|---|
| 0 | 0 | 3.4789 | 3.4787 | −0.0002 |
| 1,000 | 16,384,000 | 1.8219 | 1.8523 | +0.0304 |
| 2,000 | 32,768,000 | 1.6678 | 1.6771 | +0.0092 |
| 3,000 | 49,152,000 | 1.6068 | 1.6109 | +0.0041 |
| **4,000** | **65,536,000** | 1.5708 | **1.5699** | **−0.0009 ← crossover** |
| 6,000 | 98,304,000 | 1.5247 | 1.5197 | −0.0050 |
| 12,000 | 196,608,000 | 1.4545 | 1.4409 | −0.0136 |
| 18,000 | 294,912,000 | 1.4071 | 1.3887 | −0.0184 |
| 24,000 | 393,216,000 | 1.3676 | 1.3472 | −0.0205 |
| 30,000 | 491,520,000 | 1.3461 | 1.3238 | −0.0223 |
| **30,518** | **500,006,912** | **1.3453** | **1.3231** | **−0.0222** |

**Best validation bits per byte:** baseline **1.3453**, variant **1.3231** (−0.0222, −1.65 %).

## Cost

| Model | Parameters | FLOPs/token (6N + attention) | Total training FLOPs | Wall clock |
|---|---|---|---|---|
| 8 layers | 27,795,968 | 191.9 M | 9.60 × 10¹⁶ | 2.50 h |
| 12 layers | 40,645,120 (+46.2 %) | 281.6 M (+46.7 %) | 1.41 × 10¹⁷ | 3.65 h (1.46×) |

## Interpretation

- The deeper model is **behind early** and **crosses over at ~4,000 steps (~65 M tokens, 13 % of the
  budget)**, then its lead widens steadily. This is the expected signature of a larger parameter
  space: slower early optimisation, better asymptote.
- The budget is ≈1.09 token views per training token, so under independent random-window sampling
  about a third of the corpus (e^−1.09 ≈ 33 %) is never seen. The model is therefore **not yet
  strongly data-limited**, consistent with capacity still helping.
- **Determinism verified.** The 8-layer configuration was run twice, on two different A100s
  (40 GB in the earlier run, 80 GB here). The two checkpoints have **bit-identical model weights**
  (all 58 tensors element-wise equal, maximum absolute difference 0.0) and the validation curve is
  **identical at all 32 evaluation points** (worst |delta val_loss| = 0.0). A formal multi-seed sweep
  was not run, but run-to-run noise on this setup is nil.
- Per-token perplexity: **≈25.9** (8 layers), **≈24.6** (12 layers). Uniform-guess floor on this
  corpus: ≈3.44 bpb (12 bits/token ÷ 3.49 bytes/token).
- Bytes per token has two valid averages: **4.448** over token *types* (each of the 4,096 ids weighted
  equally) and **3.49** over token *occurrences* (3.4901 train / 3.4907 validation, frequency-weighted).
  The evaluator counts occurrences, so every bpb↔PPL conversion uses 3.49; using 4.448 would wrongly
  give PPL ≈63.
- Gradient-norm spikes above the 1.0 clipping threshold: 87 logged steps for the 8-layer model (last
  at 75 M tokens, max 11.2) and 120 for the 12-layer model (max 16.8; all but one within the first
  100 M tokens, plus a single isolated spike at ~335 M tokens). Clipping is intermittent, not
  continuous.

## Robustness patch (documented)

`save_checkpoint` in `helpers/infrastructure.py` now retries the write with exponential backoff
(1 s, 2 s, 4 s), removes the partial `.tmp` file, and re-raises only after 4 attempts:

```python
def save_checkpoint(path, state, attempts=4):
    temporary = path.with_suffix(".tmp")
    for attempt in range(attempts):
        try:
            torch.save(state, temporary); os.replace(temporary, path); return
        except (OSError, RuntimeError):
            if attempt == attempts - 1: raise
            temporary.unlink(missing_ok=True); time.sleep(2 ** attempt)
```

The 12-layer run used the pre-patch version (its source snapshot was taken at job start); the
requeued baseline used the patched version. The change only affects the file write, never the
training mathematics.

## Hardware note

The 12-layer model does **not** fit the course-default 11 GB RTX 2080 Ti at batch 32 × context 512
(measured `torch.OutOfMemoryError`: 10.05 GiB allocated of 10.57 GiB). Both runs therefore used one
A100-SXM4-80GB (IT010147), sequentially on the same card.

## Local development run (assignment §5)

`runs/laptop-12L` (laptop configuration with `--layers 12`, 500 steps, T500 GPU): validation bits per
byte 3.1674 → 2.6770, i.e. the modification trains correctly at small scale before the final runs.
