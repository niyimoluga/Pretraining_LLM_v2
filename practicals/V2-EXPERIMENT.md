# v2 experiment — depth ablation (12 layers vs 8)

## Why v2

v1's ablation (SiLU → GELU) was near-null: val bpb 1.3453 vs 1.3509 (+0.42 %). A capacity
change is a better question at this budget and is far easier to defend: *is capacity the binding
constraint when a 27.8M model sees each token ~once?*

## The change (one feature, as the assignment requires)

| | baseline | variant |
|---|---|---|
| Config | `configs/final.json` | `configs/final-12L.json` (= final.json with `layers: 12`) |
| Layers | **8** | **12** |
| Parameters | **27,795,968** | **40,645,120** (+46.2 %) |
| FLOPs/token (6N + attention) | ≈192 MFLOP | ≈282 MFLOP (+47 %) |
| Activation | SiLU | SiLU (unchanged) |

Everything else is identical: width 512, 8 heads, context 512, batch 32, lr 1e-3 with 500-step
warmup and cosine decay, weight decay 0.1, seed 0, same tokenizer, same `data/a1/final`,
**same 500,006,912-token budget** (30,518 steps).

Known caveat to state in the report: the provided initialisation scales residual projections by
`0.02/sqrt(2·layers)`, so changing depth also changes that constant. Unchanged parts cannot
therefore keep bit-identical initial weights; the seed and everything else are held fixed.

## Hardware

The 12-layer model **does not fit** the 11 GB RTX 2080 Ti at batch 32 × context 512
(confirmed: `torch.OutOfMemoryError`, 10.05 GiB allocated of 10.57 GiB). Both runs therefore use
**one A100-SXM4-80GB (IT010147)**, sequentially on the same card, so hardware is identical for
both models. Documented deviation from the course default (RTX 2080 Ti / IT010146).

## Commands

```sh
cd /cl_tmp/$USER/llm-course/llm-assignment1-v2/practicals

# baseline (8 layers)
sbatch --job-name=llm-baseline-v2 --nodelist=IT010147 --gres=gpu:a100.80gb:1 --time=06:00:00 \
  assignment1/train.sbatch data/a1/final runs/a1-baseline \
  --wandb-project llm-a1-v2 --wandb-name v2-baseline-8L

# variant (12 layers)
sbatch --job-name=llm-deep12 --nodelist=IT010147 --gres=gpu:a100.80gb:1 --time=08:00:00 \
  assignment1/train.sbatch data/a1/final runs/a1-deep12 --layers 12 \
  --wandb-project llm-a1-v2 --wandb-name v2-deep12
```

Submitted 2026-12-11 ~10:45: baseline job **5882874** (running), variant **5882875** (queued for the
same card; starts when the baseline releases it).

Data is reused from v1 through symlinks (`data/a1/final`, `data/a1/laptop`) and the environment
through a `.venv` symlink, so nothing was re-downloaded or re-encoded.

## Report plan (what the instructor asked for)

- loss **vs tokens** (not steps) for both models — `metrics.jsonl` already logs `tokens`
- parameters and FLOPs per model (table above)
- wall-clock per model
- discussion: capacity vs data limitation at ~1 pass; is the gain worth 46 % more parameters?
- v1's activation result demoted to a footnote ("also tested SiLU vs GELU: neutral, +0.42 %")
