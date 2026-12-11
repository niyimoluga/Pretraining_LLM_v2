# Assignment 1 — depth ablation (v2)

**Olaniyi Moluga** · Matriculation **12340366** · *Fundamentals of LLMs*, University of Graz

Two from-scratch decoder-only Transformer language models, pre-trained on **500,006,912 tokens**
each, differing in **exactly one feature: depth**.

| Model | Layers | Parameters | Best val bits per byte | Runtime | Device |
|---|---|---|---|---|---|
| baseline | 8 | 27,795,968 | **1.3453** | 2.50 h | A100-SXM4-80GB, fp32 |
| variant | **12** | **40,645,120** (+46.2 %) | **1.3231** | 3.65 h | A100-SXM4-80GB, fp32 |

The 12-layer model is **−0.0222 bpb (−1.65 %)** better at the same token budget; it crosses over the
baseline at ~4,000 steps (~65 M tokens) and its lead then widens.

## Uploaded models

- **Hugging Face:** <https://huggingface.co/lanretto/llm-assignment1-v2>
- **Revision (the graded version):** `63cc1dc414970b67fabdd40fd3d7fd95d32b2d2e`
- **Upload receipt:** [`a1-receipt.json`](a1-receipt.json)

One repository contains both models in `baseline/` and `variant/`.

## Report

- **`practicals/report/report.pdf`** — the two-page report (source `report.html`)
- `practicals/report/v2-comparison.png` — training loss, validation loss, bits per byte, gradient norm
- `practicals/notes/v2-final-runs.md` — full results, cost table and interpretation
- `practicals/notes/TESTS.md` — what each student test checks, the bug it catches and what it misses
- `practicals/notes/bug-demo.patch`, `bug-demo-fail.txt`, `bug-demo-pass.txt` — the bug demonstration

## Layout

```text
practicals/
  assignment1/
    code/model.py         causal attention, transformer block, GPT forward   (student work)
    code/train.py         next-token targets, one optimizer update           (student work)
    code/components.py    supplied RMSNorm and RoPE rotate helper
    code/tools.py         CLI: split-data | train-tokenizer | prepare | tokenize |
                          generate | evaluate | plot-runs | submission
    code/helpers/         supplied data prep, trainer, evaluation, plotting, submission
    configs/laptop.json   2 layers, width 128, context 128 (development)
    configs/final.json    8 layers, width 512, context 512 (baseline)
    configs/final-12L.json  same with layers = 12 (variant)
    tests/test_student.py three student tests (+ supplied smoke tests)
    train.sbatch          Slurm job for one training run
    prepare.sbatch        Slurm CPU job for data preparation
  notes/                  results, test explanations, bug demonstration
  report/                 two-page report and figures
  V2-EXPERIMENT.md        experiment design, commands and deviations
setup.md                  course environment and GSC1 setup
```

## How to run

```sh
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate                       # Windows: .venv\Scripts\activate.bat
uv pip install torch --torch-backend=auto       # cluster: --torch-backend=cu128
uv pip install -r assignment1/code/requirements.txt

# 1. data: split documents, train one 4,096-token BPE tokenizer, encode
python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.01 --seed 0
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt \
  --out data/a1/tokenizer --vocab-size 4096
python assignment1/code/tools.py prepare --input data/a1/splits/train.txt \
  --val-input data/a1/splits/val.txt --out data/a1/final \
  --tokenizer data/a1/tokenizer/tokenizer.json

# 2. tests
python -m pytest assignment1/tests -q            # -> 8 passed

# 3. laptop check (and the modification at small scale)
python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-baseline --device cpu
python assignment1/code/train.py --config assignment1/configs/laptop.json --layers 12 \
  --data data/a1/laptop --out runs/laptop-12L --device cpu

# 4. the two reported runs (~500M tokens each)
sbatch --job-name=llm-baseline-v2 --nodelist=IT010147 --gres=gpu:a100.80gb:1 --time=06:00:00 \
  assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch --job-name=llm-deep12 --nodelist=IT010147 --gres=gpu:a100.80gb:1 --time=08:00:00 \
  assignment1/train.sbatch data/a1/final runs/a1-deep12 --layers 12

# 5. compare, package, upload
python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-deep12 \
  --out report/v2-comparison.png
python assignment1/code/tools.py submission package --baseline runs/a1-baseline \
  --variant runs/a1-deep12 --tests assignment1/tests/test_student.py --out submissions/a1
python assignment1/code/tools.py submission upload submissions/a1 \
  --repo-id lanretto/llm-assignment1-v2 --receipt submissions/a1-receipt.json
```

## Recorded deviations

- **Hardware:** the course default is one RTX 2080 Ti (11 GB) on IT010146. The 12-layer model does not
  fit that card at batch 32 × context 512 (measured OOM at 10.05 GiB of 10.57 GiB), so both runs used
  one A100-SXM4-80GB sequentially — identical hardware for both models. Grading is bits per byte,
  which is hardware-independent.
- **Time limit:** `train.sbatch` uses `--time=12:00:00` (the runs needed 3.7 h).
- **Robustness patch:** `save_checkpoint` retries transient network-filesystem write errors
  (documented in `practicals/notes/v2-final-runs.md`); it cannot affect training mathematics.

## Note on initialisation

The supplied initialiser scales residual projections by `0.02/sqrt(2·layers)`, so changing depth also
changes that constant. Unchanged parts therefore cannot keep bit-identical initial weights across the
two models; the seed and every other setting are held fixed.

## Previous work

An earlier version of this assignment (activation ablation, SiLU vs GELU) is archived separately at
`niyimoluga/Pretraining_LLM` and `lanretto/llm-assignment1`.
