# NextLoRA: post hoc NextLat adapters and intruder dimensions

This repository trains NextLat's latent-dynamics objective as a LoRA adapter on top of an already
fine-tuned language model, and studies what it does to the weights (intruder dimensions), to
next-token quality and to self-speculative decoding. The project proposal is
`Compressing_Pretrained_Knowledge_into_Belief_States_in_LLMs.pdf`.

The pipeline has three parts:

1. **W0**: full fine-tuning of `HuggingFaceFW/ablation-model-fineweb-edu` (1.7B Llama) with the
   next-token loss on FineWeb-Edu Part A (200M tokens).
2. **Stage 1**: LoRA arms trained from W0 on Part B (300M tokens): a control (next-token loss
   only), NextLat (next-token + NextLat losses) and a frozen arm (W0 frozen, only the drafter f_psi
   trained). An EAGLE draft head is the strong-drafter baseline.
3. **Analysis**: intruder dimensions, intruder removal, compression-vs-cost trade-offs,
   calibration, learned per-matrix scaling, lm-eval benchmarks and speculative decoding.

## Repository layout

| Path | Contents |
| --- | --- |
| `nextlora/data/fineweb.py` | Packed FineWeb `.bin` loader (NextLat's format), data-order seed |
| `nextlora/models/` | Base model wrapper, full fine-tuning, LoRA, NextLat losses and arms, EAGLE head |
| `nextlora/eval/` | Weight and representation analysis, reference-model drift metrics |
| `scripts/` | Entry points (one per experiment, see below) |
| `slurm/` | One Slurm script per entry point; `submit_eagle.sh` chains the EAGLE experiments |
| `configs/` | Training configs: `w0.yaml`, `stage1.yaml`, plus smoke/memory/throughput tests |
| `artifacts/analysis/` | Result JSON files written by the analysis scripts |
| `artifacts/runs/` | Slurm logs of the runs behind those results |
| `tests/` | Unit tests (losses, masking, EAGLE wrapper, analysis) |
| `NextLat/`, `EAGLE/` | Git submodules with the reference implementations (pinned commits) |

## Setup

Requirements: Linux, Python 3.13, one NVIDIA A100 (40GB) or larger for training and analysis.

```bash
git clone --recurse-submodules https://github.com/Akash-guna/NextLORA.git
cd NextLORA
# or, in an existing clone:
git submodule update --init   # NextLat @ 3770be6, EAGLE @ cb7e084

# Recommended: uv installs the exact versions in uv.lock
uv sync --frozen
# Alternative with pip (same pinned versions, exported from uv.lock):
python3.13 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pip install -e . --no-deps
```

Key versions (from `uv.lock`): torch 2.14.1, transformers 5.20.2, peft 0.21.2, lightning 2.6.6,
datasets 4.6.1, lm-eval 0.4.13.

Logging goes to Weights & Biases (`trainer.log_to_wandb`) and to CSV under the run's output
directory. Set `trainer.log_to_wandb=false` to run without a wandb account.

### Running on Slurm

Every `slurm/*.sbatch` script is submitted from the repo root and copies its log to
`artifacts/runs/<name>-<jobid>.log` when the job ends. The `#SBATCH --account` and
`--partition` lines are those of the NYU HPC course allocation used for the paper; change them for
another cluster. Run `mkdir -p logs` once before the first `sbatch`.

If `/scratch/$USER` exists, the scripts put the Hugging Face cache and wandb files there. `data/`
and `output/` hold tens of GB (shards, W0 at about 7GB, adapters, reference caches), so on a
cluster with a small home quota, move them to scratch and symlink them:

```bash
mkdir -p /scratch/$USER/nextlora/{data,output}
ln -s /scratch/$USER/nextlora/data data
ln -s /scratch/$USER/nextlora/output output
```

## Reproducing the experiments

All commands run from the repo root. The run names below are the ones the result files and the
later commands refer to. Every training run uses `seed: 1234`.

### 1. Data

```bash
uv run python scripts/pretokenize.py --num_workers 8       # -> data/fineweb/{val,part_a,part_b}
uv run python scripts/check_data.py data/fineweb/part_a    # EOS and position checks
```

This downloads the first 10 shards of `karpathy/fineweb-edu-100b-shuffle` and tokenizes them with
NextLat's own GPT-2 pretokenizer. Documents go in order to val (20M tokens), Part A (200M) and
Part B (300M). The expected token and document counts are in `artifacts/_PRETOKENIZE_DONE.json`.

### 2. W0

```bash
sbatch --time=08:00:00 slurm/train.sbatch configs/w0.yaml          # -> output/w0
sbatch slurm/analyze.sbatch --tuned output/w0 --name w0            # -> artifacts/analysis/w0.json
```

The learning rate (1e-5) comes from a 10M-token sweep over 1e-5, 2e-5 and 3e-5; the sweep command
is in the header of `configs/w0.yaml` and its logs are `artifacts/runs/w0-140*.log`.

### 3. Stage 1 arms

The arm is chosen on the command line, so the arms share every other setting in `configs/stage1.yaml`.

```bash
# control: next-token loss only; a shadow f_psi logs the NextLat losses
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=shadow \
    trainer.gradient_checkpointing=false trainer.experiment_name=stage1-control
# frozen: W0 frozen, only f_psi trained
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=frozen \
    model.use_lora=false trainer.experiment_name=stage1-frozen
# NextLat, f_psi warm-started from the frozen arm (the main NextLat model in the analyses)
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat \
    model.nextlat.init_dynamics=output/stage1/stage1-frozen-seed1234/dynamics.pt \
    trainer.gradient_checkpointing=false trainer.experiment_name=stage1-nextlat-warm
# NextLat, random f_psi (as in NextLat); the analyses use its step-1832 snapshot
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat \
    trainer.experiment_name=stage1-nextlat
```

Outputs go to `output/stage1/<experiment_name>-seed1234/`. The exact command of every logged run,
including the pilots (`trainer.train_batches=229`), is on the `config:` line near the top of its
log in `artifacts/runs/stage1-*.log`. For a further seed, add `seed=<n> data.order_seed=<n>`.

### 4. Analyses

Each script's docstring explains what it measures; each writes `artifacts/analysis/<name>*.json`.

```bash
W0=output/w0
CONTROL=output/stage1/stage1-control-seed1234
NEXTLAT=output/stage1/stage1-nextlat-warm-seed1234
FROZEN=output/stage1/stage1-frozen-seed1234

# weights and representations against W0
sbatch slurm/analyze.sbatch --original $W0 --tuned $CONTROL/step-001832 --name stage1-control-1832
# intruder removal (whole direction, and the adapter's part only)
sbatch slurm/intervene.sbatch --tuned $NEXTLAT --name nextlat-warm --eps 0.5 0.6 0.7 0.8
sbatch slurm/intervene.sbatch --tuned $NEXTLAT --name nextlat-warm --eps 0.5 0.6 0.7 0.8 --remove update
sbatch slurm/intervene.sbatch --tuned $NEXTLAT --name nextlat-warm --per-direction-eps 0.7
# compression-vs-cost trade-off, without and with an f_psi refit
sbatch slurm/tradeoff.sbatch --tuned $NEXTLAT --name nextlat-warm --refit-steps 0
sbatch slurm/tradeoff.sbatch --tuned $NEXTLAT --name nextlat-warm --refit-steps 300
# calibration
sbatch slurm/temperature.sbatch --models control=$CONTROL nextlat=$NEXTLAT nextlat-half=$NEXTLAT@0.5 \
    nextlat-cold-1832=output/stage1/stage1-nextlat-seed1234/step-001832 --name stage1
# intruder subspace (mid-term feedback, Question 1)
sbatch slurm/subspace.sbatch --models nextlat-warm=$NEXTLAT control=$CONTROL --name stage1
# lm-eval benchmarks (Question 3) and benchmarks after intruder removal
sbatch slurm/benchmarks.sbatch --models w0=$W0 control=$CONTROL nextlat-half=$NEXTLAT@0.5 nextlat=$NEXTLAT --name stage1
sbatch --time=04:00:00 slurm/benchmarks.sbatch --models nextlat=$NEXTLAT w0=$W0 \
    "intruders-0.7=$NEXTLAT#intruders:0.7" "random-0.7=$NEXTLAT#random:0.7" \
    "intruders-0.8=$NEXTLAT#intruders:0.8" "random-0.8=$NEXTLAT#random:0.8" \
    "intruders-0.8-update=$NEXTLAT#intruders:0.8:update" --name stage1-intruders
# learned per-matrix adapter scaling (Question 4)
sbatch slurm/learn_alpha.sbatch --tuned $NEXTLAT --name nextlat-warm
sbatch slurm/learn_alpha.sbatch --tuned $NEXTLAT --name nextlat-warm --refit-steps 300
# self-speculative decoding with f_psi drafts
sbatch slurm/speculative.sbatch --models frozen=$FROZEN control=$CONTROL nextlat=$NEXTLAT \
    nextlat-half=$NEXTLAT@0.5 nextlat-quarter=$NEXTLAT@0.25 --name stage1
```

### 5. EAGLE baseline (Question 2)

```bash
bash slurm/submit_eagle.sh --dry-run   # print the four sbatch commands
bash slurm/submit_eagle.sh             # submit them as one dependency chain
```

This merges the NextLat adapter into a full model, trains an EAGLE head on W0 and one on the
NextLat model with the frozen arm's budget, then runs speculative decoding on all drafters. It
expects `output/stage1/stage1-frozen-continued-seed1234/dynamics.pt` (the matched-budget f_psi
baseline) to exist.

## Expected results

From the logged runs (single seed, 4 validation batches of 128 x 1024 tokens):

| Run | val next-token loss | KL from W0 | f_psi MSE | f_psi KL | Log |
| --- | --- | --- | --- | --- | --- |
| Original checkpoint | 2.301 | | | | `w0-14054.log` (step 0) |
| W0 | 2.294 | | | | `w0-14169.log` |
| stage1-control | 2.295 | 0.0058 | 0.553 | 1.272 | `stage1-21082.log` |
| stage1-frozen | 2.294 | 0 | 0.553 | 1.271 | `stage1-21848.log` |
| stage1-nextlat-warm | 2.387 | 0.0889 | 0.296 | 0.579 | `stage1-25366.log` |

The analysis results are in `artifacts/analysis/`; the file names match the `--name` arguments above.

## Tests

```bash
uv run pytest tests                              # 16 passed, 4 skipped
uv run python scripts/make_tiny_model.py         # tiny random Llama for the NextLat smoke tests
uv run pytest tests                              # those 3 tests now run too
RUN_REAL_MODEL=1 uv run pytest tests/test_masking.py -k real -s   # real model, GPU node
uv run python scripts/train.py configs/smoke_lora.yaml            # end-to-end smoke run on CPU
```

The smoke config reads shards from `data/fineweb-smoke/` (a `fineweb_train_*.bin` and a
`fineweb_val_000000.bin` in the pretokenized format); point `data.fineweb_data_path` at any such
directory.

## Acknowledgements

`NextLat/` (github.com/JaydenTeoh/NextLat) and `EAGLE/` (github.com/SafeAILab/EAGLE, Apache-2.0) are included as submodules;
the NextLat losses and model wrapper are ported from NextLat with references to the original
files in the code.
