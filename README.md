# NextLoRA: Post Hoc State Compression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/opening-dark.gif">
  <img src="report/opening-light.gif" width="100%" alt="Animation: self-speculative decoding with the latent dynamics model as the drafter, on the pretrained model (left) and after post hoc NextLat (right). The drafter stays on the model's path longer after NextLat: 4.14 tokens per verification pass against 3.15, with identical text.">
</picture>

*Self-speculative decoding before and after post hoc NextLat. The drafter is the latent dynamics
model: it proposes several words, and one pass of the model checks them all. After NextLat the
hidden states are easier to predict, so more drafts are accepted: 4.14 tokens per verification pass
against 3.15 (+31%), for +9.7% perplexity. The latent space is a cartoon and the sentence an
example; the numbers are measured.*

Code, run logs and result files for **Post Hoc Next-Latent Prediction: Compression, Cost, and the
Inert Intruder Dimensions of LoRA** (NYU CSCI-GA.3033-134 final project, course blog post
`2026-12-15-ar9799-posthoc-nextlat`). The project retrofits NextLat's latent dynamics model onto a
pretrained 1.7B Llama (`HuggingFaceFW/ablation-model-fineweb-edu`) through a LoRA adapter, asks
where the resulting perplexity cost lives in the weights (LoRA's intruder dimensions: it does not),
and measures what the cost and the compression mean for zero-shot benchmarks and self-speculative
decoding.

Everything in this repository reproduces a table or figure of the paper; the sections below give the
exact command behind each one. Code that no reported result depends on has been removed.

## Terms: paper and code

The code keeps NextLat's own variable names, so a few terms differ from the paper's:

| Paper | Code, configs and result files |
| --- | --- |
| latent dynamics model p_ψ ("the dynamics model", "the drafter") | `f_psi`, `NextLatDynamicsModel`, `dynamics.pt` |
| next-state error (NextLat's ℒ_next-h, a smooth-L1 loss) | `mse_loss`, `f_psi_mse` (smooth-L1 despite the name, as in NextLat's code) |
| next-state KL (ℒ_KL) | `kl_loss`, `f_psi_kl` |
| λ_next-h, λ_KL, horizon d | `model.nextlat.lambda_mse`, `lambda_kl`, `horizon` |
| control arm, frozen arm, NextLat arm | `model.nextlat.mode=shadow`, `frozen`, `nextlat` |
| cost (next-token loss above W0) | `cost`, `loss_tuned - loss_ref` |
| KL from W0 | `kl_from_ref` |
| effective latent rank | `hidden_effective_rank` |
| adapter strength α (W0 + α·ΔW) | `dir@0.5` in a model spec |
| intruder threshold ε | `--eps` |

## Layout

| Path | Contents |
| --- | --- |
| `nextlora/data/fineweb.py` | Packed FineWeb `.bin` rows in NextLat's format, with the data-order seed |
| `nextlora/models/` | Full fine-tuning (`finetune.py`), LoRA (`lora.py`), NextLat's losses and the three arms (`nextlat.py`), EAGLE's draft head (`eagle.py`), optimizer setup (`wrapper.py`) |
| `nextlora/eval/` | Weight statistics (`analysis.py`), drift from a reference model (`reference.py`), loading and scoring models offline (`scoring.py`), intruder removal and adapter scaling (`edits.py`) |
| `scripts/` | One entry point per experiment (below) |
| `slurm/` | One Slurm script per entry point; `submit_eagle.sh` chains the EAGLE experiment |
| `configs/` | `w0.yaml` and `stage1.yaml`; every run sets its arm on the command line |
| `report/` | The paper's figures, built from the files in `artifacts/` |
| `artifacts/analysis/` | Result files of the analyses, read by the paper and by `report/` |
| `artifacts/runs/` | Slurm logs of the runs behind those results (each starts with its command and commit) |
| `tests/` | Unit tests and an end-to-end CPU test of the whole pipeline |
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

Training logs to Weights & Biases (`trainer.log_to_wandb`) and to CSV in the run's output
directory; add `trainer.log_to_wandb=false` to run without a wandb account.

**Slurm.** Every `slurm/*.sbatch` script is submitted from the repo root, passes its arguments to
the script of the same name, and copies its log to `artifacts/runs/<script>-<jobid>.log` at the
end. The `#SBATCH --account` and `--partition` lines are those of the NYU HPC course allocation;
change them for another cluster. Run `mkdir -p logs` once before the first `sbatch`. If
`/scratch/$USER` exists, the scripts keep the Hugging Face cache and wandb files there. `data/` and
`output/` hold tens of GB (shards, W0 at about 7GB, adapters, reference caches); on a cluster with a
small home quota, keep them on scratch:

```bash
mkdir -p /scratch/$USER/nextlora/data /scratch/$USER/nextlora/output
ln -s /scratch/$USER/nextlora/data data
ln -s /scratch/$USER/nextlora/output output
```

## Reproducing the paper

All commands run from the repo root, in this order: data, W0, the Stage 1 runs, the analyses, the
figures. Later commands read earlier outputs by the paths shown. Every run uses `seed: 1234` unless
stated otherwise.

### 1. Data (Setup section)

```bash
uv run python scripts/pretokenize.py --num_workers 8       # -> data/fineweb/{val,part_a,part_b}
uv run python scripts/check_data.py data/fineweb/part_a    # EOS and position checks
uv run python scripts/check_data.py data/fineweb/part_b
```

This downloads the first 10 shards of `karpathy/fineweb-edu-100b-shuffle` and tokenizes them with
NextLat's own GPT-2 pretokenizer. Documents go in order to val (20M tokens), Part A (200M) and
Part B (300M). The expected counts are in `artifacts/_PRETOKENIZE_DONE.json`, and the checks'
outputs in `artifacts/check_pretok_part_{a,b}.txt`.

### 2. W0 (Setup section)

```bash
# learning-rate sweep on ~10M tokens (logs w0-14054, w0-14031, w0-14055): 1e-5 is the only rate that improves val loss
sbatch --time=02:00:00 slurm/train.sbatch configs/w0.yaml optimizer.learning_rate=1e-5 trainer.experiment_name=w0-lr-sweep trainer.train_batches=76 lr_scheduler.warmup_iters=8 lr_scheduler.warmdown_iters=0 trainer.save_final=false trainer.val_interval=25
sbatch --time=02:00:00 slurm/train.sbatch configs/w0.yaml optimizer.learning_rate=2e-5 trainer.experiment_name=w0-lr-sweep trainer.train_batches=76 lr_scheduler.warmup_iters=8 lr_scheduler.warmdown_iters=0 trainer.save_final=false trainer.val_interval=25
sbatch --time=02:00:00 slurm/train.sbatch configs/w0.yaml optimizer.learning_rate=3e-5 trainer.experiment_name=w0-lr-sweep trainer.train_batches=76 lr_scheduler.warmup_iters=8 lr_scheduler.warmdown_iters=0 trainer.save_final=false trainer.val_interval=25
# W0 itself (log w0-14169): val perplexity 9.99 -> 9.92
sbatch --time=08:00:00 slurm/train.sbatch configs/w0.yaml                                        # -> output/w0
# W0 against the original checkpoint (w0.json): no intruders at any eps up to 0.9; Part B is held-out data for W0
sbatch slurm/analyze.sbatch --tuned output/w0 --name w0
```

### 3. Stage 1 runs (Tables 1-2, Figure 2)

Outputs go to `output/stage1/<experiment_name>-seed<seed>/` (adapter, `dynamics.pt`, and a
snapshot every 229 steps in `step-*/`).

```bash
# control (log stage1-21082, wandb j9nwo1zg)
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=shadow trainer.gradient_checkpointing=false trainer.experiment_name=stage1-control
# frozen arm (stage1-21848, mg9srjos)
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=frozen model.use_lora=false trainer.experiment_name=stage1-frozen
# NextLat, warm-started from the frozen arm: the main NextLat model (stage1-25366, odby1zx0)
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/stage1-frozen-seed1234/dynamics.pt trainer.gradient_checkpointing=false trainer.experiment_name=stage1-nextlat-warm
# NextLat with a random dynamics model, "cold" (stage1-21840): its snapshots give Figure 4 and Table 3's cold columns
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat trainer.experiment_name=stage1-nextlat
# second seeds (wandb aqw1b2jo, y4f9r0x4)
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=shadow trainer.gradient_checkpointing=false trainer.experiment_name=stage1-control seed=2 data.order_seed=2
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/stage1-frozen-seed1234/dynamics.pt trainer.gradient_checkpointing=false trainer.experiment_name=stage1-nextlat-warm seed=2 data.order_seed=2
# matched budget (Table 2): the frozen arm's dynamics model trained for another 2,288 steps (wandb 58m4l6jw)
sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=frozen model.use_lora=false model.nextlat.init_dynamics=output/stage1/stage1-frozen-seed1234/dynamics.pt trainer.gradient_checkpointing=false trainer.experiment_name=stage1-frozen-continued
```

Table 1 and Table 2 are the runs' final validation metrics; Figure 2's curves are in
`artifacts/analysis/stage1-val-curves.json`, pulled from wandb by `report/fetch_val_curves.py`.

### 4. Pilots (Tables 7 and 10)

229 steps each, scored at their last validation (4 batches of 128 rows). The NextLat pilots
warm-start from the pilot frozen arm, so run that first.

```bash
# Table 10 (logs stage1-20769, -20781, -20780, -20870, -20920, -27431, -27103, -25426, -25427)
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=shadow trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-control
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=frozen model.use_lora=false trainer.gradient_checkpointing=false trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-frozen
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat trainer.gradient_checkpointing=false trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/pilot-frozen-seed1234/dynamics.pt trainer.gradient_checkpointing=false trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-warm
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/pilot-frozen-seed1234/dynamics.pt optimizer.learning_rate=5e-5 model.nextlat.dynamics_lr=2e-4 trainer.gradient_checkpointing=false trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-lr5e-5
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/pilot-frozen-seed1234/dynamics.pt model.nextlat.lambda_mse=0.3 model.nextlat.lambda_kl=0.3 trainer.gradient_checkpointing=false trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-lambda0.3
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/pilot-frozen-seed1234/dynamics.pt model.nextlat.lambda_mse=0.1 model.nextlat.lambda_kl=0.1 trainer.gradient_checkpointing=false trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-lambda0.1
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/pilot-frozen-seed1234/dynamics.pt model.nextlat.readout_protect=1024 trainer.gradient_checkpointing=false trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-readout1024
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.init_dynamics=output/stage1/pilot-frozen-seed1234/dynamics.pt model.use_lora=false optimizer.learning_rate=1e-5 trainer.gradient_checkpointing=true data.gradient_accum_steps=64 trainer.checkpoint_interval=0 trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.experiment_name=pilot-nextlat-fullft
# Table 7: NextLat at each depth, each run fitting its own dynamics model to W0 first (wandb d1xskt3e, krn9tgo7, ou7ctc5p, 87mko8i1, v1um7bx9)
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.dynamics_warmup_steps=229 trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-layer24
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.layer=6 model.nextlat.dynamics_warmup_steps=229 trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-layer6
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.layer=12 model.nextlat.dynamics_warmup_steps=229 trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-layer12
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat model.nextlat.layer=18 model.nextlat.dynamics_warmup_steps=229 trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-layer18
sbatch slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=nextlat "model.nextlat.layer=[6,12,18,24]" model.nextlat.dynamics_warmup_steps=229 trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46 trainer.val_interval=46 trainer.checkpoint_interval=46 trainer.experiment_name=pilot-nextlat-layers6-12-18-24
```

Table 10's "warm + gradient ramp" row
(log `stage1-20919`, options `model.nextlat.grad_ramp_hold=15 model.nextlat.grad_ramp_steps=50`)
ran at commit `4dd112f`, before the ramp was removed; check out that commit to rerun it. The full
λ = 0.1 run mentioned under Table 10 is log `stage1-27447`.

### 5. Analyses (Figures 3-10, Tables 3-9)

Each script's docstring explains what it measures; each writes `artifacts/analysis/<name>*.json`.

```bash
# Figure 4 (intruders over training) and the update ranks: the cold run's snapshots and the control (logs analyze-22738, -22755, -22742, -22736, -22827)
sbatch slurm/analyze.sbatch --original output/w0 --tuned output/stage1/stage1-nextlat-seed1234/step-000229 --name stage1-nextlat-cold-229
sbatch slurm/analyze.sbatch --original output/w0 --tuned output/stage1/stage1-nextlat-seed1234/step-000458 --name stage1-nextlat-cold-458
sbatch slurm/analyze.sbatch --original output/w0 --tuned output/stage1/stage1-nextlat-seed1234/step-000916 --name stage1-nextlat-cold-916
sbatch slurm/analyze.sbatch --original output/w0 --tuned output/stage1/stage1-nextlat-seed1234/step-001832 --name stage1-nextlat-cold-1832
sbatch slurm/analyze.sbatch --original output/w0 --tuned output/stage1/stage1-control-seed1234/step-001832 --name stage1-control-1832
# the low-learning-rate pilot has almost no intruders (analyze-21003, against analyze-20997)
sbatch slurm/analyze.sbatch --original output/w0 --tuned output/stage1/pilot-nextlat-warm-seed1234 --name pilot-nextlat-warm
sbatch slurm/analyze.sbatch --original output/w0 --tuned output/stage1/pilot-nextlat-lr5e-5-seed1234 --name pilot-nextlat-lr5e-5

# Table 3, Figure 5: intruder removal, whole direction and the adapter's part only (intervene-27055, -27417, -25360, -27422)
sbatch slurm/intervene.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --eps 0.5 0.6 0.7 0.8
sbatch slurm/intervene.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --eps 0.5 0.6 0.7 0.8 --remove update
sbatch slurm/intervene.sbatch --tuned output/stage1/stage1-nextlat-seed1234/step-001832 --name stage1-nextlat-cold-1832 --eps 0.5 0.6 0.7 0.8
sbatch slurm/intervene.sbatch --tuned output/stage1/stage1-nextlat-seed1234/step-001832 --name stage1-nextlat-cold-1832 --eps 0.5 0.6 0.7 0.8 --remove update

# Table 4: benchmarks after intruder removal (benchmarks-76176)
sbatch --time=04:00:00 slurm/benchmarks.sbatch --models nextlat=output/stage1/stage1-nextlat-warm-seed1234 w0=output/w0 "intruders-0.7=output/stage1/stage1-nextlat-warm-seed1234#intruders:0.7" "random-0.7=output/stage1/stage1-nextlat-warm-seed1234#random:0.7" "intruders-0.8=output/stage1/stage1-nextlat-warm-seed1234#intruders:0.8" "random-0.8=output/stage1/stage1-nextlat-warm-seed1234#random:0.8" "intruders-0.8-update=output/stage1/stage1-nextlat-warm-seed1234#intruders:0.8:update" --name stage1-intruders

# Figure 6, Table 5: are the intruders new directions? (job 60908)
sbatch slurm/subspace.sbatch --models nextlat-warm=output/stage1/stage1-nextlat-warm-seed1234 nextlat-cold-1832=output/stage1/stage1-nextlat-seed1234/step-001832 control=output/stage1/stage1-control-seed1234 control-1832=output/stage1/stage1-control-seed1234/step-001832 --name stage1

# Table 6, Figures 3 and 7: adapter scaling, without and with a dynamics-model refit (tradeoff-27035, -27045)
sbatch slurm/tradeoff.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --refit-steps 0
sbatch slurm/tradeoff.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --refit-steps 300
# λ = 0.1 against scaling, both at pilot length (tradeoff-27104, -27449)
sbatch slurm/tradeoff.sbatch --tuned output/stage1/pilot-nextlat-warm-seed1234 --name pilot-nextlat-warm --refit-steps 0
sbatch slurm/tradeoff.sbatch --tuned output/stage1/pilot-nextlat-lambda0.1-seed1234 --name pilot-lambda0.1 --refit-steps 0 --alphas 0 0.5 1 1.5 2 3
# learned per-matrix strengths (learn-alpha-76533, -75829)
sbatch slurm/learn_alpha.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm
sbatch slurm/learn_alpha.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --refit-steps 300
# a fitted temperature recovers 0.7-2.8% of the cost (temperature-27084)
sbatch slurm/temperature.sbatch --models control=output/stage1/stage1-control-seed1234 nextlat=output/stage1/stage1-nextlat-warm-seed1234 nextlat-half=output/stage1/stage1-nextlat-warm-seed1234@0.5 nextlat-cold-1832=output/stage1/stage1-nextlat-seed1234/step-001832 --name stage1

# Table 8, Figure 9, Table 6's HellaSwag column: zero-shot benchmarks (job 60910)
sbatch --time=04:00:00 slurm/benchmarks.sbatch --models w0=output/w0 control=output/stage1/stage1-control-seed1234 nextlat-quarter=output/stage1/stage1-nextlat-warm-seed1234@0.25 nextlat-half=output/stage1/stage1-nextlat-warm-seed1234@0.5 nextlat-three-quarters=output/stage1/stage1-nextlat-warm-seed1234@0.75 nextlat=output/stage1/stage1-nextlat-warm-seed1234 --name stage1

# Tables 8-9, Figure 10: self-speculative decoding with the dynamics model as drafter (speculative-33299)
sbatch slurm/speculative.sbatch --models frozen=output/stage1/stage1-frozen-seed1234 control=output/stage1/stage1-control-seed1234 nextlat=output/stage1/stage1-nextlat-warm-seed1234 nextlat-half=output/stage1/stage1-nextlat-warm-seed1234@0.5 nextlat-quarter=output/stage1/stage1-nextlat-warm-seed1234@0.25 --name stage1
```

The benchmark datasets download into `HF_HOME` on first use; if compute nodes have no internet,
fetch them once on a login node (see `scripts/benchmarks.py`).

### 6. EAGLE's draft head (Table 9, Figure 10)

```bash
bash slurm/submit_eagle.sh --dry-run   # print the four sbatch commands
bash slurm/submit_eagle.sh             # submit them as one dependency chain
```

This merges the NextLat adapter into a full float32 model (log `merge-76529`), trains EAGLE's head
on W0 and on the merged model with the dynamics models' budget (`stage1-76192`, `stage1-76530`),
then scores every drafter with the same prompts (`speculative-76531`, `stage1-eagle-speculative.json`).
It needs the frozen arm, the NextLat run and the matched-budget run from step 3.

### 7. Figures

```bash
uv run python report/fetch_val_curves.py                                    # Figure 2's curves, from wandb
uv run --with plotly --with kaleido python report/make_figures.py <html dir>  # Figures 2-10
uv run python report/make_teaser_html.py <html dir>/speculative-decoding.html  # the opening animation
uv run --with websocket-client python report/make_readme_gif.py             # its GIFs at the top of this README (needs Chrome, ffmpeg)
```

`make_figures.py` writes one self-contained HTML file per figure (light and dark). Two inputs are
written out in it rather than read from `artifacts/analysis/`: the benchmark numbers of job 60910
(`BENCH`) and the layer pilots' wandb values (`LAYERS`).

## Which file backs which result

| Paper | Result files (`artifacts/analysis/`) | Logs (`artifacts/runs/`) or wandb run |
| --- | --- | --- |
| Setup: W0 | `w0.json` | `w0-14169`, sweep `w0-14054`, `w0-14031`, `w0-14055`, `analyze-14622` |
| Table 1, Figure 2 | `stage1-val-curves.json` | `stage1-21082`, `-21848`, `-25366`; wandb `aqw1b2jo`, `y4f9r0x4` (seed 2) |
| Table 2 | `stage1-val-curves.json` | wandb `58m4l6jw` |
| Figure 3, Table 6, Figure 7 | `nextlat-warm-tradeoff.json`, `nextlat-warm-tradeoff-refit300.json` | `tradeoff-27035`, `-27045` |
| Figure 4 | `stage1-nextlat-cold-{229,458,916,1832}.json`, `stage1-control-1832.json` | `analyze-22738`, `-22755`, `-22742`, `-22736`, `-22827`; `stage1-21840` |
| Table 3, Figure 5 | `nextlat-warm-intervene[-update].json`, `stage1-nextlat-cold-1832-intervene[-update].json` | `intervene-27055`, `-27417`, `-25360`, `-27422` |
| Table 4 | `stage1-intruders-benchmarks.json` | `benchmarks-76176` |
| Figure 6, Table 5 | `stage1-subspace.json` | job 60908 |
| Learned per-matrix strengths | `nextlat-warm-learned-alpha[-refit300].json` | `learn-alpha-76533`, `-75829` |
| λ = 0.1 against scaling | `pilot-lambda0.1-tradeoff.json`, `pilot-nextlat-warm-tradeoff.json` | `tradeoff-27449`, `-27104` |
| Temperature (0.7-2.8%) | `stage1-temperature.json` | `temperature-27084` |
| Low learning rate, no intruders | `pilot-nextlat-lr5e-5.json`, `pilot-nextlat-warm.json` | `analyze-21003`, `-20997` |
| Table 7, Figure 8 | values in `report/make_figures.py` | wandb `d1xskt3e` (layer 24), `krn9tgo7`, `ou7ctc5p`, `87mko8i1`, `v1um7bx9` |
| Table 8, Figure 9 | values in `report/make_figures.py` | job 60910 |
| Table 9, Figure 10, opening animation | `stage1-speculative.json`, `stage1-eagle-speculative.json` | `speculative-33299`, `-76531` |
| Table 10 | the pilots' logs | `stage1-20769`, `-20780`, `-20870`, `-20919`, `-20920`, `-27431`, `-27103`, `-25426`, `-25427`, `-27447` |

## Tests

```bash
uv run python scripts/make_tiny_model.py   # once: a tiny random Llama with the real tokenizer (downloads the tokenizer)
uv run pytest tests                        # about 2 minutes on a laptop CPU
RUN_REAL_MODEL=1 uv run pytest tests/test_masking.py -k real -s   # the real 1.7B model, on a GPU node
```

- `test_nextlat.py`: the NextLat port matches the reference implementation's losses and gradients
  (NextLat submodule); the arms send gradients where they should; warm starts; readout protection.
- `test_masking.py`: packed documents give the same hidden states as documents run alone; rows
  are independent.
- `test_eagle.py`: the EAGLE head matches EAGLE's own forward pass and stays within documents.
- `test_edits.py`: intruder detection, removal (whole direction and the adapter's part), scaling,
  and that `benchmarks.py` removes the same random controls `intervene.py` scored.
- `test_pipeline.py`: the whole pipeline on CPU with the tiny model and generated shards: W0, the
  three arms, the matched-budget continuation, every pilot option of Tables 7 and 10, EAGLE's head,
  then every analysis script on their outputs (speculative decoding must reproduce greedy decoding
  exactly). Only the downloads (pretokenization, benchmark datasets) are left out.

- `test_manhattan.py`: the Manhattan extension: packing and loss masks against NextLat's own code,
  LoRA on GPT-2, the restricted loaders, the checkpoint conversion, the world-model metrics against an
  oracle that knows the map, and the whole chain on a toy city.
- `test_backup.py`: the backup packs what it should, restores byte for byte, resumes, and uploads
  only finished archives.
- `test_slurm_chain.py`: the Slurm chain against fake Slurm commands: the job watcher, the preflight
  re-queue, the dependencies the submit script wires, and the pilot gate.

Without `data/tiny-llama`, the tests that need it are skipped.

## Backup

Models, data and run logs go to NYU Box as compressed archives, one per folder, with checksums and
restore steps (`scripts/backup_box.sh`; `output/merged` and `output/ref_cache` are left out, since
runs rebuild them):

```bash
bash scripts/backup_box.sh list        # what will be packed, with sizes
sbatch slurm/backup_pack.sbatch        # pack on the CPU partition, into /scratch/$USER/nextlora-backup
bash scripts/backup_box.sh upload      # rclone to box:NextLORA-backup, then verify every file's hash
```

## Extension: Manhattan world model

[MANHATTAN.md](MANHATTAN.md) plans post hoc NextLat on Manhattan taxi rides, starting from Vafa et al.'s
pretrained random-walks model, and evaluates it with NextLat's world-model metrics. Everything, as one
Slurm chain (pilot, gate, full runs): `bash slurm/submit_manhattan.sh all`.

## Acknowledgements

`NextLat/` (github.com/JaydenTeoh/NextLat) and `EAGLE/` (github.com/SafeAILab/EAGLE, Apache-2.0)
are included as submodules; the NextLat losses, data format and model wrapper are ported from
NextLat with references to the original files in the code.
