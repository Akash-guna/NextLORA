# Extension: post hoc NextLat on a world model (Manhattan taxi rides)

On FineWeb-Edu there is no true state to check a belief state against, so we could only measure
compression (next-state error and KL) and cost. NextLat's headline claim is about world models: on
Manhattan taxi rides (Vafa et al., 2024), where the true state is known (the current intersection
and the destination), a transformer trained from scratch with NextLat builds a more coherent map
(Teoh et al., Table 1). This extension asks whether post hoc NextLat gives the same to a transformer
that already learned the task with next-token prediction.

## Questions and what would answer them

| | Question | Supported if, against both W0 and the control |
|---|---|---|
| Q1 | Does post hoc NextLat compress the representation here too? | effective latent rank falls; next-state error and KL fall |
| Q2 | Does the map become more coherent? | sequence compression rises; detour robustness rises |
| Q3 | Does it keep what W0 does well? | next-token test stays near 100%; valid trajectories do not fall |
| Q4 | Is the cost smaller when the data has a compact state? | next-token cost well below FineWeb's +9.7% perplexity (relative terms) |
| Q5 | Does the strength dial work for world-model quality? | the Q1-Q2 gains shrink smoothly with α, faster than the cost |

Q4 is the new test of the FineWeb story. A route's state is genuinely compact (a node and a
destination), so if post hoc NextLat still costs as much as on text, the cost comes from moving a
pretrained model, not from asking text for a compression it does not have.

## Setup

**W0: Vafa et al.'s released random-walks model.** A GPT-2 with 1.49B parameters (48 layers, width
1600, 25 heads, vocabulary 4,587) trained for 180k steps on 4.7B tokens of random walks; MIT license,
github.com/keyonvafa/world-model-evaluation. It is close in size to our FineWeb model and was trained
by someone else, the same situation as FineWeb. Checked here: its vocabulary is identical to NextLat's
(same 4,587 ids), and its tensors load into Hugging Face's GPT-2 with no missing or extra keys.

**Data: NextLat's tokenized random walks** (HF dataset JaydenTeoh/manhattan, the same trips Vafa et
al. trained on). Each trip is `[origin, destination, direction, ..., end]`, 52 tokens on average;
99.97% of held-out trips are legal traversals under the graph files (the rest contain an
intersection missing from the vocabulary). Training reads 16 of the 363 shards (~190M tokens after
packing); validation uses held-out shard 0, the next-token test held-out shard 3.

**Arms**, as in Stage 1 (same data, order and schedule; only the objective differs):

| Arm | Trains | Purpose |
|---|---|---|
| W0 | nothing | baseline for every metric |
| frozen | the dynamics model only (W0 fixed) | W0's own next-state error; warm start for NextLat |
| control | LoRA, next-token loss (a shadow dynamics model logs the NextLat losses) | separates "more training" from NextLat |
| NextLat | LoRA, next-token + NextLat losses, dynamics model warm-started from frozen | the treatment |

Evaluation adds NextLat at α = 0.5 and 0.25 (W = W0 + α ΔW, no retraining). Seed 1234 first; seed 2
of control and NextLat if the first seed shows an effect.

**Settings.** Everything NextLat-specific is NextLat's Manhattan setting; the adapter recipe is Stage
1's, so the two domains differ only in model and data.

| | Value | Source |
|---|---|---|
| rows, batch | 256 tokens, 256 rows per step (65,536 tokens) | NextLat Manhattan config |
| λ_next-h, λ_KL, horizon d | 1, 0.1, 8 | NextLat Manhattan config and sweep; Table 7 |
| dynamics model | width factor 2 (input 3,200 → 6,400 → 6,400 → 1,600), weight decay 0.01 | NextLat Manhattan |
| masks | origin and destination never predicted (context_length 1); next-state losses skip each trip's first state | NextLat compute_loss |
| LoRA | rank 32, scale 2, every block matrix (c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj), no weight decay | Stage 1 |
| optimizer | AdamW, lr 2e-4, warmup-stable-decay (5% / 20%), clip 1.0, bf16 compute on float32 weights | Stage 1 |
| budget | 2,288 steps = 150M tokens, about 3% of the tokens W0 was trained on | Stage 1's step count |

**Deviations from NextLat, on purpose:**
1. Trip boundaries. NextLat's own models treat `end` as the first token of the next trip; W0 was
   trained with each trip starting at its origin and `end` closing it, so we keep W0's convention.
   Every boundary-dependent part (attention mask, positions, loss masks) follows from it, and packed
   trips give the same outputs as trips run alone (tests).
2. Multi-step chains (d = 8) may run across a trip boundary, as in NextLat's code: only the boundary
   state itself is skipped. Kept to match NextLat.
3. The adapter recipe and the warm start come from Stage 1 (NextLat trains everything from scratch).

## Metrics (scripts/manhattan_eval.py)

NextLat's Table 1, ported from NextLat/data/manhattan and Vafa et al.'s code. Every model gets the same
pairs, prefixes and detour draws (fixed seeds), so differences between models are paired.

| Metric | Definition | Sample (NextLat's) |
|---|---|---|
| next-token test | share of top-1 predictions that are legal turns, teacher-forced on held-out trips | 5,000 trips |
| valid trajectories | share of greedy trips that only take legal turns and stop at the destination: random pairs (out of distribution) and held-out pairs | 5,120 each (5,120) |
| sequence compression | two random traversals reaching the same intersection, same destination: suffixes sampled after the first (probability ≥ 0.01) must all stay above 0.01 after the second | 500 trials × 30 samples (100) |
| detour robustness | each step, with probability 0.75, a random legal turn that can still reach the destination replaces the model's choice; success = every turn legal (NextLat) and = also arrives (Vafa et al.) | 1,000 trips (100) |
| effective latent rank | of the final hidden states of 256 packed held-out rows of 256 tokens, plus participation ratio | 4 batches (1) |
| cost and drift | next-token loss vs W0, KL(W0 ‖ model), top-1 agreement, entropy change, on the predicted tokens of 2,048 held-out rows | |
| next-state error, KL | the run's dynamics model, d = 8, as in training | 2,048 rows |

Two differences from NextLat's released evaluation scripts, reported both ways where it matters:
- **Sequence compression.** NextLat's `sequence_compression.py` scores the samples after the *first*
  prefix (its `generate()` returns prompt + sample), which tests sampling of low-probability tokens,
  not compression. We report Vafa et al.'s definition as the result and NextLat's script's number as
  `compression.nextlat_script`.
- **Effective latent rank.** NextLat's `latent_compression.py` unpacks its NextLat model's outputs in
  the GPT order, so for NextLat it measures the input token embeddings. We use final hidden states for
  every model.

Comparisons with NextLat's Table 1 are context only: its models are 88M-parameter transformers trained
for 6 epochs, ours start from Vafa et al.'s 1.49B model trained for one.

## Running it

Everything runs from the repo root on the `manhattan` branch, chained the way distilling-wm chains its
runs: named jobs that wait for each other (`afterok`, and Slurm cancels the rest of a chain when a job
fails), jobs that re-queue themselves under the same id when they land on a bad node
(`slurm/preflight.sh`), and a watcher that releases held jobs, unsticks jobs stuck in CONFIGURING and
keeps jobs off bad nodes (`slurm/watch_jobs.sh`). Jobs that use no GPU (data and W0 preparation, the
gate) run on the CPU partition `n2c48m24`, since the cluster cancels GPU jobs that leave their GPU idle.

1. Everything, as one chain:

       mkdir -p logs
       bash slurm/submit_manhattan.sh all --dry-run
       bash slurm/submit_manhattan.sh all
       tmux new -s watch 'bash slurm/watch_jobs.sh'

   `all` submits 16 jobs: data and W0 → the pilot (229 steps of frozen, then control and NextLat;
   evaluations of W0, control and NextLat) → the gate → the full runs (2,288 steps) → the evaluations
   of W0, control and NextLat at α = 1, 0.5, 0.25. The first job downloads ~2.5 GB of data and the
   17.8 GB checkpoint (deleted after conversion), so `data/` and `output/` should already point to
   scratch as for FineWeb.

2. The gate (`scripts/manhattan_gate.py`) runs after the pilot's three arms and W0's evaluation. It
   fails, and Slurm then cancels the whole full chain, if W0's next-token test is below 0.95 (the
   conversion or vocabulary is wrong), a loss is not finite, peak memory passes 38.5 GB, or a full run
   would not fit its time limit at the pilot's speed. Its report,
   `artifacts/analysis/manhattan-pilot-gate.json`, also records the first signs: NextLat's next-state
   error and KL against the frozen arm's, and its cost against the control. After fixing what it
   names, submit the full chain alone: `bash slurm/submit_manhattan.sh full`.
   (`bash slurm/submit_manhattan.sh pilot` runs the pilot alone, without the gate.)

3. If NextLat moves any world-model metric beyond the control, the second seed of both (reusing the
   frozen arm's dynamics model):

       bash slurm/submit_manhattan.sh seed2

Results: wandb groups `manhattan-*`, JSON in `artifacts/analysis/manhattan-*.json`, logs in
`artifacts/runs/`.

**Compute, roughly.** The FineWeb LoRA arms trained at 9.2k tokens/s on the same A100; per token this
model costs about the same, plus the d = 8 dynamics model. Expect a few hours per LoRA arm at 150M
tokens, under 3 for the frozen arm, and about an hour per evaluation (mostly sequence compression).
These are estimates; the pilot measures them.

## Optional follow-ups

- d = 1 (our FineWeb horizon) instead of 8: does the horizon matter post hoc?
- The map reconstruction of NextLat's Figure 3 (`NextLat/data/manhattan/make_graphs.py`, needs
  `osmnx` and OpenStreetMap downloads).
- Self-speculative decoding on Manhattan with the trained dynamics model as the drafter.
- A matched-budget frozen arm (the dynamics model trained for as long as NextLat's), as in Table 2.

## Files

`nextlora/data/manhattan.py` (trips, packing, graph), `nextlora/eval/world_model.py` (metrics),
`scripts/manhattan_prepare.py`, `scripts/manhattan_eval.py`, `scripts/manhattan_gate.py`,
`configs/manhattan.yaml`, `slurm/manhattan_*.sbatch`, `slurm/submit_manhattan.sh`, `slurm/preflight.sh`,
`slurm/watch_jobs.sh`, `tests/test_manhattan.py`, `tests/test_slurm_chain.py`. The shared model
code takes the dataset's trip boundaries (`FinetuneModel(dataset=...)`); FineWeb behaves exactly as
before (identical losses and gradients to `main`, checked).
