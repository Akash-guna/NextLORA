"""
Print the status and key metrics of wandb runs, so runs can be checked from the terminal.

Needs a one-time login on this machine (same wandb server the cluster logs to):
    uv run wandb login --host https://api.forge.coreweave.com

Examples (from the repo root):
    uv run python scripts/wandb_status.py                         # latest runs in the project
    uv run python scripts/wandb_status.py --group w0-lr-sweep     # one experiment
    uv run python scripts/wandb_status.py --run 87564wb1 --history  # one run's metric curves
"""

import argparse
import math
import os

# The wandb server the cluster logs to (wandb is hosted by CoreWeave)
os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")

import wandb  # noqa: E402

ENTITY = os.environ.get("WANDB_ENTITY")  # None: your default wandb entity
PROJECT = os.environ.get("WANDB_PROJECT", "nextlora")

# Metrics worth seeing at a glance (NextLat names plus our additions)
TRAIN_KEYS = ["loss", "lr", "grad_norm", "clip_frac", "tokens_per_sec", "peak_mem_gb", "tokens_seen"]
VAL_KEYS = [
    "val/loss",
    "val/ppl",
    "val/kl_from_ref",
    "val/top1_agree",
    "val/entropy_delta",
    "val/frac_tokens_worse",
    "val/dloss_p90",
]


def fmt(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def print_run(run, history: bool) -> None:
    summary = run.summary
    hours = (summary.get("_runtime") or 0) / 3600
    # trainer/global_step is the optimizer step (wandb's own _step just counts log calls)
    print(f"\n{run.name}  [{run.state}]  id={run.id}  group={run.group}  step={summary.get('trainer/global_step')}  {hours:.2f}h")
    print(f"  {run.url}")
    info = run.config.get("run", {})
    if info:
        print(f"  commit {info.get('git_commit')} dirty={info.get('git_dirty')} job={info.get('slurm_job_id')} gpu={info.get('gpu')}")
    lr = run.config.get("optimizer", {}).get("learning_rate")
    print(f"  config: lr={lr}  train_batches={run.config.get('trainer', {}).get('train_batches')}")
    print("  train: " + "  ".join(f"{k}={fmt(summary.get(k))}" for k in TRAIN_KEYS))
    print("  val:   " + "  ".join(f"{k.removeprefix('val/')}={fmt(summary.get(k))}" for k in VAL_KEYS))

    if history:
        # val metrics are logged only at validation steps; train metrics every log_interval
        for keys, title in ((VAL_KEYS, "validation"), (TRAIN_KEYS, "training")):
            rows = run.history(keys=["trainer/global_step", *keys], pandas=False)
            rows = [r for r in rows if any(r.get(k) is not None for k in keys)]
            if not rows:
                continue
            print(f"  --- {title} history")
            print("  " + "  ".join(["step", *[k.removeprefix("val/") for k in keys]]))
            for r in rows:
                print("  " + "  ".join([fmt(r.get("trainer/global_step")), *[fmt(r.get(k)) for k in keys]]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--entity", default=ENTITY)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--group", help="experiment_name, e.g. w0-lr-sweep")
    parser.add_argument("--run", help="a single run id (from its URL)")
    parser.add_argument("--state", help="running, finished, crashed, failed")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--history", action="store_true", help="also print metric curves")
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    entity = args.entity or api.default_entity
    path = f"{entity}/{args.project}"
    if args.run:
        runs = [api.run(f"{path}/{args.run}")]
    else:
        filters = {}
        if args.group:
            filters["group"] = args.group
        if args.state:
            filters["state"] = args.state
        runs = list(api.runs(path, filters=filters, order="-created_at", per_page=args.limit))[: args.limit]

    if not runs:
        print(f"no runs found in {path} with filters group={args.group} state={args.state}")
    for run in runs:
        print_run(run, args.history)


if __name__ == "__main__":
    main()
