"""
Gate between the Manhattan pilot and the full runs (slurm/submit_manhattan.sh all). It exits with an
error, which makes Slurm cancel the full chain (it waits with afterok), unless the pilot shows the
setup works:
  - W0 (the converted checkpoint) passes the next-token test: the conversion and vocabulary are right
  - every pilot arm logged finite losses and a final validation
  - peak GPU memory stays below --max-mem-gb
  - at the pilot's speed, each full run fits its time limit, with --overhead for validation and saving
The first signs of the result (NextLat's next-state error and KL against the frozen arm's, its cost
against the control) are recorded but never gate: a pilot that shows no effect is still a result.
Writes artifacts/analysis/<prefix>-gate.json.

    uv run python scripts/manhattan_gate.py
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ("frozen", "control", "nextlat")
LOSSES = ("loss", "next_token_loss", "mse_loss", "kl_loss", "val/next_token_loss", "val/mse_loss", "val/kl_loss")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", default="manhattan-pilot")
    parser.add_argument("--outputs", default="output/manhattan")
    parser.add_argument("--analysis", default="artifacts/analysis")
    parser.add_argument("--min-next-token-test", type=float, default=0.95)
    parser.add_argument("--max-mem-gb", type=float, default=38.5, help="A100 40GB: 40 GiB in all")
    parser.add_argument("--full-steps", type=int, default=2288)
    parser.add_argument("--tokens-per-step", type=int, default=256 * 256)
    parser.add_argument("--hours", nargs=3, type=float, default=[6, 10, 10], metavar=("FROZEN", "CONTROL", "NEXTLAT"),
                        help="the full runs' --time limits")
    parser.add_argument("--overhead", type=float, default=1.25, help="validation, snapshots, start-up")
    return parser.parse_args()


def metrics_csv(out_dir: Path) -> list:
    """Rows of the run's CSV log (the newest, if the job ran more than once)."""
    files = sorted(out_dir.glob("logs/*/version_*/metrics.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        return []
    with open(files[-1]) as f:
        return [{k: float(v) for k, v in row.items() if v not in ("", None)} for row in csv.DictReader(f)]


def column(rows, key):
    return [r[key] for r in rows if key in r]


def main() -> int:
    args = parse_args()
    problems, report = [], {"prefix": args.prefix, "arms": {}}

    w0_path = Path(args.analysis) / f"{args.prefix}-w0.json"
    if not w0_path.exists():
        problems.append(f"{w0_path} missing: the W0 evaluation did not finish")
    else:
        w0 = json.loads(w0_path.read_text())["results"]
        report["w0"] = {k: w0[k] for k in ("next_token_test", "valid_trajectories_heldout", "valid_trajectories_ood", "cost") if k in w0}
        test = w0.get("next_token_test", {}).get("mean", 0.0)
        if test < args.min_next_token_test:
            problems.append(f"W0's next-token test is {test:.3f} < {args.min_next_token_test}: check the conversion and vocabulary")

    for arm, hours in zip(ARMS, args.hours):
        rows = metrics_csv(Path(args.outputs) / f"{args.prefix}-{arm}-seed1234")
        if not rows:
            problems.append(f"{arm}: no metrics.csv")
            continue
        bad = [k for k in LOSSES for v in column(rows, k) if not math.isfinite(v)]
        if bad:
            problems.append(f"{arm}: non-finite {sorted(set(bad))}")
        val = [r for r in rows if "val/next_token_loss" in r]
        if len(val) < 2:
            problems.append(f"{arm}: no final validation")
        speed = column(rows, "tokens_per_sec")
        mem = max(column(rows, "peak_mem_gb"), default=float("nan"))
        info = {"final_val": {k: v for k, v in val[-1].items() if k.startswith("val/")} if val else {},
                "start_val": {k: v for k, v in val[0].items() if k.startswith("val/")} if val else {},
                "peak_mem_gb": mem}
        if speed:
            tps = statistics.median(speed)
            projected = args.full_steps * args.tokens_per_step / tps / 3600 * args.overhead
            info.update(tokens_per_sec=tps, projected_full_hours=projected, time_limit_hours=hours)
            if projected > hours:
                problems.append(f"{arm}: the full run would take ~{projected:.1f} h at {tps:.0f} tokens/s, over its {hours:g} h limit")
        else:
            problems.append(f"{arm}: no tokens_per_sec logged")
        if not mem < args.max_mem_gb:
            problems.append(f"{arm}: peak memory {mem:.1f} GB, limit {args.max_mem_gb} GB")
        report["arms"][arm] = info

    # first signs of the result: recorded, never gating
    arms = report["arms"]
    if all(a in arms and arms[a]["final_val"] for a in ARMS):
        f, c, n = (arms[a]["final_val"] for a in ARMS)
        report["signs"] = {
            "next_state_error_nextlat_vs_frozen": (n.get("val/mse_loss"), f.get("val/mse_loss")),
            "next_state_kl_nextlat_vs_frozen": (n.get("val/kl_loss"), f.get("val/kl_loss")),
            "cost_nextlat_minus_control_nats": n["val/next_token_loss"] - c["val/next_token_loss"],
            "control_drift_nats": c["val/next_token_loss"] - f["val/next_token_loss"],
        }

    report["problems"], report["passed"] = problems, not problems
    out = Path(args.analysis) / f"{args.prefix}-gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"wrote {out}")
    if problems:
        print("GATE FAILED: the full runs will be cancelled\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print("GATE PASSED: the full runs start")
    return 0


if __name__ == "__main__":
    sys.exit(main())
