"""
Remove a fine-tuned model's intruder dimensions and measure what changes (Table 3, Figure 5).

    sbatch slurm/intervene.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --eps 0.5 0.6 0.7 0.8
    sbatch slurm/intervene.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --eps 0.5 0.6 0.7 0.8 --remove update

For each layer weight matrix W_t of the fine-tuned model (a LoRA adapter merged into --original in
float32), a top-k singular vector is an intruder if its best |cos| with every singular vector of
the starting matrix W0 is below eps, on the left or the right side (nextlora/eval/edits.py).

Conditions, each scored on the same val rows:
  - the starting model and the unmodified fine-tuned model
  - intruders removed, for each eps: the whole singular direction of W_t (Shuttleworth et al.,
    --remove direction), or only the adapter's part along it (--remove update)
  - the same number of random non-intruder top-k directions removed from the same matrices
  - the whole update halved (W0 + 0.5 * dW)
Scores: next-token loss, entropy, loss by document position, KL from the starting model, f_psi's
smooth-L1 error ("mse") and KL (the run's dynamics.pt), and hidden-state effective rank. Writes
artifacts/analysis/<name>-intervene[-update].json.
"""

import argparse
import json
import random
import time
from pathlib import Path

from nextlora.eval.edits import remove, restore, scale_update, select_edits, top_directions
from nextlora.eval.scoring import device_and_autocast, evaluate, load_dynamics, load_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0", help="starting model (Stage 1: W0)")
    parser.add_argument("--tuned", required=True, help="LoRA adapter dir (with dynamics.pt) or full model dir")
    parser.add_argument("--name", required=True)
    parser.add_argument("--val", default="data/fineweb/part_a/fineweb_val_000000.bin")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--k", type=int, default=10, help="top singular vectors checked per matrix")
    parser.add_argument("--eps", type=float, nargs="+", default=[0.7, 0.8])
    parser.add_argument("--proj-factor", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=0, help="for the random-direction control")
    parser.add_argument("--remove", choices=("direction", "update"), default="direction",
                        help="direction: delete W_t's whole singular direction (Shuttleworth et al.); "
                             "update: delete only the adapter's part along it, keeping W0's")
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device, autocast = device_and_autocast(args.device)
    start = time.perf_counter()

    original = load_model(args.original, args.original, device)
    tuned = load_model(args.tuned, args.original, device)
    dynamics = load_dynamics(Path(args.tuned) / "dynamics.pt", tuned.config.hidden_size, args.proj_factor, device)
    tag = "-update" if args.remove == "update" else ""  # keep the whole-direction results' names
    info = top_directions(original, tuned, args.k, device)
    print(f"loaded models and SVDs ({time.perf_counter() - start:.0f}s)")

    results = {"starting model": evaluate(original, original, dynamics, args, autocast, device)}
    results["fine-tuned"] = evaluate(tuned, original, dynamics, args, autocast, device)
    rng = random.Random(args.seed)
    edits_by_eps = {}
    for eps in args.eps:
        edits_by_eps[eps] = select_edits(info, eps, args.k, rng)
        intruders, controls = edits_by_eps[eps]["intruders"], edits_by_eps[eps]["random"]
        for label, edits in ((f"intruders removed (eps {eps}, n={len(intruders)})", intruders),
                             (f"random top-k removed (eps {eps}, n={len(controls)})", controls)):
            saved = remove(tuned, original, info, edits, args.remove)
            results[label] = evaluate(tuned, original, dynamics, args, autocast, device)
            restore(tuned, saved)
            print(f"{label} done ({time.perf_counter() - start:.0f}s)")
    saved = scale_update(tuned, original, 0.5)
    results["update halved"] = evaluate(tuned, original, dynamics, args, autocast, device)
    restore(tuned, saved)

    print("\ncondition                                    loss    cost    entropy  kl_ref  f_psi_mse f_psi_kl  rank   loss@1   loss@512+")
    base = results["starting model"]["loss"]
    for label, r in results.items():
        pos = r["loss_by_position"]
        print(f"{label:44s} {r['loss']:.4f} {r['loss'] - base:+.4f} {r['entropy']:.4f}  {r['kl_from_ref']:.4f}  {r['f_psi_mse']:.4f}    "
              f"{r['f_psi_kl']:.4f}  {r['hidden_effective_rank']:6.1f} {pos.get('1', float('nan')):.4f}  {pos.get('512-1023', float('nan')):.4f}")

    report = {
        "meta": vars(args),
        "results": results,
        "edits": {str(eps): {k: [[n, j, round(info[n]["cos"][j].item(), 4)] for n, j in v] for k, v in e.items()} for eps, e in edits_by_eps.items()},
    }
    out = Path(args.output_dir) / f"{args.name}-intervene{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
