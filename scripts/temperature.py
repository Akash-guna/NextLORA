"""
Temperature check: how much of a model's next-token cost is miscalibration that one scalar fixes.

    sbatch slurm/temperature.sbatch \
        --models control=output/stage1/stage1-control-seed1234 \
                 nextlat=output/stage1/stage1-nextlat-warm-seed1234 \
                 nextlat-half=output/stage1/stage1-nextlat-warm-seed1234@0.5 \
        --name stage1-warm

For each model (a LoRA adapter merged into --original in float32; "path@alpha" scales the update,
W = W0 + alpha * dW), logits on the val rows are divided by every temperature in a grid. Even rows
pick the temperature T* with the lowest loss; odd rows report loss and entropy at T = 1 and at T*,
so the gain is measured on rows T* was not fitted to. The starting model is scored the same way and
is the reference for the cost. Writes artifacts/analysis/<name>-temperature.json.
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from analyze import load_model, packed_rows
from intervene import restore, run, scale_update


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0")
    parser.add_argument("--models", nargs="+", required=True, help="name=adapter_dir or name=adapter_dir@alpha")
    parser.add_argument("--name", required=True)
    parser.add_argument("--val", default="data/fineweb/part_a/fineweb_val_000000.bin")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--t-min", type=float, default=0.70)
    parser.add_argument("--t-max", type=float, default=1.30)
    parser.add_argument("--t-steps", type=int, default=61)
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


@torch.no_grad()
def score(model, temps: torch.Tensor, args, autocast, device) -> dict:
    """Per temperature: summed loss and entropy over fit (even) and eval (odd) rows, and token counts."""
    sums = {half: {"loss": torch.zeros_like(temps, dtype=torch.float64), "entropy": torch.zeros_like(temps, dtype=torch.float64)}
            for half in ("fit", "eval")}
    tokens = {"fit": 0, "eval": 0}
    row = 0
    for ids in packed_rows(args.val, args.rows, args.block_size, args.micro_batch):
        ids = ids.to(device)
        _, _, logits = run(model, ids, autocast)
        logits = logits[:, :-1].float()
        targets = ids[:, 1:]
        halves = ["fit" if (row + i) % 2 == 0 else "eval" for i in range(ids.shape[0])]
        row += ids.shape[0]
        for k, t in enumerate(temps.tolist()):
            logp = F.log_softmax(logits / t, dim=-1)
            loss = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, T)
            entropy = -(logp.exp() * logp).sum(-1)
            for i, half in enumerate(halves):
                sums[half]["loss"][k] += loss[i].sum().double()
                sums[half]["entropy"][k] += entropy[i].sum().double()
        for half in halves:
            tokens[half] += targets.shape[1]
    out = {}
    for half in ("fit", "eval"):
        out[half] = {k: (v / tokens[half]).cpu() for k, v in sums[half].items()}
    return out


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    temps = torch.linspace(args.t_min, args.t_max, args.t_steps, dtype=torch.float64)
    one = int(torch.argmin((temps - 1.0).abs()))
    start = time.perf_counter()

    original = load_model(args.original, args.original, device)
    entries = [("starting model", None, 1.0)]
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, alpha = (path.rsplit("@", 1)[0], float(path.rsplit("@", 1)[1])) if "@" in path else (path, 1.0)
        entries.append((name, path, alpha))

    results = {}
    for name, path, alpha in entries:
        if path is None:
            model = original
        else:
            model = load_model(path, args.original, device)
            if alpha != 1.0:
                scale_update(model, original, alpha)
        s = score(model, temps, args, autocast, device)
        best = int(torch.argmin(s["fit"]["loss"]))
        results[name] = {
            "path": path, "alpha": alpha,
            "t_star": temps[best].item(),
            "eval_loss_t1": s["eval"]["loss"][one].item(),
            "eval_loss_tstar": s["eval"]["loss"][best].item(),
            "eval_entropy_t1": s["eval"]["entropy"][one].item(),
            "eval_entropy_tstar": s["eval"]["entropy"][best].item(),
            "eval_loss_oracle": s["eval"]["loss"].min().item(),
            "eval_loss_by_t": s["eval"]["loss"].tolist(),
        }
        if model is not original:
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None
        print(f"{name} done ({time.perf_counter() - start:.0f}s)")

    ref = results["starting model"]
    print(f"\nheld-out rows; cost relative to the starting model at T = 1 ({ref['eval_loss_t1']:.4f}) "
          f"and at its own T* ({ref['eval_loss_tstar']:.4f})")
    print("model              alpha   T*     cost@T=1  cost@T*  recovered  entropy@1  entropy@T*")
    for name, r in results.items():
        cost1 = r["eval_loss_t1"] - ref["eval_loss_t1"]
        cost_star = r["eval_loss_tstar"] - ref["eval_loss_tstar"]
        recovered = (cost1 - cost_star) / cost1 if abs(cost1) > 1e-6 else float("nan")
        r.update({"cost_t1": cost1, "cost_tstar": cost_star, "recovered_share": recovered})
        print(f"{name:18s} {r['alpha']:5.2f}  {r['t_star']:.3f}  {cost1:+.4f}   {cost_star:+.4f}   {100 * recovered:6.1f}%"
              f"   {r['eval_entropy_t1']:.4f}     {r['eval_entropy_tstar']:.4f}")

    out = Path(args.output_dir) / f"{args.name}-temperature.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": vars(args), "temperatures": temps.tolist(), "results": results}, indent=1))
    print(f"\nwrote {out} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
