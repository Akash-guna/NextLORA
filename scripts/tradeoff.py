"""
Compression-vs-cost trade-off curves for a fine-tuned NextLat adapter, post hoc.

    sbatch slurm/tradeoff.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --refit-steps 0
    sbatch slurm/tradeoff.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --refit-steps 300

Two families of edits of every layer matrix, with dW = W_t - W0:
  uniform:               W = W0 + alpha * dW
  intruder-preserving:   W = W0 + dW_I + alpha * (dW - dW_I),   dW_I = U_I U_I^T dW V_I V_I^T
where U_I, V_I are the matrix's intruder singular vectors (top-k vectors of W_t whose best |cos|
with W0's singular vectors is below eps, left or right). alpha = 0 is W0 (uniform) or "intruders
only" (intruder-preserving).

Each condition is scored on the same val rows: cost (next-token loss minus W0's), entropy, KL from
W0, hidden-state rank, and compression as f_psi's MSE and KL. With --refit-steps 0, f_psi is the
run's own (trained with the unedited model), which penalizes edited models for the mismatch. With
--refit-steps N, a fresh f_psi is fitted to each edited model first (warm-started from the run's,
model frozen, N steps on Part B training rows), so every condition is judged by an f_psi fitted to it.
Writes artifacts/analysis/<name>-tradeoff[-refit<N>].json.
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from analyze import load_model, packed_rows
from intervene import evaluate, restore, run, top_directions
from nextlora.models.finetune import EOS_ID
from nextlora.models.nextlat import NextLatDynamicsModel, nextlat_losses


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0")
    parser.add_argument("--tuned", required=True, help="LoRA adapter dir with dynamics.pt")
    parser.add_argument("--name", required=True)
    parser.add_argument("--val", default="data/fineweb/part_a/fineweb_val_000000.bin")
    parser.add_argument("--train", default="data/fineweb/part_b/fineweb_train_000001.bin", help="rows for the f_psi re-fit")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--eps", type=float, default=0.7, help="intruder threshold for the preserving edit")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--refit-steps", type=int, default=0, help="0: score with the run's own f_psi")
    parser.add_argument("--refit-rows", type=int, default=4, help="rows per re-fit step")
    parser.add_argument("--refit-lr", type=float, default=2e-4)
    parser.add_argument("--proj-factor", type=float, default=1.6)
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


@torch.no_grad()
def intruder_parts(original, tuned, info, eps: float) -> dict:
    """Per matrix with intruders: dW_I, the part of dW = W_t - W0 in the intruder subspace."""
    ref, params = dict(original.named_parameters()), dict(tuned.named_parameters())
    parts = {}
    for name, d in info.items():
        idx = [j for j in range(len(d["cos"])) if d["cos"][j] < eps]
        if not idx:
            continue
        u, v = d["u"][:, idx], d["v"][idx].T  # (out, p), (in, p), orthonormal columns
        delta = params[name] - ref[name]
        parts[name] = u @ (u.T @ delta @ v) @ v.T
    return parts


@torch.no_grad()
def set_weights(tuned, original, tuned_weights: dict, alpha: float, parts: dict | None) -> None:
    """W = W0 + alpha * dW, or W0 + dW_I + alpha * (dW - dW_I) where parts has dW_I."""
    ref, params = dict(original.named_parameters()), dict(tuned.named_parameters())
    for name, wt in tuned_weights.items():
        delta = wt.to(ref[name].device) - ref[name]
        if parts is not None and name in parts:
            new = ref[name] + parts[name] + alpha * (delta - parts[name])
        else:
            new = ref[name] + alpha * delta
        params[name].copy_(new)


def refit_dynamics(model, init_state: dict, args, autocast, device) -> NextLatDynamicsModel:
    """A fresh f_psi fitted to this model's hidden states (model frozen), warm-started from init_state."""
    dynamics = NextLatDynamicsModel(model.config.hidden_size, args.proj_factor)
    dynamics.load_state_dict(init_state)
    dynamics = dynamics.to(device).train()
    decay = [p for p in dynamics.parameters() if p.dim() >= 2]
    no_decay = [p for p in dynamics.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.refit_lr, betas=(0.9, 0.95),
    )
    rows = packed_rows(args.train, args.refit_steps * args.refit_rows, args.block_size, args.refit_rows)
    for ids in rows:
        ids = ids.to(device)
        with torch.no_grad():
            hidden, embeds, _ = run(model, ids, autocast)
        with autocast():
            _, mse, kl, _ = nextlat_losses(
                hidden, embeds, ids[:, 1:], ids == EOS_ID, model.get_output_embeddings(), dynamics, detach_input=True
            )
        (mse + kl).backward()
        torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return dynamics.eval()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    start = time.perf_counter()

    original = load_model(args.original, args.original, device)
    tuned = load_model(args.tuned, args.original, device)
    run_dynamics_state = torch.load(Path(args.tuned) / "dynamics.pt", map_location="cpu", weights_only=True)
    run_dynamics = NextLatDynamicsModel(tuned.config.hidden_size, args.proj_factor)
    run_dynamics.load_state_dict(run_dynamics_state)
    run_dynamics = run_dynamics.to(device).eval()

    info = top_directions(original, tuned, args.k, device)
    parts = intruder_parts(original, tuned, info, args.eps)
    # fine-tuned layer weights, kept on the CPU (a GPU copy plus two models and the f_psi re-fit
    # exceeds 40 GB)
    tuned_weights = {n: p.detach().to("cpu", copy=True) for n, p in tuned.named_parameters() if p.ndim == 2 and "layers" in n}
    n_intruders = sum(int((d["cos"] < args.eps).sum()) for d in info.values())
    print(f"loaded, SVDs done; {n_intruders} intruder directions in {len(parts)} matrices at eps {args.eps} "
          f"({time.perf_counter() - start:.0f}s)")

    results = []
    for family in ("uniform", "intruder-preserving"):
        for alpha in args.alphas:
            if family == "intruder-preserving" and alpha == 1.0:
                continue  # identical to uniform at alpha 1
            set_weights(tuned, original, tuned_weights, alpha, parts if family == "intruder-preserving" else None)
            dynamics = (
                refit_dynamics(tuned, run_dynamics_state, args, autocast, device) if args.refit_steps > 0 else run_dynamics
            )
            r = evaluate(tuned, original, dynamics, args, autocast, device)
            results.append({"family": family, "alpha": alpha, **r})
            print(f"{family} alpha {alpha} done ({time.perf_counter() - start:.0f}s)")
    restore(tuned, tuned_weights)

    w0 = next(r for r in results if r["family"] == "uniform" and r["alpha"] == 0.0)
    full = next(r for r in results if r["family"] == "uniform" and r["alpha"] == 1.0)
    span = w0["f_psi_mse"] - full["f_psi_mse"]
    for r in results:
        r["cost"] = r["loss"] - w0["loss"]
        r["cost_share"] = r["cost"] / (full["loss"] - w0["loss"])
        r["compression_share"] = (w0["f_psi_mse"] - r["f_psi_mse"]) / span if span else float("nan")

    print(f"\nf_psi: {'re-fitted, ' + str(args.refit_steps) + ' steps' if args.refit_steps else 'the run own'}; intruders at eps {args.eps}")
    print("family                alpha   cost     cost%   compression%  f_psi_mse  entropy  rank    kl_ref")
    for r in results:
        print(f"{r['family']:21s} {r['alpha']:5.2f}  {r['cost']:+.4f}  {100 * r['cost_share']:6.1f}  {100 * r['compression_share']:11.1f}"
              f"   {r['f_psi_mse']:.4f}     {r['entropy']:.4f}  {r['hidden_effective_rank']:6.1f}  {r['kl_from_ref']:.4f}")

    suffix = f"-refit{args.refit_steps}" if args.refit_steps else ""
    out = Path(args.output_dir) / f"{args.name}-tradeoff{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": vars(args), "n_intruders": n_intruders, "results": results}, indent=1))
    print(f"\nwrote {out} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
