"""
Learned non-uniform scaling of a NextLat adapter, post hoc (extension).

    sbatch slurm/learn_alpha.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm

Uniform scaling, W = W0 + alpha * dW, trades f_psi's gain against a cost that is close to the KL
from W0 (scripts/tradeoff.py). Here each group of layer matrices gets its own strength alpha_g in
[0, alpha_max], learned by gradient descent on

    lambda_mse * f_psi MSE + lambda_kl * f_psi KL  +  mu * KL(W0 || model)

on Part B training rows. The base weights, the adapter and f_psi (the run's own dynamics.pt) stay
frozen; only the alphas move. f_psi's losses reach the alphas the way NextLat's reach the model
(through f_psi's input; targets and teacher detached). Groups: each layer matrix (24 x 7), each
layer, or each module type. One fit per mu traces a frontier.

Uniform alphas are scored on the same val rows with the same f_psi, so each learned point is
compared with the uniform curve at the same KL from W0 and at the same cost (interpolated). The
run's f_psi was trained on the unscaled model, which handicaps small alphas equally in both families;
--refit-steps N instead fits a fresh f_psi to every scored model first, as in tradeoff.py.

Writes artifacts/analysis/<name>-learned-alpha.json, plus <name>-alphas-mu<mu>.json per mu: the
alphas keyed by layer matrix, which benchmarks.py accepts as name=<adapter dir>@<that json>.
"""

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from analyze import load_model, module_of, packed_rows
from intervene import evaluate, run
from nextlora.models.finetune import EOS_ID
from nextlora.models.nextlat import NextLatDynamicsModel, nextlat_losses
from tradeoff import refit_dynamics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0")
    parser.add_argument("--tuned", required=True, help="LoRA adapter dir with dynamics.pt")
    parser.add_argument("--name", required=True)
    parser.add_argument("--group", choices=["matrix", "layer", "module"], default="matrix")
    parser.add_argument("--mus", type=float, nargs="+", default=[3.0, 6.0, 12.0, 25.0], help="weights on KL from W0")
    parser.add_argument("--uniform", type=float, nargs="+", default=[0.0, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])
    parser.add_argument("--alpha-init", type=float, default=0.5)
    parser.add_argument("--alpha-max", type=float, default=1.0, help="1: never beyond the trained update")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rows-per-step", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.05, help="Adam, on the alphas' logits")
    parser.add_argument("--lambda-mse", type=float, default=1.0)
    parser.add_argument("--lambda-kl", type=float, default=1.0)
    parser.add_argument("--train", default="data/fineweb/part_b/fineweb_train_000001.bin")
    parser.add_argument("--val", default="data/fineweb/part_a/fineweb_val_000000.bin")
    parser.add_argument("--rows", type=int, default=256, help="val rows for scoring")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=4, help="val micro-batch")
    parser.add_argument("--refit-steps", type=int, default=0, help="0: score with the run's own f_psi")
    parser.add_argument("--refit-rows", type=int, default=4)
    parser.add_argument("--refit-lr", type=float, default=2e-4)
    parser.add_argument("--proj-factor", type=float, default=1.6)
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


class ScaledAdapter:
    """Multiplies each LoRA module's update by its group's alpha (a forward hook on lora_B)."""

    def __init__(self, model, group: str):
        from peft.tuners.lora import LoraLayer

        self.names, self.groups, self.index = [], [], []
        for name, module in model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            param = name.removeprefix("base_model.model.") + ".weight"  # the merged model's parameter name
            assert "layers" in param, param
            layer, kind = module_of(param)
            key = {"matrix": param, "layer": f"layer {layer}", "module": kind}[group]
            if key not in self.groups:
                self.groups.append(key)
            idx = self.groups.index(key)
            self.names.append(param)
            self.index.append(idx)
            (adapter,) = module.lora_B.keys()
            module.lora_B[adapter].register_forward_hook(lambda m, i, out, idx=idx: out * self.alpha[idx].to(out.dtype))
        self.alpha = None

    def per_matrix(self, alpha: torch.Tensor) -> dict:
        return {n: alpha[i].item() for n, i in zip(self.names, self.index)}


def fit(model, original, dynamics, scaler, mu: float, args, autocast, device) -> tuple[torch.Tensor, list]:
    n = len(scaler.groups)
    init = min(max(args.alpha_init / args.alpha_max, 1e-4), 1 - 1e-4)
    logits = torch.full((n,), math.log(init / (1 - init)), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=args.lr)
    curve = []
    rows = packed_rows(args.train, args.steps * args.rows_per_step, args.block_size, args.rows_per_step)
    for step, ids in enumerate(rows):
        ids = ids.to(device)
        with torch.no_grad():
            _, _, ref_logits = run(original, ids, autocast)
            logp_ref = F.log_softmax(ref_logits[:, :-1].float(), dim=-1)
            del ref_logits
        scaler.alpha = args.alpha_max * torch.sigmoid(logits)
        hidden, embeds, out_logits = run(model, ids, autocast)
        kl_ref = (logp_ref.exp() * (logp_ref - F.log_softmax(out_logits[:, :-1].float(), dim=-1))).sum(-1).mean()
        del out_logits
        with autocast():
            _, mse, kl_psi, _ = nextlat_losses(
                hidden, embeds, ids[:, 1:], ids == EOS_ID, model.get_output_embeddings(), dynamics, compute_ntp=False
            )
        loss = args.lambda_mse * mse + args.lambda_kl * kl_psi + mu * kl_ref
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == args.steps - 1:
            a = scaler.alpha.detach()
            curve.append({"step": step, "f_psi_mse": mse.item(), "f_psi_kl": kl_psi.item(), "kl_from_ref": kl_ref.item(),
                          "alpha_mean": a.mean().item(), "alpha_min": a.min().item(), "alpha_max": a.max().item()})
            print(f"  mu {mu:g} step {step:4d}  f_psi mse {mse.item():.4f} kl {kl_psi.item():.4f}  kl_ref {kl_ref.item():.4f}  "
                  f"alpha mean {a.mean():.3f} [{a.min():.3f}, {a.max():.3f}]", flush=True)
    return (args.alpha_max * torch.sigmoid(logits)).detach(), curve


def score(model, original, dynamics, run_state, args, autocast, device) -> dict:
    if args.refit_steps > 0:
        dynamics = refit_dynamics(model, run_state, args, autocast, device)
    with torch.no_grad():
        r = evaluate(model, original, dynamics, args, autocast, device)
    r.pop("loss_by_position")
    return r


def interpolate(x: float, xs: list, ys: list) -> float:
    """Piecewise-linear y(x) along the uniform curve (xs increasing); nan outside it."""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0
    return float("nan")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    start = time.perf_counter()

    from peft import PeftModel

    original = load_model(args.original, args.original, device)
    original.requires_grad_(False)
    model = PeftModel.from_pretrained(load_model(args.original, args.original, "cpu"), args.tuned).to(device).eval()
    model.requires_grad_(False)
    run_state = torch.load(Path(args.tuned) / "dynamics.pt", map_location="cpu", weights_only=True)
    dynamics = NextLatDynamicsModel(original.config.hidden_size, args.proj_factor)
    dynamics.load_state_dict(run_state)
    dynamics = dynamics.to(device).eval().requires_grad_(False)
    scaler = ScaledAdapter(model, args.group)
    n = len(scaler.groups)
    print(f"{len(scaler.names)} adapted matrices in {n} groups ({args.group}); loaded ({time.perf_counter() - start:.0f}s)")

    uniform = []
    for a in args.uniform:
        scaler.alpha = torch.full((n,), a, device=device)
        uniform.append({"alpha": a, **score(model, original, dynamics, run_state, args, autocast, device)})
        print(f"uniform alpha {a}: kl_ref {uniform[-1]['kl_from_ref']:.4f}  f_psi kl {uniform[-1]['f_psi_kl']:.4f}  "
              f"({time.perf_counter() - start:.0f}s)", flush=True)
    w0_loss = next(u["loss"] for u in uniform if u["alpha"] == 0.0) if 0.0 in args.uniform else float("nan")
    for u in uniform:
        u["cost"] = u["loss"] - w0_loss
    curve = sorted(uniform, key=lambda u: u["kl_from_ref"])

    learned = []
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mu in args.mus:
        alpha, train_curve = fit(model, original, dynamics, scaler, mu, args, autocast, device)
        scaler.alpha = alpha
        r = score(model, original, dynamics, run_state, args, autocast, device)
        r["cost"] = r["loss"] - w0_loss
        for metric in ("f_psi_kl", "f_psi_mse"):
            for x in ("kl_from_ref", "cost"):
                ref = interpolate(r[x], [u[x] for u in curve], [u[metric] for u in curve])
                r[f"uniform_{metric}_at_same_{x}"] = ref
                r[f"gain_{metric}_at_same_{x}"] = ref - r[metric]  # positive: learned is better
        per_matrix = scaler.per_matrix(alpha)
        learned.append({"mu": mu, **r, "alphas": dict(zip(scaler.groups, alpha.tolist())), "train_curve": train_curve})
        (out_dir / f"{args.name}-alphas-mu{mu:g}.json").write_text(json.dumps({"mu": mu, "alphas": per_matrix}, indent=1))
        print(f"mu {mu:g}: kl_ref {r['kl_from_ref']:.4f} cost {r['cost']:+.4f} f_psi kl {r['f_psi_kl']:.4f} "
              f"(uniform at the same KL: {r['uniform_f_psi_kl_at_same_kl_from_ref']:.4f}) ({time.perf_counter() - start:.0f}s)",
              flush=True)

    print(f"\nf_psi: {'re-fitted, ' + str(args.refit_steps) + ' steps' if args.refit_steps else 'the run own'}; groups: {args.group}")
    print("                 kl_ref   cost     f_psi_kl  f_psi_mse   uniform f_psi_kl at same kl_ref / same cost")
    for u in uniform:
        print(f"uniform {u['alpha']:5.3f}    {u['kl_from_ref']:.4f}  {u['cost']:+.4f}  {u['f_psi_kl']:.4f}    {u['f_psi_mse']:.4f}")
    for r in learned:
        print(f"learned mu {r['mu']:<5g} {r['kl_from_ref']:.4f}  {r['cost']:+.4f}  {r['f_psi_kl']:.4f}    {r['f_psi_mse']:.4f}"
              f"     {r['uniform_f_psi_kl_at_same_kl_from_ref']:.4f} / {r['uniform_f_psi_kl_at_same_cost']:.4f}")

    for r in learned:
        layers, kinds = {}, {}
        for name, a in scaler.per_matrix(torch.tensor([r["alphas"][g] for g in scaler.groups])).items():
            layer, kind = module_of(name)
            layers.setdefault(layer, []).append(a)
            kinds.setdefault(kind, []).append(a)
        print(f"\nmu {r['mu']:g} alphas, mean by layer: " + " ".join(f"{l}:{sum(v) / len(v):.2f}" for l, v in sorted(layers.items())))
        print(f"mu {r['mu']:g} alphas, mean by module: " + " ".join(f"{k}:{sum(v) / len(v):.2f}" for k, v in kinds.items()))

    out = out_dir / f"{args.name}-learned-alpha{'-refit' + str(args.refit_steps) if args.refit_steps else ''}.json"
    out.write_text(json.dumps({"meta": vars(args), "groups": scaler.groups, "uniform": uniform, "learned": learned}, indent=1))
    print(f"\nwrote {out} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
