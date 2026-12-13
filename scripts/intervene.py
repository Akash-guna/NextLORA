"""
Stage 2 intervention: scale a fine-tuned model's intruder dimensions and measure what changes.

    sbatch slurm/intervene.sbatch --tuned output/stage1/pilot-nextlat-warm-seed1234 --name pilot-nextlat-warm

For each layer weight matrix W_t of the fine-tuned model (a LoRA adapter merged into --original in
float32), a top-k singular vector is an intruder if its best |cos| with every singular vector of
the starting matrix W0 is below eps, on the left or the right side. Scaling follows Shuttleworth
et al.:  W = W_t + (lambda - 1) * sigma_j * u_j v_j^T.

Conditions, each scored on the same val rows:
  - the starting model and the unmodified fine-tuned model
  - intruders removed (lambda = 0), for each eps
  - the same number of random non-intruder top-k directions removed from the same matrices
  - the whole update halved (W0 + 0.5 * dW)
Scores: next-token loss, entropy, loss by document position, KL from the starting model, f_psi's
MSE and KL (the run's dynamics.pt), and hidden-state effective rank. Writes
artifacts/analysis/<name>-intervene.json.
"""

import argparse
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from analyze import load_model, packed_rows
from nextlora.eval import analysis, reference
from nextlora.models.finetune import EOS_ID, document_attention_mask, document_position_ids
from nextlora.models.nextlat import NextLatDynamicsModel, nextlat_losses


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
    parser.add_argument("--per-direction-eps", type=float, default=None,
                        help="instead of the group conditions: remove each intruder below this eps on its own")
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


@torch.no_grad()
def top_directions(original, tuned, k: int, device) -> dict:
    """Per layer matrix: the top-k singular triplets of W_t and each one's best |cos| with W0 (min of left, right)."""
    ref = dict(original.named_parameters())
    info = {}
    for name, wt in tuned.named_parameters():
        if wt.ndim != 2 or "layers" not in name:
            continue
        u0, _, v0h = torch.linalg.svd(ref[name].float().to(device), full_matrices=False)
        ut, st, vth = torch.linalg.svd(wt.float().to(device), full_matrices=False)
        cos_left = (ut[:, :k].T @ u0).abs().max(dim=1).values
        cos_right = (vth[:k] @ v0h.T).abs().max(dim=1).values
        info[name] = {"u": ut[:, :k], "s": st[:k], "v": vth[:k], "cos": torch.minimum(cos_left, cos_right)}
    return info


@torch.no_grad()
def scale_directions(model, info, edits, lam: float) -> dict:
    """W += (lam - 1) * sigma_j u_j v_j^T for each (matrix, j). Returns the original weights for restore()."""
    params = dict(model.named_parameters())
    saved = {}
    for name, j in edits:
        saved.setdefault(name, params[name].detach().clone())
        d = info[name]
        params[name].add_((lam - 1) * d["s"][j] * torch.outer(d["u"][:, j], d["v"][j]))
    return saved


@torch.no_grad()
def remove_update_part(model, original, info, edits) -> dict:
    """
    Remove only the update's contribution along the given directions, keeping W0's: per matrix,
    W = W_t - U U^T dW V V^T with dW = W_t - W0 and U, V the directions' singular vectors of W_t.
    Returns the original weights for restore().
    """
    params, ref = dict(model.named_parameters()), dict(original.named_parameters())
    by_matrix = {}
    for name, j in edits:
        by_matrix.setdefault(name, []).append(j)
    saved = {}
    for name, idx in by_matrix.items():
        saved[name] = params[name].detach().clone()
        u, v = info[name]["u"][:, idx], info[name]["v"][idx].T
        delta = params[name] - ref[name]
        params[name].sub_(u @ (u.T @ delta @ v) @ v.T)
    return saved


def select_edits(info, eps: float, k: int, rng: random.Random) -> dict:
    """
    The (matrix, j) pairs to remove at this eps: the intruders (top-k directions whose best |cos|
    with W0 is below eps) and, as a control, the same number of random non-intruder top-k
    directions from the same matrices, drawn from rng.
    """
    intruders = [(name, j) for name, d in info.items() for j in range(k) if d["cos"][j] < eps]
    controls = []
    for name, j in intruders:
        pool = [jj for jj in range(k) if info[name]["cos"][jj] >= eps and (name, jj) not in controls]
        if pool:
            controls.append((name, rng.choice(pool)))
    return {"intruders": intruders, "random": controls}


def remove(model, original, info, edits, mode: str) -> dict:
    """mode "direction": delete the whole singular direction of W_t (Shuttleworth et al.'s scaling,
    lambda = 0), including W0's share. mode "update": delete only the update's part along it."""
    if mode == "update":
        return remove_update_part(model, original, info, edits)
    return scale_directions(model, info, edits, 0.0)


@torch.no_grad()
def scale_update(model, original, factor: float | dict) -> dict:
    """W = W0 + factor * (W_t - W0) for every layer matrix; a dict gives each matrix its own factor
    (keyed by parameter name, as scripts/learn_alpha.py writes them)."""
    params, ref = dict(model.named_parameters()), dict(original.named_parameters())
    if isinstance(factor, dict):
        layer = {n for n, w in params.items() if w.ndim == 2 and "layers" in n}
        assert set(factor) == layer, f"factors for {len(factor)} matrices, the model has {len(layer)} layer matrices"
    saved = {}
    for name, w in params.items():
        if w.ndim == 2 and "layers" in name:
            saved[name] = w.detach().clone()
            f = factor[name] if isinstance(factor, dict) else factor
            w.copy_(ref[name] + f * (w - ref[name]))
    return saved


@torch.no_grad()
def restore(model, saved: dict) -> None:
    params = dict(model.named_parameters())
    for name, w in saved.items():
        params[name].copy_(w)


def run(model, ids, autocast):
    """Final hidden states, token embeddings and logits, computed as in training (models/finetune.py)."""
    with autocast():
        hidden = model.get_decoder()(
            input_ids=ids,
            attention_mask=document_attention_mask(ids),
            position_ids=document_position_ids(ids),
            use_cache=False,
        ).last_hidden_state
        return hidden, model.get_input_embeddings()(ids), model.get_output_embeddings()(hidden)


@torch.no_grad()
def evaluate(model, original, dynamics, args, autocast, device) -> dict:
    n_buckets = int(analysis.position_bucket(torch.tensor(args.block_size - 1))) + 1
    by_pos = torch.zeros(2, n_buckets, dtype=torch.float64, device=device)  # tokens, loss
    totals = dict.fromkeys(("loss", "entropy", "kl_from_ref", "mse", "kl_psi"), 0.0)
    tokens, batches, rank_hidden = 0, 0, []
    for i, ids in enumerate(packed_rows(args.val, args.rows, args.block_size, args.micro_batch)):
        ids = ids.to(device)
        targets = ids[:, 1:]
        hidden, embeds, logits = run(model, ids, autocast)
        _, _, ref_logits = run(original, ids, autocast) if model is not original else (None, None, logits)
        logp, loss, entropy, _ = reference.token_stats(logits[:, :-1], targets)
        logp_ref = F.log_softmax(ref_logits[:, :-1].float(), dim=-1)
        kl = (logp_ref.exp() * (logp_ref - logp)).sum(-1)
        with autocast():
            _, mse, kl_psi, _ = nextlat_losses(
                hidden, embeds, targets, ids == EOS_ID, model.get_output_embeddings(), dynamics, detach_input=True
            )
        n = loss.numel()
        tokens += n
        totals["loss"] += loss.sum().item()
        totals["entropy"] += entropy.sum().item()
        totals["kl_from_ref"] += kl.sum().item()
        totals["mse"] += mse.item()
        totals["kl_psi"] += kl_psi.item()
        batches += 1
        bucket = analysis.position_bucket(document_position_ids(ids)[:, :-1]).flatten()
        by_pos[0].index_add_(0, bucket, torch.ones_like(loss).flatten().double())
        by_pos[1].index_add_(0, bucket, loss.flatten().double())
        if i < 4:  # the same 16-row sample as val/hidden_effective_rank in training
            rank_hidden.append(hidden.float().flatten(0, 1))
    count, loss_sum = by_pos.cpu()
    return {
        "loss": totals["loss"] / tokens,
        "entropy": totals["entropy"] / tokens,
        "kl_from_ref": totals["kl_from_ref"] / tokens,
        "f_psi_mse": totals["mse"] / batches,
        "f_psi_kl": totals["kl_psi"] / batches,
        "hidden_effective_rank": analysis.effective_rank(torch.linalg.svdvals(torch.cat(rank_hidden))),
        "loss_by_position": {analysis.bucket_label(b): (loss_sum[b] / count[b]).item() for b in range(n_buckets) if count[b] > 0},
    }


@torch.no_grad()
def per_direction(original, tuned, dynamics, info, args, autocast, device) -> dict:
    """
    Remove each intruder below args.per_direction_eps on its own and score the model, recording the
    intruder's singular value, its share from the update (|u^T dW v|), its best |cos| with W0, and,
    for matrices writing into the residual stream (o_proj, down_proj), its readout gain: ||E u||
    relative to the head's average gain ||E||_F / sqrt(d).
    """
    embedding = tuned.get_output_embeddings().weight.float()
    mean_gain = (embedding.norm() / embedding.shape[1] ** 0.5).item()
    ref, params = dict(original.named_parameters()), dict(tuned.named_parameters())
    base = evaluate(tuned, original, dynamics, args, autocast, device)
    intruders = [(n, j) for n, d in info.items() for j in range(args.k) if d["cos"][j] < args.per_direction_eps]
    print(f"{len(intruders)} intruders below eps {args.per_direction_eps}")
    rows = []
    for i, (name, j) in enumerate(intruders):
        d = info[name]
        u, v = d["u"][:, j], d["v"][j]
        delta = params[name] - ref[name]
        writes_residual = name.endswith(("o_proj.weight", "down_proj.weight"))
        saved = remove(tuned, original, info, [(name, j)], args.remove)
        r = evaluate(tuned, original, dynamics, args, autocast, device)
        restore(tuned, saved)
        rows.append({
            "matrix": name,
            "j": j,
            "sigma": d["s"][j].item(),
            "from_update": (u @ delta @ v).item(),
            "best_cos": d["cos"][j].item(),
            "readout_gain": (embedding @ u).norm().item() / mean_gain if writes_residual else None,
            "d_cost": r["loss"] - base["loss"],
            "d_f_psi_mse": r["f_psi_mse"] - base["f_psi_mse"],
            "d_f_psi_kl": r["f_psi_kl"] - base["f_psi_kl"],
            "d_entropy": r["entropy"] - base["entropy"],
            "d_rank": r["hidden_effective_rank"] - base["hidden_effective_rank"],
            "d_loss_512": r["loss_by_position"].get("512-1023", float("nan")) - base["loss_by_position"].get("512-1023", float("nan")),
        })
        print(f"[{i + 1}/{len(intruders)}] {name} j={j} done")
    return {"base": base, "intruders": rows}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    start = time.perf_counter()

    original = load_model(args.original, args.original, device)
    tuned = load_model(args.tuned, args.original, device)
    dynamics = NextLatDynamicsModel(tuned.config.hidden_size, args.proj_factor)
    dynamics.load_state_dict(torch.load(Path(args.tuned) / "dynamics.pt", map_location="cpu", weights_only=True))
    dynamics = dynamics.to(device).eval()
    tag = "-update" if args.remove == "update" else ""  # keep the whole-direction results' names
    info = top_directions(original, tuned, args.k, device)
    print(f"loaded models and SVDs ({time.perf_counter() - start:.0f}s)")

    if args.per_direction_eps is not None:
        report = per_direction(original, tuned, dynamics, info, args, autocast, device)
        rows = sorted(report["intruders"], key=lambda r: r["d_cost"])
        print("\nmatrix                          j  best_cos  sigma   from_dW  readout   d_cost    d_mse     d_entropy")
        for r in rows:
            gain = f"{r['readout_gain']:7.2f}" if r["readout_gain"] is not None else "      -"
            print(f"{r['matrix'].replace('model.layers.', 'L').replace('.weight', ''):30s} {r['j']:2d}  {r['best_cos']:.3f}  "
                  f"{r['sigma']:7.3f} {r['from_update']:+7.3f} {gain}  {r['d_cost']:+.4f}  {r['d_f_psi_mse']:+.4f}  {r['d_entropy']:+.4f}")
        total = sum(r["d_cost"] for r in rows)
        print(f"\nsum of individual cost changes {total:+.4f} (compare with removing all at once in the group run)")
        out = Path(args.output_dir) / f"{args.name}-perdir-eps{args.per_direction_eps}{tag}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"meta": vars(args), **report}, indent=1))
        print(f"wrote {out} ({time.perf_counter() - start:.0f}s)")
        return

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
