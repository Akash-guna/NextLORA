"""
Are the intruders new directions, or blends of W0's own top directions? (mid-term feedback, Question 1)

    sbatch slurm/subspace.sbatch \
        --models nextlat-warm=output/stage1/stage1-nextlat-warm-seed1234 \
                 control=output/stage1/stage1-control-seed1234 \
        --name stage1

Weights only (float32, no data). For each layer matrix, the top-k singular vectors of the fine-tuned
matrix W_t = W0 + dW are compared with W0's singular vectors (sorted by singular value). For one
such vector x (left: output side, right: input side), with c_i its squared cosine with W0's i-th
singular vector:
  - best |cos| = max_i sqrt(c_i), as in intervene.py. A vector is an intruder below eps when the
    smaller of its left and right best |cos| is below eps (intervene.py's rule); that side is reported
  - overlap@m = sum_{i<m} c_i: the share of x inside W0's top-m subspace (chance: m / dim)
  - outside = 1 - sum_i c_i: the share outside W0's column (row) space; nonzero only on the long
    side of a non-square matrix
  - spread = (sum_i c_i)^2 / sum_i c_i^2: about how many of W0's directions x mixes
    (1: a single W0 direction; 2: an even blend of two)
  - the W0 indices holding most of x, W0's singular values there, and the relative gap of W0's
    spectrum at the main index, min(sigma_{i-1} - sigma_i, sigma_i - sigma_{i+1}) / sigma_i
  - sigma = u^T W0 v + u^T dW v: W0's share and the update's share of the singular value
A rotation inside W0's top subspace (nearby singular values mixing) has overlap@m close to 1 for m a
little above k, a spread of 2-3 and small gaps. A new direction has a low overlap and a large spread.
"subspace intruders" counts top-k vectors whose overlap@m is below 0.5 on either side: an intruder
definition that a rotation within W0's top-m subspace cannot trigger.
Writes artifacts/analysis/<name>-subspace.json (per-vector details for vectors below the largest eps).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from nextlora.eval.scoring import load_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0", help="starting model (Stage 1: W0)")
    parser.add_argument("--models", nargs="+", required=True,
                        help="name=dir: a LoRA adapter dir (merged into --original in float32) or a full model dir")
    parser.add_argument("--name", required=True)
    parser.add_argument("--k", type=int, default=10, help="top singular vectors of W_t checked (as in intervene.py)")
    parser.add_argument("--m", type=int, nargs="+", default=[10, 20, 50], help="sizes of W0's top subspace")
    parser.add_argument("--eps", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8])
    parser.add_argument("--show-eps", type=float, default=0.7, help="print every intruder below this eps")
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def side_stats(x: torch.Tensor, basis: torch.Tensor, s0: torch.Tensor, ms, top: int = 3) -> dict:
    """x: a unit vector. basis: W0's singular vectors on the same side, as columns, by singular value."""
    c = (basis.T @ x).double().cpu() ** 2
    total = c.sum()
    main = torch.topk(c, top)
    i = int(main.indices[0])
    below = s0[i - 1] - s0[i] if i > 0 else float("inf")
    above = s0[i] - s0[i + 1] if i + 1 < len(s0) else float("inf")
    return {
        "best_cos": c.max().sqrt().item(),
        "overlap": {str(m): c[:m].sum().item() for m in ms},
        "chance": {str(m): m / x.numel() for m in ms},
        "outside": max(0.0, 1.0 - total.item()),
        "spread": (total**2 / (c**2).sum()).item(),
        "main_indices": main.indices.tolist(),
        "main_shares": main.values.tolist(),
        "main_sigmas": s0[main.indices].tolist(),
        "gap": float(min(below, above) / s0[i]),
    }


@torch.no_grad()
def matrix_stats(w0: torch.Tensor, wt: torch.Tensor, k: int, ms) -> list[dict]:
    """Subspace statistics for each of W_t's top-k singular vectors, against W0's."""
    u0, s0, v0h = torch.linalg.svd(w0, full_matrices=False)
    ut, st, vth = torch.linalg.svd(wt, full_matrices=False)
    s0 = s0.double().cpu()
    delta = wt - w0
    out = []
    for j in range(k):
        u, v = ut[:, j], vth[j]
        left, right = side_stats(u, u0, s0, ms), side_stats(v, v0h.T, s0, ms)
        side = "left" if left["best_cos"] <= right["best_cos"] else "right"
        out.append({
            "j": j,
            "sigma": st[j].item(),
            "w0_share": (u @ w0 @ v).item(),
            "update_share": (u @ delta @ v).item(),
            "best_cos": min(left["best_cos"], right["best_cos"]),
            "side": side,
            "left": left,
            "right": right,
        })
    return out


def describe(vectors: list[dict], ms) -> dict:
    """Medians over a group of vectors, on each vector's intruding side (the smaller best |cos|)."""
    if not vectors:
        return {"n": 0}
    med = lambda xs: statistics.median(xs)  # noqa: E731
    on_side = [v[v["side"]] for v in vectors]
    return {
        "n": len(vectors),
        "median_best_cos": med([v["best_cos"] for v in vectors]),
        "median_overlap": {str(m): med([s["overlap"][str(m)] for s in on_side]) for m in ms},
        "chance": {str(m): med([s["chance"][str(m)] for s in on_side]) for m in ms},
        "median_outside": med([s["outside"] for s in on_side]),
        "median_spread": med([s["spread"] for s in on_side]),
        "median_gap": med([s["gap"] for s in on_side]),
        "median_update_share": med([v["update_share"] / v["sigma"] for v in vectors]),
    }


def summarize(per_matrix: dict, args) -> dict:
    flat = [v for vectors in per_matrix.values() for v in vectors]
    by_eps = {}
    for eps in args.eps:
        by_eps[str(eps)] = {
            "intruders": describe([v for v in flat if v["best_cos"] < eps], args.m),
            "others": describe([v for v in flat if v["best_cos"] >= eps], args.m),
        }
    low = lambda v, m: min(v["left"]["overlap"][str(m)], v["right"]["overlap"][str(m)]) < 0.5  # noqa: E731
    return {
        "vectors": len(flat),
        "by_eps": by_eps,
        "subspace_intruders": {str(m): sum(low(v, m) for v in flat) for m in args.m},
    }


def short(name: str) -> str:
    return name.removeprefix("model.").removesuffix(".weight")


def print_report(model_name: str, per_matrix: dict, summary: dict, args) -> None:
    ms = args.m
    print(f"\n=== {model_name}: {summary['vectors']} top-{args.k} vectors")
    head = "  ".join(f"ovl@{m:<3d}" for m in ms)
    print(f"  {'eps':>4s}  {'group':9s}  {'n':>4s}  {'best cos':>8s}  {head}  {'spread':>6s}  {'gap':>6s}  {'upd/sigma':>9s}")
    for eps, groups in summary["by_eps"].items():
        for group, d in groups.items():
            if d["n"] == 0:
                print(f"  {eps:>4s}  {group:9s}  {0:4d}")
                continue
            ovl = "  ".join(f"{d['median_overlap'][str(m)]:7.3f}" for m in ms)
            print(f"  {eps:>4s}  {group:9s}  {d['n']:4d}  {d['median_best_cos']:8.3f}  {ovl}  {d['median_spread']:6.2f}"
                  f"  {d['median_gap']:6.3f}  {d['median_update_share']:9.3f}")
    groups = [d for g in summary["by_eps"].values() for d in g.values() if d["n"] > 0]
    if groups:
        chance = ", ".join(f"m={m}: {groups[0]['chance'][str(m)]:.4f}" for m in ms)
        print(f"  (medians on each vector's intruding side; overlap of a random direction, median: {chance})")
    print(f"  subspace intruders (overlap@m < 0.5 on either side): "
          + ", ".join(f"m={m}: {n}" for m, n in summary["subspace_intruders"].items()))

    print(f"\n  intruders below eps {args.show_eps} (overlap and spread on the intruding side):")
    print(f"  {'matrix':28s} {'j':>2s}  {'sigma':>6s}  {'W0':>6s}  {'update':>6s}  {'cos':>5s}  side   {head}  {'spread':>6s}  "
          f"{'outside':>7s}  {'gap':>5s}  W0 indices (share)")
    for name, vectors in per_matrix.items():
        for v in vectors:
            if v["best_cos"] >= args.show_eps:
                continue
            s = v[v["side"]]
            ovl = "  ".join(f"{s['overlap'][str(m)]:7.3f}" for m in ms)
            mains = ", ".join(f"{i} ({c:.2f})" for i, c in zip(s["main_indices"], s["main_shares"]))
            print(f"  {short(name):28s} {v['j']:2d}  {v['sigma']:6.2f}  {v['w0_share']:6.2f}  {v['update_share']:6.2f}  "
                  f"{v['best_cos']:5.2f}  {v['side']:5s}  {ovl}  {s['spread']:6.2f}  {s['outside']:7.3f}  {s['gap']:5.3f}  {mains}")


def rounded(x, digits: int = 5):
    if isinstance(x, float):
        return float(f"{x:.{digits}g}")
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v, digits) for v in x]
    return x


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    start = time.perf_counter()
    original = load_model(args.original, args.original, "cpu")
    ref = dict(original.named_parameters())
    report = {"meta": {**vars(args), "device": str(device)}, "models": {}}
    for spec in args.models:
        name, path = spec.split("=", 1)
        tuned = load_model(path, args.original, "cpu")
        per_matrix = {}
        for pname, wt in tuned.named_parameters():
            if wt.ndim == 2 and "layers" in pname:
                per_matrix[pname] = matrix_stats(ref[pname].float().to(device), wt.float().to(device), args.k, args.m)
        summary = summarize(per_matrix, args)
        print_report(name, per_matrix, summary, args)
        loosest = max(args.eps)
        report["models"][name] = {
            "path": path,
            "summary": summary,
            "vectors": {short(n): [v for v in vs if v["best_cos"] < loosest] for n, vs in per_matrix.items()
                        if any(v["best_cos"] < loosest for v in vs)},
        }
        print(f"  ({time.perf_counter() - start:.0f}s)")
        del tuned

    out = Path(args.output_dir) / f"{args.name}-subspace.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rounded(report), indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
