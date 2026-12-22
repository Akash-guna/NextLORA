"""
World-model evaluation of one Manhattan model (nextlora/eval/world_model.py): NextLat's Table 1
metrics, the next-token cost and drift from W0, and the dynamics model's next-state losses.

    uv run python scripts/manhattan_eval.py --name w0 --model output/manhattan/w0 \
        --dynamics output/manhattan/frozen-seed1234/dynamics.pt
    uv run python scripts/manhattan_eval.py --name nextlat-half --model output/manhattan/nextlat-seed1234 --alpha 0.5

--model: W0 (a full model dir) or a LoRA adapter dir, merged into --original in float32; --alpha
scales the update (W = W0 + alpha * dW, every block matrix). --dynamics: a dynamics.pt for the
next-state losses (default: the adapter dir's own, if any; at alpha < 1 it was trained on the
full-strength model). Sample sizes default to more than NextLat's 100 trials, for paired comparisons
between models: every model sees the same pairs, prefixes and detour draws (fixed seeds).
Writes artifacts/analysis/manhattan-<name>.json.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nextlora.data.manhattan import Graph, ManhattanPackedDataset  # noqa: E402
from nextlora.eval import world_model as wm  # noqa: E402
from nextlora.eval.edits import scale_update  # noqa: E402
from nextlora.eval.scoring import device_and_autocast, load_model  # noqa: E402
from nextlora.models.nextlat import NextLatDynamicsModel  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True, help="W0 dir or LoRA adapter dir")
    parser.add_argument("--original", default="output/manhattan/w0")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--dynamics", default=None, help="dynamics.pt for next-state losses (default: --model's own)")
    parser.add_argument("--horizon", type=int, default=8, help="for the next-state losses (NextLat's Manhattan d)")
    parser.add_argument("--proj-factor", type=float, default=2.0)
    parser.add_argument("--data", default="data/manhattan")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--val-rows", type=int, default=2048, help="packed val rows for cost, drift and next-state losses")
    parser.add_argument("--rank-rows", type=int, default=256, help="packed val rows per latent-rank batch (NextLat: 256)")
    parser.add_argument("--rank-batches", type=int, default=4, help="latent-rank batches (NextLat: 1)")
    parser.add_argument("--next-token-trips", type=int, default=5000)
    parser.add_argument("--trajectories", type=int, default=5120, help="NextLat: 20 batches of 256")
    parser.add_argument("--compression-trials", type=int, default=500, help="NextLat: 100")
    parser.add_argument("--compression-samples", type=int, default=30)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--detour-trials", type=int, default=1000, help="NextLat: 100")
    parser.add_argument("--detour-prob", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip", nargs="*", default=[], help="metrics to skip, e.g. compression detour")
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def val_rows(path: Path, n: int, block: int) -> torch.Tensor:
    """The first n packed val rows, in the fixed order validation uses."""
    rows = []
    for example in ManhattanPackedDataset([path], block, shuffle=False):
        rows.append(example["input_ids"])
        if len(rows) == n:
            break
    return torch.stack(rows)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device, autocast = device_and_autocast(args.device)
    data = Path(args.data)
    start = time.perf_counter()
    results, timings = {}, {}

    def timed(key, fn):
        if key in args.skip:
            return
        t = time.perf_counter()
        results[key] = fn()
        timings[key] = round(time.perf_counter() - t, 1)
        print(f"{key}: {json.dumps(results[key])[:400]} ({timings[key]}s)", flush=True)

    graph = Graph.load(data)
    print(f"graph: {len(graph.valid_turns)} intersections, {len(graph.eval_pairs):,} eval pairs, "
          f"{len(graph.all_pairs):,} pairs ({time.perf_counter() - start:.0f}s)", flush=True)
    original = load_model(args.original, args.original, device)
    model = original
    if Path(args.model).resolve() != Path(args.original).resolve():
        model = load_model(args.model, args.original, device)
    if args.alpha != 1.0:
        assert model is not original, "--alpha scales an adapter's update"
        scale_update(model, original, args.alpha)

    rows = val_rows(data / "val_000000.bin", max(args.val_rows, args.rank_rows * args.rank_batches), args.block_size)
    timed("cost", lambda: wm.cost_and_drift(model, original, rows[:args.val_rows], autocast, device))
    dynamics_path = args.dynamics or (Path(args.model) / "dynamics.pt" if (Path(args.model) / "dynamics.pt").exists() else None)
    if dynamics_path:
        dynamics = NextLatDynamicsModel(model.config.hidden_size, args.proj_factor)
        dynamics.load_state_dict(torch.load(dynamics_path, map_location="cpu", weights_only=True))
        dynamics = dynamics.to(device).eval()
        timed("next_state", lambda: {**wm.next_state_losses(model, dynamics, rows[:args.val_rows], args.horizon, autocast, device),
                                     "dynamics": str(dynamics_path)})
    timed("latent_rank", lambda: wm.latent_rank(model, rows[:args.rank_rows * args.rank_batches], autocast, device,
                                                 batch_rows=args.rank_rows, micro=min(32, args.rank_rows)))

    test_trips = wm.documents(data / "test_000000.bin", max(args.next_token_trips, args.trajectories))
    timed("next_token_test", lambda: wm.next_token_test(model, graph, test_trips[:args.next_token_trips], autocast, device, args.block_size))
    pick = np.random.default_rng(args.seed)
    ood_pairs = [tuple(graph.all_pairs[i]) for i in pick.choice(len(graph.all_pairs), args.trajectories)]
    heldout_pairs = [(int(graph.id_to_word[t[0]]), int(graph.id_to_word[t[1]])) for t in test_trips[:args.trajectories]
                     if graph.id_to_word[t[0]].isdigit() and graph.id_to_word[t[1]].isdigit()]
    timed("valid_trajectories_ood", lambda: wm.valid_trajectories(model, graph, ood_pairs, autocast, device))
    timed("valid_trajectories_heldout", lambda: wm.valid_trajectories(model, graph, heldout_pairs, autocast, device))
    timed("compression", lambda: wm.sequence_compression(model, graph, args.compression_trials, args.compression_samples,
                                                          args.epsilon, args.seed, autocast, device))
    timed("detour", lambda: wm.detour_robustness(model, graph, args.detour_trials, args.detour_prob, args.seed, autocast, device))

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    out = Path(args.output_dir) / f"manhattan-{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {**vars(args), "commit": commit, "seconds": timings,
                                        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"},
                               "results": results}, indent=1))
    print(f"wrote {out} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
