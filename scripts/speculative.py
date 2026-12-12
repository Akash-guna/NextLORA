"""
Self-speculative decoding with f_psi, following NextLat (models/model_nextlat.py:speculative_propose,
utils/speculative_sampling.py) with greedy decoding (NextLat's spec_eval_top_k = 1).

    sbatch slurm/speculative.sbatch \
        --models frozen=output/stage1/stage1-frozen-seed1234 \
                 control=output/stage1/stage1-control-seed1234 \
                 nextlat=output/stage1/stage1-nextlat-warm-seed1234 \
                 nextlat-half=output/stage1/stage1-nextlat-warm-seed1234@0.5 \
        --name stage1

Each round: the model's next token from the last hidden state is the first draft (position 1, the
model's own prediction), then f_psi is rolled forward gamma - 1 steps on its own predicted states,
each giving a further draft token through the output head. One forward pass verifies all drafts;
the longest prefix that matches the model's greedy tokens is kept, plus the model's next token.

Models: a directory with dynamics.pt and either a LoRA adapter (merged into --original in float32;
"dir@alpha" scales the update, W = W0 + alpha * dW) or no adapter (the frozen arm: W0 itself).
"target+drafter_dir" drafts with drafter_dir's dynamics.pt instead of the target's own, e.g. an
EAGLE head trained on the NextLat model by the frozen arm. A target with config.json is a full model.
The drafter is f_psi or EAGLE's head (nextlora/models/eagle.py), told apart by dynamics.pt's keys.
EAGLE's head attends over the earlier (h, x) pairs, so each draft step re-reads them all (the
target's states for the verified prefix, its own predictions for the drafts), without a KV cache,
as the target itself is re-run.
Prompts: the first --prompt-tokens tokens of val documents, starting with EOS as in training.
Reports, as NextLat does, acceptance excluding position 1: acceptance_rate (accepted / drafted at
positions 2+) and avg_accepted_tokens_per_step (accepted drafts at positions 2+ per round), plus
tokens per verification pass and per-position acceptance. --check-exact compares the output with
plain greedy generation for the first prompts.
Writes artifacts/analysis/<name>-speculative.json.
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from analyze import load_model
from intervene import run, scale_update
from tradeoff import refit_dynamics
from nextlora.data.fineweb import _load_data_shard
from nextlora.models.eagle import load_drafter
from nextlora.models.finetune import EOS_ID


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0")
    parser.add_argument("--models", nargs="+", required=True, help="name=dir or name=dir@alpha")
    parser.add_argument("--name", required=True)
    parser.add_argument("--val", default="data/fineweb/part_a/fineweb_val_000000.bin")
    parser.add_argument("--prompts", type=int, default=64)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--gamma", type=int, default=6, help="drafted tokens per round (NextLat: 6)")
    parser.add_argument("--check-exact", type=int, default=2, help="prompts compared with plain greedy decoding")
    parser.add_argument("--refit-steps", type=int, default=0,
                        help="for scaled adapters (alpha != 1): fit f_psi to the scaled model first, model frozen")
    parser.add_argument("--refit-rows", type=int, default=4)
    parser.add_argument("--refit-lr", type=float, default=5e-5)
    parser.add_argument("--train", default="data/fineweb/part_b/fineweb_train_000001.bin", help="rows for the f_psi re-fit")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--proj-factor", type=float, default=1.6)
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def collect_prompts(path: str, n: int, length: int) -> list[torch.Tensor]:
    """The first `length` tokens of the first n val documents that are long enough, each starting with EOS."""
    tokens = _load_data_shard(Path(path)).to(torch.long)
    eos = (tokens == EOS_ID).nonzero().flatten().tolist()
    prompts = []
    for start, end in zip(eos, eos[1:]):
        if end - start >= length:
            prompts.append(tokens[start : start + length].unsqueeze(0))
            if len(prompts) == n:
                break
    return prompts


@torch.no_grad()
def propose(model, dynamics, seq, steps: int, autocast):
    """Position 1: the model's own next token; positions 2+: the drafter rolled forward on predicted states."""
    hidden, _, logits = run(model, seq, autocast)
    tok = logits[:, -1].argmax(-1, keepdim=True)
    drafts = [tok]
    embed, head = model.get_input_embeddings(), model.get_output_embeddings()
    with autocast():
        if getattr(dynamics, "attends", False):
            # EAGLE: pairs (h_i, x_{i+1}) for every position; each step appends its predicted state
            states, next_tokens = hidden, torch.cat((seq[:, 1:], tok), dim=1)
            for _ in range(steps - 1):
                tokens = torch.cat((seq, *drafts), dim=1)[:, : states.shape[1]]  # x_i at each pair position
                state = dynamics(states, embed(next_tokens), tokens == EOS_ID)[:, -1:]
                tok = head(state).argmax(-1)
                drafts.append(tok)
                states = torch.cat((states, state.to(states.dtype)), dim=1)
                next_tokens = torch.cat((next_tokens, tok), dim=1)
        else:
            state = hidden[:, -1]
            for _ in range(steps - 1):
                state = dynamics(state, embed(tok).squeeze(1))
                tok = head(state).argmax(-1, keepdim=True)
                drafts.append(tok)
    return torch.cat(drafts, dim=1)


@torch.no_grad()
def speculative_generate(model, dynamics, prompt, new_tokens: int, gamma: int, autocast, stats: dict):
    seq, target_len = prompt, prompt.shape[1] + new_tokens
    while seq.shape[1] < target_len:
        steps = min(gamma, target_len - seq.shape[1])
        drafts = propose(model, dynamics, seq, steps, autocast)
        _, _, logits = run(model, torch.cat((seq, drafts), dim=1), autocast)
        prefix = seq.shape[1]
        greedy = logits[:, prefix - 1 : prefix + steps].argmax(-1)  # target tokens for each draft, plus one more
        match = (greedy[:, :steps] == drafts)[0]
        accepted = int(match.long().cumprod(0).sum())
        for i in range(steps):
            stats["proposed_by_pos"][i] += 1
            stats["accepted_by_pos"][i] += int(i < accepted)
        stats["rounds"] += 1
        seq = torch.cat((seq, drafts[:, :accepted], greedy[:, accepted : accepted + 1]), dim=1)
    return seq[:, :target_len]


@torch.no_grad()
def greedy_generate(model, prompt, new_tokens: int, autocast):
    seq = prompt
    for _ in range(new_tokens):
        _, _, logits = run(model, seq, autocast)
        seq = torch.cat((seq, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
    return seq


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    start = time.perf_counter()
    prompts = [p.to(device) for p in collect_prompts(args.val, args.prompts, args.prompt_tokens)]
    print(f"{len(prompts)} prompts of {args.prompt_tokens} tokens; {args.new_tokens} new tokens; gamma {args.gamma}")
    original = load_model(args.original, args.original, device)

    results = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, drafter_path = path.split("+", 1) if "+" in path else (path, None)
        path, alpha = (path.rsplit("@", 1)[0], float(path.rsplit("@", 1)[1])) if "@" in path else (path, 1.0)
        drafter_path = drafter_path or path
        if (Path(path) / "adapter_config.json").exists():
            model = load_model(path, args.original, device)
            if alpha != 1.0:
                scale_update(model, original, alpha)
        elif (Path(path) / "config.json").exists() and Path(path).resolve() != Path(args.original).resolve():
            assert alpha == 1.0, f"{spec}: alpha scales an adapter"
            model = load_model(path, args.original, device)  # a full model, e.g. a merged adapter
        else:
            model = original  # frozen arm: W0 with its own f_psi
        state = torch.load(Path(drafter_path) / "dynamics.pt", map_location="cpu", weights_only=True)
        eagle = "fc.weight" in state
        if alpha != 1.0 and args.refit_steps > 0:
            # the run's f_psi was trained on the alpha = 1 model's states; fit it to the scaled model
            assert not eagle, "re-fitting is implemented for f_psi"
            dynamics = refit_dynamics(model, state, args, autocast, device)
        else:
            dynamics = load_drafter(state, model.config, args.proj_factor).to(device).eval()

        stats = {"proposed_by_pos": [0] * args.gamma, "accepted_by_pos": [0] * args.gamma, "rounds": 0}
        exact, t0 = [], time.perf_counter()
        for i, prompt in enumerate(prompts):
            out = speculative_generate(model, dynamics, prompt, args.new_tokens, args.gamma, autocast, stats)
            if i < args.check_exact:
                ref = greedy_generate(model, prompt, args.new_tokens, autocast)
                exact.append((out == ref).float().mean().item())
        accepted2 = sum(stats["accepted_by_pos"][1:])
        proposed2 = sum(stats["proposed_by_pos"][1:])
        generated = len(prompts) * args.new_tokens
        results[name] = {
            "path": path, "alpha": alpha,
            "drafter": "eagle" if eagle else "f_psi", "drafter_path": drafter_path,
            "f_psi_refit_steps": args.refit_steps if alpha != 1.0 else 0,
            "acceptance_rate": accepted2 / max(proposed2, 1),
            "avg_accepted_tokens_per_step": accepted2 / max(stats["rounds"], 1),
            "tokens_per_verification": generated / max(stats["rounds"], 1),
            "acceptance_by_pos": [a / max(p, 1) for a, p in zip(stats["accepted_by_pos"], stats["proposed_by_pos"])],
            "rounds": stats["rounds"],
            "exact_match_with_greedy": exact,
            "seconds": time.perf_counter() - t0,
        }
        r = results[name]
        print(f"{name}: acceptance (pos 2+) {r['acceptance_rate']:.3f}, accepted per step {r['avg_accepted_tokens_per_step']:.3f}, "
              f"tokens per pass {r['tokens_per_verification']:.3f}, by pos {[round(a, 3) for a in r['acceptance_by_pos']]}, "
              f"exact {exact} ({time.perf_counter() - start:.0f}s)")
        if model is not original:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("\nmodel              alpha   acceptance(pos2+)  accepted/step  tokens/pass")
    for name, r in results.items():
        print(f"{name:18s} {r['alpha']:5.2f}   {r['acceptance_rate']:.3f}              {r['avg_accepted_tokens_per_step']:.3f}          {r['tokens_per_verification']:.3f}")
    out = Path(args.output_dir) / f"{args.name}-speculative.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": vars(args), "results": results}, indent=1))
    print(f"\nwrote {out} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
