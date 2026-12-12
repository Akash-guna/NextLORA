"""
Zero-shot benchmarks (lm-eval) for W0, the control and scaled NextLat adapters: what a perplexity
cost means downstream (mid-term feedback, Question 3).

    sbatch slurm/benchmarks.sbatch \
        --models w0=output/w0 \
                 control=output/stage1/stage1-control-seed1234 \
                 nextlat-half=output/stage1/stage1-nextlat-warm-seed1234@0.5 \
                 nextlat=output/stage1/stage1-nextlat-warm-seed1234 \
        --name stage1

Models as in speculative.py: a LoRA adapter dir merged into --original in float32 ("dir@alpha":
W = W0 + alpha * dW; "dir@<alphas json>": a strength per layer matrix, from scripts/learn_alpha.py),
or a full model dir (output/w0 is W0 itself).

Intruder removal, as in scripts/intervene.py: "dir#intruders:<eps>" removes every top-k singular
direction of the merged W whose best |cos| with W0 is below eps; "dir#random:<eps>" removes the
matched control (the same number of random non-intruder top-k directions from the same matrices).
By default the whole direction is deleted from the merged W (Shuttleworth et al.), W0's share
included; append ":update" to delete only the adapter's part ("dir#intruders:0.8:update"). Random
controls are drawn in the --control-eps order from --seed, as in intervene.py's Stage 1 runs, so
each edited model is the one intervene.py scored for perplexity. For example, does removing the
intruders undo NextLat's forgetting? With the unedited model as the reference:

    sbatch slurm/benchmarks.sbatch \
        --models nextlat=output/stage1/stage1-nextlat-warm-seed1234 \
                 w0=output/w0 \
                 intruders-0.7=output/stage1/stage1-nextlat-warm-seed1234#intruders:0.7 \
                 random-0.7=output/stage1/stage1-nextlat-warm-seed1234#random:0.7 \
        --name stage1-intruders

Tasks: lm-eval's standard
zero-shot configs (default hellaswag, arc_easy, piqa; acc and length-normalized acc_norm). Weights are
float32 and forward passes use bf16 autocast on GPU, as in training. Every context starts with EOS,
as every training document does.
All models answer the same items, so each is compared with the first model item by item: the mean
change in correctness, its paired standard error (std of the per-item change / sqrt(n)), and the
number of items gained and lost. The paired error is much smaller than either accuracy's own.
Writes artifacts/analysis/<name>-benchmarks.json, with per-item correctness as 0/1 strings.

The datasets download into HF_HOME on first use. If compute nodes have no internet, fetch them once
on a login node, with the HF_HOME the sbatch file uses, through lm-eval's own loader:
    uv run python -c "from lm_eval.tasks import TaskManager, get_task_dict; get_task_dict(['hellaswag', 'arc_easy', 'piqa'], TaskManager())"
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from analyze import load_model
from intervene import remove, scale_update, select_edits, top_directions

METRICS = ("acc", "acc_norm")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0", help="starting model (Stage 1: W0)")
    parser.add_argument("--models", nargs="+", required=True,
                        help="name=dir, name=dir@alpha, name=dir@alphas.json or name=dir#intruders|random:eps[:update]; "
                             "the first model is the reference for paired differences")
    parser.add_argument("--name", required=True)
    parser.add_argument("--k", type=int, default=10, help="top singular vectors checked per matrix (intruder removal)")
    parser.add_argument("--seed", type=int, default=0, help="for the random-direction control")
    parser.add_argument("--control-eps", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8],
                        help="random controls are drawn in this eps order, as intervene.py's Stage 1 runs drew them")
    parser.add_argument("--tasks", nargs="+", default=["hellaswag", "arc_easy", "piqa"])
    parser.add_argument("--tokenizer", default="HuggingFaceFW/ablation-model-fineweb-edu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="items per task (smoke tests only)")
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def parse_spec(spec: str):
    """name=dir[@alpha | @alphas.json][#intruders|random:eps[:direction|update]] -> name, path, scale, alpha, removal."""
    name, path = spec.split("=", 1)
    path, removal = path.split("#", 1) if "#" in path else (path, None)
    path, scale = (path.rsplit("@", 1)[0], path.rsplit("@", 1)[1]) if "@" in path else (path, "1.0")
    alpha = json.loads(Path(scale).read_text())["alphas"] if scale.endswith(".json") else float(scale)
    if removal is not None:
        which, eps, *mode = removal.split(":")
        removal = {"set": which, "eps": float(eps), "mode": mode[0] if mode else "direction"}
        assert which in ("intruders", "random") and len(mode) <= 1 and removal["mode"] in ("direction", "update"), spec
        assert alpha == 1.0, f"{spec}: intruder removal applies to the unscaled model"
    return name, path, scale, alpha, removal


def removal_edits(info, removal: dict, args) -> list:
    """The directions to remove: the intruders below eps, or their random control drawn as intervene.py draws it."""
    order = list(args.control_eps) + ([removal["eps"]] if removal["eps"] not in args.control_eps else [])
    rng = random.Random(args.seed)
    for eps in order:
        edits = select_edits(info, eps, args.k, rng)
        if eps == removal["eps"]:
            return edits[removal["set"]]


def build(path: str, alpha: float | dict, original, args, device):
    """The model at `path` (W0 + alpha * dW for an adapter; alpha per matrix if a dict), float32 on `device`."""
    if not (Path(path) / "adapter_config.json").exists():
        if Path(path).resolve() == Path(args.original).resolve():
            return original
        return load_model(path, args.original, device)
    model = load_model(path, args.original, device)
    if alpha != 1.0:
        scale_update(model, original, alpha)
    return model


def evaluate(model, tokenizer, args, device) -> dict:
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        add_bos_token=True,
        mixed_precision_dtype=torch.bfloat16 if device.type == "cuda" else None,
    )
    out = simple_evaluate(model=lm, tasks=args.tasks, num_fewshot=0, limit=args.limit, log_samples=True)
    tasks = {}
    for task, samples in out["samples"].items():
        samples = sorted(samples, key=lambda s: s["doc_id"])
        result = out["results"][task]
        metrics = [m for m in METRICS if m in samples[0]]
        tasks[task] = {
            "n": len(samples),
            **{m: result[f"{m},none"] for m in metrics},
            **{f"{m}_stderr": result[f"{m}_stderr,none"] for m in metrics},
            "doc_ids": [s["doc_id"] for s in samples],
            "items": {m: "".join(str(int(s[m])) for s in samples) for m in metrics},
        }
    return tasks


def paired(reference: str, other: str) -> dict:
    """Per-item change in correctness (other - reference) over the same items."""
    d = torch.tensor([int(b) - int(a) for a, b in zip(reference, other)], dtype=torch.float64)
    n = len(d)
    return {
        "diff": d.mean().item(),
        "se": (d.std(unbiased=True) / math.sqrt(n)).item() if n > 1 else float("nan"),
        "gained": int((d > 0).sum()),
        "lost": int((d < 0).sum()),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, add_bos_token=True)
    assert tokenizer.encode("a")[0] == tokenizer.eos_token_id, "contexts must start with EOS, as in training"
    original = load_model(args.original, args.original, device)

    results, directions = {}, {}
    for spec in args.models:
        name, path, scale, alpha, removal = parse_spec(spec)
        model = build(path, alpha, original, args, device)
        record = {"path": path, "alpha": alpha if isinstance(alpha, float) else scale}
        label = f"alpha {alpha if isinstance(alpha, float) else 'per matrix'}"
        if removal is not None:
            assert model is not original, f"{spec}: removal needs a fine-tuned model, not --original"
            if path not in directions:  # SVDs of the unedited merged model, shared by its removal variants
                directions[path] = top_directions(original, model, args.k, device)
            info = directions[path]
            edits = removal_edits(info, removal, args)
            remove(model, original, info, edits, removal["mode"])
            record["removal"] = {**removal, "n": len(edits),
                                 "edits": [[n, j, round(info[n]["cos"][j].item(), 4)] for n, j in edits]}
            label = f"{removal['set']} removed, eps {removal['eps']}, {removal['mode']}, n={len(edits)}"
        tasks = evaluate(model, tokenizer, args, device)
        results[name] = {**record, "tasks": tasks}
        summary = ", ".join(f"{t}: acc {r['acc']:.4f} acc_norm {r.get('acc_norm', float('nan')):.4f}" for t, r in tasks.items())
        print(f"{name} ({label}): {summary} ({time.perf_counter() - start:.0f}s)")
        if model is not original:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    reference = next(iter(results))
    for name, r in results.items():
        if name == reference:
            continue
        for task, t in r["tasks"].items():
            ref_task = results[reference]["tasks"][task]
            assert t["doc_ids"] == ref_task["doc_ids"], f"{task}: models answered different items"
            t["vs_reference"] = {m: paired(ref_task["items"][m], t["items"][m]) for m in t["items"]}

    print(f"\npaired difference vs {reference} (points, +- 1 paired s.e.; items gained / lost)")
    for task in results[reference]["tasks"]:
        n = results[reference]["tasks"][task]["n"]
        print(f"  {task} ({n} items)")
        for name, r in results.items():
            t = r["tasks"][task]
            cells = []
            for m in t["items"]:
                own = f"{100 * t[m]:.2f} +- {100 * t[m + '_stderr']:.2f}"
                if name == reference:
                    cells.append(f"{m} {own}")
                else:
                    p = t["vs_reference"][m]
                    cells.append(f"{m} {own}  diff {100 * p['diff']:+.2f} +- {100 * p['se']:.2f} ({p['gained']}/{p['lost']})")
            print(f"    {name:14s} " + " | ".join(cells))

    out = Path(args.output_dir) / f"{args.name}-benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {**vars(args), "device": str(device), "reference": reference}
    out.write_text(json.dumps({"meta": meta, "models": results}, indent=1))
    print(f"\nwrote {out} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
