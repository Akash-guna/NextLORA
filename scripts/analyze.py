"""
Compare a fine-tuned model with the model it started from, offline, and write a JSON report to
artifacts/analysis/<name>.json (small, committed so it can be read elsewhere).

    W0 against the original checkpoint:
        sbatch slurm/analyze.sbatch --tuned output/w0 --name w0
    A Stage 1 arm (LoRA adapter, merged in float32) against W0:
        sbatch slurm/analyze.sbatch --original output/w0 --tuned output/control-seed1 --name control-seed1

Weights are float32; forward passes use bf16 autocast on GPU, as in training. Reports:
  1-2. per weight matrix: intruder dimensions (top k, eps) and the size and rank of the update
  3-5. per layer, on the first split's tokens: linear CKA, effective rank of each model's hidden
       states, and held-out ridge R^2 predicting each model's hidden states from the other's
  6.   loss, entropy and KL(starting || fine-tuned) by position in the document
  7.   loss of both models on each split (val, Part A, Part B)
  8.   the fine-tuned model's readout subspace (SVD of the tied output embedding), saved for Stage 2
"""

import argparse
import json
import subprocess
import time
from contextlib import nullcontext
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from nextlora.data.fineweb import FineWebIterableDataset
from nextlora.eval import analysis, reference
from nextlora.models.finetune import document_attention_mask, document_position_ids

DEFAULT_SPLITS = [
    "val=data/fineweb/part_a/fineweb_val_000000.bin",
    "part_a=data/fineweb/part_a/fineweb_train_000001.bin",
    "part_b=data/fineweb/part_b/fineweb_train_000001.bin",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="HuggingFaceFW/ablation-model-fineweb-edu", help="starting model (HF id or dir)")
    parser.add_argument("--tuned", required=True, help="fine-tuned model dir, or a LoRA adapter dir (merged into --original)")
    parser.add_argument("--name", required=True, help="report name, e.g. w0")
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS,
                        help="name=token_file; the first is used for the hidden-state and position analysis")
    parser.add_argument("--rows", type=int, default=256, help="packed rows per split")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--k", type=int, default=10, help="top singular vectors checked for intruders")
    parser.add_argument("--eps", type=float, default=0.5, help="intruder threshold on max |cosine|")
    parser.add_argument("--skip-positions", type=int, default=4,
                        help="leave the first document positions out of the hidden-state statistics "
                             "(their very large activations would dominate the covariances)")
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--readout-dir", default="output/analysis", help="where <name>-readout.pt goes (large)")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_model(path: str, base: str, device) -> torch.nn.Module:
    """A full model (HF id or dir), or a LoRA adapter dir merged into `base`, in float32."""
    if (Path(path) / "adapter_config.json").exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(load_model(base, base, "cpu"), path).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa")
    return model.to(device).eval()


def packed_rows(path: str, n_rows: int, block_size: int, micro_batch: int):
    """The first n_rows packed rows of a token file, in the order validation uses (fixed seed)."""
    dataset = FineWebIterableDataset([Path(path)], block_size, rank=0, world_size=1, shuffle=False)
    examples = (example["input_ids"] for example in islice(dataset, n_rows))
    while batch := list(islice(examples, micro_batch)):
        yield torch.stack(batch)


def module_of(name: str):
    """'model.layers.3.self_attn.q_proj.weight' -> (3, 'q_proj'); embedding -> (None, 'embed_tokens')."""
    parts = name.split(".")
    layer = int(parts[parts.index("layers") + 1]) if "layers" in parts else None
    return layer, parts[-2]


@torch.no_grad()
def weight_report(original, tuned, k: int, eps: float) -> dict:
    ref = dict(original.named_parameters())
    per_matrix = {}
    # named_parameters lists the tied embedding once (model.embed_tokens.weight)
    for name, weight in tuned.named_parameters():
        if weight.ndim == 2:
            per_matrix[name] = analysis.compare_weights(ref[name], weight, k, eps)

    def aggregate(group_of):
        groups = {}
        for name, m in per_matrix.items():
            g = groups.setdefault(str(group_of(name)), {"matrices": 0, "intruders_left": 0, "intruders_right": 0, "rel_change": 0.0})
            g["matrices"] += 1
            g["intruders_left"] += m["intruders_left"]
            g["intruders_right"] += m["intruders_right"]
            g["rel_change"] += m["rel_change"]
        for g in groups.values():
            g["mean_rel_change"] = g.pop("rel_change") / g["matrices"]
        return groups

    return {
        "total": aggregate(lambda name: "all")["all"],
        "by_module": aggregate(lambda name: module_of(name)[1]),
        "by_layer": aggregate(lambda name: module_of(name)[0]),
        "per_matrix": per_matrix,
    }


@torch.no_grad()
def save_readout(tuned, path: Path, source: str) -> None:
    # logits = h @ E^T, so the readout directions in hidden space are E's right singular vectors
    embedding = tuned.get_output_embeddings().weight.float()
    _, s, vh = torch.linalg.svd(embedding, full_matrices=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"singular_values": s.cpu(), "right_singular_vectors": vh.cpu(), "model": source}, path)


def forward(model, ids, autocast, hidden: bool):
    with autocast():
        return model(
            input_ids=ids,
            attention_mask=document_attention_mask(ids),
            position_ids=document_position_ids(ids),
            output_hidden_states=hidden,
            use_cache=False,
        )


@torch.no_grad()
def hidden_and_position_report(original, tuned, batches, autocast, args, device) -> tuple[list, dict]:
    """Paired hidden-state statistics per layer, and loss/entropy/KL by document position."""
    dim = tuned.config.hidden_size
    # hidden_states: embeddings, then each layer's output (the last one after the final norm)
    stats = [analysis.PairedStats(dim, device) for _ in range(tuned.config.num_hidden_layers + 1)]
    n_buckets = int(analysis.position_bucket(torch.tensor(args.block_size - 1))) + 1
    # rows: tokens, loss_ref, loss_tuned, entropy_ref, entropy_tuned, kl
    by_pos = torch.zeros(6, n_buckets, dtype=torch.float64, device=device)
    agree = worse = 0
    row_index = 0

    for ids in batches:
        ids = ids.to(device)
        out_ref = forward(original, ids, autocast, hidden=True)
        out_tuned = forward(tuned, ids, autocast, hidden=True)

        targets = ids[:, 1:]
        logp_ref, loss_ref, ent_ref, arg_ref = reference.token_stats(out_ref.logits[:, :-1], targets)
        logp_tuned, loss_tuned, ent_tuned, arg_tuned = reference.token_stats(out_tuned.logits[:, :-1], targets)
        kl = (logp_ref.exp() * (logp_ref - logp_tuned)).sum(-1)  # exact, full vocabulary
        del logp_ref, logp_tuned

        positions = document_position_ids(ids)
        bucket = analysis.position_bucket(positions[:, :-1]).flatten()
        for i, values in enumerate((torch.ones_like(loss_ref), loss_ref, loss_tuned, ent_ref, ent_tuned, kl)):
            by_pos[i].index_add_(0, bucket, values.flatten().double())
        agree += (arg_ref == arg_tuned).sum().item()
        worse += (loss_tuned > loss_ref).sum().item()

        # alternate rows between the probe's fit and held-out halves
        keep = positions >= args.skip_positions
        row_half = (row_index + torch.arange(ids.shape[0], device=device)) % 2
        for layer, (h_tuned, h_ref) in enumerate(zip(out_tuned.hidden_states, out_ref.hidden_states)):
            for half in (0, 1):
                selected = keep & (row_half == half).unsqueeze(1)
                stats[layer].add(h_tuned[selected].float(), h_ref[selected].float(), half)
        row_index += ids.shape[0]

    layers = [{"layer": i, **s.summary(args.ridge)} for i, s in enumerate(stats)]

    count, loss_ref, loss_tuned, ent_ref, ent_tuned, kl = by_pos.cpu()
    tokens = count.sum().item()
    outputs = {
        "tokens": tokens,
        "loss_ref": (loss_ref.sum() / tokens).item(),
        "loss_tuned": (loss_tuned.sum() / tokens).item(),
        "entropy_ref": (ent_ref.sum() / tokens).item(),
        "entropy_tuned": (ent_tuned.sum() / tokens).item(),
        "kl_ref_to_tuned": (kl.sum() / tokens).item(),
        "top1_agree": agree / tokens,
        "frac_tokens_worse": worse / tokens,
        "by_position": [
            {
                "positions": analysis.bucket_label(b),
                "tokens": int(count[b]),
                "loss_ref": (loss_ref[b] / count[b]).item(),
                "loss_tuned": (loss_tuned[b] / count[b]).item(),
                "entropy_ref": (ent_ref[b] / count[b]).item(),
                "entropy_tuned": (ent_tuned[b] / count[b]).item(),
                "kl": (kl[b] / count[b]).item(),
            }
            for b in range(n_buckets)
            if count[b] > 0
        ],
    }
    return layers, outputs


@torch.no_grad()
def split_loss(model, batches, autocast, device) -> float:
    total = tokens = 0
    for ids in batches:
        ids = ids.to(device)
        logits = forward(model, ids, autocast, hidden=False).logits[:, :-1].float()
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum").item()
        tokens += ids[:, 1:].numel()
    return total / tokens


def print_report(report: dict) -> None:
    w = report["weights"]
    print("\n=== weights (intruders: top-k singular vectors with max |cos| < eps)")
    print(f"  all: {w['total']}")
    for name, g in w["by_module"].items():
        print(f"  {name:14s} intruders L/R {g['intruders_left']:4d}/{g['intruders_right']:4d}  mean rel change {g['mean_rel_change']:.3e}")
    print("\n=== hidden states (tuned vs ref, per layer)")
    print("  layer  cka      erank_ref  erank_tuned  r2_tuned->ref  r2_ref->tuned")
    for r in report["representations"]:
        print(f"  {r['layer']:5d}  {r['cka']:.5f}  {r['effective_rank_ref']:9.1f}  {r['effective_rank_tuned']:11.1f}"
              f"  {r['r2_tuned_to_ref']:13.5f}  {r['r2_ref_to_tuned']:13.5f}")
    o = report["outputs"]
    print("\n=== outputs on the first split")
    print("  " + "  ".join(f"{k}={v:.5g}" for k, v in o.items() if k != "by_position"))
    print("  positions   tokens    loss_ref  loss_tuned  ent_ref  ent_tuned  kl")
    for b in o["by_position"]:
        print(f"  {b['positions']:>9s}  {b['tokens']:7d}  {b['loss_ref']:9.4f}  {b['loss_tuned']:10.4f}"
              f"  {b['entropy_ref']:7.4f}  {b['entropy_tuned']:9.4f}  {b['kl']:.5f}")
    print("\n=== loss by split")
    for name, s in report["splits"].items():
        print(f"  {name:8s} ref {s['loss_ref']:.4f}  tuned {s['loss_tuned']:.4f}  delta {s['loss_tuned'] - s['loss_ref']:+.4f}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        def autocast():
            return torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        autocast = nullcontext
    splits = dict(spec.split("=", 1) for spec in args.splits)
    start = time.perf_counter()

    original = load_model(args.original, args.original, device)
    tuned = load_model(args.tuned, args.original, device)
    print(f"loaded {args.original} and {args.tuned} ({time.perf_counter() - start:.0f}s)")

    report = {"meta": {
        **{k: v for k, v in vars(args).items()},
        "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }}

    report["weights"] = weight_report(original, tuned, args.k, args.eps)
    print(f"weights done ({time.perf_counter() - start:.0f}s)")

    readout_path = Path(args.readout_dir) / f"{args.name}-readout.pt"
    save_readout(tuned, readout_path, args.tuned)
    report["readout_path"] = str(readout_path)

    first, *others = splits
    batches = packed_rows(splits[first], args.rows, args.block_size, args.micro_batch)
    report["representations"], report["outputs"] = hidden_and_position_report(original, tuned, batches, autocast, args, device)
    print(f"hidden states done ({time.perf_counter() - start:.0f}s)")

    report["splits"] = {first: {"loss_ref": report["outputs"]["loss_ref"], "loss_tuned": report["outputs"]["loss_tuned"]}}
    for name in others:
        report["splits"][name] = {
            key: split_loss(model, packed_rows(splits[name], args.rows, args.block_size, args.micro_batch), autocast, device)
            for key, model in (("loss_ref", original), ("loss_tuned", tuned))
        }

    print_report(report)
    out_path = Path(args.output_dir) / f"{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out_path} and {readout_path} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
