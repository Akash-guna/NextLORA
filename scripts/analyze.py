"""
Compare a fine-tuned model with the model it started from, offline, and write a JSON report to
artifacts/analysis/<name>.json.

    W0 against the original checkpoint:
        sbatch slurm/analyze.sbatch --tuned output/w0 --name w0
    A Stage 1 arm or snapshot (LoRA adapter, merged in float32) against W0:
        sbatch slurm/analyze.sbatch --original output/w0 \
            --tuned output/stage1/stage1-nextlat-seed1234/step-001832 --name stage1-nextlat-cold-1832

Weights are float32; forward passes use bf16 autocast on GPU, as in training. Reports:
  weights: per weight matrix, intruder dimensions (top k singular vectors, the best |cos| of each
           so any eps can be applied later) and the size and rank of the update
  outputs: on the first split, loss, entropy and KL(starting || fine-tuned), overall and by
           position in the document
  splits:  loss of both models on each split (val, Part A, Part B)
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from nextlora.eval import analysis, reference
from nextlora.eval.scoring import device_and_autocast, load_model, packed_rows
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
                        help="name=token_file; the first is used for the output and position analysis")
    parser.add_argument("--rows", type=int, default=256, help="packed rows per split")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--k", type=int, default=10, help="top singular vectors checked for intruders")
    parser.add_argument("--eps", type=float, default=0.5, help="intruder threshold on max |cosine| (for the counts)")
    parser.add_argument("--output-dir", default="artifacts/analysis")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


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
        "by_module": aggregate(lambda name: analysis.module_of(name)[1]),
        "by_layer": aggregate(lambda name: analysis.module_of(name)[0]),
        "per_matrix": per_matrix,
    }


def logits_of(model, ids, autocast):
    with autocast():
        return model(
            input_ids=ids,
            attention_mask=document_attention_mask(ids),
            position_ids=document_position_ids(ids),
            use_cache=False,
        ).logits


@torch.no_grad()
def output_report(original, tuned, batches, autocast, args, device) -> dict:
    """Loss, entropy and KL(starting || fine-tuned) of both models, overall and by document position."""
    n_buckets = int(analysis.position_bucket(torch.tensor(args.block_size - 1))) + 1
    # rows: tokens, loss_ref, loss_tuned, entropy_ref, entropy_tuned, kl
    by_pos = torch.zeros(6, n_buckets, dtype=torch.float64, device=device)
    agree = worse = 0

    for ids in batches:
        ids = ids.to(device)
        targets = ids[:, 1:]
        logp_ref, loss_ref, ent_ref, arg_ref = reference.token_stats(logits_of(original, ids, autocast)[:, :-1], targets)
        logp_tuned, loss_tuned, ent_tuned, arg_tuned = reference.token_stats(logits_of(tuned, ids, autocast)[:, :-1], targets)
        kl = (logp_ref.exp() * (logp_ref - logp_tuned)).sum(-1)  # exact, full vocabulary
        del logp_ref, logp_tuned

        bucket = analysis.position_bucket(document_position_ids(ids)[:, :-1]).flatten()
        for i, values in enumerate((torch.ones_like(loss_ref), loss_ref, loss_tuned, ent_ref, ent_tuned, kl)):
            by_pos[i].index_add_(0, bucket, values.flatten().double())
        agree += (arg_ref == arg_tuned).sum().item()
        worse += (loss_tuned > loss_ref).sum().item()

    count, loss_ref, loss_tuned, ent_ref, ent_tuned, kl = by_pos.cpu()
    tokens = count.sum().item()
    return {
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


@torch.no_grad()
def split_loss(model, batches, autocast, device) -> float:
    total = tokens = 0
    for ids in batches:
        ids = ids.to(device)
        logits = logits_of(model, ids, autocast)[:, :-1].float()
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum").item()
        tokens += ids[:, 1:].numel()
    return total / tokens


def print_report(report: dict) -> None:
    w = report["weights"]
    print("\n=== weights (intruders: top-k singular vectors with max |cos| < eps)")
    print(f"  all: {w['total']}")
    for name, g in w["by_module"].items():
        print(f"  {name:14s} intruders L/R {g['intruders_left']:4d}/{g['intruders_right']:4d}  mean rel change {g['mean_rel_change']:.3e}")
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
    device, autocast = device_and_autocast(args.device)
    splits = dict(spec.split("=", 1) for spec in args.splits)
    start = time.perf_counter()

    original = load_model(args.original, args.original, device)
    tuned = load_model(args.tuned, args.original, device)
    print(f"loaded {args.original} and {args.tuned} ({time.perf_counter() - start:.0f}s)")

    report = {"meta": {
        **vars(args),
        "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }}

    report["weights"] = weight_report(original, tuned, args.k, args.eps)
    print(f"weights done ({time.perf_counter() - start:.0f}s)")

    first, *others = splits
    batches = packed_rows(splits[first], args.rows, args.block_size, args.micro_batch)
    report["outputs"] = output_report(original, tuned, batches, autocast, args, device)
    print(f"outputs done ({time.perf_counter() - start:.0f}s)")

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
    print(f"\nwrote {out_path} ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
