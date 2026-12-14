"""
Merge a LoRA adapter into --original in float32 and save the full model with its tokenizer, so a
frozen arm can train a drafter on it (model.base_model), e.g. EAGLE's head on the NextLat model.

    sbatch slurm/merge_adapter.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 \
        --out output/merged/stage1-nextlat-warm-seed1234

The merge is nextlora.eval.scoring.load_model's (PEFT merge_and_unload in float32), the one the
analysis scripts apply on the fly, and the saved model is reloaded and checked against it. About
6.8 GB for the 1.7B model.
"""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from nextlora.eval.scoring import device_and_autocast, load_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0", help="starting model (Stage 1: W0)")
    parser.add_argument("--tuned", required=True, help="LoRA adapter dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device, _ = device_and_autocast(args.device)
    start = time.perf_counter()
    path = args.tuned
    assert (Path(path) / "adapter_config.json").exists(), f"{path} is not a LoRA adapter dir"
    model = load_model(path, args.original, device)
    out = Path(args.out)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(args.original).save_pretrained(out)
    reloaded = load_model(str(out), args.original, device)
    saved, ref = dict(reloaded.named_parameters()), dict(model.named_parameters())
    assert saved.keys() == ref.keys(), "parameter names changed on save"
    diff = max((saved[n] - ref[n]).abs().max().item() for n in ref)
    assert all(p.dtype == torch.float32 for p in saved.values()) and diff == 0.0, f"saved model differs by {diff}"
    print(f"merged {path} into {args.original}: {out}, float32, reload identical ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
