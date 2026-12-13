"""
Merge a LoRA adapter into --original in float32 and save the full model with its tokenizer, so a
frozen arm can train a drafter on it (model.base_model), e.g. EAGLE's head on the NextLat model.

    sbatch slurm/merge_adapter.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 \
        --out output/merged/stage1-nextlat-warm-seed1234

"dir@alpha" saves W0 + alpha * dW. The merge is analyze.load_model's (PEFT merge_and_unload in
float32), the one speculative.py and benchmarks.py apply on the fly, and the saved model is
reloaded and checked against it. About 6.8 GB for the 1.7B model.
"""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from analyze import load_model
from intervene import scale_update


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--original", default="output/w0", help="starting model (Stage 1: W0)")
    parser.add_argument("--tuned", required=True, help="LoRA adapter dir, or dir@alpha")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    start = time.perf_counter()
    path, alpha = (args.tuned.rsplit("@", 1)[0], float(args.tuned.rsplit("@", 1)[1])) if "@" in args.tuned else (args.tuned, 1.0)
    assert (Path(path) / "adapter_config.json").exists(), f"{path} is not a LoRA adapter dir"
    model = load_model(path, args.original, device)
    if alpha != 1.0:
        scale_update(model, load_model(args.original, args.original, device), alpha)
    out = Path(args.out)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(args.original).save_pretrained(out)
    reloaded = load_model(str(out), args.original, device)
    saved, ref = dict(reloaded.named_parameters()), dict(model.named_parameters())
    assert saved.keys() == ref.keys(), "parameter names changed on save"
    diff = max((saved[n] - ref[n]).abs().max().item() for n in ref)
    assert all(p.dtype == torch.float32 for p in saved.values()) and diff == 0.0, f"saved model differs by {diff}"
    print(f"merged {path} (alpha {alpha}) into {args.original}: {out}, float32, reload identical ({time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
