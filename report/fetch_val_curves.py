"""
Pull the validation curves of the main Stage 1 runs from wandb into
artifacts/analysis/stage1-val-curves.json, the input of Figure 2 (make_figures.py's training figure)
and of Tables 1-2's second-seed and matched-budget numbers.

    uv run python report/fetch_val_curves.py [--entity <wandb entity>] [--project nextlora]

The run ids are those of the paper's runs (the README lists their commands). Point --entity at the
account the runs logged to (default: WANDB_ENTITY, else your default entity). The wandb server is
WANDB_BASE_URL (the course cluster logged to https://api.forge.coreweave.com).
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")

import wandb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"frozen": "mg9srjos", "frozen-cont": "58m4l6jw", "warm-1234": "odby1zx0", "warm-2": "y4f9r0x4",
        "control-1234": "j9nwo1zg", "control-2": "aqw1b2jo"}
KEYS = ["trainer/global_step", "val/next_token_loss", "val/kl_loss", "val/mse_loss", "val/kl_from_ref",
        "val/top1_agree", "val/entropy_delta"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "nextlora"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "analysis" / "stage1-val-curves.json"))
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    path = f"{args.entity or api.default_entity}/{args.project}"
    curves = {}
    for name, run_id in RUNS.items():
        rows = api.run(f"{path}/{run_id}").history(keys=KEYS, pandas=False)
        curves[name] = [{k.split("/")[-1]: r[k] for k in r if k != "_step"} for r in rows]
    out = {
        "meta": {
            "source": f"wandb project {args.project}, validation metrics val/* by trainer/global_step",
            "runs": RUNS,
            "keys": "kl_loss = f_psi KL, mse_loss = f_psi smooth-L1 error, next_token_loss, "
                    "kl_from_ref = KL(W0 || model), top1_agree, entropy_delta",
        },
        "curves": curves,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}: " + ", ".join(f"{k} {len(v)} points" for k, v in curves.items()))


if __name__ == "__main__":
    main()
