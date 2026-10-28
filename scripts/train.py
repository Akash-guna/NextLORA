"""
Train with the next-token loss only: full fine-tuning (W0, model.use_lora: false) or a LoRA
adapter (Stage 1 control arm, model.use_lora: true).
Mirrors NextLat's training loop (NextLat/core_train.py: _train_loop, _validation_loop) and its
logging (NextLat/train.py: WandbLogger + CSVLogger, metric names).

Run from the repo root:
    uv run python scripts/train.py configs/smoke_lora.yaml [key=value overrides]
"""

import math
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path

import lightning as L
import torch
from lightning.fabric.loggers import CSVLogger
from omegaconf import OmegaConf

from nextlora.data.fineweb import FineWebDataModule
from nextlora.eval import reference
from nextlora.models.finetune import FinetuneModel
from nextlora.models.lora import LoRAModel

# Allow TF32 for any remaining float32 matmuls on Ampere+ GPUs
torch.set_float32_matmul_precision("high")

# 1. Config (CLI overrides like trainer.train_batches=10)
config = OmegaConf.load(sys.argv[1])
config = OmegaConf.merge(config, OmegaConf.from_cli(sys.argv[2:]))

# Derived batch sizes, as in NextLat/train.py:141-152 (single device)
config.data.device_batch_size = config.data.effective_batch_size
assert (
    config.data.device_batch_size % config.data.gradient_accum_steps == 0
), f"device_batch_size {config.data.device_batch_size} must be divisible by gradient_accum_steps {config.data.gradient_accum_steps}"
config.data.micro_batch_size = config.data.device_batch_size // config.data.gradient_accum_steps
accum_steps = config.data.gradient_accum_steps
micro_batch_size = config.data.micro_batch_size
tokens_per_step = config.data.effective_batch_size * config.model.block_size
trainer_cfg = config.trainer


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# Run identity, recorded with every logged run so curves trace back to code, settings and hardware
job_id = os.environ.get("SLURM_JOB_ID", "local")
experiment_name = trainer_cfg.get("experiment_name", Path(sys.argv[1]).stem)
run_name = f"{experiment_name}-seed{config.seed}-{job_id}"
run_info = {
    "git_commit": git("rev-parse", "--short", "HEAD"),
    # modified tracked files only; untracked files (e.g. uncommitted run logs) don't change the code
    "git_dirty": git("status", "--porcelain", "--untracked-files=no") != "",
    "slurm_job_id": job_id,
    "hostname": socket.gethostname(),
    "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    "tokens_per_step": tokens_per_step,
}

# 2. Loggers + Fabric + seed (seed sets model init only; data order comes from the datamodule's epoch)
loggers = []
if trainer_cfg.get("log_to_file", True):
    loggers.append(
        CSVLogger(root_dir=Path(trainer_cfg.out_dir) / "logs", name=run_name, flush_logs_every_n_steps=1)
    )
wandb_logger = None
if trainer_cfg.get("log_to_wandb", False):
    from wandb.integration.lightning.fabric import WandbLogger

    wandb_logger = WandbLogger(
        project=trainer_cfg.get("wandb_project", "nextlora"),
        entity=trainer_cfg.get("wandb_entity", None),
        name=run_name,
        group=experiment_name,
        tags=list(trainer_cfg.get("wandb_tags", [])),
        save_dir=os.environ.get("WANDB_DIR", trainer_cfg.out_dir),
        config={**OmegaConf.to_container(config, resolve=True), "run": run_info},
    )
    loggers.append(wandb_logger)

fabric = L.Fabric(
    accelerator=trainer_cfg.accelerator, devices=1, precision=trainer_cfg.precision, loggers=loggers
)
fabric.launch()
L.seed_everything(config.seed)
fabric.print(f"run {run_name} | {run_info}")

# 3. Data
datamodule = FineWebDataModule(fabric, config)

# 4. Model + optimizer, in NextLat's order (core_train.py:215-237)
model_kwargs = dict(
    base_dtype=getattr(torch, config.model.base_dtype),
    gradient_checkpointing=trainer_cfg.get("gradient_checkpointing", False),
    verbose=True,
)
if config.model.use_lora:
    model = LoRAModel(
        config.model.base_model,
        r=config.model.lora_r,
        alpha=config.model.lora_alpha,
        target_modules=config.model.target_modules,
        **model_kwargs,
    )
else:
    model = FinetuneModel(config.model.base_model, **model_kwargs)
model.setup_fabric(fabric)  # wrap model, move to device
model.configure_optimizers(
    weight_decay=config.optimizer.weight_decay,
    learning_rate=config.optimizer.learning_rate,
    betas=(config.optimizer.beta1, config.optimizer.beta2),
)
model.setup_fabric(fabric)  # wrap optimizer
for group in model.optimizer.param_groups:
    fabric.print(
        f"param group: {len(group['params'])} tensors, weight_decay={group['weight_decay']}, lr={group['lr']}"
    )


# 5. LR scheduler: NextLat's warmup-stable-decay (core_train.py:996)
def lr_lambda(step: int) -> float:
    warmup_iters = config.lr_scheduler.get("warmup_iters", 0)
    warmdown_iters = config.lr_scheduler.get("warmdown_iters", 0)
    train_batches = trainer_cfg.train_batches

    # Constant LR mode when both warmup and warmdown are disabled.
    if warmup_iters <= 0 and warmdown_iters <= 0:
        return 1.0

    # 1) linear warmup to base LR
    if step < warmup_iters:
        return step / max(warmup_iters, 1)

    # 2) hold at base LR if warmdown is disabled.
    if not (warmdown_iters and warmdown_iters > 0):
        return 1.0

    # 3) hold until warmdown starts, then linearly warm down to 0.
    warmdown_start = max(warmup_iters, train_batches - warmdown_iters)
    if step < warmdown_start:
        return 1.0
    if step <= train_batches:
        warmdown_ratio = (step - warmdown_start) / max(warmdown_iters, 1)
        return 1.0 - min(max(warmdown_ratio, 0.0), 1.0)
    return 0.0


scheduler = torch.optim.lr_scheduler.LambdaLR(model.optimizer, lr_lambda)


def micro_batches(batch):
    for k in range(accum_steps):
        yield batch[k * micro_batch_size : (k + 1) * micro_batch_size]


def val_batches():
    """The first val_batches batches of the (unshuffled, fixed) val split, as token tensors."""
    for batch in islice(datamodule.val_dataloader(), trainer_cfg.val_batches):
        yield batch["input_ids"]


# 6. Reference comparison: cache the starting model's val outputs once, then track drift from it.
#    Both steps are optional; our experiment configs turn both on.
ref_cache = None
save_ref = trainer_cfg.get("save_reference_outputs", False)
report_ref = trainer_cfg.get("report_reference_kl", False)
if save_ref or report_ref:
    cache_path = Path(trainer_cfg.reference_cache)
    ref_meta = {
        "reference_model": str(config.model.base_model),
        "val_file": str(datamodule.val_files[0].resolve()),
        "block_size": config.model.block_size,
        "top_k": trainer_cfg.get("reference_top_k", 100),
    }
    rows_needed = trainer_cfg.val_batches * config.data.effective_batch_size
    if not cache_path.exists():
        if not save_ref:
            raise FileNotFoundError(
                f"report_reference_kl is on but {cache_path} does not exist; "
                "set trainer.save_reference_outputs=true to build it"
            )
        fabric.print(f"building reference cache from the starting model -> {cache_path}")
        start = time.perf_counter()
        cache = reference.build_cache(model, val_batches(), micro_batches, ref_meta["top_k"], ref_meta)
        reference.save_cache(cache, cache_path)
        fabric.print(f"reference cache: {cache['meta']['rows']} rows in {time.perf_counter() - start:.0f}s")
    if report_ref:
        ref_cache = reference.load_cache(cache_path, ref_meta, rows_needed)


# 7. Validation: mean next-token loss over the first val_batches batches, plus drift from the reference
def validate() -> dict:
    model.eval()
    total, num_batches, row = 0.0, 0, 0
    per_token = defaultdict(list)
    with torch.no_grad():
        for batch in val_batches():
            for sub in micro_batches(batch):
                # losses are divided by accum_steps, so summing them gives the batch mean
                total += model.compute_loss(sub, backpropagate=False, loss_div=accum_steps)["loss"].item()
                if ref_cache is not None:
                    with fabric.autocast():
                        logits = model.forward(sub)["logits"][:, :-1]
                    for k, v in reference.compare(logits, sub[:, 1:], ref_cache, row).items():
                        per_token[k].append(v)
                row += sub.shape[0]
            num_batches += 1
    model.train()
    val_loss = total / max(num_batches, 1)
    metrics = {"val/loss": val_loss, "val/next_token_loss": val_loss, "val/ppl": math.exp(val_loss)}
    if ref_cache is not None:
        metrics.update(reference.summarize({k: torch.cat(v) for k, v in per_token.items()}))
    return metrics


def log(metrics: dict, step: int, prefix: str = "") -> None:
    fabric.log_dict(metrics, step=step)
    shown = " | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items())
    fabric.print(f"step {step} | {prefix}{shown}")


# 8. Training loop (core_train.py:439-520)
train_start = time.perf_counter()
val_metrics = validate()
log({**val_metrics, "tokens_seen": 0}, step=0)
step = 0
running_loss, grad_norms = 0.0, []
window_start = time.perf_counter()
model.train()

for batch in datamodule.train_dataloader():
    if step % trainer_cfg.val_interval == 0 and step > 0:
        val_start = time.perf_counter()
        val_metrics = validate()
        log({**val_metrics, "tokens_seen": step * tokens_per_step}, step=step)
        window_start += time.perf_counter() - val_start  # keep validation time out of tokens/s

    batch_loss = 0.0
    for sub in micro_batches(batch["input_ids"]):
        batch_loss += model.compute_loss(sub, backpropagate=True, loss_div=accum_steps)["loss"].item()

    lr = scheduler.get_last_lr()[0]  # LR used for this step
    grad_norm = float(model.optimizer_step(trainer_cfg.grad_clip))
    scheduler.step()
    step += 1

    running_loss += batch_loss
    grad_norms.append(grad_norm)
    if step % trainer_cfg.log_interval == 0:
        elapsed = time.perf_counter() - window_start
        mean_loss = running_loss / len(grad_norms)
        metrics = {
            "loss": mean_loss,
            "next_token_loss": mean_loss,
            "ppl": math.exp(min(mean_loss, 20.0)),
            "lr": lr,
            "grad_norm": grad_norm,
            "grad_norm_max": max(grad_norms),
            "clip_frac": sum(g > trainer_cfg.grad_clip for g in grad_norms) / len(grad_norms),
            "tokens_per_sec": len(grad_norms) * tokens_per_step / elapsed,
            "steps_per_sec": len(grad_norms) / elapsed,
            "tokens_seen": step * tokens_per_step,
        }
        if torch.cuda.is_available():
            metrics["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        log(metrics, step=step)
        running_loss, grad_norms = 0.0, []
        window_start = time.perf_counter()

    if step >= trainer_cfg.train_batches:
        break

if step < trainer_cfg.train_batches:
    fabric.print(f"WARNING: data ran out after {step} of {trainer_cfg.train_batches} steps")

val_metrics = validate()
log({**val_metrics, "tokens_seen": step * tokens_per_step}, step=step, prefix="final | ")

# LoRA: adapter only (float32). Full fine-tune: the whole float32 model plus tokenizer, so the
# output dir can be used directly as model.base_model for Stage 1.
out_dir = Path(trainer_cfg.out_dir)
if trainer_cfg.get("save_final", True):
    model.model.save_pretrained(out_dir)
    model.tokenizer.save_pretrained(out_dir)
    fabric.print(f"saved {'LoRA adapter' if config.model.use_lora else 'full model'} to {out_dir}")

if wandb_logger is not None:
    run = wandb_logger.experiment
    run.summary.update(
        {
            "final/" + k.removeprefix("val/"): v
            for k, v in val_metrics.items()
        }
        | {"train_hours": (time.perf_counter() - train_start) / 3600, "steps": step, "output_dir": str(out_dir.resolve())}
    )
    # Upload LoRA adapters (~145MB); a full fine-tuned W0 (~7GB) stays on disk, path in the summary
    if config.model.use_lora and trainer_cfg.get("save_final", True):
        import wandb

        artifact = wandb.Artifact(name=f"{run_name}-adapter", type="lora-adapter")
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            artifact.add_file(str(out_dir / name))
        run.log_artifact(artifact)

for logger in fabric.loggers:
    logger.finalize("success")
