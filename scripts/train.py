"""
Train W0 (configs/w0.yaml: full fine-tuning with the next-token loss) or a Stage 1 arm
(configs/stage1.yaml, model.nextlat.mode: nextlat / shadow (control) / frozen; see
nextlora/models/nextlat.py). Mirrors NextLat's training loop (NextLat/core_train.py: _train_loop,
_validation_loop) and its logging (NextLat/train.py: WandbLogger + CSVLogger, metric names).

Run from the repo root (on Slurm: slurm/train.sbatch with the same arguments):
    uv run python scripts/train.py configs/stage1.yaml model.nextlat.mode=shadow [key=value overrides]
The same arms on Manhattan taxi rides (data.dataset: manhattan): configs/manhattan.yaml.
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

from nextlora.data.fineweb import FineWebDataModule, FineWebIterableDataset
from nextlora.data.manhattan import ManhattanDataModule
from nextlora.eval import analysis, reference
from nextlora.models.finetune import FinetuneModel
from nextlora.models.nextlat import NextLatFrozenModel, NextLatFullModel, NextLatLoRAModel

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

# 2. Loggers + Fabric + seed (seed sets model init only; data order comes from the datamodule's
#    epoch and data.order_seed)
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

# 3. Data (FineWeb-Edu, or Manhattan taxi rides: configs/manhattan.yaml)
dataset = config.data.get("dataset", "fineweb")
datamodule = ManhattanDataModule(fabric, config) if dataset == "manhattan" else FineWebDataModule(fabric, config)
assert dataset == "fineweb" or not trainer_cfg.get("extra_val"), "trainer.extra_val reads FineWeb token files"

# 4. Model + optimizer, in NextLat's order (core_train.py:215-237)
model_kwargs = dict(
    base_dtype=getattr(torch, config.model.base_dtype),
    gradient_checkpointing=trainer_cfg.get("gradient_checkpointing", False),
    verbose=True,
    dataset=dataset,
)
nextlat_cfg = config.model.get("nextlat")
if nextlat_cfg is None:  # W0: full fine-tuning with the next-token loss
    assert not config.model.use_lora, "a LoRA adapter is trained as a Stage 1 arm (set model.nextlat)"
    model = FinetuneModel(config.model.base_model, **model_kwargs)
else:
    nextlat_kwargs = {k: v for k, v in OmegaConf.to_container(nextlat_cfg).items() if k != "mode"}
    if nextlat_cfg.mode == "frozen":
        assert not config.model.use_lora, "the frozen arm has no adapter: set model.use_lora=false"
        model = NextLatFrozenModel(config.model.base_model, nextlat_kwargs, seed=config.seed, **model_kwargs)
    elif config.model.use_lora:
        model = NextLatLoRAModel(
            config.model.base_model, nextlat_cfg.mode, nextlat_kwargs, seed=config.seed,
            r=config.model.lora_r, alpha=config.model.lora_alpha, target_modules=config.model.target_modules,
            **model_kwargs,
        )
    else:  # full fine-tuning: the no-low-rank comparison for the LoRA arms (Table 10 pilot)
        model = NextLatFullModel(config.model.base_model, nextlat_cfg.mode, nextlat_kwargs, seed=config.seed, **model_kwargs)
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


# 7. Validation: mean losses over the first val_batches batches, plus drift from the reference.
#    Extra token files (trainer.extra_val, e.g. Part A for forgetting) get the next-token loss only.
def file_batches(path):
    """The first val_batches batches of a token file, in validation order (unshuffled, fixed)."""
    dataset = FineWebIterableDataset([Path(path)], config.model.block_size, rank=0, world_size=1, shuffle=False)
    rows = (example["input_ids"] for example in dataset)
    for _ in range(trainer_cfg.val_batches):
        batch = list(islice(rows, config.data.device_batch_size))
        if len(batch) < config.data.device_batch_size:
            return
        yield torch.stack(batch).to(fabric.device)


def mean_losses(batches, compare_ref: bool = False):
    sums, num_batches, row = defaultdict(float), 0, 0
    per_token = defaultdict(list)
    for batch in batches:
        for sub in micro_batches(batch):
            # losses are divided by accum_steps, so summing them gives the batch mean
            for k, v in model.compute_loss(sub, backpropagate=False, loss_div=accum_steps).items():
                sums[k] += v.item()
            if compare_ref:
                with fabric.autocast():
                    logits = model.forward(sub)["logits"][:, :-1]
                for k, v in reference.compare(logits, sub[:, 1:], ref_cache, row).items():
                    per_token[k].append(v)
            row += sub.shape[0]
        num_batches += 1
    return {k: v / max(num_batches, 1) for k, v in sums.items()}, per_token


def hidden_effective_rank(num_micro_batches: int = 4) -> float:
    """
    Effective rank of the final hidden states on a fixed val sample (the first micro-batches of
    the first val batch), computed as NextLat's compute_hidden_state_rank does (uncentered).
    A falling value means the representation is flattening.
    """
    batch = next(iter(val_batches()))
    hidden = []
    for sub in islice(micro_batches(batch), num_micro_batches):
        with fabric.autocast():
            hidden.append(model.forward(sub, return_logits=False)["hidden_states"].float().flatten(0, 1))
    return analysis.effective_rank(torch.linalg.svdvals(torch.cat(hidden)))


def f_psi_input_scales() -> dict:
    """
    RMS of the two halves of f_psi's input (h_t and the next token's embedding) on one val
    micro-batch, logged as init/*. f_psi normalizes their concatenation jointly, so if one half is
    much larger it dominates f_psi's input until the learned norm gain adapts. Keep this call: its
    val dataloader draws one number from the global RNG, so removing it would change the training
    noise of EAGLE's head (the only random draws in training) in the logged runs.
    """
    sub = next(micro_batches(next(iter(val_batches()))))
    with torch.no_grad(), fabric.autocast():
        out, states = model.latent_states(sub)  # f_psi's input at each NextLat layer
    rms = {layer: h.float().pow(2).mean().sqrt().item() for layer, h in states.items()}
    embed_rms = out["token_embeddings"].float().pow(2).mean().sqrt().item()
    hidden_rms = next(iter(rms.values()))
    metrics = {"init/hidden_rms": hidden_rms, "init/embed_rms": embed_rms, "init/hidden_to_embed_rms": hidden_rms / embed_rms}
    if len(rms) > 1:
        metrics.update({f"init/hidden_rms_layer{layer}": v for layer, v in rms.items()})
    return metrics


def validate() -> dict:
    model.eval()
    with torch.no_grad():
        losses, per_token = mean_losses(val_batches(), compare_ref=ref_cache is not None)
        metrics = {f"val/{k}": v for k, v in losses.items()}
        metrics["val/ppl"] = math.exp(losses["next_token_loss"])
        metrics["val/hidden_effective_rank"] = hidden_effective_rank()
        for name, path in trainer_cfg.get("extra_val", {}).items():
            extra, _ = mean_losses(file_batches(path))
            metrics[f"val_{name}/next_token_loss"] = extra["next_token_loss"]
    model.train()
    if ref_cache is not None:
        metrics.update(reference.summarize({k: torch.cat(v) for k, v in per_token.items()}))
    return metrics


def save_outputs(path: Path) -> None:
    """LoRA: adapter only (float32), plus f_psi as dynamics.pt. Full fine-tune (W0): the whole
    float32 model plus tokenizer, so the dir can be used directly as model.base_model for Stage 1.
    Frozen arm: f_psi only (the model is W0, unchanged)."""
    path.mkdir(parents=True, exist_ok=True)
    if getattr(model, "mode", None) != "frozen":
        model.model.save_pretrained(path)
        if model.tokenizer is not None:  # Manhattan: the vocabulary is saved with W0
            model.tokenizer.save_pretrained(path)
    if hasattr(model, "save_dynamics"):
        model.save_dynamics(path / "dynamics.pt")


def log(metrics: dict, step: int, prefix: str = "") -> None:
    fabric.log_dict(metrics, step=step)
    shown = " | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items())
    fabric.print(f"step {step} | {prefix}{shown}")


# 8. Training loop (core_train.py:439-520), after the optional f_psi warm-up
train_start = time.perf_counter()


def warm_up_dynamics(num_steps: int) -> dict:
    """
    Fit f_psi to the starting model before training: num_steps optimizer steps on the first training
    batches with the model frozen (as in the frozen arm), at the constant base learning rate. A
    random f_psi's large early losses otherwise push the model hard before f_psi has learned
    anything (pilot: +0.4 nats next-token loss within 20 steps). Training then starts from the
    first batch, so the model sees exactly the control's data. The layer pilots (Table 7) use it.
    """
    model.dynamics_warmup = True
    scheduled_lrs = [g["lr"] for g in model.optimizer.param_groups]
    for g in model.optimizer.param_groups:
        g["lr"] = g["initial_lr"]
    sums = defaultdict(float)
    model.train()
    for step, batch in enumerate(datamodule.train_dataloader()):
        if step >= num_steps:
            break
        for sub in micro_batches(batch["input_ids"]):
            for k, v in model.compute_loss(sub, backpropagate=True, loss_div=accum_steps).items():
                if step >= num_steps - 10:
                    sums[k] += v.item()
        model.optimizer_step(trainer_cfg.grad_clip)
    for g, lr in zip(model.optimizer.param_groups, scheduled_lrs):
        g["lr"] = lr
    model.dynamics_warmup = False
    model.training_steps = 0
    # f_psi's losses over the last 10 warm-up steps
    return {f"warmup/{k}": v / min(10, num_steps) for k, v in sums.items() if k != "next_token_loss"}


warmup_metrics = {}
if nextlat_cfg is not None and nextlat_cfg.get("dynamics_warmup_steps", 0) > 0:
    assert nextlat_cfg.mode == "nextlat", "the f_psi warm-up is for the nextlat arm"
    warmup_start = time.perf_counter()
    warmup_metrics = warm_up_dynamics(nextlat_cfg.dynamics_warmup_steps)
    fabric.print(f"f_psi warm-up: {nextlat_cfg.dynamics_warmup_steps} steps in {time.perf_counter() - warmup_start:.0f}s | {warmup_metrics}")

val_metrics = validate()
init_metrics = f_psi_input_scales() if nextlat_cfg is not None else {}
init_metrics.update(warmup_metrics)
log({**val_metrics, **init_metrics, "tokens_seen": 0}, step=0)
step = 0
running, grad_norms, part_norms = defaultdict(float), [], defaultdict(list)
window_start = time.perf_counter()
model.train()
out_dir = Path(trainer_cfg.out_dir)
checkpoint_interval = trainer_cfg.get("checkpoint_interval", 0)

for batch in datamodule.train_dataloader():
    if step % trainer_cfg.val_interval == 0 and step > 0:
        val_start = time.perf_counter()
        val_metrics = validate()
        log({**val_metrics, "tokens_seen": step * tokens_per_step}, step=step)
        window_start += time.perf_counter() - val_start  # keep validation time out of tokens/s

    for sub in micro_batches(batch["input_ids"]):
        for k, v in model.compute_loss(sub, backpropagate=True, loss_div=accum_steps).items():
            running[k] += v.item()

    lr = scheduler.get_last_lr()[0]  # LR used for this step
    grad_norm = float(model.optimizer_step(trainer_cfg.grad_clip))
    scheduler.step()
    step += 1

    grad_norms.append(grad_norm)
    for k, v in getattr(model, "last_grad_norms", {}).items():
        part_norms[k].append(v)
    # Snapshots every checkpoint_interval steps (Stage 1: every 10%), for Stage 2's analysis
    if checkpoint_interval and step % checkpoint_interval == 0 and step < trainer_cfg.train_batches:
        save_start = time.perf_counter()
        save_outputs(out_dir / f"step-{step:06d}")
        window_start += time.perf_counter() - save_start
    if step % trainer_cfg.log_interval == 0:
        elapsed = time.perf_counter() - window_start
        means = {k: v / len(grad_norms) for k, v in running.items()}
        metrics = {
            **means,
            "ppl": math.exp(min(means["next_token_loss"], 20.0)),
            "lr": lr,
            "grad_norm": grad_norm,
            "grad_norm_max": max(grad_norms),
            "clip_frac": sum(g > trainer_cfg.grad_clip for g in grad_norms) / len(grad_norms),
            "tokens_per_sec": len(grad_norms) * tokens_per_step / elapsed,
            "steps_per_sec": len(grad_norms) / elapsed,
            "tokens_seen": step * tokens_per_step,
        }
        metrics.update({k: sum(v) / len(v) for k, v in part_norms.items()})
        if torch.cuda.is_available():
            metrics["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        log(metrics, step=step)
        running, grad_norms, part_norms = defaultdict(float), [], defaultdict(list)
        window_start = time.perf_counter()

    if step >= trainer_cfg.train_batches:
        break

if step < trainer_cfg.train_batches:
    fabric.print(f"WARNING: data ran out after {step} of {trainer_cfg.train_batches} steps")

val_metrics = validate()
log({**val_metrics, "tokens_seen": step * tokens_per_step}, step=step, prefix="final | ")

if trainer_cfg.get("save_final", True):
    save_outputs(out_dir)
    saved = "f_psi" if getattr(model, "mode", None) == "frozen" else "LoRA adapter" if config.model.use_lora else "model"
    fabric.print(f"saved {saved} to {out_dir}")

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
