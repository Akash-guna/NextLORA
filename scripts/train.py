"""
Train with the next-token loss only: full fine-tuning (W0, model.use_lora: false) or a LoRA
adapter (Stage 1 control arm, model.use_lora: true).
Mirrors NextLat's training loop (NextLat/core_train.py: _train_loop, _validation_loop).

Run from the repo root:
    uv run python scripts/train.py configs/smoke_lora.yaml [key=value overrides]
"""

import math
import sys
import time

import lightning as L
import torch
from omegaconf import OmegaConf

from nextlora.data.fineweb import FineWebDataModule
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

# 2. Fabric + seed (seed sets model init only; data order comes from the datamodule's epoch)
fabric = L.Fabric(accelerator=config.trainer.accelerator, devices=1, precision=config.trainer.precision)
fabric.launch()
L.seed_everything(config.seed)

# 3. Data
datamodule = FineWebDataModule(fabric, config)

# 4. Model + optimizer, in NextLat's order (core_train.py:215-237)
model_kwargs = dict(
    base_dtype=getattr(torch, config.model.base_dtype),
    gradient_checkpointing=config.trainer.get("gradient_checkpointing", False),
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
    train_batches = config.trainer.train_batches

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


# 6. Validation: mean next-token loss over the first val_batches batches (val is unshuffled)
def validate() -> dict:
    model.eval()
    total, num_batches = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(datamodule.val_dataloader()):
            if i >= config.trainer.val_batches:
                break
            for sub in micro_batches(batch["input_ids"]):
                # losses are divided by accum_steps, so summing them gives the batch mean
                total += model.compute_loss(sub, backpropagate=False, loss_div=accum_steps)["loss"].item()
            num_batches += 1
    model.train()
    val_loss = total / max(num_batches, 1)
    return {"val/loss": val_loss, "val/ppl": math.exp(val_loss)}


# 7. Training loop (core_train.py:439-520)
fabric.print(f"step 0 | {validate()}")
step = 0
running_loss, running_steps = 0.0, 0
window_start = time.perf_counter()
model.train()

for batch in datamodule.train_dataloader():
    if step % config.trainer.val_interval == 0 and step > 0:
        fabric.print(f"step {step} | {validate()}")

    batch_loss = 0.0
    for sub in micro_batches(batch["input_ids"]):
        batch_loss += model.compute_loss(sub, backpropagate=True, loss_div=accum_steps)["loss"].item()

    lr = scheduler.get_last_lr()[0]  # LR used for this step
    grad_norm = model.optimizer_step(config.trainer.grad_clip)
    scheduler.step()
    step += 1

    running_loss += batch_loss
    running_steps += 1
    if step % config.trainer.log_interval == 0:
        mean_loss = running_loss / running_steps
        tokens_per_sec = (
            running_steps * config.data.effective_batch_size * config.model.block_size
            / (time.perf_counter() - window_start)
        )
        peak_mem = (
            f" | peak_mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
            if torch.cuda.is_available()
            else ""
        )
        fabric.print(
            f"step {step} | loss {mean_loss:.4f} | ppl {math.exp(mean_loss):.2f} | lr {lr:.2e}"
            f" | grad_norm {float(grad_norm):.3f} | tok/s {tokens_per_sec:,.0f}{peak_mem}"
        )
        running_loss, running_steps = 0.0, 0
        window_start = time.perf_counter()

    if step >= config.trainer.train_batches:
        break

if step < config.trainer.train_batches:
    fabric.print(f"WARNING: data ran out after {step} of {config.trainer.train_batches} steps")

fabric.print(f"step {step} | final | {validate()}")
# LoRA: adapter only (float32). Full fine-tune: the whole float32 model plus tokenizer, so the
# output dir can be used directly as model.base_model for Stage 1.
if config.trainer.get("save_final", True):
    model.model.save_pretrained(config.trainer.out_dir)
    model.tokenizer.save_pretrained(config.trainer.out_dir)
    fabric.print(f"saved {'LoRA adapter' if config.model.use_lora else 'full model'} to {config.trainer.out_dir}")
