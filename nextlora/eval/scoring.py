"""
Loading and scoring models offline, shared by the analysis scripts.

Weights are float32 everywhere; on GPU, forward passes use bf16 autocast, as in training. A LoRA
adapter is merged into its starting model (W0) in float32 before anything is measured.
"""

from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from nextlora.data.fineweb import FineWebIterableDataset
from nextlora.eval import analysis, reference
from nextlora.models.finetune import EOS_ID, document_attention_mask, document_position_ids
from nextlora.models.nextlat import NextLatDynamicsModel, nextlat_losses


def device_and_autocast(device: str | None = None):
    """The device (default: cuda if available) and an autocast context: bf16 on GPU, none on CPU."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    return device, autocast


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


def run(model, ids, autocast):
    """Final hidden states, token embeddings and logits, computed as in training (models/finetune.py)."""
    with autocast():
        hidden = model.get_decoder()(
            input_ids=ids,
            attention_mask=document_attention_mask(ids),
            position_ids=document_position_ids(ids),
            use_cache=False,
        ).last_hidden_state
        return hidden, model.get_input_embeddings()(ids), model.get_output_embeddings()(hidden)


@torch.no_grad()
def evaluate(model, original, dynamics, args, autocast, device) -> dict:
    """
    Scores `model` on the first args.rows rows of args.val (args.block_size, args.micro_batch):
    next-token loss, entropy, KL from `original` (W0), f_psi's smooth-L1 error ("mse") and KL on
    the model's hidden states, the hidden states' effective rank, and the loss by document position.
    """
    n_buckets = int(analysis.position_bucket(torch.tensor(args.block_size - 1))) + 1
    by_pos = torch.zeros(2, n_buckets, dtype=torch.float64, device=device)  # tokens, loss
    totals = dict.fromkeys(("loss", "entropy", "kl_from_ref", "mse", "kl_psi"), 0.0)
    tokens, batches, rank_hidden = 0, 0, []
    for i, ids in enumerate(packed_rows(args.val, args.rows, args.block_size, args.micro_batch)):
        ids = ids.to(device)
        targets = ids[:, 1:]
        hidden, embeds, logits = run(model, ids, autocast)
        _, _, ref_logits = run(original, ids, autocast) if model is not original else (None, None, logits)
        logp, loss, entropy, _ = reference.token_stats(logits[:, :-1], targets)
        logp_ref = F.log_softmax(ref_logits[:, :-1].float(), dim=-1)
        kl = (logp_ref.exp() * (logp_ref - logp)).sum(-1)
        with autocast():
            _, mse, kl_psi, _ = nextlat_losses(
                hidden, embeds, targets, ids == EOS_ID, model.get_output_embeddings(), dynamics, detach_input=True
            )
        n = loss.numel()
        tokens += n
        totals["loss"] += loss.sum().item()
        totals["entropy"] += entropy.sum().item()
        totals["kl_from_ref"] += kl.sum().item()
        totals["mse"] += mse.item()
        totals["kl_psi"] += kl_psi.item()
        batches += 1
        bucket = analysis.position_bucket(document_position_ids(ids)[:, :-1]).flatten()
        by_pos[0].index_add_(0, bucket, torch.ones_like(loss).flatten().double())
        by_pos[1].index_add_(0, bucket, loss.flatten().double())
        if i < 4:  # the same 16-row sample as val/hidden_effective_rank in training
            rank_hidden.append(hidden.float().flatten(0, 1))
    count, loss_sum = by_pos.cpu()
    return {
        "loss": totals["loss"] / tokens,
        "entropy": totals["entropy"] / tokens,
        "kl_from_ref": totals["kl_from_ref"] / tokens,
        "f_psi_mse": totals["mse"] / batches,
        "f_psi_kl": totals["kl_psi"] / batches,
        "hidden_effective_rank": analysis.effective_rank(torch.linalg.svdvals(torch.cat(rank_hidden))),
        "loss_by_position": {analysis.bucket_label(b): (loss_sum[b] / count[b]).item() for b in range(n_buckets) if count[b] > 0},
    }


def refit_dynamics(model, init_state: dict, args, autocast, device) -> NextLatDynamicsModel:
    """
    A fresh f_psi fitted to this model's hidden states (model frozen), warm-started from init_state:
    args.refit_steps AdamW steps of args.refit_rows rows of args.train at args.refit_lr.
    """
    dynamics = NextLatDynamicsModel(model.config.hidden_size, args.proj_factor)
    dynamics.load_state_dict(init_state)
    dynamics = dynamics.to(device).train()
    decay = [p for p in dynamics.parameters() if p.dim() >= 2]
    no_decay = [p for p in dynamics.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.refit_lr, betas=(0.9, 0.95),
    )
    rows = packed_rows(args.train, args.refit_steps * args.refit_rows, args.block_size, args.refit_rows)
    for ids in rows:
        ids = ids.to(device)
        with torch.no_grad():
            hidden, embeds, _ = run(model, ids, autocast)
        with autocast():
            _, mse, kl, _ = nextlat_losses(
                hidden, embeds, ids[:, 1:], ids == EOS_ID, model.get_output_embeddings(), dynamics, detach_input=True
            )
        (mse + kl).backward()
        torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return dynamics.eval()


def load_dynamics(path, hidden_size: int, proj_factor: float, device) -> NextLatDynamicsModel:
    """A run's f_psi (its dynamics.pt), in eval mode on `device`."""
    dynamics = NextLatDynamicsModel(hidden_size, proj_factor)
    dynamics.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return dynamics.to(device).eval()
