"""
Compare a model's next-token distributions against a cached reference model on fixed val rows.

The reference is the model a run starts from (the original checkpoint for W0, W0 for Stage 1).
Its per-token outputs are cached once (top-k log-probs, loss, entropy, argmax), so drift can be
tracked during training without keeping a second model in memory.

KL(ref || current) is computed over the reference's top-k tokens plus one "rest" bucket holding
the remaining probability mass. Merging tokens into a bucket can only lower KL, so this is a
(tight, for k=100) lower bound on the true KL.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

CACHE_VERSION = 1


def token_stats(logits: torch.Tensor, targets: torch.Tensor):
    """Per-token log-probs, loss on the true next token, entropy and argmax. logits: (B, T, V)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    loss = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    return logp, loss, entropy, logp.argmax(-1)


@torch.no_grad()
def build_cache(model, val_batches, micro_batches, top_k: int, meta: dict) -> dict:
    """
    Run the (starting) model over the val batches and store, per predicted token:
    top-k token ids and log-probs, loss on the true token, entropy and argmax.
    Rows are stored in the order the val dataloader yields them.
    """
    model.eval()
    fields = {"topk_ids": [], "topk_logp": [], "loss": [], "entropy": [], "argmax": []}
    for batch in val_batches:
        for sub in micro_batches(batch):
            with model.fabric.autocast():
                logits = model.forward(sub)["logits"][:, :-1]
            logp, loss, entropy, argmax = token_stats(logits, sub[:, 1:])
            topk_logp, topk_ids = logp.topk(top_k, dim=-1)
            fields["topk_ids"].append(topk_ids.int().cpu())
            fields["topk_logp"].append(topk_logp.cpu())
            fields["loss"].append(loss.cpu())
            fields["entropy"].append(entropy.cpu())
            fields["argmax"].append(argmax.int().cpu())
    model.train()
    cache = {k: torch.cat(v) for k, v in fields.items()}
    cache["meta"] = {**meta, "version": CACHE_VERSION, "top_k": top_k, "rows": cache["loss"].shape[0]}
    return cache


def save_cache(cache: dict, path) -> None:
    """Written to a temporary file and renamed, so a job stopped mid-write leaves no partial cache."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(cache, tmp)
    tmp.replace(path)


def load_cache(path, expected_meta: dict, rows_needed: int) -> dict:
    """Load a cache and check it was built from the same reference model, data and settings."""
    cache = torch.load(path, map_location="cpu")
    meta = cache["meta"]
    mismatched = {k: (meta.get(k), v) for k, v in expected_meta.items() if meta.get(k) != v}
    if meta.get("version") != CACHE_VERSION or mismatched:
        raise ValueError(
            f"reference cache {path} does not match this run (cache, run): {mismatched}; "
            "delete it or point trainer.reference_cache elsewhere to rebuild"
        )
    if meta["rows"] < rows_needed:
        raise ValueError(
            f"reference cache {path} has {meta['rows']} val rows but validation needs {rows_needed}; "
            "rebuild it with at least trainer.val_batches * data.effective_batch_size rows"
        )
    return cache


def compare(logits: torch.Tensor, targets: torch.Tensor, cache: dict, row_start: int) -> dict:
    """
    Per-token comparison of the current model with the cached reference for rows
    [row_start, row_start + batch). Returns per-token tensors (flattened) to be aggregated.
    """
    rows = slice(row_start, row_start + logits.shape[0])
    device = logits.device
    ref_ids = cache["topk_ids"][rows].to(device).long()
    ref_logp = cache["topk_logp"][rows].to(device)

    logp, loss, entropy, argmax = token_stats(logits, targets)

    # KL(ref || current) over the reference's top-k plus a "rest" bucket
    cur_logp_topk = logp.gather(-1, ref_ids)
    ref_p = ref_logp.exp()
    kl_topk = (ref_p * (ref_logp - cur_logp_topk)).sum(-1)
    ref_rest = (1 - ref_p.sum(-1)).clamp_min(1e-12)
    cur_rest = (1 - cur_logp_topk.exp().sum(-1)).clamp_min(1e-12)
    kl = kl_topk + ref_rest * (ref_rest.log() - cur_rest.log())

    return {
        "kl": kl.flatten(),
        "top1_agree": (argmax == cache["argmax"][rows].to(device)).float().flatten(),
        "entropy_delta": (entropy - cache["entropy"][rows].to(device)).flatten(),
        "dloss": (loss - cache["loss"][rows].to(device)).flatten(),
    }


def summarize(per_token: dict) -> dict:
    """Aggregate per-token comparison tensors (concatenated over all val rows) into scalars."""
    dloss = per_token["dloss"]
    return {
        "val/kl_from_ref": per_token["kl"].mean().item(),
        "val/top1_agree": per_token["top1_agree"].mean().item(),
        "val/entropy_delta": per_token["entropy_delta"].mean().item(),
        "val/frac_tokens_worse": (dloss > 0).float().mean().item(),
        "val/dloss_p90": torch.quantile(dloss.float()[: 2**24], 0.9).item(),
    }
