"""
Weight and position statistics for comparing a fine-tuned model with the model it started from:
intruder dimensions and the size and rank of each weight update (Shuttleworth et al., 2024), the
effective rank used for hidden states (as NextLat computes it), and document-position buckets.
"""

import torch


def effective_rank(singular_values: torch.Tensor) -> float:
    """exp(entropy) of the normalized singular values (Roy & Vetterli, 2007)."""
    s = singular_values.double().clamp_min(0)
    if s.sum() == 0:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()


@torch.no_grad()
def compare_weights(w0: torch.Tensor, wt: torch.Tensor, k: int = 10, eps: float = 0.5) -> dict:
    """
    Intruder dimensions (Shuttleworth et al., 2024): a top-k singular vector of the fine-tuned
    matrix whose largest |cosine| with every singular vector of the starting matrix is below eps.
    Checked for left (output-space) and right (input-space) singular vectors; the max cosines are
    kept so other eps values can be applied later. Also the size and rank of the update.
    """
    w0, wt = w0.float(), wt.float()
    u0, s0, v0h = torch.linalg.svd(w0, full_matrices=False)
    ut, st, vth = torch.linalg.svd(wt, full_matrices=False)
    cos_left = (ut[:, :k].T @ u0).abs().max(dim=1).values
    cos_right = (vth[:k] @ v0h.T).abs().max(dim=1).values

    delta = wt - w0
    delta_sv = torch.linalg.svdvals(delta)
    energy = delta_sv.double() ** 2
    total = energy.sum()
    return {
        "shape": list(w0.shape),
        "max_cos_left": cos_left.tolist(),
        "max_cos_right": cos_right.tolist(),
        "intruders_left": int((cos_left < eps).sum()),
        "intruders_right": int((cos_right < eps).sum()),
        "rel_change": (delta.norm() / w0.norm()).item(),
        "delta_effective_rank": effective_rank(delta_sv),
        # ||dW||_F^2 / sigma_max^2: how many directions carry the update's energy
        "delta_stable_rank": (total / energy[0]).item() if total > 0 else 0.0,
        "delta_top10_energy": (energy[:10].sum() / total).item() if total > 0 else 0.0,
        "top_sv_ratio": (st[:k] / s0[:k]).tolist(),
    }


def position_bucket(pos: torch.Tensor) -> torch.Tensor:
    """Document position -> log2 bucket: 0 -> 0 (EOS, starts a document), 1 -> 1, 2-3 -> 2, 4-7 -> 3, ..."""
    return torch.where(pos == 0, 0, torch.floor(torch.log2(pos.clamp_min(1).float())).long() + 1)


def bucket_label(bucket: int) -> str:
    if bucket <= 1:
        return str(bucket)
    return f"{2 ** (bucket - 1)}-{2**bucket - 1}"


def module_of(name: str):
    """'model.layers.3.self_attn.q_proj.weight' -> (3, 'q_proj'); embedding -> (None, 'embed_tokens')."""
    parts = name.split(".")
    layer = int(parts[parts.index("layers") + 1]) if "layers" in parts else None
    return layer, parts[-2]
