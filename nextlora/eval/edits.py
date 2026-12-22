"""
Post hoc weight edits of a fine-tuned model W_t = W0 + dW (a LoRA adapter merged in float32),
shared by the analysis scripts. Edits change the model's parameters in place and return the
original weights, which restore() puts back.

Intruder dimensions (Shuttleworth et al.): a top-k singular vector of W_t is an intruder when its
best |cos| with every singular vector of W0 is below eps, on the left or the right side.
"""

import random

import torch


def is_layer_matrix(name: str, w: torch.Tensor) -> bool:
    """A weight matrix inside a transformer block (Llama: model.layers.N; GPT-2: transformer.h.N)."""
    return w.ndim == 2 and ("layers" in name or ".h." in name)


@torch.no_grad()
def top_directions(original, tuned, k: int, device) -> dict:
    """Per layer matrix: the top-k singular triplets of W_t and each one's best |cos| with W0 (min of left, right)."""
    ref = dict(original.named_parameters())
    info = {}
    for name, wt in tuned.named_parameters():
        if not is_layer_matrix(name, wt):
            continue
        u0, _, v0h = torch.linalg.svd(ref[name].float().to(device), full_matrices=False)
        ut, st, vth = torch.linalg.svd(wt.float().to(device), full_matrices=False)
        cos_left = (ut[:, :k].T @ u0).abs().max(dim=1).values
        cos_right = (vth[:k] @ v0h.T).abs().max(dim=1).values
        info[name] = {"u": ut[:, :k], "s": st[:k], "v": vth[:k], "cos": torch.minimum(cos_left, cos_right)}
    return info


def select_edits(info, eps: float, k: int, rng: random.Random) -> dict:
    """
    The (matrix, j) pairs to remove at this eps: the intruders (top-k directions whose best |cos|
    with W0 is below eps) and, as a control, the same number of random non-intruder top-k
    directions from the same matrices, drawn from rng.
    """
    intruders = [(name, j) for name, d in info.items() for j in range(k) if d["cos"][j] < eps]
    controls = []
    for name, j in intruders:
        pool = [jj for jj in range(k) if info[name]["cos"][jj] >= eps and (name, jj) not in controls]
        if pool:
            controls.append((name, rng.choice(pool)))
    return {"intruders": intruders, "random": controls}


@torch.no_grad()
def scale_directions(model, info, edits, lam: float) -> dict:
    """W += (lam - 1) * sigma_j u_j v_j^T for each (matrix, j). Returns the original weights for restore()."""
    params = dict(model.named_parameters())
    saved = {}
    for name, j in edits:
        saved.setdefault(name, params[name].detach().clone())
        d = info[name]
        params[name].add_((lam - 1) * d["s"][j] * torch.outer(d["u"][:, j], d["v"][j]))
    return saved


@torch.no_grad()
def remove_update_part(model, original, info, edits) -> dict:
    """
    Remove only the update's contribution along the given directions, keeping W0's: per matrix,
    W = W_t - U U^T dW V V^T with dW = W_t - W0 and U, V the directions' singular vectors of W_t.
    Returns the original weights for restore().
    """
    params, ref = dict(model.named_parameters()), dict(original.named_parameters())
    by_matrix = {}
    for name, j in edits:
        by_matrix.setdefault(name, []).append(j)
    saved = {}
    for name, idx in by_matrix.items():
        saved[name] = params[name].detach().clone()
        u, v = info[name]["u"][:, idx], info[name]["v"][idx].T
        delta = params[name] - ref[name]
        params[name].sub_(u @ (u.T @ delta @ v) @ v.T)
    return saved


def remove(model, original, info, edits, mode: str) -> dict:
    """mode "direction": delete the whole singular direction of W_t (Shuttleworth et al.'s scaling,
    lambda = 0), including W0's share. mode "update": delete only the update's part along it."""
    if mode == "update":
        return remove_update_part(model, original, info, edits)
    return scale_directions(model, info, edits, 0.0)


@torch.no_grad()
def scale_update(model, original, factor: float) -> dict:
    """W = W0 + factor * (W_t - W0) for every layer matrix. Returns the original weights for restore()."""
    params, ref = dict(model.named_parameters()), dict(original.named_parameters())
    saved = {}
    for name, w in params.items():
        if is_layer_matrix(name, w):
            saved[name] = w.detach().clone()
            w.copy_(ref[name] + factor * (w - ref[name]))
    return saved


@torch.no_grad()
def restore(model, saved: dict) -> None:
    params = dict(model.named_parameters())
    for name, w in saved.items():
        params[name].copy_(w)
