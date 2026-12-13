"""
Offline comparison of a fine-tuned model with the model it started from (W0 against the original
checkpoint, or a Stage 1 arm against W0).

Weights: intruder dimensions and the size and rank of the update, per weight matrix (float32).
Hidden states: paired statistics of both models on the same tokens, per layer: linear CKA,
effective rank, and a held-out ridge probe of how well one model's hidden states predict the
other's (if the fine-tuned model lost information the starting model had, predicting the
starting model from the fine-tuned one gets worse than the reverse).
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


class PairedStats:
    """
    Running sums of hidden states x (fine-tuned model) and y (starting model) for the same tokens,
    in float64, with a constant 1 appended so means come out of the same matrices.
    Tokens go to one of two halves: the ridge probe is fit on half 0 and scored on half 1.
    """

    def __init__(self, dim: int, device):
        shape = (dim + 1, dim + 1)
        self.dim = dim
        self.n = [0, 0]
        self.xx = [torch.zeros(shape, dtype=torch.float64, device=device) for _ in range(2)]
        self.yy = [torch.zeros(shape, dtype=torch.float64, device=device) for _ in range(2)]
        self.xy = [torch.zeros(shape, dtype=torch.float64, device=device) for _ in range(2)]

    def add(self, x: torch.Tensor, y: torch.Tensor, half: int) -> None:
        """x, y: (N, dim) hidden states of the two models for the same N tokens."""
        ones = x.new_ones(x.shape[0], 1)
        x = torch.cat([x, ones], dim=1).double()
        y = torch.cat([y, ones], dim=1).double()
        self.n[half] += x.shape[0]
        self.xx[half] += x.T @ x
        self.yy[half] += y.T @ y
        self.xy[half] += x.T @ y

    def covariances(self):
        """Centered covariances over both halves: C_xx, C_yy, C_xy (each dim x dim)."""
        n, d = sum(self.n), self.dim
        xx, yy, xy = (m[0] + m[1] for m in (self.xx, self.yy, self.xy))
        mean_x, mean_y = xx[:d, d] / n, yy[:d, d] / n
        cxx = xx[:d, :d] / n - torch.outer(mean_x, mean_x)
        cyy = yy[:d, :d] / n - torch.outer(mean_y, mean_y)
        cxy = xy[:d, :d] / n - torch.outer(mean_x, mean_y)
        return cxx, cyy, cxy

    def summary(self, ridge: float = 1e-3) -> dict:
        cxx, cyy, cxy = self.covariances()
        x_to_y = ridge_r2(self.xx, self.xy, self.yy, self.n, ridge)
        y_to_x = ridge_r2(self.yy, [m.T for m in self.xy], self.xx, self.n, ridge)
        return {
            "tokens": sum(self.n),
            # linear CKA (Kornblith et al., 2019) from feature covariances
            "cka": (cxy.norm() ** 2 / (cxx.norm() * cyy.norm())).item(),
            "effective_rank_tuned": effective_rank(torch.linalg.eigvalsh(cxx).clamp_min(0).sqrt()),
            "effective_rank_ref": effective_rank(torch.linalg.eigvalsh(cyy).clamp_min(0).sqrt()),
            "r2_tuned_to_ref": x_to_y["r2"],
            "r2_ref_to_tuned": y_to_x["r2"],
            "r2_dim_tuned_to_ref": x_to_y["r2_mean_dim"],
            "r2_dim_ref_to_tuned": y_to_x["r2_mean_dim"],
        }


def ridge_r2(aa, ab, bb, n, ridge: float) -> dict:
    """
    Held-out R^2 of a ridge regression (with intercept) predicting b from a, fit on half 0 and
    scored on half 1. aa, ab, bb: per-half augmented sums of [a,1][a,1]^T, [a,1][b,1]^T, [b,1][b,1]^T.
    The penalty is ridge * (mean feature variance) per token, and the intercept is not penalized.
    Returns the variance-weighted R^2 and the mean of per-dimension R^2.
    """
    d = aa[0].shape[0] - 1
    fit = aa[0]
    mean = fit[:d, d] / n[0]
    var = (fit.diagonal()[:d] / n[0] - mean**2).clamp_min(0)
    penalty = torch.zeros(d + 1, dtype=fit.dtype, device=fit.device)
    penalty[:d] = ridge * var.mean() * n[0]
    coef = torch.linalg.solve(fit + torch.diag(penalty), ab[0][:, :d])  # (d + 1, d)

    eval_aa, eval_ab, eval_bb = aa[1], ab[1][:, :d], bb[1]
    # per output dim j: sum (b_j - [a,1] coef_j)^2, expanded in the sums
    sse = eval_bb.diagonal()[:d] - 2 * (coef * eval_ab).sum(0) + ((eval_aa @ coef) * coef).sum(0)
    sst = eval_bb.diagonal()[:d] - eval_bb[:d, d] ** 2 / n[1]
    varying = sst > 1e-8 * sst.mean()  # skip (near-)constant dims in the per-dim mean
    return {
        "r2": (1 - sse.sum() / sst.sum()).item(),
        "r2_mean_dim": (1 - sse[varying] / sst[varying]).mean().item(),
    }


def position_bucket(pos: torch.Tensor) -> torch.Tensor:
    """Document position -> log2 bucket: 0 -> 0 (EOS, starts a document), 1 -> 1, 2-3 -> 2, 4-7 -> 3, ..."""
    return torch.where(pos == 0, 0, torch.floor(torch.log2(pos.clamp_min(1).float())).long() + 1)


def bucket_label(bucket: int) -> str:
    if bucket <= 1:
        return str(bucket)
    return f"{2 ** (bucket - 1)}-{2**bucket - 1}"
