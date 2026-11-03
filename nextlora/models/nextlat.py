"""
NextLat (Teoh et al., 2026) added post hoc to a pretrained model: the latent dynamics model f_psi
and its losses, ported from NextLat/models/model_nextlat.py with the same stop-gradients
(target state detached, teacher distribution detached, lm_head weight detached for the student).

The three Stage 1 arms share this code through `mode`:
  - "nextlat": LoRA adapter trained with the next-token + NextLat losses (f_psi attached)
  - "shadow":  control arm. LoRA adapter trained with the next-token loss only; f_psi is trained on
               detached hidden states, so the NextLat losses are logged for every arm but never
               reach the model
  - "frozen":  no adapter, base model frozen; only f_psi is trained
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.fabric import is_wrapped

from nextlora.models.finetune import EOS_ID, FinetuneModel
from nextlora.models.lora import LoRAModel

MODES = ("nextlat", "shadow", "frozen")


# from next_lat/models/model_base.py:804
class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. If bias=False, use RMSNorm."""

    def __init__(self, ndim: int, bias: bool, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.bias is not None:
            return F.layer_norm(input, self.weight.shape, self.weight, self.bias, self.eps)
        return F.rms_norm(input, self.weight.shape, self.weight, self.eps)


# from next_lat/models/model_nextlat.py:47 (dropout 0 and bias False, as in NextLat's FineWeb configs)
class NextLatDynamicsModel(nn.Module):
    """f_psi: h_{t+1} ~ h_t + MLP(norm([x_{t+1} embedding, h_t]))."""

    def __init__(self, n_embd: int, proj_factor: float = 1.6, bias: bool = False):
        super().__init__()
        input_dim = n_embd * 2  # hidden states and next token embeddings
        hidden_dim = 128 * round(proj_factor * input_dim / 128)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=bias),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=bias),
            nn.GELU(),
            nn.Linear(hidden_dim, n_embd, bias=bias),
        )
        self.norm_x = LayerNorm(input_dim, bias=bias)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, current_states: torch.Tensor, next_token_embeds: torch.Tensor) -> torch.Tensor:
        x = torch.cat([next_token_embeds, current_states], dim=-1)
        x = self.norm_x(x)
        return self.mlp(x) + current_states  # residual connection


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Same value as x; the gradient flowing back through it is multiplied by scale."""
    if scale == 1.0:
        return x
    if scale == 0.0:
        return x.detach()
    return x.detach() + scale * (x - x.detach())


def nextlat_losses(hidden, token_embeds, targets, curr_token_is_eos, lm_head, dynamics, horizon=1, input_grad_scale=1.0):
    """
    Next-token loss and NextLat losses from the final hidden states, following
    NextLat/models/model_nextlat.py:_nextlat_compute_losses and _nextlat_loss_function.
    hidden, token_embeds: (B, T, d); targets: (B, T-1); curr_token_is_eos: (B, T).
    input_grad_scale: factor on f_psi's gradient into hidden/token_embeds, the only path from the
    NextLat losses into the model. 1 is NextLat; 0 is the control arm's shadow f_psi (no effect on
    the model); values in between are the nextlat arm's gradient ramp.
    Logits are cast to float32 for the losses (bf16 cross-entropy is too coarse).
    Returns ntp_loss, mse_loss and kl_loss (summed over the horizon) and per-step f_psi token losses.
    """
    vocab = lm_head.weight.shape[0]
    # positions where x_{t+1} is EOS: next-next-token prediction would cross documents
    token_pred_mask = ~curr_token_is_eos[:, :-1]

    # Standard next-token prediction loss (explicit logits are also the KL teacher)
    teacher_logits = lm_head(hidden[:, :-1])
    ntp_loss = F.cross_entropy(teacher_logits.float().reshape(-1, vocab), targets.reshape(-1))

    pred_next_states = scale_grad(hidden, input_grad_scale)
    next_tokens = scale_grad(token_embeds, input_grad_scale)
    next_states = hidden
    mse_total = hidden.new_zeros((), dtype=torch.float32)
    kl_total = hidden.new_zeros((), dtype=torch.float32)
    token_losses = []
    # Recursive multi-step prediction: h^_{t+k} = f_psi(h^_{t+k-1}, x_{t+k})
    for i in range(horizon):
        pred_next_states = pred_next_states[:, :-1]
        next_tokens = next_tokens[:, 1:]
        next_states = next_states[:, 1:]
        targets = targets[:, 1:]
        teacher_logits = teacher_logits[:, 1:]
        token_pred_mask = token_pred_mask[:, 1:]

        pred_next_states = dynamics(pred_next_states, next_tokens)

        # Skip h_{t+1} of EOS tokens: EOS is the first hidden state of the next document
        mse_mask = ~curr_token_is_eos[:, i + 1 :]
        mse_elem = F.smooth_l1_loss(pred_next_states, next_states.detach(), reduction="none")
        w = mse_mask.unsqueeze(-1).to(dtype=mse_elem.dtype)
        mse_total = mse_total + (mse_elem * w).sum() / w.expand_as(mse_elem).sum().clamp_min(1.0)

        # f_psi's next-next-token distribution through a detached lm_head, so these losses
        # never update the head
        student_logits = F.linear(pred_next_states[:, :-1], lm_head.weight.detach()).float()
        masked_targets = targets.masked_fill(~token_pred_mask, -100)
        token_losses.append(
            F.cross_entropy(student_logits.reshape(-1, vocab), masked_targets.reshape(-1), ignore_index=-100)
        )
        # KL(teacher || student), teacher detached, mean over valid positions
        log_q = F.log_softmax(teacher_logits.detach().float(), dim=-1)
        log_p = F.log_softmax(student_logits, dim=-1)
        kl_per_token = F.kl_div(log_p, log_q, log_target=True, reduction="none").sum(-1)
        mask = token_pred_mask.to(dtype=kl_per_token.dtype)
        kl_total = kl_total + (kl_per_token * mask).sum() / mask.sum().clamp_min(1.0)

    return ntp_loss, mse_total, kl_total, torch.stack(token_losses)


def _unwrap(module: nn.Module) -> nn.Module:
    return module.module if is_wrapped(module) else module


class NextLatMixin:
    """Adds f_psi and the NextLat loss to FinetuneModel / LoRAModel (see the classes below)."""

    def _init_nextlat(
        self,
        mode,
        proj_factor=1.6,
        lambda_mse=1.0,
        lambda_kl=1.0,
        horizon=1,
        dynamics_lr=None,
        init_dynamics=None,
        grad_ramp_hold=0,
        grad_ramp_steps=0,
        seed=0,
    ):
        assert mode in MODES, f"mode must be one of {MODES}, got {mode}"
        self.mode = mode
        self.grad_ramp_hold, self.grad_ramp_steps = grad_ramp_hold, grad_ramp_steps
        self.lambda_mse, self.lambda_kl, self.horizon = lambda_mse, lambda_kl, horizon
        self.dynamics_lr = dynamics_lr
        self.last_grad_norms = {}
        # Same f_psi initialization in every arm, whatever the adapter consumed from the RNG
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.dynamics = NextLatDynamicsModel(self.model.config.hidden_size, proj_factor)
        # Warm start: a random f_psi's large early losses push the pretrained model hard before
        # f_psi has learned anything (pilot: +0.4 nats next-token loss within 20 steps). Starting
        # from an f_psi already trained on the same model's hidden states (the frozen arm's
        # dynamics.pt) avoids that. NextLat itself trains everything from scratch together.
        if init_dynamics is not None:
            self.dynamics.load_state_dict(torch.load(init_dynamics, map_location="cpu", weights_only=True))
        if self.verbose:
            print(f"NextLat mode={mode}, f_psi parameters: {sum(p.numel() for p in self.dynamics.parameters()):,}")

    def input_grad_scale(self) -> float:
        """
        How much of f_psi's gradient reaches the model at the current optimizer step.
        nextlat arm: 0 for grad_ramp_hold steps, then linear to 1 over grad_ramp_steps (both 0: 1 from
        the start, as in NextLat). Phasing the NextLat pressure in lets the model adjust gradually
        instead of being pushed all at once. Shadow (control): always 0.
        """
        if self.mode != "nextlat":
            return 0.0
        step = self.training_steps - self.grad_ramp_hold
        if step < 0:
            return 0.0
        return min(1.0, step / self.grad_ramp_steps) if self.grad_ramp_steps > 0 else 1.0

    def setup_fabric(self, fabric):
        self.fabric = fabric
        if not is_wrapped(self.dynamics):
            self.dynamics = fabric.setup_module(self.dynamics)
        super().setup_fabric(fabric)

    def _optimizer_modules(self):
        return (self.model, self.dynamics)

    def _get_param_lr_overrides(self, param_dict, learning_rate):
        if self.dynamics_lr is None:
            return {}
        dynamics_params = {id(p) for p in self.dynamics.parameters()}
        return {name: self.dynamics_lr for name, p in param_dict.items() if id(p) in dynamics_params}

    def train(self):
        super().train()
        self.dynamics.train()

    def eval(self):
        super().eval()
        self.dynamics.eval()

    def compute_loss(self, batch, backpropagate, no_sync=False, loss_div=1, **kwargs):
        """
        Next-token + NextLat losses on a packed batch (NextLat/models/model_nextlat.py:compute_loss).
        As in NextLat, losses are computed on detached hidden states, backpropagated to them, and
        the accumulated gradient is then sent through the trunk once. Returns detached losses.
        """
        self._assert_fabric_is_setup()
        targets = batch[:, 1:]
        curr_token_is_eos = batch == EOS_ID

        trunk_trainable = any(p.requires_grad for p in self.model.parameters())
        with torch.set_grad_enabled(torch.is_grad_enabled() and trunk_trainable), self.fabric.autocast():
            out = self.forward(batch, return_logits=False)
        hidden, embeds = out["hidden_states"], out["token_embeddings"]
        hidden_det = hidden.detach().requires_grad_()
        embeds_det = embeds.detach().requires_grad_()

        with self.fabric.autocast():
            ntp_loss, mse_loss, kl_loss, token_losses = nextlat_losses(
                hidden_det,
                embeds_det,
                targets,
                curr_token_is_eos,
                self.model.get_output_embeddings(),
                self.dynamics,
                horizon=self.horizon,
                input_grad_scale=self.input_grad_scale(),
            )
            mse_loss, kl_loss = mse_loss / self.horizon, kl_loss / self.horizon
            loss = (ntp_loss + self.lambda_mse * mse_loss + self.lambda_kl * kl_loss) / loss_div

        if backpropagate:
            self.fabric.backward(loss)
            outputs, grads = [], []
            for tensor, det in ((hidden, hidden_det), (embeds, embeds_det)):
                if tensor.requires_grad and det.grad is not None:
                    outputs.append(tensor)
                    grads.append(det.grad)
            if outputs:
                self.fabric.backward(torch.cat(outputs), gradient=torch.cat(grads))

        result = {
            "loss": loss.detach(),
            "next_token_loss": ntp_loss.detach() / loss_div,
            "mse_loss": mse_loss.detach() / loss_div,
            "kl_loss": kl_loss.detach() / loss_div,
        }
        result.update({f"loss_token_{i + 1}": t.detach() / loss_div for i, t in enumerate(token_losses)})
        if self.mode == "nextlat":
            # divided like the losses, so the per-step logging sums it back to its value
            result["nextlat_grad_scale"] = torch.tensor(self.input_grad_scale() / loss_div)
        return result

    def optimizer_step(self, grad_clip=None):
        """
        Clip, step and zero gradients. The nextlat arm clips the adapter and f_psi jointly, as
        NextLat does (f_psi is part of its model). The other arms clip them separately, so f_psi's
        gradients never rescale the control's next-token update. Returns the adapter's grad norm;
        both norms are kept in last_grad_norms.
        """
        self._assert_fabric_is_setup()
        model_params = [p for p in self.model.parameters() if p.grad is not None]
        dynamics_params = [p for p in self.dynamics.parameters() if p.grad is not None]
        norm = torch.nn.utils.get_total_norm
        model_norm = norm([p.grad for p in model_params]) if model_params else torch.zeros(())
        dynamics_norm = norm([p.grad for p in dynamics_params])
        if grad_clip is not None:
            joint = self.mode == "nextlat" and self.input_grad_scale() > 0  # separate during a ramp's hold
            groups = [model_params + dynamics_params] if joint else [model_params, dynamics_params]
            for params in groups:
                if params:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.training_steps += 1
        self.last_grad_norms = {"grad_norm_model": float(model_norm), "grad_norm_dynamics": float(dynamics_norm)}
        return model_norm

    def save_dynamics(self, path) -> None:
        torch.save(_unwrap(self.dynamics).state_dict(), path)


class NextLatLoRAModel(NextLatMixin, LoRAModel):
    """LoRA adapter plus f_psi: the nextlat arm (mode="nextlat") or the control arm (mode="shadow")."""

    def __init__(self, base_model, mode, nextlat_kwargs=None, seed=0, **lora_kwargs):
        assert mode in ("nextlat", "shadow"), "a LoRA model is the nextlat or the shadow (control) arm"
        super().__init__(base_model, **lora_kwargs)
        self._init_nextlat(mode, seed=seed, **(nextlat_kwargs or {}))


class NextLatFrozenModel(NextLatMixin, FinetuneModel):
    """The frozen base model plus f_psi (mode="frozen"): only f_psi is trained."""

    def __init__(self, base_model, nextlat_kwargs=None, seed=0, **model_kwargs):
        super().__init__(base_model, **model_kwargs)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._init_nextlat("frozen", seed=seed, **(nextlat_kwargs or {}))
