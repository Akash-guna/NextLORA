"""
NextLat (Teoh et al., 2026) added post hoc to a pretrained model: the latent dynamics model f_psi
(the paper's p_psi, "the dynamics model" or "the drafter") and its losses, ported from
NextLat/models/model_nextlat.py with the same stop-gradients (target state detached, teacher
distribution detached, lm_head weight detached for the student). mse_loss is NextLat's smooth-L1
next-state loss (the paper's next-state error), kl_loss its KL (next-state KL), and lambda_mse,
lambda_kl and horizon are NextLat's lambda_next-h, lambda_KL and d.

The three Stage 1 arms share this code through `mode`:
  - "nextlat": LoRA adapter trained with the next-token + NextLat losses (f_psi attached)
  - "shadow":  control arm. LoRA adapter trained with the next-token loss only; f_psi is trained on
               detached hidden states, so the NextLat losses are logged for every arm but never
               reach the model
  - "frozen":  no adapter, base model frozen; only f_psi is trained
"""

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.fabric import is_wrapped

from torch.utils.checkpoint import checkpoint
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from nextlora.models.eagle import EagleDrafter
from nextlora.models.finetune import EOS_ID, FinetuneModel, document_attention_mask, document_position_ids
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


class ProjectOutGrad(torch.autograd.Function):
    """
    Identity in the forward pass. In the backward pass, removes the gradient's component in the
    span of basis (orthonormal rows, (m, d)), and records the removed fraction of its norm in stats.
    """

    @staticmethod
    def forward(ctx, x, basis, stats):
        ctx.save_for_backward(basis)
        ctx.stats = stats
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        (basis,) = ctx.saved_tensors
        g = grad.float()
        removed = (g @ basis.T) @ basis
        if ctx.stats is not None:
            ctx.stats["readout_grad_frac"] = (removed.norm() / g.norm().clamp_min(1e-12)).detach()
        return (g - removed).to(grad.dtype), None, None


def nextlat_losses(
    hidden, token_embeds, targets, curr_token_is_eos, lm_head, dynamics, horizon=1, detach_input=False,
    readout_basis=None, grad_stats=None, latent=None, readout=None, compute_ntp=True, target_mask=None,
):
    """
    Next-token loss and NextLat losses from the final hidden states, following
    NextLat/models/model_nextlat.py:_nextlat_compute_losses and _nextlat_loss_function.
    hidden, token_embeds: (B, T, d); targets: (B, T-1); curr_token_is_eos: (B, T).
    detach_input: stop f_psi's gradient into hidden/token_embeds, the only path from the NextLat
    losses into the model (the control arm's shadow f_psi, and the nextlat arm's f_psi warm-up).
    readout_basis: (m, d) orthonormal directions the output head reads most strongly; f_psi's
    gradient into hidden loses its component in their span, so NextLat can only write history
    where the head barely reads (the capacity-competition test). grad_stats receives the removed fraction.
    Logits are cast to float32 for the losses (bf16 cross-entropy is too coarse).
    latent, readout: NextLat at an intermediate layer. f_psi predicts latent (B, T, d), the output
    of that layer, instead of the final hidden states; readout maps f_psi's predicted states for
    positions 1..T-1 to final hidden states (the layers above, the final norm), so the KL and token
    losses still go through the output head. None: NextLat's final-layer version.
    compute_ntp: False skips the next-token loss (returned as None), for the second and later
    layers of a multi-layer run, which share the first layer's.
    curr_token_is_eos: the first token of each document (FineWeb: EOS, as in NextLat; Manhattan: the
    origin, see nextlora/data/manhattan.py). target_mask: (B, T-1) targets that no token loss
    predicts (Manhattan: origin and destination), NextLat's context_length_mask; None: none.
    Returns ntp_loss, mse_loss and kl_loss (summed over the horizon) and per-step f_psi token losses.
    """
    vocab = lm_head.weight.shape[0]
    assert readout is None or horizon == 1, "the intermediate-layer readout is implemented for horizon 1"
    states = hidden if latent is None else latent
    # positions where x_{t+1} is EOS: next-next-token prediction would cross documents
    token_pred_mask = ~curr_token_is_eos[:, :-1]
    if target_mask is not None:  # NextLat's context mask (models/model_nextlat.py: compute_loss)
        targets = targets.masked_fill(target_mask, -100)
        token_pred_mask = token_pred_mask & ~target_mask

    # Standard next-token prediction loss (explicit logits are also the KL teacher)
    teacher_logits = lm_head(hidden[:, :-1])
    ntp_loss = None
    if compute_ntp:
        ntp_loss = F.cross_entropy(teacher_logits.float().reshape(-1, vocab), targets.reshape(-1))
    else:
        teacher_logits = teacher_logits.detach()  # only the KL's (detached) teacher

    if detach_input:
        pred_next_states = states.detach()
    elif readout_basis is not None:
        pred_next_states = ProjectOutGrad.apply(states, readout_basis, grad_stats)
    else:
        pred_next_states = states
    next_tokens = token_embeds.detach() if detach_input else token_embeds
    next_states = states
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

        if getattr(_unwrap(dynamics), "attends", False):
            # EAGLE's head attends over the earlier pairs: give it the document starts (horizon 1)
            pred_next_states = dynamics(pred_next_states, next_tokens, curr_token_is_eos[:, : pred_next_states.shape[1]])
        else:
            pred_next_states = dynamics(pred_next_states, next_tokens)

        # Skip h_{t+1} of EOS tokens: EOS is the first hidden state of the next document
        mse_mask = ~curr_token_is_eos[:, i + 1 :]
        mse_elem = F.smooth_l1_loss(pred_next_states, next_states.detach(), reduction="none")
        w = mse_mask.unsqueeze(-1).to(dtype=mse_elem.dtype)
        mse_total = mse_total + (mse_elem * w).sum() / w.expand_as(mse_elem).sum().clamp_min(1.0)

        # f_psi's next-next-token distribution through a detached lm_head, so these losses
        # never update the head (intermediate layer: through the detached layers above first)
        student_states = pred_next_states if readout is None else readout(pred_next_states)
        student_logits = F.linear(student_states[:, :-1], lm_head.weight.detach()).float()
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


class _ReadoutLayer(nn.Module):
    """
    One Llama decoder layer applied to f_psi's predicted states. The predicted state for position j
    attends to the real states before j in its document and to itself, as a drafted token does in
    speculative decoding (the real prefix is in the KV cache). Real keys and values are computed
    without gradient: like NextLat's detached teacher, the real context is a fixed target.
    """

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, x, real, cos, sin, mask):
        attn = self.layer.self_attn

        def heads(proj, h):
            return proj(h).view(*h.shape[:-1], -1, attn.head_dim).transpose(1, 2)

        with torch.no_grad():
            real_normed = self.layer.input_layernorm(real)
            k_real, v_real = heads(attn.k_proj, real_normed), heads(attn.v_proj, real_normed)
            k_real = apply_rotary_pos_emb(k_real, k_real, cos, sin)[0]
        normed = self.layer.input_layernorm(x)
        q, k, v = heads(attn.q_proj, normed), heads(attn.k_proj, normed), heads(attn.v_proj, normed)
        q, k = apply_rotary_pos_emb(q, k, cos[:, 1:], sin[:, 1:])
        k = repeat_kv(torch.cat((k_real, k), dim=2), attn.num_key_value_groups)
        v = repeat_kv(torch.cat((v_real, v), dim=2), attn.num_key_value_groups)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=attn.scaling)
        x = x + attn.o_proj(out.transpose(1, 2).reshape(*x.shape[:-1], -1))
        return x + self.layer.mlp(self.layer.post_attention_layernorm(x))


def readout_mask(batch: torch.Tensor, starts=None) -> torch.Tensor:
    """
    (B, 1, T-1, 2T-1) attention mask for _ReadoutLayer, True = attend: the predicted state for
    position j (rows, j = 1..T-1) sees the real positions k < j of its document, then itself.
    """
    T = batch.shape[1]
    same_doc_causal = document_attention_mask(batch, starts)[:, :, 1:, :]  # rows j = 1..T-1, keys k <= j
    before = torch.ones(T - 1, T, dtype=torch.bool, device=batch.device).tril()  # k < j
    self_only = torch.eye(T - 1, dtype=torch.bool, device=batch.device)
    return torch.cat((same_doc_causal & before, self_only.expand(batch.shape[0], 1, -1, -1)), dim=-1)


def _frozen_call(module: nn.Module, *args):
    """module(*args) with its parameters detached: gradients reach the inputs, never the weights."""
    params = {name: p.detach() for name, p in module.named_parameters()}
    return torch.func.functional_call(module, params, args)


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
        dynamics_warmup_steps=0,  # read by scripts/train.py
        readout_protect=0,
        layer=None,
        drafter="mlp",
        eagle_noise_std=0.2,
        seed=0,
    ):
        assert mode in MODES, f"mode must be one of {MODES}, got {mode}"
        # drafter: "mlp" is NextLat's f_psi; "eagle" is EAGLE's draft head (nextlora/models/eagle.py),
        # trained by the frozen arm as a strong-drafter baseline (with lambda_kl = 0.1, EAGLE's p_w)
        assert drafter in ("mlp", "eagle"), f"drafter must be mlp or eagle, got {drafter}"
        if drafter == "eagle":
            assert horizon == 1 and layer is None and not readout_protect, "EAGLE's head: final layer, horizon 1, no readout protection"
            assert self.dataset == "fineweb", "EAGLE's head marks documents by EOS: FineWeb only"
        self.mode = mode
        # NextLat at intermediate layers: f_psi predicts the output of decoder layer `layer`
        # (1-indexed); its predictions reach the output head through the layers above (detached,
        # see _readout). A list of layers gives each its own f_psi, and the NextLat losses are
        # averaged over them (total weight stays lambda). None or the last layer: NextLat's
        # final-layer version.
        num_layers = self.model.config.num_hidden_layers
        layers = [num_layers] if layer is None else [layer] if isinstance(layer, int) else list(layer)
        assert layers and all(1 <= l <= num_layers for l in layers), f"layers must be in 1..{num_layers}, got {layer}"
        assert len(set(layers)) == len(layers), f"repeated layer in {layer}"
        self.nextlat_layers = sorted(layers)
        self.num_layers = num_layers
        if self.nextlat_layers != [num_layers]:
            assert self.model.config.model_type == "llama", "the readout layers mirror Llama's decoder layer"
            assert horizon == 1, "the intermediate-layer readout is implemented for horizon 1"
            assert not readout_protect, "readout protection is defined for the final layer only"
        # Readout protection: remove f_psi's gradient into h along the output head's top
        # readout_protect directions (right singular vectors of the output embedding, which LoRA
        # does not change). Basis computed on first use, on the training device.
        self.readout_protect = readout_protect
        self.readout_basis = None
        self.grad_stats = {}
        # f_psi warm-up before training (scripts/train.py): model frozen, only f_psi trains
        self.dynamics_warmup_steps = dynamics_warmup_steps
        self.dynamics_warmup = False
        self.lambda_mse, self.lambda_kl, self.horizon = lambda_mse, lambda_kl, horizon
        self.dynamics_lr = dynamics_lr
        self.last_grad_norms = {}
        # Same f_psi initialization in every arm, whatever the adapter consumed from the RNG
        # (several layers: one f_psi per layer, in nextlat_layers order, as an nn.ModuleList)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if drafter == "eagle":
                fs = [EagleDrafter(self.model.config, eagle_noise_std)]
            else:
                fs = [NextLatDynamicsModel(self.model.config.hidden_size, proj_factor) for _ in self.nextlat_layers]
            self.dynamics = fs[0] if len(fs) == 1 else nn.ModuleList(fs)
        # Warm start: a random f_psi's large early losses push the pretrained model hard before
        # f_psi has learned anything (pilot: +0.4 nats next-token loss within 20 steps). Starting
        # from an f_psi already trained on the same model's hidden states (the frozen arm's
        # dynamics.pt) avoids that. NextLat itself trains everything from scratch together.
        if init_dynamics is not None:
            self.dynamics.load_state_dict(torch.load(init_dynamics, map_location="cpu", weights_only=True))
        if self.verbose:
            print(f"NextLat mode={mode}, layers {self.nextlat_layers}, "
                  f"f_psi parameters: {sum(p.numel() for p in self.dynamics.parameters()):,}")

    @property
    def latent_layer(self):
        """The single intermediate NextLat layer, or None (final layer, or several layers)."""
        layers = self.nextlat_layers
        return layers[0] if len(layers) == 1 and layers[0] != self.num_layers else None

    def latent_states(self, batch):
        """(forward outputs, {layer: f_psi's input states}) for each NextLat layer."""
        if self.nextlat_layers == [self.num_layers]:
            out, captured = self.forward(batch, return_logits=False), {}
        else:
            out, captured = self._forward_capturing(batch)
        return out, {l: out["hidden_states"] if l == self.num_layers else captured[l - 1] for l in self.nextlat_layers}

    def _dynamics(self, i):
        """f_psi for the i-th layer of nextlat_layers."""
        return self.dynamics if len(self.nextlat_layers) == 1 else _unwrap(self.dynamics)[i]

    @torch.no_grad()
    def _readout_basis(self, device):
        if self.readout_protect and self.readout_basis is None:
            embedding = self.model.get_output_embeddings().weight.detach().to(device, torch.float32)
            _, s, vh = torch.linalg.svd(embedding, full_matrices=False)
            self.readout_basis = vh[: self.readout_protect].contiguous()
            if self.verbose:
                share = (s[: self.readout_protect] ** 2).sum() / (s**2).sum()
                print(f"readout protection: top {self.readout_protect} directions, {share:.1%} of the head's energy")
        return self.readout_basis

    def _forward_capturing(self, batch):
        """
        self.forward, plus {i: output of decoder layer i (0-indexed)} for every layer from the
        lowest NextLat layer up to N-1: the latent states (still attached to the graph) and the
        real inputs of the layers above them. The hooks are removed before backward, so
        gradient-checkpoint recomputation skips them.
        """
        layers = self.model.get_decoder().layers
        captured = {}

        def capture(index, module, args, output):
            captured[index] = output

        first, last = self.nextlat_layers[0] - 1, self.num_layers - 1
        hooks = [layers[i].register_forward_hook(partial(capture, i)) for i in range(first, last)]
        try:
            out = self.forward(batch, return_logits=False)
        finally:
            for hook in hooks:
                hook.remove()
        return out, captured

    def _readout(self, batch, layer, captured, mask=None):
        """
        Maps f_psi's predicted states at `layer` for positions 1..T-1 to final hidden states:
        decoder layers layer+1..N (each prediction attends to the real states before it, see
        _ReadoutLayer), then the final norm. Their weights are detached, as NextLat detaches the
        output head for the student, so the NextLat losses update only f_psi and the layers up to
        `layer` (option B: the KL is taken through the real readout).
        """
        decoder = self.model.get_decoder()
        upper = decoder.layers[layer:]
        layer_inputs = [captured[i] for i in range(layer - 1, self.num_layers - 1)]
        mask = readout_mask(batch) if mask is None else mask
        cos, sin = decoder.rotary_emb(layer_inputs[0], position_ids=document_position_ids(batch))
        reals = [h.detach() for h in layer_inputs]
        use_checkpoint = torch.is_grad_enabled() and getattr(self.model, "is_gradient_checkpointing", False)

        def readout(pred):
            x = pred
            for layer, real in zip(upper, reals):
                run = partial(_frozen_call, _ReadoutLayer(layer))
                x = checkpoint(run, x, real, cos, sin, mask, use_reentrant=False) if use_checkpoint else run(x, real, cos, sin, mask)
            return _frozen_call(decoder.norm, x)

        return readout

    def nextlat_reaches_model(self) -> bool:
        """True when f_psi's gradient flows into the model: the nextlat arm, outside the f_psi warm-up."""
        return self.mode == "nextlat" and not self.dynamics_warmup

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
        curr_token_is_eos = self.doc_starts(batch)  # first token of each document (FineWeb: EOS)
        target_mask = self.context_target_mask(batch, curr_token_is_eos)  # FineWeb: None

        trunk_trainable = not self.dynamics_warmup and any(p.requires_grad for p in self.model.parameters())
        with torch.set_grad_enabled(torch.is_grad_enabled() and trunk_trainable), self.fabric.autocast():
            if self.nextlat_layers == [self.num_layers]:
                out, captured = self.forward(batch, return_logits=False), {}
            else:
                out, captured = self._forward_capturing(batch)
        hidden, embeds = out["hidden_states"], out["token_embeddings"]
        hidden_det = hidden.detach().requires_grad_()
        embeds_det = embeds.detach().requires_grad_()
        attached = [(hidden, hidden_det), (embeds, embeds_det)]
        mask = readout_mask(batch, curr_token_is_eos) if captured else None

        # One NextLat loss per layer (its own f_psi); the next-token loss once, from the first
        mses, kls, token_losses, per_layer = [], [], [], {}
        multi = len(self.nextlat_layers) > 1
        with self.fabric.autocast():
            for i, layer in enumerate(self.nextlat_layers):
                latent_det, readout = None, None
                if layer != self.num_layers:
                    latent_det = captured[layer - 1].detach().requires_grad_()
                    attached.append((captured[layer - 1], latent_det))
                    readout = self._readout(batch, layer, captured, mask)
                ntp, mse, kl, tokens = nextlat_losses(
                    hidden_det,
                    embeds_det,
                    targets,
                    curr_token_is_eos,
                    self.model.get_output_embeddings(),
                    self._dynamics(i),
                    horizon=self.horizon,
                    detach_input=not self.nextlat_reaches_model(),
                    readout_basis=self._readout_basis(batch.device) if layer == self.num_layers else None,
                    grad_stats=self.grad_stats,
                    latent=latent_det,
                    readout=readout,
                    compute_ntp=i == 0,
                    target_mask=target_mask,
                )
                if i == 0:
                    ntp_loss = ntp
                mse, kl = mse / self.horizon, kl / self.horizon
                if multi and backpropagate:
                    # backpropagate each layer's NextLat loss (into the detached states and its
                    # f_psi) right away, so its full-vocabulary logits are freed before the next
                    nextlat = (self.lambda_mse * mse + self.lambda_kl * kl) / len(self.nextlat_layers)
                    self.fabric.backward(nextlat / loss_div)
                    mse, kl, tokens = mse.detach(), kl.detach(), tokens.detach()
                mses.append(mse)
                kls.append(kl)
                token_losses.append(tokens)
                per_layer[layer] = (mse, kl, tokens)
            # mean over layers, so the NextLat weight is lambda whatever the number of layers
            mse_loss, kl_loss = sum(mses) / len(mses), sum(kls) / len(kls)
            token_losses = sum(token_losses) / len(token_losses)
            loss = (ntp_loss + self.lambda_mse * mse_loss + self.lambda_kl * kl_loss) / loss_div

        if backpropagate:
            # several layers: their NextLat losses were backpropagated above; the next-token loss is left
            self.fabric.backward(ntp_loss / loss_div if multi else loss)
            outputs, grads = [], []
            for tensor, det in attached:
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
        if len(per_layer) > 1:
            for layer, (mse, kl, tokens) in per_layer.items():
                result[f"mse_loss_layer{layer}"] = mse.detach() / loss_div
                result[f"kl_loss_layer{layer}"] = kl.detach() / loss_div
                result[f"loss_token_1_layer{layer}"] = tokens[0].detach() / loss_div
        if "readout_grad_frac" in self.grad_stats:
            # share of f_psi's gradient into h removed by readout protection (set in backward)
            result["readout_grad_frac"] = self.grad_stats.pop("readout_grad_frac") / loss_div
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
            joint = self.nextlat_reaches_model()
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


class NextLatFullModel(NextLatMixin, FinetuneModel):
    """
    Full fine-tuning plus f_psi (mode="nextlat" or "shadow"). No low-rank constraint, so full
    fine-tuning creates essentially no intruders (W0 had none): the comparison for whether the
    LoRA arms' cost depends on the adapter's limited rank.
    """

    def __init__(self, base_model, mode, nextlat_kwargs=None, seed=0, **model_kwargs):
        assert mode in ("nextlat", "shadow"), "a fully fine-tuned model is the nextlat or the shadow (control) arm"
        super().__init__(base_model, **model_kwargs)
        self._init_nextlat(mode, seed=seed, **(nextlat_kwargs or {}))


class NextLatFrozenModel(NextLatMixin, FinetuneModel):
    """The frozen base model plus f_psi (mode="frozen"): only f_psi is trained."""

    def __init__(self, base_model, nextlat_kwargs=None, seed=0, **model_kwargs):
        super().__init__(base_model, **model_kwargs)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._init_nextlat("frozen", seed=seed, **(nextlat_kwargs or {}))
