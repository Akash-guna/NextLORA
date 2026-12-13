"""
EAGLE's draft head (EAGLE-1/2, Li et al. 2024) as an alternative to f_psi, built from the official
implementation pinned as a submodule (EAGLE/eagle/model/cnets1.py, the head EAGLE-1 trains and
EAGLE-2 drafts with).

EAGLE's head solves the problem f_psi does. From the target's final hidden state h_t (after the
final norm, the output head's input) and the embedding of the next token x_{t+1}, it predicts
h_{t+1}, and tokens come from the target's frozen output head. f_psi is a per-position MLP.
EAGLE's head is fc([embedding, h]) followed by one Llama decoder layer (no input norm on the first
layer, no final norm), so it also attends over the earlier (h, x) pairs. Its loss
(eagle/train/main.py) is f_psi's: smooth-L1 on the states plus a cross-entropy against the
target's next-token distribution (the same gradient as NextLat's KL), weighted v_w = 1 and
p_w = 0.1. So the frozen arm trains it with lambda_mse = 1 and lambda_kl = 0.1. During training,
EAGLE adds uniform noise to the input states, as here.

Departures from EAGLE's own code, none of which changes what the head computes:
- Packed rows: attention stays within documents, with the target's document mask (from the EOS
  flags). Positions are global, EAGLE's default; under RoPE this is equivalent to per-document
  positions when attention never crosses documents.
- The next-token embeddings come from the target's embedding table, of which EAGLE keeps a frozen copy.
- The config is a plain namespace holding the fields cnets1 reads. transformers 5's
  PretrainedConfig rewrites rope_scaling into rope_parameters, which cnets1 (written for
  transformers 4) misreads.
- No gradient checkpointing (one layer).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from nextlora.models.finetune import EOS_ID, document_attention_mask

EAGLE_ROOT = Path(__file__).resolve().parents[2] / "EAGLE"
if str(EAGLE_ROOT) not in sys.path:
    sys.path.insert(0, str(EAGLE_ROOT))
from eagle.model.cnets1 import Model as _EagleHead  # noqa: E402


def eagle_config(base_config) -> SimpleNamespace:
    """EAGLE's head config for a Llama target: the target's own layer settings, one layer
    (as in EAGLE's configs, e.g. eagle/train/llama_2_chat_7B_config.json)."""
    rope = getattr(base_config, "rope_parameters", None) or {}
    rope_theta = getattr(base_config, "rope_theta", None) or rope.get("rope_theta", 10000.0)
    assert rope.get("rope_type", "default") == "default", "EAGLE's head here assumes unscaled RoPE"
    heads = base_config.num_attention_heads
    return SimpleNamespace(
        vocab_size=base_config.vocab_size,
        hidden_size=base_config.hidden_size,
        intermediate_size=base_config.intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=heads,
        num_key_value_heads=getattr(base_config, "num_key_value_heads", None) or heads,
        hidden_act=base_config.hidden_act,
        max_position_embeddings=base_config.max_position_embeddings,
        rms_norm_eps=base_config.rms_norm_eps,
        rope_theta=rope_theta,
        rope_scaling=None,
        pretraining_tp=1,
        pad_token_id=None,
    )


class EagleDrafter(nn.Module):
    """
    EAGLE's head with f_psi's interface: forward(states, next_token_embeds, is_eos) -> predicted
    next states, for whole sequences of (h_t, x_{t+1}) pairs (B, L, d). is_eos (B, L) marks the
    positions that start a new document (as in the target's input), so attention stays in documents.
    """

    attends = True  # reads the whole history of pairs, not only the last state

    def __init__(self, base_config, noise_std: float = 0.2):
        super().__init__()
        head = _EagleHead(eagle_config(base_config))  # EAGLE's modules and initialization
        self.fc, self.layers = head.fc, head.layers  # its frozen embedding copy is not needed
        self.noise_std = noise_std

    def forward(self, states: torch.Tensor, next_token_embeds: torch.Tensor, is_eos: torch.Tensor | None = None):
        batch, length, _ = states.shape
        if self.training and self.noise_std:
            # eagle/train/main.py AddUniformNoise: U(-0.5, 0.5) * std * 512 / sequence length
            states = states.float() + (torch.rand_like(states, dtype=torch.float32) - 0.5) * self.noise_std * 512 / length
        doc = torch.zeros(batch, length, dtype=torch.long, device=states.device)
        if is_eos is not None:
            doc = doc.masked_fill(is_eos, EOS_ID)
        allowed = document_attention_mask(doc)  # causal, within documents: (B, 1, L, L)
        mask = torch.zeros(allowed.shape, dtype=torch.float32, device=states.device)
        mask = mask.masked_fill(~allowed, torch.finfo(torch.float32).min)
        positions = torch.arange(length, device=states.device).expand(batch, length)
        x = self.fc(torch.cat((next_token_embeds.to(states.dtype), states), dim=-1))
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_ids=positions)[0]
        return x


def load_drafter(state: dict, base_config, proj_factor: float = 1.6) -> nn.Module:
    """f_psi or an EAGLE head from a saved dynamics.pt state dict (told apart by their keys)."""
    from nextlora.models.nextlat import NextLatDynamicsModel

    if "fc.weight" in state:
        drafter = EagleDrafter(base_config)
    else:
        drafter = NextLatDynamicsModel(base_config.hidden_size, proj_factor)
    drafter.load_state_dict(state)
    return drafter
