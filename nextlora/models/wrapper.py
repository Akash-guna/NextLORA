# Trimmed from NextLat's ModelBase (models/model_base.py at
# https://github.com/JaydenTeoh/NextLat/blob/3770be6009cea2b3c455a9ce7f2ca88b504bb955/models/model_base.py):
# the optimizer setup and step that training uses, unchanged; checkpointing, compilation, Muon and
# the rank statistics are not used here.

from typing import Dict, Tuple

import lightning as L
import torch
import torch.nn as nn
from lightning.fabric import is_wrapped


class ModelBase:
    """Optimizer setup and step shared by the full fine-tuning, LoRA and NextLat models."""

    def __init__(self):
        self.fabric: L.Fabric = None  # set by setup_fabric()
        self.optimizer: torch.optim.Optimizer = None  # set by configure_optimizers()
        self.training_steps: int = 0

    def _assert_fabric_is_setup(self):
        assert self.fabric is not None, "Fabric must be set up before calling this function"

    def _optimizer_modules(self) -> Tuple[nn.Module, ...]:
        """Modules whose parameters are optimized (and whose gradients are clipped)."""
        raise NotImplementedError

    def _get_param_lr_overrides(self, param_dict: Dict[str, nn.Parameter], learning_rate: float) -> Dict[str, float]:
        """Absolute learning rates for some parameters, by name (NextLat models: f_psi's own rate)."""
        return {}

    def _get_param_weight_decay_overrides(self, param_dict: Dict[str, nn.Parameter], weight_decay: float) -> Dict[str, float]:
        """Absolute weight decays for some parameters, by name (LoRA models: none on the adapter)."""
        return {}

    def configure_optimizers(self, weight_decay: float, learning_rate: float, betas: Tuple[float, float]):
        """
        AdamW over the trainable parameters of _optimizer_modules(). Matrix-like tensors decay,
        everything else (biases, norms) does not, unless overridden; parameters sharing a learning
        rate and weight decay form one group.
        """
        param_dict: Dict[str, nn.Parameter] = {}
        for module in self._optimizer_modules():
            module_params = {name: p for name, p in module.named_parameters() if p.requires_grad}
            overlap = set(param_dict).intersection(module_params)
            assert not overlap, f"Overlapping parameter names found: {overlap}"
            param_dict.update(module_params)

        lr_overrides = self._get_param_lr_overrides(param_dict, learning_rate)
        wd_overrides = self._get_param_weight_decay_overrides(param_dict, weight_decay)
        groups: Dict[Tuple[float, float], list] = {}
        for name, param in param_dict.items():
            lr = float(lr_overrides.get(name, learning_rate))
            wd = float(wd_overrides.get(name, weight_decay if param.dim() >= 2 else 0.0))
            groups.setdefault((lr, wd), []).append(param)
        optim_groups = [{"params": params, "weight_decay": wd, "lr": lr} for (lr, wd), params in groups.items()]
        self.optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, eps=1e-8, fused=None)

    def optimizer_step(self, grad_clip: float | None = None):
        """
        Clip each optimized module's gradient norm to grad_clip (through Fabric), step and zero the
        gradients. Returns the gradient norm before clipping (None without clipping).
        """
        self._assert_fabric_is_setup()
        grad_norm = None
        if grad_clip is not None:
            norms = [self.fabric.clip_gradients(m, self.optimizer, max_norm=grad_clip) for m in self._optimizer_modules()]
            grad_norm = norms[0] if len(norms) == 1 else torch.nn.utils.get_total_norm(norms)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.training_steps += 1
        return grad_norm

    def _setup_optimizer_with_fabric(self, fabric: L.Fabric):
        if self.optimizer is not None and not is_wrapped(self.optimizer):
            self.optimizer = fabric.setup_optimizers(self.optimizer)
