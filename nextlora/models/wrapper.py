#modified from https://github.com/JaydenTeoh/NextLat/blob/3770be6009cea2b3c455a9ce7f2ca88b504bb955/models/model_base.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from lightning.fabric import is_wrapped
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union


class ModelBase:
    """Shared base class for BST and GPT models"""

    def __init__(self):
        # To be filled in by setup_fabric()
        self.fabric: L.Fabric = None

        # To be filled in by configure_optimizers()
        self.optimizer: Union[
            torch.optim.Optimizer, List[torch.optim.Optimizer], None
        ] = None

        # Total number of training steps
        self.training_steps: int = 0
        # Optional trainer-owned scheduler state persisted with checkpoints.
        self.lr_scheduler_state: Optional[Dict[str, Any]] = None

    def _assert_fabric_is_setup(self, setup: bool = True):
        """Checks that setup_fabric() has been called"""
        if setup:
            assert (
                self.fabric is not None
            ), "Fabric must be set up before calling this function"
        else:
            assert (
                self.fabric is None
            ), "This function must be called before setup_fabric()"

    def setup_fabric(self, fabric: L.Fabric):
        """
        Sets up the model with the provided Fabric object.
        This should set self.fabric = fabric and call fabric.setup_module()
        and fabric.setup_optimizers() on the applicable model and optimizer.
        """
        raise NotImplementedError

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float],
        use_fused: Optional[bool] = None,
        optimizer_type: str = "adam",
    ):
        """Create optimizer for training the model"""
        # model_*.py must indicate the modules whose parameters are optimized by configure_optimizers()
        # via self._optimizer_modules()
        param_dict = self._get_trainable_param_dict(*self._optimizer_modules())
        optimizer_type = optimizer_type.lower()
        # create optim groups based on choice of optimizer type
        if optimizer_type == "adam":
            self._configure_adamw(
                param_dict=param_dict,
                weight_decay=weight_decay,
                learning_rate=learning_rate,
                betas=betas,
                use_fused=use_fused,
            )
            return
        elif optimizer_type == "muon":
            raise NotImplementedError("Muon optimizer is not implemented yet")

        raise ValueError(f"Unsupported optimizer_type: {optimizer_type}")

    def compile(self):
        """Compiles the model for faster training and inference"""
        raise NotImplementedError

    def train(self):
        """Set the model to training mode"""
        raise NotImplementedError

    def eval(self):
        """Set the model to evaluation mode"""
        raise NotImplementedError

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Returns the number of parameters in the model"""
        raise NotImplementedError

    def compute_loss(
        self,
        batch: torch.Tensor,  # Shape is (batch_size, seq_len)
        backpropagate: bool,  # Run backward pass if true, otherwise only compute loss
        no_sync: bool = False,  # If True, don't sync gradients across multiple GPUs
        loss_div: int = 1,  # Loss will be divided by this number
        **kwargs,  # Extra arguments ignored for compatibility between models
    ) -> torch.Tensor:
        """Computes the loss for a batch of data"""
        raise NotImplementedError

    def optimizer_step(
        self,
        grad_clip: Optional[float] = None,  # If given, clip gradient norm
    ) -> Optional[torch.Tensor]:
        """
        Performs a single optimization step.
        If gradient clipping is enabled, return the gradient norm before clipping.
        """
        # LR scheduling is handled in trainer via scheduler step.
        return self._optimizer_step_common(
            grad_clip=grad_clip,
            clip_modules=self._clip_modules(),
        )

    def _optimizer_modules(self) -> Tuple[nn.Module, ...]:
        """Modules whose parameters are optimized by configure_optimizers()."""
        raise NotImplementedError


    def _clip_modules(self) -> Tuple[nn.Module, ...]:
        """Modules whose gradients are clipped by optimizer_step()."""
        return self._optimizer_modules()

    def _get_param_lr_overrides(
        self,
        param_dict: Dict[str, torch.nn.Parameter],
        learning_rate: float,
    ) -> Dict[str, float]:
        """
        Optional parameter-specific learning-rate overrides.
        Keys are parameter names from `param_dict`, values are absolute LRs.
        """
        return {}

    def _get_param_weight_decay_overrides(
        self,
        param_dict: Dict[str, torch.nn.Parameter],
        weight_decay: float,
    ) -> Dict[str, float]:
        """
        Optional parameter-specific weight-decay overrides.
        Keys are parameter names from `param_dict`, values are absolute weight decays.
        """
        return {}

    def _get_trainable_param_dict(
        self,
        *modules: nn.Module,
    ) -> Dict[str, torch.nn.Parameter]:
        """
        Return all trainable parameters from one or more modules.
        Raises if parameter names overlap across modules.
        """
        param_dict: Dict[str, torch.nn.Parameter] = {}
        for module in modules:
            module_params = {
                pn: p for pn, p in module.named_parameters() if p.requires_grad
            }
            overlap = set(param_dict).intersection(module_params)
            assert not overlap, f"Overlapping parameter names found: {overlap}"
            param_dict.update(module_params)
        return param_dict

    def _build_decay_param_groups(
        self,
        param_dict: Dict[str, torch.nn.Parameter],
        weight_decay: float,
        learning_rate: float,
    ) -> list[Dict[str, Any]]:
        """
        Build two AdamW groups: decay for matrix-like tensors, no-decay otherwise.
        """
        lr_overrides = self._get_param_lr_overrides(param_dict, learning_rate)
        wd_overrides = self._get_param_weight_decay_overrides(param_dict, weight_decay)
        groups_by_key: Dict[Tuple[float, float], List[torch.nn.Parameter]] = {}
        for name, param in param_dict.items():
            lr = float(lr_overrides.get(name, learning_rate))
            # Any matrix parameter will be weighted decayed, otherwise no
            # i.e., all weight tensors in matmuls + embeddings decay, all biases and layernorms don't
            default_wd = weight_decay if param.dim() >= 2 else 0.0
            wd = float(wd_overrides.get(name, default_wd))
            key = (lr, wd)
            groups_by_key.setdefault(key, []).append(param)

        groups: List[Dict[str, Any]] = []
        for (lr, wd), params in groups_by_key.items():
            if params:
                groups.append({"params": params, "weight_decay": wd, "lr": lr})
        return groups

    def _configure_adamw(
        self,
        *,
        param_dict: Dict[str, torch.nn.Parameter],
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float],
        use_fused: Optional[bool] = None,
    ):
        """Configure and store an AdamW optimizer from a parameter dictionary."""
        optim_groups = self._build_decay_param_groups(
            param_dict=param_dict,
            weight_decay=weight_decay,
            learning_rate=learning_rate,
        )
        # create AdamW optimizer and use the fused version if available
        self.optimizer = torch.optim.AdamW(
            optim_groups,
            lr=learning_rate,
            betas=betas,
            eps=1e-8,
            fused=use_fused,
        )

    def _optimizer_step_common(
        self,
        *,
        grad_clip: Optional[float] = None,
        clip_modules: Optional[Iterable[nn.Module]] = None,
    ) -> Optional[torch.Tensor]:
        """
        Shared optimizer step logic.
        Clips gradients (if requested), then steps and zeroes optimizer.
        """
        self._assert_fabric_is_setup()
        assert (
            self.optimizer is not None
        ), "Optimizer must be set up before calling this function"
        optimizers = (
            list(self.optimizer)
            if isinstance(self.optimizer, (list, tuple))
            else [self.optimizer]
        )

        grad_norm = None
        if grad_clip is not None and clip_modules is not None:
            clip_values = []
            for optimizer in optimizers:
                for module in clip_modules:
                    clip_values.append(
                        self.fabric.clip_gradients(
                            module, optimizer, max_norm=grad_clip
                        )
                    )
            if len(clip_values) == 1:
                grad_norm = clip_values[0]
            elif len(clip_values) > 1:
                grad_norm = torch.nn.utils.get_total_norm(clip_values)

        for optimizer in optimizers:
            optimizer.step()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        self.training_steps += 1
        return grad_norm

    def _setup_optimizer_with_fabric(self, fabric: L.Fabric):
        if self.optimizer is None:
            return
        #only used if we have multiple optimizers, we have removed muon for now. (else is what runs)
        if isinstance(self.optimizer, (list, tuple)):
            optimizers = list(self.optimizer)
            if all(is_wrapped(o) for o in optimizers):
                return
            setup_result = fabric.setup_optimizers(*optimizers)
            if isinstance(setup_result, tuple):
                self.optimizer = list(setup_result)
            else:
                self.optimizer = [setup_result]
        else:
            if not is_wrapped(self.optimizer):
                self.optimizer = fabric.setup_optimizers(self.optimizer)

    def _get_checkpoint_state(self) -> Dict[str, Any]:
        """Get the state of the model for checkpoint save/load"""
        raise NotImplementedError

    def save_checkpoint(self, file_path: str):
        """
        Save the model checkpoint to the given file path.
        This includes the encoder, text head, optimizer, and training steps.
        """
        self._assert_fabric_is_setup()
        self.fabric.print(f"Saving checkpoint to {file_path}")
        state = self._get_checkpoint_state()
        if "training_steps" not in state:
            # Make sure to save training steps
            state["training_steps"] = self.training_steps
        if self.lr_scheduler_state is not None:
            state["lr_scheduler_state"] = self.lr_scheduler_state
        self.fabric.save(file_path, state)

    def load_checkpoint(self, file_path: str, strict: bool = True):
        """
        Load the model checkpoint from the given file path.
        If model does not have optimizer, load only the model weights.
        """
        self._assert_fabric_is_setup()
        self.fabric.print(f"Loading checkpoint from {file_path}")
        state = self._get_checkpoint_state()
        if self.optimizer is None:
            # Optimizer has not been initialized, so don't load it
            # No optimizer needed for inference
            self.fabric.print(
                "Optimizer not configured, loading model for inference only"
            )
            state.pop("optimizer", None)
        # fabric.load() will in-place modify all objects in the state
        self.fabric.load(file_path, state, strict=strict, weights_only=False)
        # Update training steps manually because it is an int
        self.training_steps = state["training_steps"]
        self.lr_scheduler_state = self._read_scheduler_state_from_checkpoint(file_path)

    @staticmethod
    def _read_scheduler_state_from_checkpoint(
        file_path: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Read optional lr_scheduler_state directly from checkpoint payload if present.
        """
        try:
            raw_state = torch.load(file_path, map_location="cpu", weights_only=False)
            if isinstance(raw_state, dict):
                scheduler_state = raw_state.get("lr_scheduler_state")
                if isinstance(scheduler_state, dict):
                    return scheduler_state
        except Exception:
            # Scheduler state is optional and checkpoint format may vary by strategy.
            return None
        return None

    def get_custom_metrics(self) -> Dict[str, Any]:
        """
        Returns a dictionary of custom metrics for the model.
        This is used for logging and monitoring during training.
        """
        return {}

    @torch.no_grad()
    def compute_hidden_state_rank(
        self, hidden_states: torch.Tensor, loss_div: int = 1, torch_nr: bool = False,
    ) -> dict:
        """
        Compute batch-level rank metrics for hidden states.

        Args:
            hidden_states: Tensor of shape (batch_size, seq_len, hidden_dim)

        Returns:
            Dictionary containing rank metrics
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        loss_div = max(int(loss_div), 1)

        # Compute rank for the entire batch (treating as one large matrix)
        try:
            #convert to float
            hidden_states = hidden_states.float()
            # Reshape to (batch_size * seq_len, hidden_dim)
            batch_matrix = hidden_states.view(-1, hidden_dim)

            # Compute SVD for effective rank and condition number
            S_batch = torch.linalg.svdvals(batch_matrix)

            # Effective rank (Shannon entropy of normalized singular values)
            normalized_s_batch = S_batch / S_batch.sum()
            epsilon = 1e-12
            normalized_s_batch = torch.clamp(normalized_s_batch, min=epsilon)

            # Compute numerical rank using torch.linalg.matrix_rank
            atol = 1e-3
            rtol = 1e-3
            if torch_nr == True:
                batch_numerical_rank = torch.linalg.matrix_rank(
                    batch_matrix, atol=atol, rtol=rtol
                ).item()
            else:
                batch_numerical_rank =(S_batch > max(atol, rtol * S_batch[0])).sum().item()

            batch_effective_rank = torch.exp(
                -torch.sum(normalized_s_batch * torch.log(normalized_s_batch))
            ).item()

            
            # Condition number
            batch_condition_number = (
                (S_batch[0] / S_batch[-1]).item() if S_batch[0] > 0 else float("inf")
            )

            # Maximum possible rank
            max_possible_rank = min(batch_size * seq_len, hidden_dim)

            rank_stats = {
                "batch_numerical_rank": torch.tensor(
                    batch_numerical_rank,
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
                "batch_effective_rank": torch.tensor(
                    batch_effective_rank,
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
                "batch_condition_number": torch.tensor(
                    batch_condition_number,
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
                "max_possible_rank": torch.tensor(
                    max_possible_rank, device=hidden_states.device, dtype=torch.float32
                ),
                "rank_utilization": torch.tensor(
                    batch_numerical_rank / max_possible_rank,
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
            }

        except Exception as e:
            print(f"Error computing rank statistics: {e}")
            rank_stats = {
                "batch_numerical_rank": torch.tensor(
                    0.0, device=hidden_states.device, dtype=torch.float32
                ),
                "batch_effective_rank": torch.tensor(
                    0.0, device=hidden_states.device, dtype=torch.float32
                ),
                "batch_condition_number": torch.tensor(
                    float("inf"), device=hidden_states.device, dtype=torch.float32
                ),
                "max_possible_rank": torch.tensor(
                    min(batch_size * seq_len, hidden_dim),
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
                "rank_utilization": torch.tensor(
                    0.0, device=hidden_states.device, dtype=torch.float32
                ),
            }

        return {k: (v / loss_div) for k, v in rank_stats.items()}