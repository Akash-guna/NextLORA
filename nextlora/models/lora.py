from peft import LoraConfig, TaskType, get_peft_model
import torch

# Masking helpers and EOS_ID live in finetune.py; re-exported here for existing imports
from nextlora.models.finetune import (  # noqa: F401
    EOS_ID,
    FinetuneModel,
    document_attention_mask,
    document_position_ids,
)

#TODO: As moving forward, consider adding support for selective LoRA Depending on theory on where compression happens vs sharpness happens.
TARGET_MODULES = {
            "attention": ["q_proj", "k_proj", "v_proj", "o_proj"] ,
            "mlp": ["gate_proj", "up_proj", "down_proj"],
            "all-linear" : ["q_proj", "k_proj", "v_proj", "o_proj","gate_proj", "up_proj", "down_proj"],
        }

class LoRAModel(FinetuneModel):
    """FinetuneModel with a LoRA adapter; forward, loss and masking are inherited unchanged."""

    def __init__(self, base_model, r = 32, alpha = 64,dropout =0, target_modules="all-linear", base_dtype=torch.float32, verbose = False, gradient_checkpointing=False):
        # Loads tokenizer + base model (and enables checkpointing) once, in FinetuneModel
        super().__init__(base_model, base_dtype=base_dtype, gradient_checkpointing=gradient_checkpointing)
        self.verbose = verbose

        assert alpha/r ==2, "Alpha must be twice the value of r" # As per LoRA vs Finetuning Paper

        self.config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=r,                        # rank of the low-rank update
            lora_alpha=alpha,              # scaling factor
            lora_dropout= dropout, # Lora Vs Finetuning uses 0 dropout
            target_modules= TARGET_MODULES[target_modules]
        )
        self.model = get_peft_model(self.model, self.config)
        if self.verbose:
            print("LoRA model initialized with config:", self.config)
            print("Trainable Parameters")
            self.model.print_trainable_parameters()

    def _get_param_weight_decay_overrides(self, param_dict, weight_decay=None):
        # No weight decay on LoRA A or B: decay pulls ΔW toward zero and would change
        # its spectrum (intruder dimensions). fψ keeps the default, as in NextLat.
        return {name: 0.0 for name in param_dict if "lora_" in name}
