import torch
from peft import LoraConfig, TaskType, get_peft_model

from nextlora.models.finetune import FinetuneModel

TARGET_MODULES = {
            "attention": ["q_proj", "k_proj", "v_proj", "o_proj"] ,
            "mlp": ["gate_proj", "up_proj", "down_proj"],
            "all-linear" : ["q_proj", "k_proj", "v_proj", "o_proj","gate_proj", "up_proj", "down_proj"],
        }
# GPT-2 (the Manhattan model): fused query/key/value, attention output, MLP in and out (Conv1D;
# "c_proj" matches both the attention and the MLP output projection)
GPT2_TARGET_MODULES = {
            "attention": ["c_attn", "attn.c_proj"],
            "mlp": ["c_fc", "mlp.c_proj"],
            "all-linear": ["c_attn", "c_proj", "c_fc"],
        }

class LoRAModel(FinetuneModel):
    """FinetuneModel with a LoRA adapter; forward, loss and masking are inherited unchanged."""

    def __init__(self, base_model, r = 32, alpha = 64,dropout =0, target_modules="all-linear", base_dtype=torch.float32, verbose = False, gradient_checkpointing=False, dataset="fineweb"):
        # Loads tokenizer + base model (and enables checkpointing) once, in FinetuneModel
        super().__init__(base_model, base_dtype=base_dtype, gradient_checkpointing=gradient_checkpointing, dataset=dataset)
        self.verbose = verbose

        assert alpha/r ==2, "Alpha must be twice the value of r" # As per LoRA vs Finetuning Paper

        self.config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=r,                        # rank of the low-rank update
            lora_alpha=alpha,              # scaling factor
            lora_dropout= dropout, # Lora Vs Finetuning uses 0 dropout
            target_modules= (GPT2_TARGET_MODULES if self.model.config.model_type == "gpt2" else TARGET_MODULES)[target_modules],
            fan_in_fan_out=self.model.config.model_type == "gpt2",  # GPT-2's Conv1D stores weights transposed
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
