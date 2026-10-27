from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
import torch
EOS_ID = 50256 # tokenizer's <|endoftext|>; config.json's eos_token_id=2 is wrong
TARGET_MODULES = {
            "attention": ["q_proj", "k_proj", "v_proj", "o_proj"] ,
            "mlp": ["gate_proj", "up_proj", "down_proj"],
            "all-linear" : ["q_proj", "k_proj", "v_proj", "o_proj","gate_proj", "up_proj", "down_proj"],
        }
#from next_lat/model_base.py:572
def document_position_ids(batch):
    # [A, B, C, EOS, D, E] -> [1, 2, 3, 0, 1, 2]
    seq_indices = torch.arange(batch.size(1), device=batch.device).expand_as(batch)
    doc_offsets = torch.where(batch == EOS_ID, seq_indices, -1)
    return seq_indices - torch.cummax(doc_offsets, dim=1).values

#from next_lat/model_nextlat.py:146
def document_attention_mask(batch):
    # Causal, and no attention across documents; EOS starts the next document
    document_id = torch.cumsum(batch == EOS_ID, dim=1)
    same_doc = document_id.unsqueeze(1) == document_id.unsqueeze(2)
    return torch.tril(same_doc).unsqueeze(1)  # (B, 1, T, T)

class LoRAModel:
    def __init__(self, base_model, dataset, r = 32, alpha = 64,dropout =0, target_modules="all-linear",verbose = False):
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        assert self.tokenizer.eos_token_id == 50256, f"unexpected EOS id {self.tokenizer.eos_token_id}"
        
        self.verbose = verbose
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            attn_implementation = "sdpa")
        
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
        self.dataset = dataset
    def forward(self, input_ids):
        position_ids = document_position_ids(input_ids)
        attention_mask = document_attention_mask(input_ids)
        decoder = self.model.get_decoder()
        lm_head = self.model.get_output_embeddings()
        embed = self.model.get_input_embeddings()

        hidden_states = decoder(input_ids=input_ids, 
                                attention_mask=attention_mask, 
                                position_ids=position_ids,
                                use_cache=False).last_hidden_state
        token_embeddings = embed(input_ids)
        logits = lm_head(hidden_states)

        return {
            "hidden_states": hidden_states,
            "token_embeddings": token_embeddings,
            "logits": logits
        }
    

