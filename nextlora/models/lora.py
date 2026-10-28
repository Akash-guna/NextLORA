from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from nextlora.models.wrapper import ModelBase
from lightning.fabric import is_wrapped
import torch
import torch.nn.functional as F

EOS_ID = 50256 # tokenizer's <|endoftext|>; config.json's eos_token_id=2 is wrong

#TODO: As moving forward, consider adding support for selective LoRA Depending on theory on where compression happens vs sharpness happens.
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

class LoRAModel(ModelBase):
    def __init__(self, base_model, r = 32, alpha = 64,dropout =0, target_modules="all-linear", base_dtype=torch.float32, verbose = False):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        assert self.tokenizer.eos_token_id == 50256, f"unexpected EOS id {self.tokenizer.eos_token_id}"

        self.verbose = verbose
        # Base weights are kept in float32 everywhere (training, saving, analysis); compute is
        # bf16 via Fabric's bf16-mixed autocast. A bf16 base (~4GB less, ~5% faster in run 13342,
        # same losses) is possible but we avoid bf16 weights to keep W0 exact.
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=base_dtype,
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
    def _optimizer_modules(self):
        #ModelBase._get_trainable_param_dict reduces this to lora only params.
        return (self.model,)
    
    def _get_param_weight_decay_overrides(self, param_dict, weight_decay=None):
        # No weight decay on LoRA A or B: decay pulls ΔW toward zero and would change
        # its spectrum (intruder dimensions). fψ keeps the default, as in NextLat.
        return {name: 0.0 for name in param_dict if "lora_" in name}

    def setup_fabric(self, fabric):
        self.fabric = fabric
        #check if already wrapped by fabric 
        if not is_wrapped(self.model):
            self.model = fabric.setup_module(self.model)
        
        self._setup_optimizer_with_fabric(fabric)

    #TODO: implement no_sync when doing multiple GPUs    
    def compute_loss(self, batch, backpropagate, no_sync=False, loss_div=1, **kwargs):
        """
        Next-token loss on a packed batch, matching NextLat: logits at t predict token t+1,
        with no masking (EOS is predicted, and the token after EOS starts the next document).
        Returns detached losses; runs backward (scaled by 1/loss_div) if backpropagate.
        """
        self._assert_fabric_is_setup()
        with self.fabric.autocast():
            outputs = self.forward(batch)
            # float32 loss regardless of base dtype / autocast (bf16 cross-entropy is too coarse)
            logits = outputs["logits"][:, :-1].float()
            targets = batch[:, 1:]
            ntp_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = ntp_loss / loss_div

        if backpropagate:
            self.fabric.backward(loss)

        return {"loss": loss.detach(), 
                "next_token_loss": loss.detach() #no next lat
                }
    def train(self):
        """
        Set the model to training mode
        """
        self.model.train()
    def eval(self):
        """
        Set the model to evaluation mode
        """
        self.model.eval()
    
