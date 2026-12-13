from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from nextlora.models.wrapper import ModelBase
from lightning.fabric import is_wrapped
import torch
import torch.nn.functional as F

EOS_ID = 50256 # tokenizer's <|endoftext|>; config.json's eos_token_id=2 is wrong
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

class FinetuneModel(ModelBase):
    def __init__(self, base_model, base_dtype=torch.float32, verbose = False, gradient_checkpointing=False):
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
        if gradient_checkpointing:
            # Recompute each decoder layer in backward to save activation memory (training mode
            # only). Non-reentrant so params still get grads when layer inputs don't require grad
            # (frozen embeddings under LoRA).
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if self.verbose:
            print("Finetune model initialized")
            print("Trainable Parameters: ", sum(p.numel() for p in self.model.parameters() if p.requires_grad))
            
    def forward(self, input_ids, return_logits=True):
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
        # NextLat computes logits from detached hidden states itself (models/nextlat.py)
        logits = lm_head(hidden_states) if return_logits else None

        return {
            "hidden_states": hidden_states,
            "token_embeddings": token_embeddings,
            "logits": logits
        }
    def _optimizer_modules(self):
        return (self.model,)
    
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
    
