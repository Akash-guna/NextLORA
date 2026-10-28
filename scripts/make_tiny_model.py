"""
Save a tiny random Llama with the real base-model tokenizer, for fast local smoke tests.

Same architecture class, vocab and module names as HuggingFaceFW/ablation-model-fineweb-edu,
so LoRAModel and the trainer run unchanged; only the sizes are small. Run from the repo root:
    uv run python scripts/make_tiny_model.py
then use base_model: data/tiny-llama in a config.
"""

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

BASE_MODEL = "HuggingFaceFW/ablation-model-fineweb-edu"
OUT_DIR = "data/tiny-llama"


def main() -> None:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50272,
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        bos_token_id=50256,
        eos_token_id=50256,
    )
    LlamaForCausalLM(config).save_pretrained(OUT_DIR)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(OUT_DIR)
    print(f"saved tiny model and tokenizer to {OUT_DIR}")


if __name__ == "__main__":
    main()
