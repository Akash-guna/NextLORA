"""
Checks that LoRAModel.forward applies NextLat's document masking and positions.

If masking is correct, a document cannot see the documents packed before it, so its hidden
states must be the same whether it is packed after another document or run on its own.

Fast tests use a tiny random Llama and run anywhere:
    uv run pytest tests/test_masking.py
The real-model test downloads HuggingFaceFW/ablation-model-fineweb-edu (~3.6GB) and is skipped
unless RUN_REAL_MODEL=1 (run it once on a GPU node):
    RUN_REAL_MODEL=1 uv run pytest tests/test_masking.py -k real -s
"""

import os
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from nextlora.models.finetune import EOS_ID, document_attention_mask, document_position_ids, document_starts
from nextlora.models.lora import TARGET_MODULES, LoRAModel

VOCAB_SIZE = 50272


def test_position_ids_match_nextlat_docstring():
    # Example from NextLat model_base.create_position_indices
    A, B, C, D, E, F, G, H, I, J = range(1, 11)
    batch = torch.tensor([[A, B, C, EOS_ID, D, E, F, G, H, EOS_ID, I, J]])
    expected = [1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2]
    assert document_position_ids(batch)[0].tolist() == expected


def test_attention_mask_blocks_previous_document():
    batch = torch.tensor([[5, 6, EOS_ID, 7, 8]])
    mask = document_attention_mask(batch)[0, 0]
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],  # EOS starts the next document
            [0, 0, 1, 1, 0],
            [0, 0, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected)


def tiny_lora_wrapper():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(config)
    model.config._attn_implementation = "sdpa"
    # init_lora_weights=False makes B non-zero, so the LoRA path actually changes the output
    lora_config = LoraConfig(
        r=4, lora_alpha=8, target_modules=TARGET_MODULES["all-linear"], init_lora_weights=False
    )
    peft_model = get_peft_model(model, lora_config).eval()
    # LoRAModel.forward only uses self.model and the document boundaries (FineWeb: EOS), so this
    # runs the exact forward under test
    return SimpleNamespace(model=peft_model, doc_starts=document_starts)


def random_doc(length, generator):
    doc = torch.randint(0, VOCAB_SIZE, (length,), generator=generator)
    doc[doc == EOS_ID] = 0
    return doc.tolist()


def hidden_states(wrapper, batch, mode):
    """
    mode="forward":   LoRAModel.forward (document positions + document mask)
    mode="mask_only": document mask with plain 0..T-1 positions
    mode="none":      plain 0..T-1 positions and no mask (causal across the whole row)

    transformers also infers packed documents from position_ids that reset to 0, so
    "mask_only" is what proves our 4D mask is honoured on its own, and "none" must use plain
    positions to really be unmasked.
    """
    if mode == "forward":
        return LoRAModel.forward(wrapper, batch)["hidden_states"]
    plain_positions = torch.arange(batch.size(1), device=batch.device).expand_as(batch)
    mask = document_attention_mask(batch) if mode == "mask_only" else None
    return wrapper.model.get_decoder()(
        input_ids=batch, position_ids=plain_positions, attention_mask=mask, use_cache=False
    ).last_hidden_state


def packed_vs_alone_diff(wrapper, doc_a, doc_b, mode="forward"):
    """Max |h_B(packed after A) - h_B(alone)| over B's positions, including its leading EOS."""
    packed = torch.tensor([doc_a + [EOS_ID] + doc_b])
    alone = torch.tensor([[EOS_ID] + doc_b])
    device = next(wrapper.model.parameters()).device
    packed, alone = packed.to(device), alone.to(device)

    with torch.no_grad():
        h_packed = hidden_states(wrapper, packed, mode)
        h_alone = hidden_states(wrapper, alone, mode)

    n = len(doc_b) + 1
    return (h_packed[0, -n:] - h_alone[0]).abs().max().item()


def test_tiny_packed_matches_alone():
    wrapper = tiny_lora_wrapper()
    gen = torch.Generator().manual_seed(1)
    doc_a, doc_b = random_doc(20, gen), random_doc(15, gen)

    masked = packed_vs_alone_diff(wrapper, doc_a, doc_b, mode="forward")
    mask_only = packed_vs_alone_diff(wrapper, doc_a, doc_b, mode="mask_only")
    unmasked = packed_vs_alone_diff(wrapper, doc_a, doc_b, mode="none")
    print(f"tiny: forward={masked:.2e}, mask_only={mask_only:.2e}, unmasked={unmasked:.2e}")

    assert masked < 1e-4, f"B sees A through LoRAModel.forward (diff {masked:.2e})"
    assert mask_only < 1e-4, f"our 4D mask is not honoured on its own (diff {mask_only:.2e})"
    # The test must be able to fail: without any masking, B attends to A and changes
    assert unmasked > 100 * max(masked, 1e-6), "unmasked run should differ; test is not sensitive"


def test_tiny_batch_rows_are_independent():
    wrapper = tiny_lora_wrapper()
    gen = torch.Generator().manual_seed(2)
    row0 = random_doc(10, gen) + [EOS_ID] + random_doc(10, gen)
    row1 = random_doc(5, gen) + [EOS_ID] + random_doc(15, gen)
    batch = torch.tensor([row0, row1])

    with torch.no_grad():
        h_batch = LoRAModel.forward(wrapper, batch)["hidden_states"]
        h_row1 = LoRAModel.forward(wrapper, batch[1:])["hidden_states"]
    assert (h_batch[1] - h_row1[0]).abs().max().item() < 1e-4


@pytest.mark.skipif(os.environ.get("RUN_REAL_MODEL") != "1", reason="set RUN_REAL_MODEL=1")
def test_real_model_packed_matches_alone():
    lora = LoRAModel("HuggingFaceFW/ablation-model-fineweb-edu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lora.model = lora.model.float().to(device).eval()

    tok = lora.tokenizer
    doc_a = tok.encode("The mitochondria is the powerhouse of the cell. It produces ATP through respiration.")
    doc_b = tok.encode("Paris is the capital of France and its largest city, home to the Louvre.")

    masked = packed_vs_alone_diff(lora, doc_a, doc_b, mode="forward")
    mask_only = packed_vs_alone_diff(lora, doc_a, doc_b, mode="mask_only")
    unmasked = packed_vs_alone_diff(lora, doc_a, doc_b, mode="none")
    print(f"real: forward={masked:.2e}, mask_only={mask_only:.2e}, unmasked={unmasked:.2e}")

    assert masked < 1e-2, f"B sees A through LoRAModel.forward (diff {masked:.2e})"
    assert mask_only < 1e-2, f"our 4D mask is not honoured on its own (diff {mask_only:.2e})"
    assert unmasked > 10 * masked, "unmasked run should differ; test is not sensitive"
