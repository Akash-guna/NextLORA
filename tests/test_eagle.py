"""EAGLE's draft head as a drafter (nextlora/models/eagle.py)."""

import torch
from transformers import LlamaConfig

from nextlora.models.eagle import EagleDrafter, _EagleHead, eagle_config, load_drafter
from nextlora.models.nextlat import NextLatDynamicsModel, nextlat_losses

CONFIG = LlamaConfig(hidden_size=64, num_attention_heads=4, intermediate_size=128, vocab_size=100,
                     max_position_embeddings=128, rms_norm_eps=1e-6)


def _drafter_and_head():
    torch.manual_seed(0)
    head = _EagleHead(eagle_config(CONFIG)).eval()
    drafter = EagleDrafter(CONFIG).eval()
    drafter.fc.load_state_dict(head.fc.state_dict())
    drafter.layers.load_state_dict(head.layers.state_dict())
    return drafter, head


def test_matches_eagles_own_forward_on_one_document():
    drafter, head = _drafter_and_head()
    states, ids = torch.randn(2, 9, 64), torch.randint(0, 100, (2, 9))
    with torch.no_grad():
        ours = drafter(states, head.embed_tokens(ids))
        theirs = head(states, input_ids=ids)
    assert torch.allclose(ours, theirs, atol=1e-6), (ours - theirs).abs().max()


def test_attention_stays_within_documents():
    drafter, head = _drafter_and_head()
    states, ids = torch.randn(1, 11, 64), torch.randint(0, 100, (1, 11))
    is_eos = torch.zeros(1, 11, dtype=torch.bool)
    is_eos[0, 5] = True  # the second document starts at position 5
    embeds = head.embed_tokens(ids)
    with torch.no_grad():
        packed = drafter(states, embeds, is_eos)
        first = drafter(states[:, :5], embeds[:, :5])
        second = drafter(states[:, 5:], embeds[:, 5:])
    assert torch.allclose(packed[:, :5], first, atol=1e-6)
    # global positions: the same attention as per-document positions under RoPE (relative)
    assert torch.allclose(packed[:, 5:], second, atol=1e-5), (packed[:, 5:] - second).abs().max()


def test_training_noise_follows_eagle():
    drafter, _ = _drafter_and_head()
    states, embeds = torch.randn(1, 16, 64), torch.randn(1, 16, 64)
    with torch.no_grad():
        clean = drafter(states, embeds)
        drafter.train()
        noisy = drafter(states, embeds)
        drafter.noise_std = 0.0
        again = drafter(states, embeds)
    assert not torch.allclose(clean, noisy) and torch.allclose(clean, again, atol=1e-6)


def test_load_drafter_tells_them_apart():
    drafter, _ = _drafter_and_head()
    f_psi = NextLatDynamicsModel(64, 1.6)
    for module, kind in ((drafter, EagleDrafter), (f_psi, NextLatDynamicsModel)):
        loaded = load_drafter(module.state_dict(), CONFIG)
        assert isinstance(loaded, kind)
        assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), module.state_dict().values()))


def test_nextlat_losses_train_only_the_head():
    drafter, head = _drafter_and_head()
    drafter.train()
    lm_head = torch.nn.Linear(64, 100, bias=False)
    ids = torch.randint(0, 100, (2, 12))
    hidden = torch.randn(2, 12, 64, requires_grad=True)
    embeds = head.embed_tokens(ids).detach().requires_grad_()
    is_eos = torch.zeros(2, 12, dtype=torch.bool)
    is_eos[:, 0] = is_eos[0, 6] = True
    _, mse, kl, _ = nextlat_losses(hidden, embeds, ids[:, 1:], is_eos, lm_head, drafter, detach_input=True)
    (mse + 0.1 * kl).backward()
    assert torch.isfinite(mse) and torch.isfinite(kl)
    assert hidden.grad is None and embeds.grad is None and lm_head.weight.grad is None
    assert all(p.grad is not None for p in drafter.parameters())
