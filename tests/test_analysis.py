import torch

from nextlora.eval import analysis


def test_compare_weights_finds_injected_intruder():
    torch.manual_seed(0)
    w0 = torch.randn(64, 32)
    assert analysis.compare_weights(w0, w0.clone())["intruders_left"] == 0

    # a strong rank-1 update along a random direction becomes the top singular vector
    u, v = torch.randn(64), torch.randn(32)
    wt = w0 + 50 * torch.outer(u / u.norm(), v / v.norm())
    result = analysis.compare_weights(w0, wt, k=1, eps=0.5)
    assert result["intruders_left"] == 1 and result["intruders_right"] == 1
    assert result["delta_stable_rank"] < 1.01


def test_effective_rank():
    # the effective latent rank reported for hidden states: exp(entropy) of normalized singular values
    assert abs(analysis.effective_rank(torch.ones(8)) - 8) < 1e-9
    assert abs(analysis.effective_rank(torch.tensor([3.0, 0.0, 0.0])) - 1) < 1e-9
    assert analysis.effective_rank(torch.zeros(4)) == 0.0


def test_module_of():
    assert analysis.module_of("model.layers.3.self_attn.q_proj.weight") == (3, "q_proj")
    assert analysis.module_of("model.embed_tokens.weight") == (None, "embed_tokens")


def test_position_bucket():
    pos = torch.tensor([0, 1, 2, 3, 4, 7, 8, 1023])
    assert analysis.position_bucket(pos).tolist() == [0, 1, 2, 2, 3, 3, 4, 10]
    assert [analysis.bucket_label(b) for b in (0, 1, 2, 10)] == ["0", "1", "2-3", "512-1023"]
