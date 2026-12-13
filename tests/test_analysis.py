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


def test_paired_stats_identical_and_linear():
    torch.manual_seed(0)
    x = torch.randn(4000, 16)
    same = analysis.PairedStats(16, "cpu")
    linear = analysis.PairedStats(16, "cpu")
    noise = analysis.PairedStats(16, "cpu")
    a = torch.randn(16, 16)
    for half, chunk in enumerate(x.chunk(2)):
        same.add(chunk, chunk, half)
        linear.add(chunk, chunk @ a + 3, half)
        noise.add(chunk, torch.randn_like(chunk), half)

    s = same.summary()
    assert abs(s["cka"] - 1) < 1e-6 and abs(s["effective_rank_tuned"] - s["effective_rank_ref"]) < 1e-6
    assert s["r2_tuned_to_ref"] > 0.999 and s["r2_ref_to_tuned"] > 0.999
    assert linear.summary()["r2_tuned_to_ref"] > 0.999
    n = noise.summary()
    assert n["r2_tuned_to_ref"] < 0.05 and n["cka"] < 0.1


def test_position_bucket():
    pos = torch.tensor([0, 1, 2, 3, 4, 7, 8, 1023])
    assert analysis.position_bucket(pos).tolist() == [0, 1, 2, 2, 3, 3, 4, 10]
    assert [analysis.bucket_label(b) for b in (0, 1, 2, 10)] == ["0", "1", "2-3", "512-1023"]
