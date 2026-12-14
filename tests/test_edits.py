"""The post hoc weight edits behind Tables 3-4 and 6 (nextlora/eval/edits.py), on small random matrices."""

import importlib.util
import random
from pathlib import Path

import torch
import torch.nn as nn

from nextlora.eval import edits

ROOT = Path(__file__).resolve().parents[1]


class Toy(nn.Module):
    """Parameters named like a decoder's layer matrices ("...layers.<i>...weight"), plus a bias edits must skip."""

    def __init__(self, weights):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(w.shape[1], w.shape[0]) for w in weights)
        with torch.no_grad():
            for layer, w in zip(self.layers, weights):
                layer.weight.copy_(w)


def off_span(x, basis):
    """x with its component in span(basis columns) removed, normalized."""
    x = x - basis @ (basis.T @ x)
    return x / x.norm()


def toy_pair(seed=0, strength=50.0):
    """
    W0 (random) and W_t = W0 + a strong rank-1 update per matrix, along a direction orthogonal to
    every singular vector of W0 on the matrix's longer side, so its best |cos| there is 0: an
    intruder by construction.
    """
    g = torch.Generator().manual_seed(seed)
    w0 = [torch.randn(24, 16, generator=g), torch.randn(16, 24, generator=g)]
    wt = []
    for w in w0:
        u0, _, v0h = torch.linalg.svd(w, full_matrices=False)
        u, v = torch.randn(w.shape[0], generator=g), torch.randn(w.shape[1], generator=g)
        u, v = (off_span(u, u0), v / v.norm()) if w.shape[0] > w.shape[1] else (u / u.norm(), off_span(v, v0h.T))
        wt.append(w + strength * torch.outer(u, v))
    original, tuned = Toy(w0), Toy(wt)
    tuned.load_state_dict({k: v for k, v in tuned.state_dict().items() if "weight" in k} | {
        k: v for k, v in original.state_dict().items() if "bias" in k})
    return original, tuned


def weights(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def test_top_directions_flags_the_injected_intruder():
    original, tuned = toy_pair()
    info = edits.top_directions(original, tuned, k=4, device="cpu")
    assert set(info) == {"layers.0.weight", "layers.1.weight"}  # layer matrices only, no biases
    for d in info.values():
        assert d["u"].shape[1] == d["v"].shape[0] == len(d["cos"]) == 4
        assert d["cos"][0] < 0.5 <= d["cos"][1:].min()  # the new top direction is the only intruder
    assert not any((edits.top_directions(original, original, 4, "cpu")[n]["cos"] < 0.99).any() for n in info)


def test_select_edits_matches_controls_to_intruders():
    original, tuned = toy_pair()
    info = edits.top_directions(original, tuned, k=4, device="cpu")
    chosen = edits.select_edits(info, 0.5, 4, random.Random(0))
    assert chosen["intruders"] == [("layers.0.weight", 0), ("layers.1.weight", 0)]
    # one random non-intruder top-k direction per intruder, from the same matrix
    assert [n for n, _ in chosen["random"]] == [n for n, _ in chosen["intruders"]]
    assert all(info[n]["cos"][j] >= 0.5 for n, j in chosen["random"])
    assert chosen == edits.select_edits(info, 0.5, 4, random.Random(0))  # seeded


def test_remove_whole_direction_and_update_part():
    original, tuned = toy_pair()
    w_t, w_0 = weights(tuned), weights(original)
    info = edits.top_directions(original, tuned, k=4, device="cpu")
    intruders = edits.select_edits(info, 0.5, 4, random.Random(0))["intruders"]
    for name, j in intruders:
        u, v = info[name]["u"][:, j], info[name]["v"][j]

        # whole direction (Shuttleworth et al.): W_t loses sigma_j u v^T, W0's share included
        saved = edits.remove(tuned, original, info, [(name, j)], "direction")
        w = dict(tuned.named_parameters())[name]
        assert abs(u @ w @ v) < 1e-4
        edits.restore(tuned, saved)
        assert torch.equal(dict(tuned.named_parameters())[name], w_t[name])

        # the adapter's part only: dW loses its component along (u, v); W0 is untouched there
        saved = edits.remove(tuned, original, info, [(name, j)], "update")
        w = dict(tuned.named_parameters())[name]
        assert abs(u @ (w - w_0[name]) @ v) < 1e-4
        assert torch.allclose(u @ w @ v, u @ w_0[name] @ v, atol=1e-4)
        edits.restore(tuned, saved)
        assert torch.equal(dict(tuned.named_parameters())[name], w_t[name])


def test_scale_update_interpolates_layer_matrices_only():
    original, tuned = toy_pair()
    w_t, w_0 = weights(tuned), weights(original)
    for factor in (0.0, 0.5, 1.0):
        saved = edits.scale_update(tuned, original, factor)
        for name, w in tuned.named_parameters():
            expected = w_0[name] + factor * (w_t[name] - w_0[name]) if w.ndim == 2 else w_t[name]
            assert torch.allclose(w, expected, atol=1e-6), (name, factor)
        edits.restore(tuned, saved)
    assert all(torch.equal(w, w_t[n]) for n, w in tuned.named_parameters())


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmarks_draw_the_controls_intervene_scored():
    """benchmarks.py removes the same random control directions intervene.py drew for each eps (Table 4 vs Table 3)."""
    benchmarks = load_script("benchmarks")
    original, tuned = toy_pair()
    info = edits.top_directions(original, tuned, k=4, device="cpu")
    args = type("Args", (), {"control_eps": [0.5, 0.6, 0.7, 0.8], "seed": 0, "k": 4})()
    rng = random.Random(0)  # intervene.py: one rng, eps in its --eps order
    intervene = {eps: edits.select_edits(info, eps, 4, rng) for eps in args.control_eps}
    for eps in args.control_eps:
        for which in ("intruders", "random"):
            assert benchmarks.removal_edits(info, {"set": which, "eps": eps}, args) == intervene[eps][which]

    name, path, alpha, removal = benchmarks.parse_spec("intruders-0.8-update=out/nl#intruders:0.8:update")
    assert (name, path, alpha, removal) == ("intruders-0.8-update", "out/nl", 1.0, {"set": "intruders", "eps": 0.8, "mode": "update"})
    assert benchmarks.parse_spec("half=out/nl@0.5") == ("half", "out/nl", 0.5, None)
