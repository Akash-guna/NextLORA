import sys
import types
from pathlib import Path

import lightning as L
import pytest
import torch

from nextlora.models.lora import LoRAModel
from nextlora.models.nextlat import (
    NextLatDynamicsModel,
    NextLatFrozenModel,
    NextLatLoRAModel,
    NextLatMixin,
    nextlat_losses,
)

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "data" / "tiny-llama"


def reference_nextlat():
    """NextLat's own model_nextlat module (git submodule), imported as NextLat's code expects."""
    sys.path.insert(0, str(ROOT / "NextLat"))
    try:
        from models import model_nextlat
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"NextLat submodule not importable: {e}")
    return model_nextlat


def test_dynamics_and_losses_match_nextlat():
    ref = reference_nextlat()
    torch.manual_seed(0)
    n_embd, vocab, horizon = 64, 50, 2
    config = ref.NextLatConfig(n_embd=n_embd, proj_factor=1.6, mtp_horizon=horizon, eos_token_id=0)
    ref_dynamics = ref.NextLatDynamicsModel(config)
    ours = NextLatDynamicsModel(n_embd, proj_factor=1.6)
    ours.load_state_dict(ref_dynamics.state_dict())

    h, x = torch.randn(3, 12, n_embd), torch.randn(3, 12, n_embd)
    assert torch.allclose(ours(h, x), ref_dynamics(h, x))

    # NextLat's loss methods, bound to a stand-in for its model wrapper
    lm_head = torch.nn.Linear(n_embd, vocab, bias=False)
    stub = types.SimpleNamespace(model=types.SimpleNamespace(lm_head=lm_head, dynamics_model=ref_dynamics), config=config)
    for name in ("_nextlat_loss_function", "_categorical_kl_loss"):
        setattr(stub, name, types.MethodType(getattr(ref.NextLat, name), stub))

    tokens = torch.randint(1, vocab, (3, 12))
    tokens[0, 4] = tokens[1, 7] = 0  # EOS inside rows
    eos = tokens == 0
    targets = tokens[:, 1:]

    h_ref = h.clone().requires_grad_()
    ref_out = ref.NextLat._nextlat_compute_losses(stub, h_ref, x, targets, ~eos[:, :-1], eos)
    h_ours = h.clone().requires_grad_()
    ours_out = nextlat_losses(h_ours, x, targets, eos, lm_head, ours, horizon=horizon)
    for a, b in zip(ref_out, ours_out):
        assert torch.allclose(a.squeeze(), b.squeeze(), atol=1e-5), (a, b)

    # same gradient into the hidden states (the only path from NextLat into the model)
    sum(o.sum() for o in ref_out[:3]).backward()
    sum(o.sum() for o in ours_out[:3]).backward()
    assert torch.allclose(h_ref.grad, h_ours.grad, atol=1e-6)


def test_input_grad_scale():
    torch.manual_seed(0)
    n_embd, vocab = 64, 50
    dynamics, lm_head = NextLatDynamicsModel(n_embd), torch.nn.Linear(n_embd, vocab, bias=False)
    tokens = torch.randint(1, vocab, (2, 10))
    h, x = torch.randn(2, 10, n_embd), torch.randn(2, 10, n_embd)

    losses, grads = {}, {}
    for scale in (0.0, 0.5, 1.0):
        hh = h.clone().requires_grad_()
        ntp, mse, kl, _ = nextlat_losses(hh, x, tokens[:, 1:], tokens == 0, lm_head, dynamics, input_grad_scale=scale)
        (mse + kl).backward()
        losses[scale], grads[scale] = (mse.item(), kl.item()), hh.grad
    # same losses at every scale; only the gradient into h changes
    assert losses[0.0] == losses[0.5] == losses[1.0]
    assert grads[0.0] is None or grads[0.0].abs().max() == 0  # shadow: NextLat losses never reach h
    assert grads[1.0].abs().max() > 0
    assert torch.allclose(grads[0.5], 0.5 * grads[1.0], atol=1e-7)


def test_grad_ramp_schedule():
    def scale(mode, step, hold, ramp):
        model = types.SimpleNamespace(mode=mode, training_steps=step, grad_ramp_hold=hold, grad_ramp_steps=ramp)
        return NextLatMixin.input_grad_scale(model)

    assert [scale("nextlat", s, 0, 0) for s in (0, 50)] == [1.0, 1.0]  # no ramp: NextLat
    assert [scale("nextlat", s, 15, 50) for s in (0, 14, 15, 40, 65, 500)] == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
    assert scale("shadow", 500, 15, 50) == 0.0


@pytest.fixture
def fabric():
    f = L.Fabric(accelerator="cpu", devices=1, precision="32-true")
    f.launch()
    return f


def setup(model, fabric):
    model.setup_fabric(fabric)
    model.configure_optimizers(weight_decay=0.1, learning_rate=1e-3, betas=(0.9, 0.95))
    model.setup_fabric(fabric)
    return model


def lora_grads(model):
    return {n: p.grad.clone() for n, p in model.model.named_parameters() if "lora_" in n and p.grad is not None}


@pytest.mark.skipif(not TINY.exists(), reason="run scripts/make_tiny_model.py first")
def test_arms_send_gradients_where_expected(fabric):
    batch = torch.randint(1, 1000, (2, 32))
    batch[0, 10] = 50256  # EOS

    torch.manual_seed(0)
    plain = setup(LoRAModel(str(TINY), r=4, alpha=8), fabric)
    # non-zero B so both LoRA factors get gradients
    with torch.no_grad():
        for n, p in plain.model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
    state = {n: p.detach().clone() for n, p in plain.model.named_parameters() if "lora_" in n}

    def lora_arm(mode):
        torch.manual_seed(0)
        model = setup(NextLatLoRAModel(str(TINY), mode, r=4, alpha=8), fabric)
        with torch.no_grad():
            for n, p in model.model.named_parameters():
                if n in state:
                    p.copy_(state[n])
        return model

    plain.compute_loss(batch, backpropagate=True)
    ntp_only = lora_grads(plain)

    # control: adapter gradients are exactly the next-token gradients; f_psi still trains
    shadow = lora_arm("shadow")
    out = shadow.compute_loss(batch, backpropagate=True)
    assert set(out) >= {"loss", "next_token_loss", "mse_loss", "kl_loss", "loss_token_1"}
    for n, g in lora_grads(shadow).items():
        assert torch.allclose(g, ntp_only[n], atol=1e-6), n
    assert all(p.grad is not None for p in shadow.dynamics.parameters())

    # nextlat arm: the NextLat losses change the adapter's gradients
    attached = lora_arm("nextlat")
    attached.compute_loss(batch, backpropagate=True)
    diff = max((lora_grads(attached)[n] - g).abs().max() for n, g in ntp_only.items())
    assert diff > 1e-6
    attached.optimizer_step(grad_clip=1.0)
    assert set(attached.last_grad_norms) == {"grad_norm_model", "grad_norm_dynamics"}

    # frozen arm: only f_psi gets gradients
    frozen = setup(NextLatFrozenModel(str(TINY)), fabric)
    frozen.compute_loss(batch, backpropagate=True)
    assert all(p.grad is None for p in frozen.model.parameters())
    assert all(p.grad is not None for p in frozen.dynamics.parameters())
    frozen.optimizer_step(grad_clip=1.0)


@pytest.mark.skipif(not TINY.exists(), reason="run scripts/make_tiny_model.py first")
def test_warm_start_loads_frozen_arm_dynamics(tmp_path):
    # the frozen arm's saved f_psi becomes the nextlat arm's starting f_psi
    frozen = NextLatFrozenModel(str(TINY), seed=1)
    frozen.save_dynamics(tmp_path / "dynamics.pt")
    warm = NextLatLoRAModel(str(TINY), "nextlat", {"init_dynamics": str(tmp_path / "dynamics.pt")}, seed=2, r=4, alpha=8)
    cold = NextLatLoRAModel(str(TINY), "nextlat", seed=2, r=4, alpha=8)
    for (n, a), b, c in zip(frozen.dynamics.state_dict().items(), warm.dynamics.state_dict().values(), cold.dynamics.state_dict().values()):
        assert torch.equal(a, b), n
    assert any(not torch.equal(a, c) for a, c in zip(frozen.dynamics.state_dict().values(), cold.dynamics.state_dict().values()))
