"""Does the surrogate have the properties the loop depends on?

Split deliberately from accuracy. Accuracy is Groups B and C, and needs a trained
network and a real dataset. The properties here must hold for *any* surrogate,
trained or not, because they are structural: if moment arm is not exactly the
negative length gradient, or the graph does not carry gradients, no amount of
training fixes it and the actuator is unusable in the differentiable loop.

Structural checks run on a small randomly-initialised network, which is the point
-- they should not depend on the weights.

Run: pytest tests/test_surrogate.py
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cornish_mtu.surrogate import (  # noqa: E402
    MtuSurrogate,
    SurrogateConfig,
    Standardiser,
)

N_COORDINATES = 6
N_SCALES = 3
N_MUSCLES = 5


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    config = SurrogateConfig(hidden_width=32, hidden_layers=2)
    model = MtuSurrogate(N_COORDINATES, N_SCALES, N_MUSCLES, config).double()
    model.eval()
    return model


@pytest.fixture
def inputs():
    torch.manual_seed(1)
    q = torch.randn(7, N_COORDINATES, dtype=torch.float64, requires_grad=True)
    s = torch.rand(7, N_SCALES, dtype=torch.float64) * 0.3 + 0.85
    return q, s


# -- shape and basic behaviour ----------------------------------------------


def test_shapes(net, inputs):
    q, s = inputs
    length, loa = net(q, s)
    assert length.shape == (7, N_MUSCLES)
    assert loa.shape == (7, N_MUSCLES, 3)
    assert net.moment_arms(q, s).shape == (7, N_MUSCLES, N_COORDINATES)


def test_line_of_action_is_always_unit(net, inputs):
    """Normalised on output, so this holds before training too."""
    q, s = inputs
    _, loa = net(q, s)
    norms = loa.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-10)


def test_standardiser_round_trips_and_survives_constant_columns(net):
    """A locked coordinate has zero variance; dividing by it would poison everything."""
    mean = torch.tensor([1.0, -2.0, 0.0])
    std = torch.tensor([2.0, 0.5, 0.0])  # third column constant
    norm = Standardiser(mean, std)
    x = torch.tensor([[3.0, -1.0, 7.0]])
    assert torch.allclose(norm.invert(norm(x)), x, atol=1e-12)
    assert torch.isfinite(norm(x)).all()


# -- the property the whole D5 decision rests on ----------------------------


def test_moment_arm_is_exactly_the_negative_length_gradient(net, inputs):
    """C2 by construction, not by training.

    Deriving r from the length head means this is an identity rather than a
    fitted approximation. Checked against a finite difference of the network's
    own length so a mistake in the autograd plumbing -- a sign, a transpose, a
    detached input -- cannot pass.
    """
    q, s = inputs
    analytic = net.moment_arms(q, s).detach()

    h = 1e-6
    numeric = torch.zeros_like(analytic)
    with torch.no_grad():
        for c in range(N_COORDINATES):
            step = torch.zeros_like(q)
            step[:, c] = h
            forward = net.length(q + step, s)
            backward = net.length(q - step, s)
            numeric[:, :, c] = -(forward - backward) / (2 * h)

    assert torch.allclose(analytic, numeric, atol=1e-7), (
        f"max difference {float((analytic - numeric).abs().max()):.3e}"
    )


def test_batched_and_reference_jacobians_agree(net, inputs):
    """The fast path used in training must equal the obvious one.

    Training uses is_grads_batched for a modest speedup; this is the conformance
    check that the optimisation did not change the answer.
    """
    q, s = inputs
    reference = net.moment_arms(q, s).detach()
    fast = net.moment_arms_batched(q, s).detach()
    assert torch.allclose(reference, fast, atol=1e-10), (
        f"max difference {float((reference - fast).abs().max()):.3e}"
    )


def test_lengthening_speed_uses_the_same_jacobian(net, inputs):
    """L_dot = (d lmt/dq) . q_dot, so it must equal -r . q_dot exactly."""
    q, s = inputs
    velocity = torch.randn(7, N_COORDINATES, dtype=torch.float64)
    speed = net.lengthening_speed(q, s, velocity).detach()
    arms = net.moment_arms(q, s).detach()
    expected = -(arms * velocity.unsqueeze(-2)).sum(-1)
    assert torch.allclose(speed, expected, atol=1e-12)


# -- differentiability, which is why this design was chosen -----------------


def test_moment_arm_carries_gradients_to_parameters(net, inputs):
    """Training supervises r, so r must be differentiable w.r.t. the weights."""
    q, s = inputs
    arms = net.moment_arms(q, s, create_graph=True)
    assert arms.requires_grad
    loss = arms.pow(2).sum()
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient through the moment arm"
    assert any(float(g.abs().max()) > 0 for g in grads)
    net.zero_grad(set_to_none=True)


def test_gradient_flows_from_length_back_to_coordinates(net, inputs):
    """The loop backpropagates through lmt into the skeleton's coordinates."""
    q, s = inputs
    length = net.length(q, s)
    length.sum().backward()
    assert q.grad is not None and float(q.grad.abs().max()) > 0


def test_second_order_through_moment_arm_is_available(net, inputs):
    """BPTT through r needs double-backprop; confirm it is not silently blocked.

    This is D5 option (a)'s stated cost, so it is checked rather than assumed --
    a create_graph that was quietly dropped would only show up much later as a
    wrong gradient in a rollout.
    """
    q, s = inputs
    arms = net.moment_arms(q, s, create_graph=True)
    (gradient,) = torch.autograd.grad(arms.sum(), q, create_graph=True)
    assert gradient.requires_grad, "second-order graph was not retained"
    second = torch.autograd.grad(gradient.sum(), q, allow_unused=True)[0]
    assert second is None or torch.isfinite(second).all()


# -- persistence ------------------------------------------------------------


def test_save_and_load_round_trip(net, inputs, tmp_path):
    """Weights and normalisation must travel together.

    A surrogate restored without its standardiser buffers would produce
    plausible, wrong numbers rather than fail, which is the worst kind of bug to
    ship into a simulation.
    """
    from cornish_mtu.surrogate import load, save

    q, s = inputs
    before = net.length(q, s).detach()

    path = tmp_path / "surrogate.pt"
    save(net, str(path), {
        "coordinate_names": ["c"] * N_COORDINATES,
        "muscle_names": ["m"] * N_MUSCLES,
        "scaled_segments": ["s"] * N_SCALES,
        "model_sha256": "abc",
        "opensim_version": "test",
    }, {"length_mae_m": 0.0})

    restored = load(str(path)).double()
    after = restored.length(q, s).detach()
    assert torch.allclose(before, after, atol=1e-12)
