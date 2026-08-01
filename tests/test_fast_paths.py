"""The fast inference paths must return exactly what the slow ones did.

Two optimisations live behind these tests, both added for real-time streaming
(`benchmarks/speed.py`), and both of a kind that can be wrong without looking wrong:

* **one forward for length AND moment arm.** `moment_arms` differentiates a length it
  then discards, so asking for both separately paid for the forward twice. If the
  combined call ever diverges from the separate ones, every downstream number moves
  slightly and nothing raises.
* **the closed-form Jacobian.** `r = -dl/dq` is the same chain rule autograd applies,
  written out as matmuls — which removes a backward pass and graph construction per
  group (profiled at 2.0 ms/frame). Being the same mathematics is exactly why a
  transcription error here is invisible: the result stays smooth, plausible and wrong.

So the analytic path is pinned against a **forced autograd reference** on every shipped
model and on every supported activation. The `analytic=` flag exists for that: without
it the comparison silently became analytic-vs-analytic, which passed and proved nothing.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cornish_mtu.surrogate import MtuSurrogate, SurrogateConfig  # noqa: E402

from _paths import CARD, SURROGATE  # noqa: E402

BUNDLES = pytest.mark.skipif(
    not os.path.exists(SURROGATE) or not os.path.exists(CARD),
    reason="bundle not present (git-lfs pull)")


@pytest.mark.parametrize("activation", ["silu", "gelu", "tanh"])
def test_the_analytic_jacobian_matches_autograd_for_every_activation(activation):
    """Each activation needs its own derivative; a wrong one is smooth and plausible."""
    torch.manual_seed(0)
    config = SurrogateConfig(hidden_width=32, hidden_layers=3, activation=activation)
    net = MtuSurrogate(4, 2, 5, config).double().eval()
    q = torch.randn(7, 4, dtype=torch.float64)
    s = torch.ones(7, 2, dtype=torch.float64)

    _l, analytic = net.length_and_moment_arms(q, s, analytic=True)
    _l2, autograd = net.length_and_moment_arms(q, s, analytic=False)
    autograd = autograd.detach()

    assert torch.allclose(analytic, autograd, atol=1e-10), (
        f"{activation}: max difference "
        f"{float((analytic - autograd).abs().max()):.3e}")
    # Non-vacuity: the reference must be a real, non-trivial Jacobian.
    assert autograd.abs().max() > 1e-6, "the autograd reference is all zeros"


def test_the_analytic_jacobian_respects_the_input_and_output_normalisation():
    """Both Standardisers scale the Jacobian, and forgetting either is a silent factor.

    Non-unit statistics are the normal case for a trained model (they come from the
    data), so a version that only worked at mean 0 / std 1 would pass a naive test and
    be wrong on every shipped bundle.
    """
    torch.manual_seed(1)
    config = SurrogateConfig(hidden_width=16, hidden_layers=2, activation="silu")
    net = MtuSurrogate(3, 1, 4, config,
                       input_mean=torch.tensor([0.3, -0.2, 0.1, 1.0]),
                       input_std=torch.tensor([2.0, 0.5, 1.5, 0.25]),
                       length_mean=torch.tensor([0.4, 0.3, 0.2, 0.1]),
                       length_std=torch.tensor([0.05, 0.2, 0.01, 0.5])).double().eval()
    q = torch.randn(5, 3, dtype=torch.float64)
    s = torch.ones(5, 1, dtype=torch.float64)

    _l, analytic = net.length_and_moment_arms(q, s, analytic=True)
    _l2, autograd = net.length_and_moment_arms(q, s, analytic=False)
    assert torch.allclose(analytic, autograd.detach(), atol=1e-10)


def test_asking_for_a_graph_from_the_analytic_path_is_refused():
    """`analytic=True` cannot honour `create_graph=True`; silently ignoring it would
    hand back a tensor that cannot be backpropagated, far from the call that asked."""
    net = MtuSurrogate(2, 1, 2, SurrogateConfig(hidden_width=8, hidden_layers=1)).eval()
    with pytest.raises(ValueError, match="create_graph"):
        net.length_and_moment_arms(torch.zeros(1, 2), torch.ones(1, 1),
                                   create_graph=True, analytic=True)


def test_training_still_differentiates_through_the_moment_arm():
    """The autograd path must survive: training backpropagates through r."""
    torch.manual_seed(2)
    net = MtuSurrogate(3, 1, 2, SurrogateConfig(hidden_width=16, hidden_layers=2))
    q = torch.randn(4, 3)
    _l, arms = net.length_and_moment_arms(q, torch.ones(4, 1), create_graph=True)
    arms.pow(2).sum().backward()

    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient through the moment arm"
    assert any(g.abs().sum() > 0 for g in grads), "all gradients through r were zero"


def _shipped_models():
    """Every discoverable bundle. These are per-model properties, so a new bundle must be
    held to them automatically rather than when someone remembers to extend a list."""
    import cornish_mtu

    return cornish_mtu.available_models()


@BUNDLES
@pytest.mark.parametrize("name", _shipped_models())
def test_shipped_models_agree_between_the_analytic_and_autograd_jacobians(name):
    """The claim that matters to a user: on the real weights, the paths agree."""
    import cornish_mtu

    model = cornish_mtu.load_model(name)
    rng = np.random.default_rng(0)
    q = torch.tensor(rng.uniform(-0.4, 0.4, (12, model.n_coordinates)),
                     dtype=torch.float32)
    s = torch.ones(12, model.n_scales)

    _l, analytic = model.surrogate.length_and_moment_arms(q, s, analytic=True)
    _l2, autograd = model.surrogate.length_and_moment_arms(q, s, analytic=False)
    autograd = autograd.detach()

    peak = float(autograd.abs().max())
    assert peak > 1e-3, "reference moment arms are implausibly small; test is vacuous"
    assert float((analytic - autograd).abs().max()) / peak < 1e-6


@BUNDLES
@pytest.mark.parametrize("name", _shipped_models())
def test_the_combined_call_equals_the_separate_ones(name):
    """`kinematics()` is only a speedup if it is also identical."""
    import cornish_mtu

    model = cornish_mtu.load_model(name)
    rng = np.random.default_rng(3)
    q = rng.uniform(-0.3, 0.3, (5, model.n_coordinates))
    s = np.ones((5, model.n_scales))

    length, arms = model.kinematics(q, s)
    assert np.array_equal(length, model.length(q, s))
    assert np.array_equal(arms, model.moment_arms(q, s))


@BUNDLES
def test_skipping_the_line_of_action_head_does_not_change_the_length():
    """`want_loa=False` is a pure saving -- the untrained head never fed the length."""
    import cornish_mtu

    model = cornish_mtu.load_model("rajagopal2016")
    q = torch.zeros(3, model.n_coordinates)
    s = torch.ones(3, model.n_scales)
    with torch.no_grad():
        with_loa, loa = model.surrogate(q, s, want_loa=True)
        without, none = model.surrogate(q, s, want_loa=False)

    assert none is None and loa.shape == (3, model.n_muscles, 3)
    assert torch.equal(with_loa, without)
