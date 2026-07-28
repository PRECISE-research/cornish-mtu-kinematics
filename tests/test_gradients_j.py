"""Group J1 and Group K -- surrogate differentiability and edge cases.

J1 gates Phase 1: the MTU surrogate sits on the differentiable path, so `lmt`
and its Jacobian have to be correct as *gradients*, not merely as numbers.

The double-backward check is the one that matters most and is easiest to skip.
D5(a) derives the moment arm as `r = -d(lmt)/dq` by autograd, so carrying
gradients through `r` during BPTT needs a second derivative -- `create_graph=True`
on the inner grad. A surrogate whose first derivative is perfect can still fail
there, and it would fail in Phase 1, a long way from here.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import SURROGATE  # noqa: E402
from tolerances import J_GRADIENT_REL  # noqa: E402

pytestmark = pytest.mark.skipif(
    not os.path.exists(SURROGATE),
    reason="surrogate not trained -- run cornish-mtu-train (or git-lfs pull)",
)


@pytest.fixture(scope="module")
def surrogate():
    from cornish_mtu.surrogate import load
    return load(SURROGATE).double()


@pytest.fixture(scope="module")
def blob():
    return torch.load(SURROGATE, map_location="cpu", weights_only=False)


def _inputs(blob, batch=2, seed=0):
    rng = np.random.default_rng(seed)
    q = torch.tensor(rng.uniform(-0.4, 0.9, (batch, blob["n_coordinates"])),
                     dtype=torch.float64)
    s = torch.ones(batch, blob["n_scales"], dtype=torch.float64)
    return q, s


def test_j1_length_gradient_matches_finite_differences(surrogate, blob):
    """dL/dq from autograd against central differences, in float64."""
    q, s = _inputs(blob, batch=1, seed=1)
    q = q.requires_grad_(True)

    length = surrogate(q, s)[0]
    picked = 5
    grad = torch.autograd.grad(length[0, picked], q, retain_graph=True)[0][0]

    h = 1e-6
    worst = 0.0
    for j in range(blob["n_coordinates"]):
        plus, minus = q.detach().clone(), q.detach().clone()
        plus[0, j] += h
        minus[0, j] -= h
        with torch.no_grad():
            fd = float((surrogate(plus, s)[0][0, picked]
                        - surrogate(minus, s)[0][0, picked]) / (2 * h))
        scale = max(abs(fd), 1e-4)
        worst = max(worst, abs(float(grad[j]) - fd) / scale)
    assert worst < float(J_GRADIENT_REL), (
        f"length gradient differs from FD by {worst:.3e} relative")


def test_j1_moment_arm_is_the_negative_length_gradient(surrogate, blob):
    """The identity D5(a) rests on, checked as gradients rather than values."""
    q, s = _inputs(blob, batch=1, seed=2)
    arms = surrogate.moment_arms(q, s)

    q_grad = q.detach().clone().requires_grad_(True)
    length = surrogate(q_grad, s)[0]
    picked = 3
    grad = torch.autograd.grad(length[0, picked], q_grad)[0][0]

    difference = (arms[0, picked] + grad).abs().max()
    assert float(difference) < 1e-8, (
        f"r != -dL/dq by {float(difference):.3e}; the actuator is not "
        f"conservative and Mode B's trajectory optimisation would inherit it"
    )


def test_j1_moment_arm_supports_double_backward(surrogate, blob):
    """Phase 1's real requirement: gradients must flow THROUGH the moment arm.

    With `r` derived by autograd, back-propagating a loss that involves `r` to
    the network's own parameters is a second-order operation. If the graph is
    not retained through the inner grad this raises, or silently returns None --
    and it would surface in Phase 1's BPTT, far from the cause.
    """
    q, s = _inputs(blob, batch=1, seed=3)
    arms = surrogate.moment_arms(q, s, create_graph=True)
    loss = arms.pow(2).sum()

    parameters = [p for p in surrogate.parameters() if p.requires_grad]
    assert parameters, "surrogate exposes no trainable parameters"
    grads = torch.autograd.grad(loss, parameters, allow_unused=True)

    populated = [g for g in grads if g is not None and torch.isfinite(g).all()
                 and float(g.abs().max()) > 0]
    assert populated, (
        "no parameter received a finite non-zero gradient through the moment "
        "arm; double-backward is broken and Phase 1 BPTT would fail"
    )


def test_k4_extreme_poses_do_not_produce_nan_or_inf(surrogate, blob):
    """Plan K4: degenerate poses must not poison length, arm or gradient.

    Includes poses well outside the training range. The surrogate has no reason
    to be accurate there, but it must not return NaN -- a NaN reaching the
    actuator kills a rollout with no indication of where it came from.
    """
    n = blob["n_coordinates"]
    cases = {
        "zeros": torch.zeros(1, n, dtype=torch.float64),
        "large positive": torch.full((1, n), 3.0, dtype=torch.float64),
        "large negative": torch.full((1, n), -3.0, dtype=torch.float64),
        "mixed extremes": torch.tensor(
            [[3.0 if i % 2 else -3.0 for i in range(n)]], dtype=torch.float64),
    }
    s = torch.ones(1, blob["n_scales"], dtype=torch.float64)

    for name, q in cases.items():
        q = q.requires_grad_(True)
        length, *_rest = surrogate(q, s)
        assert torch.isfinite(length).all(), f"non-finite length at {name}"

        arms = surrogate.moment_arms(q, s)
        assert torch.isfinite(arms).all(), f"non-finite moment arm at {name}"

        grad = torch.autograd.grad(length.sum(), q)[0]
        assert torch.isfinite(grad).all(), f"non-finite gradient at {name}"


def test_k3_length_varies_smoothly_across_the_range(surrogate, blob):
    """Plan K3: no wild excursions inside the range the surrogate was trained on.

    Deliberately weak as an accuracy claim -- accuracy is Groups B and C. This
    catches the different failure of a network that interpolates its training
    points and then does something violent between them.
    """
    n = blob["n_coordinates"]
    steps = 200
    q = torch.zeros(steps, n, dtype=torch.float64)
    q[:, 1] = torch.linspace(-0.4, 1.5, steps, dtype=torch.float64)
    s = torch.ones(steps, blob["n_scales"], dtype=torch.float64)

    with torch.no_grad():
        length = surrogate(q, s)[0]
    jumps = (length[1:] - length[:-1]).abs().max(dim=0).values
    span = (length.max(dim=0).values - length.min(dim=0).values).clamp(min=1e-6)
    ratio = float((jumps / span).max())
    assert ratio < 0.25, (
        f"a single {1.9 / steps:.4f} rad step moves some muscle by {ratio:.2f} of "
        f"its whole swept range -- that is a kink, not a muscle path"
    )
