"""The line of action is learnable per-group only because it is a BODY-FRAME direction.

Each sub-network sees only the coordinates its muscle group spans. A muscle's line of
action expressed in **ground** rotates with the whole proximal chain, so its target moves
with coordinates the sub-network never receives -- measured on `gasmed_r`, flexing the knee
swings the ground-frame vector 68.6 deg and the hip 51.5 deg, though neither changes the
muscle's direction relative to the calcaneus it attaches to. Expressed in the **attachment
body's** frame it depends only on the coordinates the muscle spans, which are exactly the
sub-network's inputs.

That distinction is what `GroupedLineOfActionNet` rests on -- it gives each group its own
small network over that group's coordinates alone, which measured 0.030 deg (Rajagopal) and
0.012 deg (hand model) against 0.133 and 0.032 for one network over all coordinates. These
tests pin the underlying property rather than the numbers: a direction driven by an in-group
coordinate is learned, and one driven by an out-of-group coordinate is not. If a future
change routes the ground frame back into the sampler, the second test is what notices --
the targets would become unlearnable per-group in exactly this way.

Engine-free and synthetic: no OpenSim, no data files.
"""

import functools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cornish_mtu.surrogate import (  # noqa: E402
    SurrogateConfig,
    derive_groups,
    train_loa_grouped,
)

# Two muscles in two groups: m0 spans c0 only, m1 spans c1 only. So c1 is OUT of m0's
# group and unreachable by its sub-network -- the situation a ground-frame target creates.
SPANNED = {"m0": ["c0"], "m1": ["c1"]}


def _dataset(driver_for_m0: int, n: int = 800, seed: int = 0):
    """Samples whose m0 line of action rotates with coordinate `driver_for_m0`."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(-1.0, 1.0, (n, 2)).astype("float32")

    angle = coords[:, driver_for_m0].astype("float64")
    loa = np.zeros((n, 2, 3), dtype="float64")
    loa[:, 0] = np.stack([np.cos(angle), np.sin(angle), np.zeros(n)], axis=1)
    loa[:, 1] = np.stack([np.zeros(n), np.cos(coords[:, 1]), np.sin(coords[:, 1])], axis=1)

    lmt = np.stack([0.30 + 0.05 * coords[:, 0], 0.20 + 0.04 * coords[:, 1]], axis=1)
    arms = np.zeros((n, 2, 2), dtype="float32")
    arms[:, 0, 0], arms[:, 1, 1] = -0.05, -0.04
    return {
        "coordinates": coords,
        "scale_factors": np.ones((n, 1), "float32"),
        "lmt": lmt.astype("float32"),
        "moment_arms": arms,
        "line_of_action": loa.astype("float32"),
        "spanned_mask": np.array([[True, False], [False, True]]),
        "coordinate_names": np.array(["c0", "c1"]),
        "muscle_names": np.array(["m0", "m1"]),
        "scaled_segments": np.array(["s0"]),
        "model_sha256": np.array("synthetic"),
        "opensim_version": np.array("synthetic"),
    }


@functools.lru_cache(maxsize=None)
def _median_angular_error_deg(driver_for_m0: int, epochs: int = 60) -> float:
    data = _dataset(driver_for_m0)
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=64, activation="silu",
                          batch_size=128, epochs=epochs, seed=5)
    net, history, _split = train_loa_grouped(data, derive_groups(SPANNED), cfg,
                                             device="cpu", progress=False)
    assert history[-1]["loa"] < history[0]["loa"], "the network did not train at all"

    q = torch.tensor(data["coordinates"], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"], dtype=torch.float32)
    with torch.no_grad():
        predicted = net(q, s).numpy()[:, 0]
    target = data["line_of_action"][:, 0]
    error = np.degrees(np.arctan2(np.linalg.norm(np.cross(predicted, target), axis=-1),
                                  (predicted * target).sum(-1)))
    return float(np.median(error))


def test_a_direction_driven_by_an_in_group_coordinate_is_learned():
    """The body-frame case: m0's direction turns with c0, which its sub-network sees."""
    assert _median_angular_error_deg(driver_for_m0=0) < 2.0


def test_a_direction_driven_by_an_out_of_group_coordinate_is_NOT_learned():
    """The ground-frame case, and the reason the frame matters.

    m0's direction turns with c1, a coordinate its sub-network never receives. No amount
    of training can recover it -- the best available prediction is a constant, which for a
    vector sweeping a full radian either side leaves tens of degrees of error. The
    contrast against the test above is the whole argument for sampling in the attachment
    body's frame, so it is asserted rather than described.
    """
    reachable = _median_angular_error_deg(driver_for_m0=0)
    unreachable = _median_angular_error_deg(driver_for_m0=1)
    assert unreachable > 10.0, (
        f"an out-of-group target was somehow learned to {unreachable:.2f} deg -- the "
        "sub-network should not have access to that coordinate")
    assert unreachable > 5 * reachable, (
        f"in-group {reachable:.2f} deg vs out-of-group {unreachable:.2f} deg: the two "
        "cases must separate clearly or this test proves nothing")


def test_the_predicted_line_of_action_is_a_unit_vector():
    """Downstream code treats it as a direction; a non-unit vector would scale forces."""
    data = _dataset(driver_for_m0=0, n=400)
    cfg = SurrogateConfig(hidden_layers=1, hidden_width=32, batch_size=128,
                          epochs=5, seed=5)
    net, _h, _s = train_loa_grouped(data, derive_groups(SPANNED), cfg,
                                    device="cpu", progress=False)
    q = torch.tensor(data["coordinates"], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"], dtype=torch.float32)
    with torch.no_grad():
        norms = net(q, s).norm(dim=-1).numpy()
    assert np.allclose(norms, 1.0, atol=1e-5)
