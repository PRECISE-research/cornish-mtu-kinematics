"""The high-level MtuModel API: array tier, named tier, and their agreement.

These check the *interface* (ordering, defaults, named<->array equivalence, the
escape hatch), not surrogate accuracy -- that is Groups B/C. Engine-free.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import SURROGATE  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(SURROGATE),
                                reason="rajagopal2016 bundle not present (git-lfs pull)")


@pytest.fixture(scope="module")
def model():
    import cornish_mtu

    return cornish_mtu.load_model("rajagopal2016")


def _q_from_named(model, named):
    q = np.zeros(model.n_coordinates)
    for name, value in named.items():
        q[model.coordinate_names.index(name)] = value
    return q


def test_the_array_api_rejects_a_dict_by_naming_the_alternative():
    """A dict on the array API is the expected mistake, so it must say what to do.

    The two tiers sit next to each other in the docs and the named one takes
    `scale_factors={"femur_r": 1.05}`, so passing that dict to `length(q, scales)` is
    the natural slip. It used to die in `float()` with a message naming neither the
    argument nor the alternative.
    """
    import cornish_mtu

    model = cornish_mtu.load_model("rajagopal2016")
    q = np.zeros(model.n_coordinates)

    with pytest.raises(TypeError, match="scale_segment_names"):
        model.length(q, {"femur_r": 1.05})
    with pytest.raises(TypeError, match="coordinate_names"):
        model.length({"knee_angle_r": 0.5})


def test_scale_factors_reach_the_array_api_and_change_the_length():
    """Anthropometry is the second positional argument, in scale_segment_names order.

    A scales vector that was silently ignored would look exactly like a correct call,
    so the effect is asserted rather than the call merely succeeding.
    """
    import cornish_mtu

    model = cornish_mtu.load_model("rajagopal2016")
    q = np.zeros(model.n_coordinates)
    scales = np.ones(model.n_scales)
    scales[model.scale_segment_names.index("femur_r")] = 1.05

    unscaled, scaled = model.length(q), model.length(q, scales)
    recfem = model.muscle_names.index("recfem_r")
    assert scaled[recfem] - unscaled[recfem] > 0.005, "a longer femur must lengthen recfem_r"

    # One scale row must broadcast over a batch of poses rather than erroring.
    assert model.length(np.tile(q, (5, 1)), scales).shape == (5, model.n_muscles)


def test_array_shapes(model):
    q = np.zeros(model.n_coordinates)
    assert model.length(q).shape == (model.n_muscles,)
    assert model.moment_arms(q).shape == (model.n_muscles, model.n_coordinates)
    assert model.line_of_action(q).shape == (model.n_muscles, 3)
    batch = np.zeros((5, model.n_coordinates))
    assert model.length(batch).shape == (5, model.n_muscles)
    assert model.moment_arms(batch).shape == (5, model.n_muscles, model.n_coordinates)


def test_named_compute_equals_array_call(model):
    named = {"knee_angle_r": 0.5, "hip_flexion_r": 0.3}
    q = _q_from_named(model, named)
    result = model.compute(named)
    assert np.allclose(result.length_array, model.length(q))
    assert np.allclose(result.moment_arm_array, model.moment_arms(q))
    # named views point at the same numbers
    assert result.length["recfem_r"] == pytest.approx(float(model.length(q)[model.muscle_names.index("recfem_r")]))


def test_unspecified_coords_default_zero_and_scales_default_one(model):
    empty = model.compute({})
    baseline = model.length(np.zeros(model.n_coordinates),
                            np.ones(model.n_scales))
    assert np.allclose(empty.length_array, baseline)


def test_moment_arms_surface_the_surrogate_quantity(model):
    """The API's moment_arms must be exactly what the (separately B/C-validated)
    surrogate computes -- and, loosely at float32, the negative length gradient."""
    q = _q_from_named(model, {"knee_angle_r": 0.6, "ankle_angle_r": -0.2})
    api = model.moment_arms(q)
    qt = torch.as_tensor(q, dtype=next(model.surrogate.parameters()).dtype).unsqueeze(0)
    ref = model.surrogate.moment_arms(qt, torch.ones(1, model.n_scales, dtype=qt.dtype))
    assert np.allclose(api, ref.detach().numpy()[0], atol=1e-6)

    # sign/consistency sanity via finite difference of model.length (float32 -> loose).
    j = model.coordinate_names.index("knee_angle_r")
    h = 1e-4
    qp, qm = q.copy(), q.copy()
    qp[j] += h; qm[j] -= h
    fd = -(model.length(qp) - model.length(qm)) / (2 * h)
    assert np.abs(api[:, j] - fd).max() < 5e-3


def test_batch_matches_per_row(model):
    rng = np.random.default_rng(0)
    Q = rng.uniform(-0.3, 0.7, (4, model.n_coordinates))
    batch = model.compute_batch(Q)
    lengths = np.asarray(batch.length)          # ndarray (pandas absent) or DataFrame
    lengths = lengths if isinstance(lengths, np.ndarray) else lengths.to_numpy()
    for i in range(4):
        assert np.allclose(lengths[i], model.length(Q[i]))


def test_scale_factors_change_lengths(model):
    q = _q_from_named(model, {"knee_angle_r": 0.4})
    base = model.compute(q).length_array
    scaled = model.compute(q, scale_factors={"femur_r": 1.10, "tibia_r": 1.10}).length_array
    assert not np.allclose(base, scaled), "scaling a segment should move muscle lengths"


def test_lengthening_speed_is_minus_r_dot_qdot(model):
    q = _q_from_named(model, {"knee_angle_r": 0.5})
    qdot = _q_from_named(model, {"knee_angle_r": 1.3})
    result = model.compute(q, velocities={"knee_angle_r": 1.3})
    arms = model.moment_arms(q)
    expected = -(arms * qdot[None, :]).sum(-1)
    assert np.allclose(result.lengthening_speed_array, expected, atol=1e-6)


def test_surrogate_escape_hatch_is_the_grouped_net(model):
    assert type(model.surrogate).__name__ == "GroupedMtuSurrogate"


def test_unknown_coordinate_name_warns(model):
    with pytest.warns(UserWarning):
        model.compute({"not_a_coordinate": 1.0})
