"""The high-level MtuModel API: array tier, named tier, and their agreement.

These check the *interface* (ordering, defaults, named<->array equivalence, the
escape hatch), not surrogate accuracy -- that is Groups B/C. Engine-free.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import SURROGATE, have  # noqa: E402
pytestmark = pytest.mark.skipif(not have(SURROGATE),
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


def test_the_line_of_action_has_one_vector_per_named_pair(model):
    """The pair axis is named, sized and shaped consistently on both tiers."""
    q = np.zeros(model.n_coordinates)
    pairs = model.line_of_action_pairs
    assert len(pairs) == model.n_line_of_action_pairs == len(model.line_of_action_pair_unit)
    assert model.line_of_action_by_pair(q).shape == (len(pairs), 3)
    assert model.line_of_action_by_pair(np.zeros((4, model.n_coordinates))).shape == \
        (4, len(pairs), 3)
    unit = np.array(model.line_of_action_pair_unit)
    norms = np.linalg.norm(model.line_of_action_by_pair(q), axis=-1)
    assert np.allclose(norms[unit], 1.0, atol=1e-5)


def test_gastrocnemius_loads_the_femur_and_the_tibia_too(model):
    """The reason pairs exist: a two-joint muscle loads every body along its path, not
    just the one it ends on, and the knee contact force needs the femur's share."""
    bodies = [b for m, b in model.line_of_action_pairs if m == "gasmed_r"]
    assert bodies == ["femur_r", "tibia_r", "calcn_r"]
    unit = dict(zip(model.line_of_action_pairs, model.line_of_action_pair_unit))
    assert unit[("gasmed_r", "femur_r")] and unit[("gasmed_r", "calcn_r")]
    assert not unit[("gasmed_r", "tibia_r")], "the shank wrap's resultant is not unit"


def test_the_per_muscle_line_of_action_is_each_muscles_last_pair(model):
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.3, 0.3, (6, model.n_coordinates))
    index = {pair: k for k, pair in enumerate(model.line_of_action_pairs)}
    last = [index[(m, b)] for m, b in zip(model.muscle_names,
                                          model.info.line_of_action_frame)]
    # Equal up to the renormalisation `line_of_action` applies (the direction of a
    # resultant, where a path comes back to its last body; roundoff everywhere else).
    by_pair = model.line_of_action_by_pair(q)[:, last]
    direction = by_pair / np.linalg.norm(by_pair, axis=-1, keepdims=True)
    assert np.allclose(model.line_of_action(q), direction, atol=1e-12)


def test_compute_names_the_bodies_each_muscle_loads(model):
    result = model.compute({"knee_angle_r": 0.5})
    by_body = result.line_of_action_by_body
    assert set(by_body) == set(model.muscle_names)
    assert set(by_body["gasmed_r"]) == {"femur_r", "tibia_r", "calcn_r"}
    assert np.allclose(by_body["soleus_r"]["calcn_r"], result.line_of_action["soleus_r"],
                       atol=1e-12)
    batch = model.compute_batch(np.zeros((3, model.n_coordinates)))
    assert batch.line_of_action_pair_array.shape == (3, model.n_line_of_action_pairs, 3)


def test_the_topology_places_each_body_relative_to_its_joint(model):
    joints = {j["name"]: j for j in model.topology["joints"]}
    assert (joints["walker_knee_r"]["parent"], joints["walker_knee_r"]["child"]) == \
        ("femur_r", "tibia_r")
    assert "knee_angle_r" in joints["walker_knee_r"]["coordinates"]
    assert {"femur_r", "tibia_r", "calcn_r"} <= set(model.topology["bodies"])


def test_rajagopal_crosses_each_joint_its_pairs_straddle(model):
    """136 (muscle, joint) crossings, 88 of them a pair: soleus crosses only the ankle and
    the subtalar joint, the ankle's vector is in the talus frame, and below the patella
    rectus femoris's crossing is exactly its patella pair."""
    assert model.has_line_of_action_by_joint and model.n_joint_crossings == 136
    crossings = list(model.joint_crossings)
    assert [j for m, j in crossings if m == "soleus_r"] == ["ankle_r", "subtalar_r"]
    assert [j for m, j in crossings if m == "recfem_r"] == \
        ["hip_r", "walker_knee_r", "patellofemoral_r"]
    body = dict(zip(crossings, model.joint_crossing_body))
    assert body[("soleus_r", "ankle_r")] == "talus_r"
    assert sum(c["pair"] >= 0 for c in model.info.joint_crossings) == 88

    rng = np.random.default_rng(0)
    q = rng.uniform(-0.3, 0.3, (5, model.n_coordinates))
    by_joint, pairs = model.line_of_action_by_joint(q), model.line_of_action_by_pair(q)
    k = crossings.index(("recfem_r", "patellofemoral_r"))
    assert np.array_equal(by_joint[:, k],
                          pairs[:, model.line_of_action_pairs.index(("recfem_r", "patella_r"))])
    unit = np.array(model.joint_crossing_unit)
    assert np.allclose(np.linalg.norm(by_joint[:, unit], axis=-1), 1.0, atol=1e-5)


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


# -- the line of action per (muscle, joint) -----------------------------------------------
#
# Synthetic: `joint_loa_net`'s three muscles behind an untrained length surrogate, so the
# interface is pinned without depending on a bundle having been migrated.


def _joint_model(loa_net, **card_overrides):
    from cornish_mtu.card import ModelCard
    from cornish_mtu.model import MtuModel
    from cornish_mtu.surrogate import GroupedMtuSurrogate, SurrogateConfig

    surrogate = GroupedMtuSurrogate(loa_net.groups, loa_net.coordinate_names,
                                    loa_net.muscle_names, loa_net.n_scales,
                                    SurrogateConfig(hidden_layers=1, hidden_width=8))
    fields = dict(
        name="synthetic", source_osim="x.osim", source_sha256="", opensim_version="",
        muscle_names=list(loa_net.muscle_names),
        coordinate_names=list(loa_net.coordinate_names),
        coordinate_motion_types={c: "rotational" for c in loa_net.coordinate_names},
        scale_segment_names=["s0", "s1"], line_of_action_frame=["b2", "b3", "b2"],
        line_of_action_pairs=[{"muscle": m, "body": b, "unit": u}
                              for (m, b), u in zip(loa_net.pairs, loa_net.unit)],
        joint_crossings=[dict(c) for c in loa_net.crossings])
    fields.update(card_overrides)
    return MtuModel(surrogate.eval(), ModelCard(**fields), loa_net=loa_net)


def test_the_line_of_action_by_joint_is_named_shaped_and_the_networks(joint_loa_net):
    model = _joint_model(joint_loa_net)
    assert model.has_line_of_action_by_joint and model.n_joint_crossings == 5
    assert model.joint_crossings == (("m0", "j0"), ("m0", "j1"), ("m1", "j2"),
                                     ("m2", "j1"), ("m2", "j3"))
    assert model.joint_crossing_unit == (False, True, True, True, True)
    assert model.joint_crossing_body == ("b1", "b2", "b3", "b2", "b4")

    rng = np.random.default_rng(0)
    q = rng.uniform(-0.4, 0.4, (6, 3))
    s = rng.uniform(0.9, 1.1, (6, 2))
    by_joint = model.line_of_action_by_joint(q, s)
    assert by_joint.shape == (6, 5, 3)
    assert model.line_of_action_by_joint(q[0], s[0]).shape == (5, 3)
    with torch.no_grad():
        expected = joint_loa_net.forward_joints(torch.as_tensor(q, dtype=torch.float32),
                                                torch.as_tensor(s, dtype=torch.float32))
    assert np.array_equal(by_joint, expected.numpy().astype(float))
    # m0 across j1 touches only b2 below it: the crossing IS that pair.
    pairs = model.line_of_action_by_pair(q, s)
    assert np.array_equal(by_joint[:, 1], pairs[:, model.line_of_action_pairs.index(
        ("m0", "b2"))])


def test_compute_names_the_joints_each_muscle_crosses(joint_loa_net):
    model = _joint_model(joint_loa_net)
    result = model.compute({"c0": 0.2}, scale_factors={"s0": 1.05})
    by_joint = result.line_of_action_by_joint
    assert {m: sorted(j) for m, j in by_joint.items()} == {
        "m0": ["j0", "j1"], "m1": ["j2"], "m2": ["j1", "j3"]}
    assert np.array_equal(by_joint["m2"]["j1"],
                          result.line_of_action_by_body["m2"]["b2"])
    assert result.line_of_action_joint_array.shape == (5, 3)
    batch = model.compute_batch(np.zeros((4, 3)))
    assert batch.line_of_action_joint_array.shape == (4, 5, 3)
    assert batch.joint_crossings == model.joint_crossings


def test_a_model_without_crossings_says_so(pair_loa_net):
    model = _joint_model(pair_loa_net, joint_crossings=[])
    assert not model.has_line_of_action_by_joint and model.joint_crossings == ()
    with pytest.raises(ValueError, match="no \\(muscle, joint\\) crossings"):
        model.line_of_action_by_joint(np.zeros(3))
    assert model.compute({}).line_of_action_by_joint == {}


def test_card_and_network_must_agree_on_the_crossings(joint_loa_net):
    swapped = [dict(c) for c in joint_loa_net.crossings]
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match="crossings"):
        _joint_model(joint_loa_net, joint_crossings=swapped)
