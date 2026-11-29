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

Per (muscle, body) pair, the same holds body by body; the tests at the end pin what is
different about pairs: path ends are unit vectors, pass-through bodies are resultants.

Engine-free and synthetic: no OpenSim, no data files.
"""

import functools
import json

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


# -- per (muscle, body) pair --------------------------------------------------------------
#
# A muscle loads every body its path touches. At the two ends of the path that is one
# segment end, a unit vector; on a body the path passes through it is the path's entry and
# exit summed, whose magnitude is part of the answer. These pin how the network treats the
# two kinds, and that the per-muscle network is still exactly the one-pair-per-muscle case.

PAIRS = [("m0", "b0"), ("m0", "b1"), ("m0", "b2"), ("m1", "b0"), ("m1", "b3")]
UNIT = [True, False, True, True, True]


def _pair_dataset(n: int = 800, seed: int = 0):
    """m0 runs b0 -> b1 -> b2; on b1 its resultant turns AND changes size with c0."""
    data = _dataset(driver_for_m0=0, n=n, seed=seed)
    angle = data["coordinates"][:, 0].astype("float64")
    other = data["coordinates"][:, 1].astype("float64")
    zeros = np.zeros(n)
    magnitude = 0.6 + 0.5 * np.sin(angle)              # 0.18 .. 1.02: not a unit vector
    loa = np.stack([
        np.stack([np.cos(angle), np.sin(angle), zeros], 1),
        magnitude[:, None] * np.stack([zeros, np.cos(angle), np.sin(angle)], 1),
        np.stack([-np.sin(angle), np.cos(angle), zeros], 1),
        np.stack([zeros, np.cos(other), np.sin(other)], 1),
        np.stack([np.sin(other), zeros, np.cos(other)], 1),
    ], axis=1)
    data["line_of_action_by_pair"] = loa.astype("float32")
    data["line_of_action_pairs"] = PAIRS
    data["line_of_action_pair_unit"] = np.array(UNIT)
    return data


def _train_pairs(data, epochs: int = 60):
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=64, activation="silu",
                          batch_size=128, epochs=epochs, seed=5)
    return train_loa_grouped(data, derive_groups(SPANNED), cfg, device="cpu",
                             progress=False)


@functools.lru_cache(maxsize=None)
def _trained_pair_net():
    data = _pair_dataset()
    net, history, _split = _train_pairs(data)
    q = torch.tensor(data["coordinates"], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"], dtype=torch.float32)
    with torch.no_grad():
        predicted = net(q, s).numpy()
    return net, history, predicted, data["line_of_action_by_pair"]


def test_the_network_has_one_output_per_pair_in_the_dataset_order():
    net, _history, predicted, _target = _trained_pair_net()
    assert net.pairs == PAIRS
    assert net.unit == UNIT
    assert predicted.shape == (800, len(PAIRS), 3)


def test_each_muscles_last_body_pair_has_a_trunk_of_its_own():
    """The per-muscle direction must not share capacity with anything new: each group's
    last-body pairs, other path ends and resultants train on separate sub-networks."""
    net, _history, _predicted, _target = _trained_pair_net()
    # last body: m0 -> b2, m1 -> b3 (each muscle's final pair along its path)
    assert net.part == [1, 2, 0, 1, 0]
    assert sorted(map(sorted, net.group_pairs)) == [[0], [1], [2], [3], [4]]


def test_unit_pairs_are_normalised_and_resultants_are_not():
    """A path end is a direction; a pass-through body's magnitude is the physics."""
    _net, _history, predicted, target = _trained_pair_net()
    norms = np.linalg.norm(predicted, axis=-1)
    unit = np.array(UNIT)
    assert np.allclose(norms[:, unit], 1.0, atol=1e-5)
    # The resultant on b1 spans 0.18-1.02 in the targets; a network that normalised it
    # would sit at 1 everywhere.
    assert norms[:, 1].min() < 0.5 and norms[:, 1].max() > 0.9
    assert np.corrcoef(norms[:, 1], np.linalg.norm(target[:, 1], axis=-1))[0, 1] > 0.95


def test_a_resultant_is_learned_as_a_vector():
    _net, history, predicted, target = _trained_pair_net()
    assert history[-1]["loa"] < history[0]["loa"]
    error = np.linalg.norm(predicted[:, 1] - target[:, 1], axis=-1)
    assert np.median(error) < 0.05, f"median resultant error {np.median(error):.3f}"


def test_a_target_opensim_did_not_supply_is_left_out_not_learned():
    """A failed wrap solve is NaN in the samples. One NaN entry used to make the whole
    loss NaN at the first step; it must be excluded and the rest still learned."""
    data = _pair_dataset()
    data["line_of_action_by_pair"][::7, 1] = np.nan
    net, history, _split = _train_pairs(data, epochs=30)
    assert all(np.isfinite(h["loa"]) for h in history)
    assert history[-1]["loa"] < history[0]["loa"]
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_a_per_muscle_network_is_the_one_unit_pair_per_muscle_case():
    """Same parameters, same outputs: an old checkpoint loads into the pair machinery
    without a single weight changing meaning."""
    from cornish_mtu.surrogate import GroupedLineOfActionNet

    cfg = SurrogateConfig(hidden_layers=1, hidden_width=16, seed=5)
    groups = derive_groups(SPANNED)
    torch.manual_seed(0)
    per_muscle = GroupedLineOfActionNet(groups, ["c0", "c1"], ["m0", "m1"], 1, cfg)
    one_pair_each = GroupedLineOfActionNet(groups, ["c0", "c1"], ["m0", "m1"], 1, cfg,
                                           pairs=[("m0", "b"), ("m1", "b")],
                                           unit=[True, True])
    one_pair_each.load_state_dict(per_muscle.state_dict())    # strict: same keys, shapes
    q = torch.randn(10, 2)
    s = torch.ones(10, 1)
    with torch.no_grad():
        assert torch.equal(per_muscle(q, s), one_pair_each(q, s))
    assert per_muscle.pairs is None and per_muscle.n_pairs == 2


def test_a_pair_network_round_trips_through_its_checkpoint(tmp_path):
    from cornish_mtu.surrogate import load_loa, save_loa

    net, _history, predicted, _target = _trained_pair_net()
    data = _pair_dataset()
    path = str(tmp_path / "loa.pt")
    save_loa(net, path, data)
    loaded = load_loa(path)
    assert loaded.pairs == PAIRS and loaded.unit == UNIT
    q = torch.tensor(data["coordinates"], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"], dtype=torch.float32)
    with torch.no_grad():
        assert np.allclose(loaded(q, s).numpy(), predicted, atol=1e-6)


def test_the_last_body_pairs_train_exactly_as_the_per_muscle_network_did():
    """The guarantee the split exists for: adding pairs cannot cost the per-muscle line of
    action anything, because its sub-networks start from the same weights, see the same
    batches and the same objective, and share no parameters with what was added."""
    data = _pair_dataset(n=400)
    last = [PAIRS.index(("m0", "b2")), PAIRS.index(("m1", "b3"))]
    data["line_of_action"] = data["line_of_action_by_pair"][:, last]
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=32, activation="silu",
                          batch_size=64, epochs=8, seed=11)
    groups = derive_groups(SPANNED)
    per_muscle, _h, _s = train_loa_grouped(data, groups, cfg, device="cpu",
                                           progress=False, pairs=False)
    per_pair, _h, _s = train_loa_grouped(data, groups, cfg, device="cpu", progress=False)

    q = torch.tensor(data["coordinates"], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"], dtype=torch.float32)
    with torch.no_grad():
        before = per_muscle(q, s).numpy()
        after = per_pair(q, s).numpy()[:, last]
    assert np.abs(after - before).max() < 1e-6


# -- the dataset's crossing axis -----------------------------------------------------------


def _write_dataset(path, data, joints=True):
    arrays = {key: np.asarray(value) for key, value in data.items()}
    arrays["line_of_action_pairs"] = np.array(PAIRS)
    arrays["line_of_action_frame"] = np.array(["b2", "b3"])
    arrays.pop("line_of_action")
    if joints:
        rng = np.random.default_rng(1)
        arrays["joint_crossings"] = np.array([["m0", "j0"], ["m0", "j1"], ["m1", "j2"]])
        arrays["joint_crossing_unit"] = np.array([True, False, True])
        arrays["joint_crossing_pair"] = np.array([-1, 1, -1], dtype=np.int32)
        arrays["line_of_action_by_joint_learned"] = rng.standard_normal(
            (len(data["lmt"]), 2, 3)).astype("float32")
        arrays["topology"] = np.array(json.dumps({"bodies": [], "joints": []}))
    np.savez(path, **arrays)
    return arrays


def test_load_dataset_rebuilds_the_crossings_a_pair_serves(tmp_path):
    """Only learned crossings are stored; one a pair serves comes back as that pair."""
    from cornish_mtu.surrogate import load_dataset

    path = str(tmp_path / "samples.npz")
    arrays = _write_dataset(path, _pair_dataset(n=20))
    loaded = load_dataset(path)
    by_joint = loaded["line_of_action_by_joint"]
    assert loaded["joint_crossings"] == [("m0", "j0"), ("m0", "j1"), ("m1", "j2")]
    assert by_joint.shape == (20, 3, 3)
    learned = arrays["line_of_action_by_joint_learned"]
    assert np.array_equal(by_joint[:, 0], learned[:, 0])
    assert np.array_equal(by_joint[:, 1], arrays["line_of_action_by_pair"][:, 1])
    assert np.array_equal(by_joint[:, 2], learned[:, 1])
    assert loaded["topology"] == {"bodies": [], "joints": []}


def test_a_dataset_without_crossings_loads_with_none(tmp_path):
    from cornish_mtu.surrogate import load_dataset

    path = str(tmp_path / "samples.npz")
    _write_dataset(path, _pair_dataset(n=20), joints=False)
    loaded = load_dataset(path)
    assert loaded["joint_crossings"] == []
    assert loaded["line_of_action_by_joint"].shape == (20, 0, 3)


# -- per (muscle, joint) crossing ----------------------------------------------------------
#
# A joint's contact force needs each crossing muscle's pull on everything below the joint,
# in the joint's child frame. One that touches only the child below the joint IS that pair
# and is copied; the rest are learned on a fourth sub-network per group. These pin that
# adding them costs the pairs nothing, bit for bit.

JOINTS = ["j0", "j1", "j2"]
CROSSINGS = [("m0", "j0"), ("m0", "j1"), ("m1", "j2")]
CROSSING_UNIT = [True, True, False]
CROSSING_PAIR = [-1, 2, -1]            # m0 across j1 touches only b2, its child: pair 2


def _joint_dataset(n: int = 800, seed: int = 0):
    data = _pair_dataset(n=n, seed=seed)
    angle = data["coordinates"][:, 0].astype("float64")
    other = data["coordinates"][:, 1].astype("float64")
    zeros = np.zeros(n)
    by_joint = np.stack([
        np.stack([np.cos(2 * angle), zeros, np.sin(2 * angle)], 1),
        data["line_of_action_by_pair"][:, 2].astype("float64"),
        (0.4 + 0.3 * np.sin(other))[:, None] * np.stack([zeros, np.sin(other),
                                                          np.cos(other)], 1),
    ], axis=1)
    data["line_of_action_by_joint"] = by_joint.astype("float32")
    data["joint_crossings"] = CROSSINGS
    data["joint_crossing_unit"] = np.array(CROSSING_UNIT)
    data["joint_crossing_pair"] = np.array(CROSSING_PAIR, dtype=np.int32)
    data["topology"] = {"bodies": ["b0", "b1", "b2", "b3"],
                        "joints": [{"name": "j0", "parent": "b0", "child": "b1"},
                                   {"name": "j1", "parent": "b1", "child": "b2"},
                                   {"name": "j2", "parent": "b0", "child": "b3"}]}
    return data


def _train_joint(data, epochs: int = 8, **kwargs):
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=32, activation="silu",
                          batch_size=64, epochs=epochs, seed=11)
    return train_loa_grouped(data, derive_groups(SPANNED), cfg, device="cpu",
                             progress=False, **kwargs)


def _qs(data):
    return (torch.tensor(data["coordinates"], dtype=torch.float32),
            torch.tensor(data["scale_factors"], dtype=torch.float32))


def test_adding_crossings_leaves_every_pair_output_bit_for_bit():
    """Built after the pair sub-networks and sharing nothing with them, the joint
    sub-networks change neither the pairs' initial weights nor their training."""
    data = _joint_dataset(n=400)
    without, _h, _s = _train_joint(data)
    with_joints, _h, _s = _train_joint(data, joints=True)
    assert len(with_joints.joint_subnets) == 2 and not without.joint_subnets
    for k in without.pair_subnets:
        for key, value in without.nets[k].state_dict().items():
            assert torch.equal(value, with_joints.nets[k].state_dict()[key]), key
    q, s = _qs(data)
    with torch.no_grad():
        assert torch.equal(without(q, s), with_joints(q, s))
        assert torch.equal(with_joints.forward_all(q, s)[0], with_joints(q, s))


@functools.lru_cache(maxsize=None)
def _frozen_base_pair():
    data = _joint_dataset()
    base, _h, _s = _train_joint(data, epochs=6)
    joint_net, history, _s = _train_joint(data, epochs=60, joints=True, base=base)
    return data, base, joint_net, history


def test_crossings_trained_on_a_frozen_base_leave_its_weights_bit_for_bit():
    data, base, joint_net, history = _frozen_base_pair()
    for k in base.pair_subnets:
        for key, value in base.nets[k].state_dict().items():
            assert torch.equal(value, joint_net.nets[k].state_dict()[key]), key
    q, s = _qs(data)
    with torch.no_grad():
        assert torch.equal(base(q, s), joint_net(q, s))
    assert history[-1]["loa"] < history[0]["loa"]


def test_a_crossing_a_pair_serves_is_that_pairs_output_and_the_rest_are_learned():
    data, _base, joint_net, _history = _frozen_base_pair()
    assert joint_net.line_of_action_crossings == CROSSINGS
    q, s = _qs(data)
    with torch.no_grad():
        pairs, crossings = joint_net.forward_all(q, s)
    assert torch.equal(crossings[:, 1], pairs[:, 2])
    assert torch.equal(joint_net.forward_joints(q, s), crossings)
    target = data["line_of_action_by_joint"]
    crossings = crossings.numpy()
    assert np.allclose(np.linalg.norm(crossings[:, 0], axis=-1), 1.0, atol=1e-5)
    error = np.degrees(np.arctan2(
        np.linalg.norm(np.cross(crossings[:, 0], target[:, 0]), axis=-1),
        (crossings[:, 0] * target[:, 0]).sum(-1)))
    assert np.median(error) < 2.0, f"unit crossing median {np.median(error):.2f} deg"
    # The resultant keeps its magnitude (0.15 .. 0.65 in the targets).
    resultant = np.linalg.norm(crossings[:, 2] - target[:, 2], axis=-1)
    assert np.median(resultant) < 0.05
    assert np.linalg.norm(crossings[:, 2], axis=-1).min() < 0.3


def test_a_base_that_is_not_the_same_pair_network_is_refused():
    data = _joint_dataset(n=200)
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=16, activation="silu",
                          batch_size=64, epochs=1, seed=11)
    other, _h, _s = train_loa_grouped(data, derive_groups(SPANNED), cfg, device="cpu",
                                      progress=False)
    with pytest.raises(ValueError, match="hidden_width"):
        _train_joint(data, epochs=1, joints=True, base=other)


def test_a_network_with_crossings_round_trips_through_its_checkpoint(tmp_path):
    from cornish_mtu.surrogate import load_loa, save_loa

    data, _base, joint_net, _history = _frozen_base_pair()
    path = str(tmp_path / "loa.pt")
    save_loa(joint_net, path, data)
    loaded = load_loa(path)
    assert loaded.crossings == joint_net.crossings and loaded.joint_names == JOINTS
    assert [c["body"] for c in loaded.crossings] == ["b1", "b2", "b3"]
    q, s = _qs(data)
    with torch.no_grad():
        for a, b in zip(loaded.forward_all(q, s), joint_net.forward_all(q, s)):
            assert torch.equal(a, b)


def test_a_checkpoint_from_before_crossings_loads_with_none(tmp_path):
    from cornish_mtu.surrogate import load_loa, save_loa

    net, _history, _predicted, _target = _trained_pair_net()
    path = str(tmp_path / "loa.pt")
    save_loa(net, path, _pair_dataset())
    blob = torch.load(path, weights_only=False)
    del blob["crossings"], blob["joints"]
    torch.save(blob, path)
    loaded = load_loa(path)
    assert loaded.crossings == [] and loaded.n_crossings == 0
    q, s = _qs(_pair_dataset())
    with torch.no_grad():
        pairs, crossings = loaded.forward_all(q, s)
    assert crossings.shape == (len(q), 0, 3)
    assert torch.equal(pairs, loaded(q, s))


def test_a_freshly_sampled_dataset_trains_as_a_reused_one_does(tmp_path):
    """`cornish-mtu-add-model` must train on its samples as `load_dataset` reads them (#11).

    `sample` returns the on-disk layout -- the topology a JSON string in a 0-d array, only
    the learned crossings -- and a fresh build used to train on that dict directly, failing
    in `dataset_crossings` where `--samples` on the very file it had just saved did not.
    """
    from cornish_mtu.cli.add_model import _save_samples
    from cornish_mtu.surrogate import dataset_crossings

    data = _joint_dataset(n=64)
    learned = data["joint_crossing_pair"] < 0
    raw = {key: np.asarray(value) for key, value in data.items()
           if key not in ("line_of_action", "line_of_action_by_joint", "topology")}
    raw["line_of_action_by_joint_learned"] = data["line_of_action_by_joint"][:, learned]
    raw["line_of_action_frame"] = np.array(["b2", "b3"])
    raw["topology"] = np.array(json.dumps(data["topology"]))
    with pytest.raises(AttributeError):
        dataset_crossings(raw)                       # what a fresh build was handed

    loaded = _save_samples(raw, str(tmp_path / "samples.npz"))
    assert (tmp_path / "samples.npz").exists()
    assert dataset_crossings(loaded) == dataset_crossings(data)
    assert np.array_equal(loaded["line_of_action_by_joint"], data["line_of_action_by_joint"])
    _train_joint(loaded, epochs=1)
