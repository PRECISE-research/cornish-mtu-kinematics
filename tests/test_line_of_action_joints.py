"""The line of action per (muscle, joint), checked against OpenSim itself.

A joint's contact force is `J_j = -Σ_m F_m w_(m,j)`, where `w_(m,j)` is the net force muscle
m's path applies to everything below joint j per unit tension, in the joint's child frame
(`opensim.reference.line_of_action_by_joint`). These pin it against the physics rather than
against its own definition:

* a muscle's tension is internal, so what its path pulls on below a joint it pulls back on
  above it: the inside sum is minus the outside sum, computed independently from the
  per-body vectors;
* where the path crosses the subtree's boundary once, `w` is that segment's direction, a
  unit vector -- counted from the path's own current points, not assumed;
* a muscle internal to a subtree pulls on nothing there; gastrocnemius across the knee is
  minus its femur pull, rotated into the tibia; the ankle's vector is in the TALUS frame,
  a body no muscle touches.

Run: pytest tests/test_line_of_action_joints.py
"""

import json

import numpy as np
import pytest

from _paths import CARD, MODEL, SAMPLES, have, opensim_or_skip  # noqa: E402

osim = opensim_or_skip()

from cornish_mtu.opensim.reference import (  # noqa: E402
    express_by_joint,
    joint_frames,
    line_of_action_by_body,
    line_of_action_by_joint,
)
from cornish_mtu.topology import joint_crossings, joint_subtrees  # noqa: E402

pytestmark = pytest.mark.skipif(not have(MODEL, CARD),
                                reason="model not fetched -- run cornish-mtu-fetch-model")


@pytest.fixture(scope="module")
def card():
    with open(CARD, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def live(card):
    model = osim.Model(MODEL)
    state = model.initSystem()
    return model, state, joint_frames(model, card["topology"])


@pytest.fixture(scope="module")
def crossings(card):
    pairs = [(p["muscle"], p["body"]) for p in card["line_of_action_pairs"]]
    return joint_crossings(pairs, card["topology"], card["muscle_names"])


def _pose(model, state, rng=None):
    """Every free coordinate at its default (rng None) or uniformly within its range."""
    coords = model.getCoordinateSet()
    for i in range(coords.getSize()):
        coord = coords.get(i)
        if coord.get_locked() or abs(coord.getRangeMax()) > 1e4:
            continue
        value = (coord.getDefaultValue() if rng is None
                 else rng.uniform(coord.getRangeMin(), coord.getRangeMax()))
        coord.setValue(state, float(value), False)
    model.assemble(state)
    model.realizePosition(state)


def _frame(model, name):
    return model.getGround() if name == "ground" else model.getBodySet().get(name)


def _vec(v) -> np.ndarray:
    return np.array([v.get(i) for i in range(3)])


def _by_joint(model, state, frames, muscle, joints):
    path = model.getMuscles().get(muscle).getGeometryPath()
    return line_of_action_by_joint(path, state, model.getGround(),
                                   {j: frames[j] for j in joints})


def _by_body(model, state, muscle):
    path = model.getMuscles().get(muscle).getGeometryPath()
    return line_of_action_by_body(path, state, model.getGround())


def _boundary_segments(model, state, muscle, below) -> int:
    """How many segments of the CURRENT path (wrap points included) cross into or out of
    the subtree: the number of segment ends that survive in the inside sum."""
    path = model.getMuscles().get(muscle).getGeometryPath()
    points = path.getCurrentPath(state)
    inside = [points.get(i).getParentFrame().findBaseFrame().getName() in below
              for i in range(points.getSize())]
    return sum(a != b for a, b in zip(inside, inside[1:]))


def test_what_a_path_pulls_below_a_joint_it_pulls_back_above_it(live, crossings):
    """The inside sum is minus the outside sum, the outside taken from the per-body
    vectors -- the check that catches a body left out of a subtree, or a wrong frame."""
    model, state, frames = live
    rng = np.random.default_rng(0)
    worst, checked = 0.0, 0
    for _ in range(6):
        _pose(model, state, rng)
        for crossing in crossings:
            muscle, joint = crossing["muscle"], crossing["joint"]
            child, below = frames[joint]
            w = _by_joint(model, state, frames, muscle, [joint])[joint]
            outside = np.zeros(3)
            for body, vector in _by_body(model, state, muscle).items():
                if body not in below:
                    outside += _vec(_frame(model, body).expressVectorInGround(
                        state, osim.Vec3(*vector)))
            inside = _vec(child.expressVectorInGround(state, osim.Vec3(*w)))
            worst = max(worst, float(np.abs(inside + outside).max()))
            checked += 1
    assert checked == 6 * len(crossings)
    assert worst < 1e-9, f"inside and outside do not balance: residual {worst:.2e}"


def test_one_boundary_crossing_is_a_unit_vector(live, crossings):
    """Counted from the path's own current points, wrap points included, at every pose."""
    model, state, frames = live
    rng = np.random.default_rng(1)
    single, worst = 0, 0.0
    for _ in range(6):
        _pose(model, state, rng)
        for crossing in crossings:
            muscle, joint = crossing["muscle"], crossing["joint"]
            if _boundary_segments(model, state, muscle, frames[joint][1]) != 1:
                continue
            w = _by_joint(model, state, frames, muscle, [joint])[joint]
            worst = max(worst, abs(float(np.linalg.norm(w)) - 1.0))
            single += 1
    assert single > 0.9 * 6 * len(crossings), "most crossings are a single segment"
    assert worst < 1e-12, f"a single crossing is not a unit vector: |1 - |w|| {worst:.2e}"


def test_a_muscle_internal_to_a_subtree_pulls_on_nothing_there(live, crossings):
    """Soleus runs tibia -> calcaneus: below the hip and the knee its tension is internal,
    so it crosses only the ankle and the subtalar joint."""
    model, state, frames = live
    _pose(model, state)
    assert [c["joint"] for c in crossings if c["muscle"] == "soleus_r"] == \
        ["ankle_r", "subtalar_r"]
    w = _by_joint(model, state, frames, "soleus_r", ["hip_r", "walker_knee_r", "ankle_r"])
    assert np.abs(w["hip_r"]).max() < 1e-12 and np.abs(w["walker_knee_r"]).max() < 1e-12
    assert np.linalg.norm(w["ankle_r"]) == pytest.approx(1.0, abs=1e-12)


def test_gastrocnemius_across_the_knee_is_its_femur_pull_rotated_into_the_tibia(live):
    """Its only body above the knee is the femur, so w = -R(tibia <- femur) v_femur."""
    model, state, frames = live
    rng = np.random.default_rng(2)
    bodies = model.getBodySet()
    for _ in range(4):
        _pose(model, state, rng)
        femur = _by_body(model, state, "gasmed_r")["femur_r"]
        expected = -_vec(bodies.get("femur_r").expressVectorInAnotherFrame(
            state, osim.Vec3(*femur), bodies.get("tibia_r")))
        w = _by_joint(model, state, frames, "gasmed_r", ["walker_knee_r"])["walker_knee_r"]
        assert np.abs(w - expected).max() < 1e-12


def test_rectus_femoris_crosses_hip_knee_and_patella_on_its_pairs(live, crossings):
    """Below the patellofemoral joint and below the knee recfem touches only the child --
    the patella, the tibia -- so those two crossings are exactly its pairs."""
    model, state, frames = live
    _pose(model, state, np.random.default_rng(3))
    recfem = {c["joint"]: c for c in crossings if c["muscle"] == "recfem_r"}
    assert list(recfem) == ["hip_r", "walker_knee_r", "patellofemoral_r"]
    w = _by_joint(model, state, frames, "recfem_r", list(recfem))
    pairs = _by_body(model, state, "recfem_r")
    assert np.array_equal(w["patellofemoral_r"], pairs["patella_r"])
    assert np.array_equal(w["walker_knee_r"], pairs["tibia_r"])
    assert recfem["patellofemoral_r"]["pair"] is not None
    assert recfem["walker_knee_r"]["pair"] is not None
    assert recfem["hip_r"]["pair"] is None


def test_extensor_digitorum_longus_crosses_ankle_subtalar_and_toes(live, crossings):
    model, state, frames = live
    _pose(model, state, np.random.default_rng(4))
    joints = [c["joint"] for c in crossings if c["muscle"] == "edl_r"]
    assert joints == ["ankle_r", "subtalar_r", "mtp_r"]
    w = _by_joint(model, state, frames, "edl_r", joints)
    for joint in joints:
        assert np.linalg.norm(w[joint]) == pytest.approx(1.0, abs=1e-12)


def test_the_ankle_crossing_is_expressed_in_the_talus(card):
    """The talus carries no muscle at all, yet the ankle's vector is in its frame.

    Rajagopal locks the subtalar joint at an angle where the talus and calcaneus frames
    coincide, which would make "in the talus" and "in the calcaneus" the same numbers. So
    the subtalar joint is unlocked and turned here: soleus's ankle vector must then be its
    calcaneus pull rotated into the talus -- and no longer the calcaneus pair itself.
    """
    model = osim.Model(MODEL)
    model.getCoordinateSet().get("subtalar_angle_r").set_locked(False)
    state = model.initSystem()
    frames = joint_frames(model, card["topology"], ["ankle_r"])
    _pose(model, state, np.random.default_rng(5))
    model.getCoordinateSet().get("subtalar_angle_r").setValue(state, 0.3, False)
    model.assemble(state)
    model.realizePosition(state)

    bodies = model.getBodySet()
    assert frames["ankle_r"][0].getName() == "talus_r"
    calcn = _by_body(model, state, "soleus_r")["calcn_r"]
    in_talus = _vec(bodies.get("calcn_r").expressVectorInAnotherFrame(
        state, osim.Vec3(*calcn), bodies.get("talus_r")))
    w = _by_joint(model, state, frames, "soleus_r", ["ankle_r"])["ankle_r"]
    assert np.abs(w - in_talus).max() < 1e-12
    assert np.abs(w - calcn).max() > 1e-2, "the talus frame, not the calcaneus pair's"


def test_express_by_joint_is_line_of_action_by_joint_from_the_pairs(live, crossings):
    """Re-expressing body-frame pairs on a posed model gives the live vector: the
    migration's computation, with no path solve."""
    model, state, frames = live
    rng = np.random.default_rng(6)
    with open(CARD, encoding="utf-8") as fh:
        bodies = {b: _frame(model, b) for b in json.load(fh)["topology"]["bodies"]}
    worst = 0.0
    for _ in range(3):
        _pose(model, state, rng)
        for muscle in sorted({c["muscle"] for c in crossings}):
            joints = {c["joint"]: frames[c["joint"]] for c in crossings
                      if c["muscle"] == muscle}
            live_w = _by_joint(model, state, frames, muscle, list(joints))
            again = express_by_joint(_by_body(model, state, muscle), state, bodies, joints)
            for joint in joints:
                worst = max(worst, float(np.abs(live_w[joint] - again[joint]).max()))
    assert worst < 1e-12


def test_rotations_into_a_childs_frame_do_not_depend_on_the_anthropometry(card):
    """Why the migration may pose the UNSCALED model: scaling moves frames, never turns
    them, and every constraint is a coordinate coupler, so the same coordinates give the
    same rotation between any two bodies -- including the patella's, which is driven."""
    from types import SimpleNamespace

    from cornish_mtu.sampling import (DEFAULT_SCALED_SEGMENTS, _scale_set,
                                      normalise_scale_groups, split_axis_entries)

    groups, axes = split_axis_entries(normalise_scale_groups(DEFAULT_SCALED_SEGMENTS))
    plan = SimpleNamespace(scaled_segments=list(groups), scale_groups=groups,
                           scale_axes=axes)
    rng = np.random.default_rng(7)
    factors = rng.uniform(0.85, 1.15, len(plan.scaled_segments))
    plain = osim.Model(MODEL)
    plain_state = plain.initSystem()
    scaled = osim.Model(MODEL)
    scaled_state = scaled.initSystem()
    assert scaled.scale(scaled_state, _scale_set(plan, factors), True, -1.0)
    scaled_state = scaled.initSystem()

    coordinates = plain.getCoordinateSet()
    ranges = {name: (coordinates.get(name).getRangeMin(), coordinates.get(name).getRangeMax())
              for name in card["coordinate_names"]}
    subtrees = joint_subtrees(card["topology"])
    worst = 0.0
    for _ in range(3):
        q = {name: rng.uniform(lo, hi) for name, (lo, hi) in ranges.items()}
        rotations = []
        for model, state in ((plain, plain_state), (scaled, scaled_state)):
            for name, value in q.items():
                model.getCoordinateSet().get(name).setValue(state, float(value), False)
            model.assemble(state)
            model.realizePosition(state)
            bodies = model.getBodySet()
            rotation = {}
            for _joint, (child, below) in subtrees.items():
                for body in below:
                    rotation[(body, child)] = np.array([_vec(
                        bodies.get(body).expressVectorInAnotherFrame(
                            state, osim.Vec3(*axis), bodies.get(child)))
                        for axis in np.eye(3)])
            rotations.append(rotation)
        for key, matrix in rotations[0].items():
            worst = max(worst, float(np.abs(matrix - rotations[1][key]).max()))
    assert worst < 1e-10, f"scaling changed a rotation by {worst:.2e}"


# -- settling the crossing axis ----------------------------------------------------------
#
# Synthetic: one muscle m on a chain ground -> a -> b -> c -> d, its path a -> b -> c, with
# d a candidate body (say a wrap) the path never reaches. With d, the crossings are j1
# (below it b, c, d), j2 (c, d) and j3 (d alone, its child: a pair); once d is dropped, j3
# has nothing inside and j2 has only its child c, so it becomes c's pair.

CHAIN = {"bodies": ["a", "b", "c", "d"],
         "joints": [{"name": "j0", "parent": "ground", "child": "a", "coordinates": []},
                    {"name": "j1", "parent": "a", "child": "b", "coordinates": []},
                    {"name": "j2", "parent": "b", "child": "c", "coordinates": []},
                    {"name": "j3", "parent": "c", "child": "d", "coordinates": []}]}
CANDIDATES = [("m", "a"), ("m", "b"), ("m", "c"), ("m", "d")]


def _settled(rows, crossing_rows):
    """`rows`: per row {body: vector}; `crossing_rows`: per row the candidate crossings'
    vectors, in `joint_crossings(CANDIDATES)` order (j1, j2, j3)."""
    from cornish_mtu.sampling import _finalise_joints, _finalise_pairs, _PairRecorder

    recorder = _PairRecorder(CANDIDATES)
    by_pair = np.zeros((len(rows), len(CANDIDATES), 3), dtype=np.float32)
    for k, row in enumerate(rows):
        recorder.record("m", row, by_pair[k])
    loa = _finalise_pairs(by_pair, recorder, ends=[True, False, True, False],
                          muscle_names=["m"])
    candidates = joint_crossings(CANDIDATES, CHAIN, ["m"])
    assert [c["joint"] for c in candidates] == ["j1", "j2", "j3"]
    by_joint = np.asarray(crossing_rows, dtype=np.float32)
    return loa, _finalise_joints(by_joint, candidates, loa, CHAIN, ["m"])


def _chain_rows(n=4):
    """Per row, the pairs of a path a -> b -> c and, consistently, the candidate crossings:
    j1 = b + c, j2 = c, j3 = nothing (d is never reached)."""
    x, half = np.array([1.0, 0, 0]), np.array([0.3, 0.4, 0])
    rows = [{"a": x, "b": half, "c": -x - half} for _ in range(n)]
    crossings = [[row["b"] + row["c"], row["c"], np.zeros(3)] for row in rows]
    return rows, crossings


def test_a_crossing_only_a_dropped_candidate_made_goes_and_its_neighbour_becomes_a_pair():
    rows, crossings = _chain_rows()
    loa, joints = _settled(rows, crossings)
    pairs = [tuple(p) for p in loa["line_of_action_pairs"]]
    assert ("m", "d") not in pairs
    assert [tuple(c) for c in joints["joint_crossings"]] == [("m", "j1"), ("m", "j2")]
    assert list(joints["joint_crossing_pair"]) == [-1, pairs.index(("m", "c"))]
    assert joints["line_of_action_by_joint_learned"].shape == (len(rows), 1, 3)
    assert json.loads(str(joints["topology"])) == CHAIN


def test_a_learned_crossing_is_nan_where_any_of_its_muscles_pairs_is():
    """A failed solve at one end of the path (a zero vector there, NaN once settled) makes
    the whole path unknown, so the learned crossing is unknown on that row too; the
    crossing served by a pair stays exactly its pair."""
    rows, crossings = _chain_rows()
    rows[1] = dict(rows[1], a=np.zeros(3))
    loa, joints = _settled(rows, crossings)
    learned = joints["line_of_action_by_joint_learned"][:, 0]
    assert np.isnan(learned[1]).all()
    assert np.isfinite(np.delete(learned, 1, axis=0)).all()


def test_a_crossing_served_by_a_pair_must_be_that_pair():
    rows, crossings = _chain_rows()
    crossings[2][1] = crossings[2][1] + 1e-3
    with pytest.raises(RuntimeError, match="not that pair's"):
        _settled(rows, crossings)


def test_a_learned_crossing_is_unit_only_if_every_sample_is():
    rows, crossings = _chain_rows()
    for crossing in crossings:
        crossing[0] = np.array([0.0, 0.0, 1.0])
    _loa, joints = _settled(rows, crossings)
    assert list(joints["joint_crossing_unit"]) == [True, False]   # j2 is c's resultant pair
    crossings[3][0] = np.array([0.0, 0.0, 1.5])                    # leaves and comes back
    _loa, joints = _settled(rows, crossings)
    assert not joints["joint_crossing_unit"][0]


# -- the migration ------------------------------------------------------------------------


@pytest.mark.skipif(not have(SAMPLES), reason="no samples (git-lfs pull)")
def test_the_migration_reproduces_a_full_path_solve_on_the_scaled_model(card):
    """`--joints-only` rotates STORED pairs on the posed UNSCALED model; here that is held
    to `line_of_action_by_joint` re-solved on each row's own scaled model."""
    from cornish_mtu.sampling import _scale_set, build_plan, recompute_joints

    plan = build_plan(MODEL)
    with np.load(SAMPLES) as raw:
        scales = raw["scale_factors"]
        draws, inverse = np.unique(scales, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        rows = np.concatenate([np.flatnonzero(inverse == d)[:6] for d in (0, 1)])
        keys = ("coordinates", "scale_factors", "lmt", "line_of_action_by_pair")
        data = {key: raw[key][rows] for key in keys}
        for key in ("muscle_names", "coordinate_names", "scaled_segments",
                    "line_of_action_pairs", "line_of_action_pair_unit"):
            data[key] = raw[key]
    migrated = recompute_joints(MODEL, data, plan, progress=False, live_rows=12)

    crossings = [tuple(c) for c in migrated["joint_crossings"]]
    pairs = [tuple(p) for p in data["line_of_action_pairs"]]
    assert crossings == [(c["muscle"], c["joint"]) for c in joint_crossings(
        pairs, card["topology"], card["muscle_names"])]
    learned = [c for c, p in zip(crossings, migrated["joint_crossing_pair"]) if p < 0]
    values = migrated["line_of_action_by_joint_learned"]

    worst = 0.0
    for d_index in (0, 1):
        model = osim.Model(MODEL)
        state = model.initSystem()
        assert model.scale(state, _scale_set(plan, draws[d_index]), True, -1.0)
        state = model.initSystem()
        frames = joint_frames(model, card["topology"])
        for k in np.flatnonzero(inverse[rows] == d_index)[:3]:
            for name, value in zip(data["coordinate_names"], data["coordinates"][k]):
                model.getCoordinateSet().get(str(name)).setValue(state, float(value), False)
            model.assemble(state)
            model.realizePosition(state)
            for c, (muscle, joint) in enumerate(learned):
                live = _by_joint(model, state, frames, muscle, [joint])[joint]
                worst = max(worst, float(np.abs(live - values[k, c]).max()))
    assert worst < 1e-3, f"migrated crossings differ from a live solve by {worst:.2e}"
