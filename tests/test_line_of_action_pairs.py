"""The line of action per (muscle, body) pair, checked against OpenSim itself.

A muscle loads every body its path touches. At each end of the path that is one segment
end -- a unit vector, the line of action as it was always defined here; on a body the path
passes through it is the path's entry and exit summed, whose magnitude is generally not 1.
`opensim.reference.line_of_action_by_body` computes that from `getPointForceDirections`,
and these tests pin it against the physics rather than against itself:

* a muscle's tension is internal to the model, so rotated back to ground its pairs must
  sum to zero -- the check that catches a missing body, a wrong frame or a flipped sign on
  a pass-through body, none of which a per-pair test could see;
* the sign: soleus pulls the calcaneus up the shank (the same pin ceinms-nn's joint contact
  force uses, so the two repositories cannot drift apart on it);
* gastrocnemius loads the femur and the tibia as well as the calcaneus -- the case the
  per-muscle line of action could not represent, and the reason pairs exist.

Run: pytest tests/test_line_of_action_pairs.py
"""

import numpy as np
import pytest

from _paths import MODEL, have, opensim_or_skip  # noqa: E402

osim = opensim_or_skip()

from cornish_mtu.opensim.reference import line_of_action, line_of_action_by_body  # noqa: E402
from cornish_mtu.sampling import (  # noqa: E402
    _drop_diverged,
    _finalise_pairs,
    _PairRecorder,
    _write_npz_from,
    line_of_action_candidates,
)

pytestmark = pytest.mark.skipif(not have(MODEL),
                                reason="model not fetched -- run cornish-mtu-fetch-model")


@pytest.fixture(scope="module")
def live():
    model = osim.Model(MODEL)
    state = model.initSystem()
    return model, state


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


def _by_body(model, state, muscle):
    path = model.getMuscles().get(muscle).getGeometryPath()
    return line_of_action_by_body(path, state, model.getGround())


def test_every_muscles_pairs_balance_in_ground(live):
    """Tension is internal: what a path pulls on one body it pulls back on another."""
    model, state = live
    bodies = model.getBodySet()
    ground = model.getGround()
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(8):
        _pose(model, state, rng)
        muscles = model.getMuscles()
        for i in range(muscles.getSize()):
            total = np.zeros(3)
            for body, vector in _by_body(model, state, muscles.get(i).getName()).items():
                frame = ground if body == "ground" else bodies.get(body)
                in_ground = frame.expressVectorInGround(state, osim.Vec3(*vector))
                total += [in_ground.get(k) for k in range(3)]
            worst = max(worst, float(np.abs(total).max()))
    assert worst < 1e-9, f"a muscle's pairs do not balance: residual {worst:.2e}"


def test_the_two_ends_are_unit_vectors_and_a_pass_through_body_is_not(live):
    model, state = live
    _pose(model, state)
    pairs = _by_body(model, state, "gasmed_r")
    assert list(pairs) == ["femur_r", "tibia_r", "calcn_r"], (
        "gastrocnemius loads the femur (origin), the tibia (its shank wrap) and the "
        "calcaneus (insertion), in that order along the path")
    assert np.linalg.norm(pairs["femur_r"]) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.norm(pairs["calcn_r"]) == pytest.approx(1.0, abs=1e-12)
    assert 0.05 < np.linalg.norm(pairs["tibia_r"]) < 0.95


def test_soleus_pulls_the_calcaneus_up_the_shank(live):
    """The sign: a pair points the way the muscle's force acts ON that body."""
    model, state = live
    _pose(model, state)
    pairs = _by_body(model, state, "soleus_r")
    assert pairs["calcn_r"][1] > 0.7, "soleus on the calcaneus should point up (+y)"
    assert pairs["tibia_r"][1] < -0.7, "and on the tibia, down toward the heel"


def test_the_last_pair_is_the_per_muscle_line_of_action(live):
    model, state = live
    rng = np.random.default_rng(1)
    _pose(model, state, rng)
    ground = model.getGround()
    muscles = model.getMuscles()
    for i in range(muscles.getSize()):
        path = muscles.get(i).getGeometryPath()
        pairs = line_of_action_by_body(path, state, ground)
        vector, body = line_of_action(path, state, ground)
        assert body == list(pairs)[-1]
        assert np.array_equal(vector, pairs[body])


def test_a_body_only_a_wrap_touches_is_a_candidate(live):
    """recfem_r has no path point on the femur, only `KnExt_at_fem_r`; it still loads it
    whenever the wrap engages, so the femur must be among its candidate bodies."""
    model, _state = live
    pairs, ends = line_of_action_candidates(model, ["recfem_r", "gasmed_r"])
    recfem = {b: e for (m, b), e in zip(pairs, ends) if m == "recfem_r"}
    gasmed = {b: e for (m, b), e in zip(pairs, ends) if m == "gasmed_r"}
    assert recfem == {"pelvis": True, "patella_r": False, "tibia_r": True, "femur_r": False}
    assert gasmed == {"femur_r": True, "calcn_r": True, "tibia_r": False}


# -- settling the pair axis -------------------------------------------------------------


def _recorded(rows):
    """A recorder that has seen `rows`: per row, {muscle: {body: vector}} in path order."""
    pairs = [("m", "a"), ("m", "c"), ("m", "b"), ("m", "never")]
    recorder = _PairRecorder(pairs)
    by_pair = np.zeros((len(rows), len(pairs), 3), dtype=np.float32)
    for k, row in enumerate(rows):
        for muscle, by_body in row.items():
            recorder.record(muscle, by_body, by_pair[k])
    return recorder, by_pair


def test_a_path_end_with_no_force_is_a_failed_solve_and_becomes_nan():
    x, half = np.array([1.0, 0, 0]), np.array([0, 0.5, 0])
    rows = [{"m": {"a": x, "b": half, "c": -x}},
            {"m": {"a": np.zeros(3), "b": half, "c": -x}}]      # a: an end, but no force
    recorder, by_pair = _recorded(rows)
    out = _finalise_pairs(by_pair, recorder, ends=[True, True, False, False],
                          muscle_names=["m"])
    pairs = [tuple(p) for p in out["line_of_action_pairs"]]
    a = pairs.index(("m", "a"))
    assert np.isnan(out["line_of_action_by_pair"][1, a]).all()
    assert np.isfinite(out["line_of_action_by_pair"][0, a]).all()


def test_pairs_are_ordered_along_the_path_and_the_unreached_are_dropped():
    x, half = np.array([1.0, 0, 0]), np.array([0, 0.5, 0])
    rows = [{"m": {"a": x, "b": half, "c": -x}}] * 3
    recorder, by_pair = _recorded(rows)
    out = _finalise_pairs(by_pair, recorder, ends=[True, True, False, False],
                          muscle_names=["m"])
    assert [tuple(p) for p in out["line_of_action_pairs"]] == [("m", "a"), ("m", "b"),
                                                                ("m", "c")]
    assert list(out["line_of_action_pair_unit"]) == [True, False, True]
    assert list(out["line_of_action_frame"]) == ["c"]


def test_a_path_that_ends_on_different_bodies_is_refused():
    x = np.array([1.0, 0, 0])
    rows = [{"m": {"a": x, "c": -x}}, {"m": {"a": x, "b": -x}}]
    recorder, by_pair = _recorded(rows)
    with pytest.raises(RuntimeError, match="ends on different bodies"):
        _finalise_pairs(by_pair, recorder, ends=[True, True, True, False],
                        muscle_names=["m"])


def test_a_pose_whose_wrap_solved_differently_keeps_no_line_of_action():
    """Re-posing found an ellipsoid wrap on another branch at isolated arm26 poses (one
    14 mm off). The line of action there belongs to a different path than the stored
    length and moment arm, so it is dropped -- that muscle, that pose, nothing else."""
    pairs = [("m0", "a"), ("m0", "b"), ("m1", "a")]
    stored = np.full((5000, 2), 0.3)
    lengths = stored.copy()
    lengths[7, 0] += 0.014
    by_pair = np.ones((5000, 3, 3), dtype=np.float32)
    _drop_diverged(by_pair, lengths, stored, pairs, ["m0", "m1"])
    assert np.isnan(by_pair[7, :2]).all()
    assert np.isfinite(by_pair[7, 2]).all()
    assert np.isfinite(np.delete(by_pair, 7, axis=0)).all()


def test_widespread_divergence_is_refused_as_the_wrong_anthropometry():
    pairs = [("m0", "a")]
    stored = np.full((100, 1), 0.3)
    by_pair = np.ones((100, 1, 3), dtype=np.float32)
    with pytest.raises(RuntimeError, match="scaling or the model"):
        _drop_diverged(by_pair, stored * 1.05, stored, pairs, ["m0"])


def test_the_last_body_is_the_one_the_path_ends_on_even_after_a_detour(monkeypatch):
    """LaiUhlrich2022's gracilis has two points on `dummyTibia` and, at some poses, a wrap
    on `tibia` between them: pelvis, dummyTibia, tibia, dummyTibia. Ordered by first
    appearance the last body would be the tibia; the path ends on dummyTibia. Scripted
    here, since the pose depends on the secondary knee coordinates."""
    from types import SimpleNamespace

    import cornish_mtu.opensim.reference as reference

    class Frame:
        def __init__(self, name):
            self.name = name

        def findBaseFrame(self):
            return self

        def getName(self):
            return self.name

    class Vector:
        def __init__(self, *xyz):
            self.xyz = xyz

        def get(self, i):
            return self.xyz[i]

    def entry(body, xyz):
        return SimpleNamespace(direction=lambda: Vector(*xyz), frame=lambda: Frame(body))

    route = [entry("pelvis", (0, -1, 0)), entry("dummyTibia", (0, 1, 0)),
             entry("tibia", (0, 0, 0)), entry("tibia", (1, 0, 0)),
             entry("dummyTibia", (-1, 0, 0))]

    class Directions(list):
        def getSize(self):
            return len(self)

        def get(self, i):
            return self[i]

    fake = SimpleNamespace(ArrayPointForceDirection=Directions, Vec3=Vector)
    monkeypatch.setattr(reference, "osim", fake)
    path = SimpleNamespace(getPointForceDirections=lambda _state, out: out.extend(route))
    ground = SimpleNamespace(expressVectorInAnotherFrame=lambda _s, v, _f: v)

    by_body = reference.line_of_action_by_body(path, None, ground)
    assert list(by_body) == ["pelvis", "tibia", "dummyTibia"]
    assert np.allclose(by_body["dummyTibia"], [-1, 1, 0])     # both of its segment ends
    assert reference.line_of_action(path, None, ground)[1] == "dummyTibia"


def test_the_migration_writes_a_dataset_np_load_reads_back_unchanged(tmp_path):
    """The migration streams its output array by array instead of `np.savez_compressed`
    (a dataset can be several GB). It must still be an ordinary `.npz`: untouched arrays
    byte-identical, replaced ones replaced, dropped ones gone, nothing left half-written."""
    rng = np.random.default_rng(0)
    source = tmp_path / "samples.npz"
    original = {"lmt": rng.random((50, 4)).astype(np.float32),
                "moment_arms": rng.random((50, 4, 3)).astype(np.float32),
                "line_of_action": rng.random((50, 4, 3)).astype(np.float32),
                "line_of_action_frame": np.array(["a", "b", "c", "d"]),
                "model_sha256": np.array("abc")}
    np.savez_compressed(source, **original)
    replace = {"line_of_action_frame": np.array(["w", "x", "y", "z"]),
               "line_of_action_by_pair": rng.random((50, 7, 3)).astype(np.float32)}
    with np.load(source) as raw:
        _write_npz_from(str(source), raw, replace, drop={"line_of_action"})

    with np.load(source) as back:
        assert set(back.files) == {"lmt", "moment_arms", "line_of_action_frame",
                                   "model_sha256", "line_of_action_by_pair"}
        for key in ("lmt", "moment_arms", "model_sha256"):
            assert np.array_equal(back[key], original[key])
        for key, value in replace.items():
            assert np.array_equal(back[key], value)
    assert not list(tmp_path.glob("*.partial*"))
