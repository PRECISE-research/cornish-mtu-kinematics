"""Is the musculotendon training data correct before we learn from it?

The surrogate can only be as good as its targets, and a systematic error here
would be learned faithfully and then be invisible: the network would reproduce
OpenSim's numbers as we recorded them, not as OpenSim produces them. So the
sampled data is checked against OpenSim directly, including the consistency
between moment arm and length that Group C2 exists for.

Deliberately small samples: this is checking correctness, not coverage.

Run: pytest tests/test_sampling.py
"""

import os

import numpy as np
import pytest

# Skips this module when OpenSim is absent, rather than failing collection --
# see `opensim_or_skip`.
from _paths import opensim_or_skip  # noqa: E402

osim = opensim_or_skip()

from cornish_mtu.sampling import build_plan, latin_hypercube, sample
from tolerances import (
    C_MOMENT_ARM_FD_NO_WRAP,
    C_MOMENT_ARM_FD_STEP,
    C_MOMENT_ARM_FD_WRAP,
)

from _paths import MODEL, have  # noqa: E402
pytestmark = pytest.mark.skipif(
    not have(MODEL),
    reason="model not fetched -- run cornish-mtu-fetch-model",
)


@pytest.fixture(scope="module")
def plan():
    return build_plan(MODEL)


@pytest.fixture(scope="module")
def live_model():
    """One OpenSim model for the whole module.

    build_plan() costs roughly 9000 pose realizations because it measures which
    coordinates each muscle spans; calling it per test dominated the runtime.
    """
    model = osim.Model(MODEL)
    state = model.initSystem()
    return model, state


@pytest.fixture(scope="module")
def data(plan):
    return sample(MODEL, n_poses=12, n_scales=2, seed=7, plan=plan)


# -- the sampling design ----------------------------------------------------


def test_latin_hypercube_is_stratified():
    """One sample per stratum per dimension -- the property that buys coverage."""
    n = 40
    bounds = [(-1.0, 1.0), (0.0, 5.0)]
    draws = latin_hypercube(n, bounds, seed=3)
    assert draws.shape == (n, 2)
    for j, (lo, hi) in enumerate(bounds):
        assert draws[:, j].min() >= lo and draws[:, j].max() <= hi
        strata = np.floor((draws[:, j] - lo) / (hi - lo) * n).astype(int)
        assert len(set(strata)) == n, "a stratum was used twice"


def test_scale_segments_this_model_does_not_have_are_reported(capsys):
    """A requested segment that does not exist must be announced, not dropped in silence.

    The default segment set is named for a lower-limb model, so pointing the sampler at
    any other one matched nothing and produced a SCALE-FREE plan -- which samples,
    trains and validates perfectly well, and whose scale-factor inputs simply do
    nothing. That is only discoverable long after the hours of sampling are spent, so
    the warning is the whole defence and is asserted here.
    """
    plan = build_plan(MODEL, scaled_segments=["no_such_bone", "also_not_a_bone"])
    captured = capsys.readouterr().out

    assert plan.scaled_segments == [], "the fake segments should not have survived"
    assert "WARNING" in captured and "SCALE-FREE" in captured, captured


def test_a_partially_matching_scale_set_keeps_what_exists_and_says_what_it_dropped(capsys):
    """The half-right case: real segments are kept, the missing ones are counted."""
    plan = build_plan(MODEL, scaled_segments=["femur_r", "no_such_bone"])
    captured = capsys.readouterr().out

    assert plan.scaled_segments == ["femur_r"]
    assert "WARNING" in captured and "1 of 2" in captured, captured


def test_plan_excludes_coordinates_the_model_controls(plan):
    """Locked and constraint-driven coordinates must not be sampled.

    Sampling them would generate poses OpenSim cannot reach, and the surrogate
    would learn to interpolate between impossible configurations.
    """
    names = set(plan.coordinate_names)
    for locked in ("subtalar_angle_r", "mtp_angle_r", "wrist_flex_l"):
        assert locked not in names
    for driven in ("knee_angle_r_beta", "knee_angle_l_beta"):
        assert driven not in names
    assert "knee_angle_r" in names and "hip_flexion_r" in names


def test_spanned_coordinates_are_measured_not_guessed(plan):
    """Anatomy sanity: a knee extensor spans the knee, not the wrist."""
    quad = plan.spanned["recfem_r"]
    assert "knee_angle_r" in quad
    assert "hip_flexion_r" in quad, "rectus femoris is biarticular"
    assert not any("elbow" in c or "wrist" in c for c in quad)

    soleus = plan.spanned["soleus_r"]
    assert "ankle_angle_r" in soleus
    assert "hip_flexion_r" not in soleus, "soleus does not cross the hip"

    # Every muscle must span something, or it would be an unlearnable constant.
    assert all(len(v) >= 1 for v in plan.spanned.values())


# -- the sampled values -----------------------------------------------------


def test_lengths_are_physically_plausible(data):
    lmt = data["lmt"]
    assert np.all(np.isfinite(lmt))
    assert np.all(lmt > 0.01), "a musculotendon length under 1 cm is not credible"
    assert np.all(lmt < 1.2), "over 1.2 m is not credible for this model"


def test_moment_arms_are_zero_exactly_where_unspanned(data):
    """The dense array must not imply dependencies that were never sampled."""
    mask = data["spanned_mask"]
    r = data["moment_arms"]
    unspanned = r[:, ~mask]
    assert np.all(unspanned == 0.0)
    spanned = r[:, mask]
    assert np.any(np.abs(spanned) > 1e-4), "no spanned moment arm is non-zero"
    assert np.all(np.abs(spanned) < 0.25), "a moment arm over 25 cm is not credible"


def test_line_of_action_pairs_are_unit_at_path_ends_and_resultants_between(data):
    """Path ends are directions; a body the path passes through carries a resultant."""
    norms = np.linalg.norm(data["line_of_action_by_pair"], axis=2)
    unit = data["line_of_action_pair_unit"]
    assert np.all(np.isfinite(norms))
    assert np.allclose(norms[:, unit], 1.0, atol=1e-5), "a path end is not normalised"
    assert (~unit).any(), "no pass-through body at all -- the patella alone should be one"
    assert not np.allclose(norms[:, ~unit], 1.0, atol=1e-3)


def test_every_muscle_ends_on_one_recorded_body(data):
    pairs = {tuple(p) for p in data["line_of_action_pairs"]}
    frames = [str(b) for b in data["line_of_action_frame"]]
    assert len(frames) == len(data["muscle_names"])
    for muscle, body in zip(data["muscle_names"], frames):
        assert (str(muscle), body) in pairs
    gasmed = [str(b) for m, b in data["line_of_action_pairs"] if m == "gasmed_r"]
    assert gasmed[0] == "femur_r" and gasmed[-1] == "calcn_r"


def test_joint_crossings_are_the_ones_the_pairs_imply(data):
    """Every (muscle, joint) the sampled pairs cross is present, in order; a crossing one
    pair serves is not stored again; a learned one that is flagged unit is unit."""
    import json

    from cornish_mtu.topology import joint_crossings

    topology = json.loads(str(data["topology"]))
    pairs = [tuple(p) for p in data["line_of_action_pairs"]]
    expected = joint_crossings(pairs, topology, [str(m) for m in data["muscle_names"]])
    assert [tuple(c) for c in data["joint_crossings"]] == \
        [(c["muscle"], c["joint"]) for c in expected]
    source = data["joint_crossing_pair"]
    assert list(source) == [-1 if c["pair"] is None else c["pair"] for c in expected]
    learned = data["line_of_action_by_joint_learned"]
    assert learned.shape == (len(data["lmt"]), int((source < 0).sum()), 3)
    unit = np.asarray(data["joint_crossing_unit"])[source < 0]
    assert unit.any(), "a single segment across a joint is a unit vector"
    norms = np.linalg.norm(learned, axis=-1)
    assert np.allclose(norms[:, unit], 1.0, atol=1e-5)


def test_samples_actually_vary(data):
    """Guards a dataset of identical rows, which would train perfectly and mean nothing."""
    assert data["coordinates"].std(axis=0).min() > 1e-3
    assert data["lmt"].std(axis=0).max() > 1e-3
    assert data["scale_factors"].std(axis=0).min() > 1e-3


def test_provenance_travels_with_the_data(data):
    """A dataset that outlives its model is a silent correctness hazard."""
    assert str(data["model_sha256"]) == (
        "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4"
    )
    assert "4.5.2" in str(data["opensim_version"])


# -- Group C2: is the recorded moment arm the derivative of the length? -----


def _moment_arm_vs_gradient(model, state, plan, wrapping: bool):
    """Compare OpenSim's analytic moment arm with a difference of its own length.

    The step size is the subtle part and is documented in tolerances: OpenSim's
    path length has enough roundoff that a small step measures the difference
    method rather than the model. At 1e-4 a clean non-wrapping muscle looks like
    it disagrees by 7.5e-03 relative; at 1e-3 the same case is 6.5e-04, and the
    error keeps falling with larger steps. An earlier version of this test used
    1e-4 and concluded several non-wrapping muscles were inconsistent, which was
    an artefact.
    """
    # Reset every coordinate first. The model fixture is module-scoped and this
    # helper moves coordinates, so without this the operating point would depend
    # on which test ran before -- making the result order-dependent, which cost
    # an afternoon when a measured 9.4e-06 reappeared as 6.7e-05 inside the suite.
    coordinates = model.getCoordinateSet()
    for i in range(coordinates.getSize()):
        coordinate = coordinates.get(i)
        if not coordinate.get_locked():
            coordinate.setValue(state, coordinate.getDefaultValue(), False)
    model.assemble(state)
    model.realizePosition(state)

    h = float(C_MOMENT_ARM_FD_STEP)
    worst = 0.0
    worst_case = None
    checked = 0

    for muscle_name in plan.muscle_names:
        path = model.getMuscles().get(muscle_name).getGeometryPath()
        if (path.getWrapSet().getSize() > 0) != wrapping:
            continue
        for coord_name in plan.spanned[muscle_name][:3]:
            coord = model.getCoordinateSet().get(coord_name)
            lo, hi = coord.getRangeMin(), coord.getRangeMax()
            for fraction in (0.35, 0.65):
                q = lo + fraction * (hi - lo)
                if q - h < lo or q + h > hi:
                    continue

                coord.setValue(state, float(q), True)
                model.realizePosition(state)
                reported = path.computeMomentArm(state, coord)

                coord.setValue(state, float(q + h), True)
                model.realizePosition(state)
                length_plus = path.getLength(state)

                coord.setValue(state, float(q - h), True)
                model.realizePosition(state)
                length_minus = path.getLength(state)

                gradient = -(length_plus - length_minus) / (2 * h)
                difference = abs(reported - gradient)
                checked += 1
                if difference > worst:
                    worst = difference
                    worst_case = (muscle_name, coord_name, round(float(q), 4),
                                  reported, gradient)
            coord.setValue(state, coord.getDefaultValue(), True)
            model.realizePosition(state)
    return worst, worst_case, checked


def test_c2_no_wrapping_means_moment_arm_is_the_length_gradient(plan, live_model):
    """Without wrapping the two must agree, so this is the defect detector.

    A muscle with no wrap object has a path that is a smooth function of the
    coordinates, so OpenSim's analytic Jacobian and a difference of its own
    length are computing the same quantity. Measured max 6.70e-05 m across 156
    cases (worst: bflh_r about hip flexion).
    """
    model, state = live_model
    worst, worst_case, checked = _moment_arm_vs_gradient(model, state, plan, wrapping=False)

    assert checked > 100, f"only {checked} non-wrapping cases checked"
    assert worst < float(C_MOMENT_ARM_FD_NO_WRAP), (
        f"non-wrapping muscles disagree by {worst:.3e} m at {worst_case}; with no "
        "wrap object this cannot be explained by path non-smoothness"
    )


def test_c2_wrapping_disagrees_more_but_within_the_plan_floor(plan, live_model):
    """With wrapping the two genuinely differ, and by how much matters for D5.

    Wrapping makes the path length only piecewise smooth, so the analytic moment
    arm and a difference of the length are not obliged to agree. Measured max
    4.94e-04 m across 220 cases (worst: addmagProx_l about hip adduction) --
    about 7x the non-wrapping maximum, and inside plan C1's 1 mm floor.

    The consequence is the reason D5 derives r by autodiff rather than fitting a
    second head: OpenSim's own r and lmt are mutually inconsistent at this level
    for wrapping muscles, so a surrogate fitting both independently would inherit
    that inconsistency, and no training penalty can remove an inconsistency that
    is present in the targets.
    """
    model, state = live_model
    worst, worst_case, checked = _moment_arm_vs_gradient(model, state, plan, wrapping=True)

    assert checked > 150, f"only {checked} wrapping cases checked"
    assert worst < float(C_MOMENT_ARM_FD_WRAP), (
        f"wrapping disagreement {worst:.3e} m at {worst_case} exceeds plan C1's "
        "1 mm floor, which would no longer be explainable by wrapping"
    )

    no_wrap_worst, _, _ = _moment_arm_vs_gradient(model, state, plan, wrapping=False)
    assert worst > no_wrap_worst, (
        "wrapping muscles no longer disagree more than non-wrapping ones; if that "
        "is genuine, D5's rationale for deriving r by autodiff should be revisited"
    )


def test_c3_coupled_knee_moment_arm_accounts_for_coupling(live_model):
    """A muscle crossing the knee sees the coupled motion, not just the hinge.

    walker_knee drives four axes from knee_angle, so the length gradient about
    knee_angle includes those. If the moment arm ignored them it would be a
    hinge's answer to a coupled joint's question.
    """
    model, state = live_model
    coord = model.getCoordinateSet().get("knee_angle_r")
    path = model.getMuscles().get("vasint_r").getGeometryPath()

    arms = []
    for q in np.linspace(0.2, 1.8, 9):
        coord.setValue(state, float(q), True)
        model.assemble(state)
        model.realizePosition(state)
        arms.append(path.computeMomentArm(state, coord))

    arms = np.array(arms)
    assert np.all(np.abs(arms) > 1e-3), "vasti should always have a knee moment arm"
    # A pure hinge would give a nearly constant arm; the coupled knee does not.
    assert arms.std() / np.abs(arms).mean() > 0.02, (
        "knee moment arm is suspiciously constant across flexion, which would "
        "suggest the coupled translations are not being felt"
    )
