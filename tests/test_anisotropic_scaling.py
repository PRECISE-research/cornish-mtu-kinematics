"""Per-axis scale factors, and the OpenSim behaviour that constrains how they are applied.

A segment written `pelvis:xyz` becomes three surrogate inputs, `pelvis_x`, `pelvis_y` and
`pelvis_z`, each driving one axis of the same body. The pelvis is the case that motivates
it: its width, height and depth vary independently between people, and it carries ten wrap
cylinders (gluteus maximus, psoas and iliacus at the brim) that put its shape straight into
the hip muscles' moment arms.

Two measured facts shape the implementation and are pinned here:

* **OpenSim keeps the FIRST `Scale` entry for a body and ignores later ones.** Appending
  (2,1,1) then (1,3,4) applies (2,1,1). So per-axis factors must be aggregated into one
  `Vec3` per body; emitting one entry per axis would apply the first axis and silently
  leave the other two at 1.0.
* **The three axes are not interchangeable.** Scaling the pelvis 20% on each axis in turn
  moves `psoas_r` by 6.6, 24.9 and 1.9 mm, and `bflh_r` changes sign between them. An
  isotropic factor conflates all of that.
"""

import glob
import os

import numpy as np
import pytest

# Skips this module when OpenSim is absent, rather than failing collection --
# see `opensim_or_skip`.
from _paths import opensim_or_skip  # noqa: E402

opensim_or_skip()

from cornish_mtu.sampling import (  # noqa: E402
    AXES,
    normalise_scale_groups,
    parse_scale_groups,
    split_axis_entries,
)

MODEL = glob.glob(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "rajagopal2016", "*.osim"))


# -- expansion, engine-free -------------------------------------------------


def test_an_axis_suffix_becomes_one_input_per_axis():
    groups, axes = split_axis_entries(normalise_scale_groups(["pelvis:xyz", "femur_r"]))

    assert list(groups) == ["pelvis_x", "pelvis_y", "pelvis_z", "femur_r"]
    assert axes == {"pelvis_x": "x", "pelvis_y": "y", "pelvis_z": "z", "femur_r": AXES}
    # Every expanded entry drives the same body, and the suffix is not part of it.
    assert groups["pelvis_x"] == groups["pelvis_y"] == groups["pelvis_z"] == ["pelvis"]


@pytest.mark.parametrize("parse", [
    lambda spec: normalise_scale_groups([spec]),
    lambda spec: parse_scale_groups(spec),
])
def test_the_axis_suffix_is_stripped_from_the_body_name(parse):
    """The bug this caught: `pelvis:xyz` was looked up as a BODY called `pelvis:xyz`.

    No such body exists, so all three entries were dropped and the model silently sampled
    with an unscaled pelvis. It surfaced only as a "segments do not exist" warning, which
    reads like a typo in the spec rather than a parsing fault.

    **Parametrised over BOTH parse paths, because the first version of this test covered
    only `normalise_scale_groups` and the CLI does not use it.** `parse_scale_groups` had
    the same defect, unfixed, and the green test read as though the case were covered --
    so `cornish-mtu-add-model --scaled-segments "pelvis:xyz,..."` went on dropping the
    pelvis. It cost a 120,000-pose gait2392 sampling run, which had to be discarded and
    repeated. A test passes only for the entry point it calls.
    """
    assert parse("pelvis:xyz") == {"pelvis:xyz": ["pelvis"]}


def test_a_subset_of_axes_is_allowed():
    groups, axes = split_axis_entries(normalise_scale_groups(["pelvis:xy"]))
    assert list(groups) == ["pelvis_x", "pelvis_y"]
    assert axes["pelvis_y"] == "y"


def test_a_group_can_also_be_anisotropic():
    """Axis expansion and body grouping are independent and compose."""
    groups, axes = split_axis_entries({"torso:xz": ["torso", "head"]})
    assert groups == {"torso_x": ["torso", "head"], "torso_z": ["torso", "head"]}
    assert axes == {"torso_x": "x", "torso_z": "z"}


@pytest.mark.parametrize("spec", ["pelvis:", "pelvis:w", "pelvis:xx", "pelvis:XYZW"])
def test_a_malformed_axis_spec_is_refused(spec):
    """Silently ignoring an unknown axis would scale nothing and look like it worked."""
    with pytest.raises(ValueError, match="axes|repeated"):
        split_axis_entries(normalise_scale_groups([spec]))


# -- application, needs OpenSim ---------------------------------------------

needs_model = pytest.mark.skipif(not MODEL, reason="rajagopal2016 .osim not fetched")


@needs_model
def test_one_scale_entry_per_body_carrying_all_three_axes():
    """The composition trap: OpenSim ignores a second entry for the same body."""
    from cornish_mtu.sampling import _scale_set, build_plan

    plan = build_plan(MODEL[0])
    factors = np.ones(len(plan.scaled_segments))
    for name, value in (("pelvis_x", 1.30), ("pelvis_y", 1.00), ("pelvis_z", 0.80)):
        factors[plan.scaled_segments.index(name)] = value

    scales = _scale_set(plan, factors)
    pelvis = [scales.get(i) for i in range(scales.getSize())
              if scales.get(i).getSegmentName() == "pelvis"]

    assert len(pelvis) == 1, (
        f"{len(pelvis)} Scale entries for the pelvis; OpenSim applies only the first, so "
        "the later axes would be silently discarded")
    vec = pelvis[0].getScaleFactors()
    assert (vec.get(0), vec.get(1), vec.get(2)) == pytest.approx((1.30, 1.00, 0.80))


@needs_model
def test_opensim_applies_only_the_first_scale_entry_for_a_body():
    """The upstream behaviour the aggregation exists for.

    Pinned so that if a future OpenSim composes entries instead, this fails and the
    aggregation can be reconsidered rather than left as unexplained caution.
    """
    from cornish_mtu.opensim.env import osim

    def pelvis_point(model):
        state = model.initSystem()
        for i in range(model.getMuscles().getSize()):
            path = model.getMuscles().get(i).getGeometryPath()
            points = path.getPathPointSet()
            for j in range(points.getSize()):
                point = points.get(j)
                if point.getParentFrame().getName() == "pelvis":
                    location = point.getLocation(state)
                    return np.array([location.get(k) for k in range(3)])
        raise AssertionError("no pelvis-attached path point found")

    base = pelvis_point(osim.Model(MODEL[0]))

    model = osim.Model(MODEL[0])
    state = model.initSystem()
    scales = osim.ScaleSet()
    for factors in ((2.0, 1.0, 1.0), (1.0, 3.0, 4.0)):
        entry = osim.Scale()
        entry.setSegmentName("pelvis")
        entry.setScaleFactors(osim.Vec3(*factors))
        entry.setApply(True)
        scales.cloneAndAppend(entry)
    model.scale(state, scales, True, -1.0)

    ratio = pelvis_point(model) / base
    assert ratio == pytest.approx([2.0, 1.0, 1.0], abs=1e-3), (
        f"two entries composed to {ratio}; OpenSim used to keep only the first, and the "
        "per-body aggregation in _scale_set assumes that")


@needs_model
def test_the_three_pelvis_axes_move_the_muscles_differently():
    """Without this the extra inputs would be dimensions the network cannot use.

    Measured: a 20% pelvis stretch moves psoas_r by 6.6 mm on x, 24.9 mm on y and 1.9 mm
    on z, and bflh_r changes sign between axes.
    """
    from cornish_mtu.opensim.env import osim
    from cornish_mtu.sampling import _scale_set, build_plan

    plan = build_plan(MODEL[0])

    def lengths(factors):
        model = osim.Model(MODEL[0])
        state = model.initSystem()
        model.scale(state, _scale_set(plan, factors), True, -1.0)
        state = model.initSystem()
        model.realizePosition(state)
        muscles = model.getMuscles()
        return {muscles.get(i).getName():
                muscles.get(i).getGeometryPath().getLength(state)
                for i in range(muscles.getSize())}

    base = lengths(np.ones(len(plan.scaled_segments)))
    moved = {}
    for axis in AXES:
        factors = np.ones(len(plan.scaled_segments))
        factors[plan.scaled_segments.index(f"pelvis_{axis}")] = 1.20
        after = lengths(factors)
        moved[axis] = {name: (after[name] - base[name]) * 1000.0 for name in base}

    # A hip muscle must respond, and respond differently, on the three axes.
    psoas = [moved[axis]["psoas_r"] for axis in AXES]
    assert max(psoas) - min(psoas) > 5.0, (
        f"psoas_r moved {psoas} mm across the three axes; an isotropic factor would "
        "capture this just as well")

    differing = sum(
        1 for name in base
        if max(abs(moved[a][name]) for a in AXES)
        - min(abs(moved[a][name]) for a in AXES) > 1.0)
    assert differing >= 20, (
        f"only {differing} muscles distinguish the pelvis axes by >1 mm; the extra "
        "inputs are not earning their dimensions")

    # And a distal muscle must not respond to the pelvis at all, on any axis.
    assert all(abs(moved[a]["gasmed_r"]) < 0.05 for a in AXES)
