"""Classify musculotendon path transitions before deciding to resample.

The plan's original instruction was to sample densely near wrapping transitions.
That was corrected (user, 2026-07-21): OpenSim's wrapping discontinuities are
substantially *artefacts* of its wrapping algorithm, not physiology -- a muscle
path does not physically teleport -- and section 2.2 wants the surrogate to
smooth them. Densifying there trains the network to reproduce an error with
greater fidelity, which for a platform that integrates forward is worse than
smoothing: a faithfully-learned kink is a non-physical impulse in the actuator.

So the rule is audit first, resample only what the audit justifies:

* a **C0 jump** -- `lmt` itself stepping -- is almost certainly an artefact, and
  the surrogate should be allowed to smooth straight through it;
* a **C1 kink** -- the slope breaking while length stays continuous -- is a wrap
  engaging or disengaging, which is real geometry;
* **neither** means the path is smooth there and any surrogate error is a
  coverage or capacity problem, not a smoothness one.

That third case is the one that matters in practice. Run on this model, the two
worst-fitting muscles land on opposite sides of it -- see
`validation/test_wrap_audit.py`.
"""

from __future__ import annotations

import numpy as np


def sweep_path_length(model, state, muscle_name, coordinate_name, samples=2000):
    """`lmt` along one coordinate's full range, everything else at default."""
    muscle = model.getMuscles().get(muscle_name)
    coordinate = model.getCoordinateSet().get(coordinate_name)
    lo, hi = coordinate.getRangeMin(), coordinate.getRangeMax()
    q = np.linspace(lo, hi, samples)
    length = np.empty(samples)
    for i, value in enumerate(q):
        coordinate.setValue(state, float(value), False)
        model.assemble(state)
        model.realizePosition(state)
        length[i] = muscle.getGeometryPath().getLength(state)
    return q, length


def classify_transitions(q, length, jump_factor=20.0, kink_factor=20.0):
    """Locate C0 jumps and C1 kinks in a swept path length.

    Both tests are relative to the *median* step rather than an absolute
    threshold, because path lengths differ by an order of magnitude between
    muscles and a fixed threshold would flag the long ones and miss the short.
    """
    steps = np.abs(np.diff(length))
    median_step = float(np.median(steps))
    jumps = (np.where(steps > jump_factor * median_step)[0]
             if median_step > 0 else np.array([], dtype=int))

    slope = np.gradient(length, q)
    slope_steps = np.abs(np.diff(slope))
    median_slope_step = float(np.median(slope_steps))
    kinks = (np.where(slope_steps > kink_factor * median_slope_step)[0]
             if median_slope_step > 0 else np.array([], dtype=int))

    return {
        "c0_jumps": jumps,
        "c1_kinks": kinks,
        "worst_step_ratio": float(steps.max() / median_step) if median_step > 0 else 0.0,
        "smooth": len(jumps) == 0 and len(kinks) == 0,
    }


def error_concentration(errors, coordinates, decile=90.0):
    """Where in the input space a muscle's surrogate error lives.

    A ratio near 2-3 between the 95th percentile and the median is what uniform
    error looks like. Much higher means the error is concentrated, and the mean
    coordinate values of the worst decile say where -- which distinguishes "the
    network is too small" from "this region was barely sampled".
    """
    errors = np.asarray(errors)
    coordinates = np.asarray(coordinates)
    worst = errors > np.percentile(errors, decile)
    return {
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "max": float(errors.max()),
        "concentration": float(np.percentile(errors, 95) / np.median(errors)),
        "worst_decile_mean": coordinates[worst].mean(axis=0),
        "overall_mean": coordinates.mean(axis=0),
    }
