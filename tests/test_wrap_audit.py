"""The wrap-transition audit that gates any resampling decision.

B1, C1 and Group H's two per-muscle xfails all trace to the same handful of
wrapping muscles. The obvious fix -- sample densely at wrap transitions -- was
ruled out on principle (those discontinuities are OpenSim artefacts and the
surrogate is supposed to smooth them). These tests establish what the actual
cause is, by measurement, so the next attempt does not start by resampling
something that would not help.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

# Skips this module when OpenSim is absent, rather than failing collection --
# see `opensim_or_skip`.
from _paths import opensim_or_skip  # noqa: E402

osim = opensim_or_skip()

from cornish_mtu.wrap_audit import (  # noqa: E402
    classify_transitions, error_concentration, sweep_path_length)

from _paths import MODEL, SURROGATE, have  # noqa: E402
from _paths import SAMPLES as DATASET, have  # noqa: E402
pytestmark = pytest.mark.skipif(
    not have(MODEL),
    reason="model not fetched -- run cornish-mtu-fetch-model",
)


@pytest.fixture(scope="module")
def live():
    model = osim.Model(MODEL)
    state = model.initSystem()
    return model, state


def test_the_worst_fitting_muscle_has_no_path_discontinuity(live):
    """glmax1 is the worst-fitting muscle and its path is SMOOTH.

    This is the audit's load-bearing result. It disproves the natural assumption
    -- that the worst-fitting muscles are the ones whose paths kink -- and so
    rules out resampling wrap transitions as the fix for them. Sweeping both hip
    coordinates at 2000 points finds no jump in length and no break in slope.
    """
    model, state = live
    for coordinate in ("hip_flexion_r", "hip_adduction_r"):
        q, length = sweep_path_length(model, state, "glmax1_r", coordinate)
        found = classify_transitions(q, length)
        assert found["smooth"], (
            f"glmax1_r vs {coordinate}: {len(found['c0_jumps'])} jumps and "
            f"{len(found['c1_kinks'])} kinks -- if this now fails, the audit's "
            f"conclusion changes and resampling becomes worth reconsidering"
        )


def test_a_wrapping_muscle_that_does_kink_is_detected(live):
    """Control: the classifier must find a real transition where one exists.

    Without this, the test above could be passing because the classifier never
    fires, rather than because glmax1's path is smooth.
    """
    model, state = live
    q, length = sweep_path_length(model, state, "gasmed_r", "knee_angle_r")
    found = classify_transitions(q, length)
    assert len(found["c1_kinks"]) > 0, (
        "gasmed_r wraps over the femoral condyles and its slope should break "
        "somewhere across the knee's range; a classifier that finds nothing "
        "here cannot be trusted to have found nothing for glmax1"
    )
    assert len(found["c0_jumps"]) == 0, (
        "a C0 jump would mean the path length itself steps, which is an OpenSim "
        "wrapping artefact rather than geometry -- worth knowing about"
    )


@pytest.mark.skipif(not have(SURROGATE, DATASET),
                    reason="surrogate or dataset not built")
def test_the_error_is_concentrated_where_sampling_is_thin():
    """glmax1's error lives at deep hip flexion, not spread across the range.

    Concentration is what separates a coverage problem from a capacity one. A
    p95/median around 2-3 is uniform error, which would point at the network
    being too small. Measured here it is ~12, and the worst decile sits at high
    hip flexion -- the corner of the range a Latin hypercube covers most thinly.

    So the indicated fix is denser coverage of the flexion extreme, which is a
    legitimate resampling: it adds samples where the function is smooth but
    sparsely observed, NOT at a discontinuity we want smoothed over.
    """
    import torch

    from cornish_mtu.surrogate import load, load_dataset

    net = load(SURROGATE).double()
    blob = torch.load(SURROGATE, map_location="cpu", weights_only=False)
    names = [str(m) for m in blob["muscle_names"]]
    data = load_dataset(DATASET)

    order = [list(data["coordinate_names"]).index(c) for c in blob["coordinate_names"]]
    q = torch.tensor(data["coordinates"][:6000][:, order], dtype=torch.float64)
    scales = torch.tensor(data["scale_factors"][:6000], dtype=torch.float64)
    truth = torch.tensor(data["lmt"][:6000], dtype=torch.float64)
    with torch.no_grad():
        predicted = net(q, scales)[0]

    index = names.index("glmax1_r")
    errors = (predicted - truth).abs()[:, index].numpy()

    group = next(g for g, (_c, ms) in enumerate(blob["groups"]) if "glmax1_r" in ms)
    group_coords = blob["groups"][group][0]
    columns = [list(blob["coordinate_names"]).index(c) for c in group_coords]
    summary = error_concentration(errors, q[:, columns].numpy())

    assert summary["concentration"] > 6.0, (
        f"glmax1_r's error is only {summary['concentration']:.1f}x concentrated; "
        f"if it has become uniform the diagnosis changes from coverage to capacity"
    )
    flexion = group_coords.index("hip_flexion_r")
    assert (summary["worst_decile_mean"][flexion]
            > summary["overall_mean"][flexion] + 0.3), (
        "the worst errors no longer sit at high hip flexion, so the coverage "
        "argument for where to resample no longer holds"
    )
