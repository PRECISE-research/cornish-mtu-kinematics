"""The fused real-time evaluator must be the same model, only faster.

`RealtimeEvaluator` pads every muscle group's weights to a common shape and stacks them,
so one frame is a handful of batched matmuls instead of one set of framework calls per
group. That is a re-layout of trained weights, and a re-layout is precisely the kind of
change that produces smooth, plausible, wrong numbers: nothing raises, the output has the
right shape and magnitude, and only a comparison against the original catches it.

It did exactly that during development. The padded input is `[coords | pad | scales]`,
but the first layer's weight rows were written contiguously as `[coords | scales]`, so
every scale-factor weight sat against a padding slot. Musculotendon lengths were wrong by
**74 mm** and still looked entirely reasonable. `test_scale_factors_reach_the_fused_path`
is that bug, kept.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import CARD, SURROGATE, have  # noqa: E402
pytestmark = pytest.mark.skipif(
    not have(SURROGATE, CARD),
    reason="bundle not present (git-lfs pull)")

def _shipped_models():
    """Every discoverable bundle: the evaluator must reproduce all of them.

    `RealtimeEvaluator` repacks the first-layer weights into a padded batched form, and
    the bug it shipped with -- writing the coordinate and scale blocks contiguously into a
    `[coords | pad | scales]` layout, wrong by 74 mm -- depends on the exact coordinate and
    scale counts. That is a per-model property, so it is checked per model.
    """
    import cornish_mtu

    return cornish_mtu.available_models()


MODELS = _shipped_models()


def _load(name):
    import cornish_mtu
    from cornish_mtu.realtime import RealtimeEvaluator

    model = cornish_mtu.load_model(name)
    return model, RealtimeEvaluator(model)


@pytest.mark.parametrize("name", MODELS)
def test_the_fused_evaluator_matches_the_reference_model(name):
    """Across random poses AND random anthropometry, not just the default pose."""
    model, fast = _load(name)
    rng = np.random.default_rng(0)

    worst_length = worst_arms = 0.0
    for _ in range(15):
        q = rng.uniform(-0.4, 0.4, model.n_coordinates)
        s = rng.uniform(0.9, 1.1, model.n_scales)
        length, arms = fast(q, s)
        ref_length, ref_arms = model.kinematics(q, s)
        worst_length = max(worst_length, float(np.abs(length - ref_length).max()))
        worst_arms = max(worst_arms, float(np.abs(arms - ref_arms).max()))

    assert worst_length < 1e-5, f"length differs by {worst_length:.3e} m"
    assert worst_arms < 1e-5, f"moment arm differs by {worst_arms:.3e} m"


@pytest.mark.parametrize("name", MODELS)
def test_scale_factors_reach_the_fused_path(name):
    """The 74 mm bug, kept as a test.

    Two properties, because either alone can pass while the layout is wrong: scaling must
    CHANGE the lengths, and it must change them to the values the reference model gives.
    A version that ignored the scale weights entirely would still satisfy a comparison
    run only at scale 1.0.

    Every segment is scaled together rather than one of them, because "which segment
    matters" is model-specific -- on the hand model, segment 0 is the clavicle, which
    almost no wrist muscle spans, and a 10% change there moves lengths by 0.05 mm.
    The non-vacuity bar is taken from the REFERENCE's own sensitivity, so the test can
    never demand more movement than the model actually has.
    """
    model, fast = _load(name)
    if model.n_scales == 0:
        # A bundle built for one subject takes no scale factors, so there is no
        # anthropometry for the fused path to carry and nothing here to assert.
        # gait10dof18musc is the first such bundle; without this the test trips its own
        # non-vacuity guard, which is designed to catch an insensitive PROBE rather than
        # a model that is deliberately scale-free.
        pytest.skip(f"{name} takes no scale factors")
    q = np.zeros(model.n_coordinates)
    unit = np.ones(model.n_scales)
    scaled = unit * 1.10

    base, _ = fast(q, unit)
    grown, _ = fast(q, scaled)
    ref, _ = model.kinematics(q, scaled)
    ref_base, _ = model.kinematics(q, unit)

    reference_moved = float(np.abs(ref - ref_base).max())
    assert reference_moved > 1e-3, (
        f"the probe is vacuous: the reference model itself only moves "
        f"{reference_moved:.2e} m when every segment is scaled by 10%")
    assert float(np.abs(grown - base).max()) > 0.5 * reference_moved, (
        "the fused path barely responded to anthropometry -- the scale inputs are not "
        "reaching the network")
    assert float(np.abs(grown - ref).max()) < 1e-5


@pytest.mark.parametrize("name", MODELS)
def test_omitting_the_scales_means_an_unscaled_model(name):
    """The convenience default must equal passing all ones, not zeros or padding."""
    model, fast = _load(name)
    q = np.linspace(-0.2, 0.2, model.n_coordinates)

    implicit, implicit_arms = fast(q)
    explicit, explicit_arms = fast(q, np.ones(model.n_scales))
    assert np.array_equal(implicit, explicit)
    assert np.array_equal(implicit_arms, explicit_arms)


@pytest.mark.parametrize("name", MODELS)
def test_shapes_and_the_unspanned_moment_arms_are_exactly_zero(name):
    """Padding must not leak into pairs a muscle does not span -- those are exact zeros."""
    model, fast = _load(name)
    length, arms = fast(np.zeros(model.n_coordinates))

    assert length.shape == (model.n_muscles,)
    assert arms.shape == (model.n_muscles, model.n_coordinates)

    reference = model.moment_arms(np.zeros(model.n_coordinates))
    unspanned = reference == 0.0
    assert unspanned.any(), "test is vacuous: every pair is spanned"
    assert np.all(arms[unspanned] == 0.0), "padding leaked into an unspanned moment arm"


def test_the_evaluator_refuses_groups_it_cannot_fuse():
    """Fusing assumes one trunk shape across groups; a mismatch must not be papered over."""
    from cornish_mtu.realtime import RealtimeEvaluator
    from cornish_mtu.surrogate import GroupedMtuSurrogate, MtuSurrogate, SurrogateConfig

    groups = [(["c0"], ["m0"]), (["c1"], ["m1"])]
    net = GroupedMtuSurrogate(groups, ["c0", "c1"], ["m0", "m1"], 1,
                              SurrogateConfig(hidden_width=8, hidden_layers=1))
    # Replace one sub-network with a differently shaped one.
    net.nets[1] = MtuSurrogate(1, 1, 1, SurrogateConfig(hidden_width=16, hidden_layers=1))
    with pytest.raises(ValueError, match="one trunk shape"):
        RealtimeEvaluator(net)
