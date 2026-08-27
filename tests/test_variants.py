"""Speed and accuracy tiers must be real, distinct, and correctly labelled.

`load_model(name, variant=...)` picks a smaller network in exchange for latency. Three
things can go wrong quietly, and each has a test here:

* the variant argument is ignored and every tier returns the default network, so a user
  believes they are running the fast model while paying for the accurate one;
* a tier's declared accuracy in the card does not match the weights that ship with it,
  which happens if a card is edited without retraining or weights are replaced without
  updating the card, and looks entirely normal from the outside;
* a bundle declares a variant whose weight file is missing, which must fail at load
  rather than fall back to the default.

The tiers are genuinely different networks rather than quantisations of one, so their
outputs differ by design. The tests check they are close but not identical: identical
would mean the selection did nothing.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import CARD, SURROGATE, have  # noqa: E402
pytestmark = pytest.mark.skipif(
    not have(SURROGATE, CARD),
    reason="bundle not present (git-lfs pull)")

#: Cornish et al. (2024), the tolerances every shipped tier claims to meet.
REFERENCE_LENGTH_PCT = 0.10
REFERENCE_MOMENT_ARM_PCT = 0.25

def _tiered_models():
    """Every discoverable bundle shipping more than the default tier.

    Discovered, not listed. The hardcoded pair this replaces meant `arm26` shipped with
    no tier coverage at all and nothing said so: the suite stayed green because it was
    not looking. A bundle now earns coverage by existing.
    """
    import cornish_mtu

    return [name for name in cornish_mtu.available_models()
            if len(cornish_mtu.available_variants(name)) > 1]


#: Models shipping tiers, discovered at collection time.
TIERED = _tiered_models()


def _in_domain_probe(model):
    """A pose every tier was actually trained on, built from the weights alone.

    The probe here used to be `np.linspace(-0.3, 0.3, n_coordinates)`, which is in domain
    for a model whose coordinates are all wide-ranging joint angles and out of it for one
    that is not. `laiuhlrich2022_acl` has eight secondary knee coordinates with a
    +/-0.1 rad range, and that probe drove them to 3x their limit; two tiers then differed
    by 13 mm -- not because either is wrong, but because neither was ever shown that pose.
    Clamp those eight back into range and the same pair agrees to 0.7 mm. The assumption
    held for the first four bundles by luck: it puts 0 of gait2392's 17 coordinates out of
    range and 1 of rajagopal2016's 10, by 0.1 rad.

    Each sub-network standardises its own inputs, so the training distribution is already
    in the checkpoint: `input_norm` carries mean and std over
    [this group's coordinates..., scale factors...]. The probe walks +/-1 standard
    deviation across the coordinates, which keeps the "a varied pose, not all zeros"
    character of the linspace it replaces while staying inside what every tier was fitted
    on. It reads the weights only -- no `samples.npz` -- so this still runs in the
    weights-only CI job.
    """
    surrogate = model.surrogate
    mean = np.zeros(model.n_coordinates)
    spread = np.zeros(model.n_coordinates)
    for net, indices in zip(surrogate.nets, surrogate.group_coordinates):
        for position, coordinate in enumerate(indices):
            mean[coordinate] = float(net.input_norm.mean[position])
            spread[coordinate] = float(net.input_norm.std[position])
    return mean + np.linspace(-1.0, 1.0, model.n_coordinates) * spread


@pytest.mark.parametrize("model_name", TIERED)
def test_the_default_variant_is_the_most_accurate_one(model_name):
    """A user who does not choose must get the best model, not the fastest."""
    import cornish_mtu

    assert cornish_mtu.available_variants(model_name)[0] == "accurate"
    default = cornish_mtu.load_model(model_name)
    explicit = cornish_mtu.load_model(model_name, variant="accurate")

    q = _in_domain_probe(default)
    assert np.array_equal(default.length(q), explicit.length(q))
    assert default.variant == "accurate"


@pytest.mark.parametrize("model_name", TIERED)
def test_each_variant_loads_a_different_network(model_name):
    """The selection must change the weights being evaluated, not just a label."""
    import cornish_mtu

    variants = cornish_mtu.available_variants(model_name)
    assert len(variants) >= 2, "test is vacuous with only one tier"

    shapes, outputs = {}, {}
    for variant in variants:
        model = cornish_mtu.load_model(model_name, variant=variant)
        assert model.variant == variant
        config = model.surrogate.config
        shapes[variant] = (config.hidden_width, config.hidden_layers)
        q = _in_domain_probe(model)
        outputs[variant] = model.length(q)

    assert len(set(shapes.values())) == len(variants), f"tiers share a shape: {shapes}"
    for first, second in zip(variants, variants[1:]):
        assert not np.array_equal(outputs[first], outputs[second]), (
            f"{first} and {second} returned identical lengths; the variant argument "
            "did nothing")
        # Different networks fitting the same data: close, but not the same.
        assert np.abs(outputs[first] - outputs[second]).max() < 5e-3, (
            f"{first} and {second} disagree by more than 5 mm, which is not a tier "
            "difference")


@pytest.mark.parametrize("model_name", TIERED)
def test_every_shipped_variant_meets_the_reference_it_claims(model_name):
    """The card's accuracy claim is load-bearing: it is how a user picks a tier."""
    import cornish_mtu

    for variant in cornish_mtu.available_variants(model_name):
        info = cornish_mtu.variant_info(model_name, variant)
        if not info.get("meets_reference"):
            continue
        assert info["length_mfe_pct"] <= REFERENCE_LENGTH_PCT, f"{model_name}/{variant}"
        assert info["moment_arm_mfe_pct"] <= REFERENCE_MOMENT_ARM_PCT, (
            f"{model_name}/{variant}")


@pytest.mark.parametrize("model_name", TIERED)
def test_the_declared_accuracy_matches_the_weights_that_ship(model_name):
    """Re-measure every tier on the held-out split rather than trusting the card."""
    import cornish_mtu
    from cornish_mtu.card import ModelCard
    from cornish_mtu.registry import bundle_dir
    from cornish_mtu.surrogate import load_dataset, restrict_to_coordinates
    from cornish_mtu.validation import _angular_error_deg, _metrics

    bundle = bundle_dir(model_name)
    # Re-measuring needs the SAMPLES, which are the large half of the LFS payload (891 MB
    # against 27 MB of weights). CI fetches weights only on every push and the full set on
    # release, so this skips there rather than failing -- the module guard covers the
    # card and the weights, not this.
    if not have(str(bundle / "samples.npz")):
        pytest.skip(f"{model_name} samples.npz not fetched (git-lfs pull)")

    card = ModelCard.from_json(str(bundle / "card.json"))
    data = restrict_to_coordinates(load_dataset(str(bundle / "samples.npz")),
                                   list(card.coordinate_names))
    generator = torch.Generator().manual_seed(card.training["seed"])
    order = torch.randperm(len(data["lmt"]), generator=generator)
    held_out = order[:int(len(data["lmt"]) * card.training["validation_fraction"])]
    val = held_out.numpy()[:4000]

    q = torch.tensor(data["coordinates"][val], dtype=torch.float32)
    scales = torch.tensor(data["scale_factors"][val], dtype=torch.float32)
    placeholder = np.zeros((len(val), len(card.muscle_names), 3))
    placeholder[..., 0] = 1.0

    for variant in cornish_mtu.available_variants(model_name):
        model = cornish_mtu.load_model(model_name, variant=variant)
        with torch.no_grad():
            length, arms = model.surrogate.length_and_moment_arms(q, scales)
        measured = _metrics(length.numpy(), data["lmt"][val],
                            arms.numpy(), data["moment_arms"][val],
                            data["spanned_mask"].astype(bool),
                            _angular_error_deg(placeholder, placeholder))

        claimed = cornish_mtu.variant_info(model_name, variant)
        for key in ("length_mfe_pct", "moment_arm_mfe_pct"):
            value = measured[key]
            value = value[0] if isinstance(value, (list, tuple)) else value
            # A subset of the split, so allow a margin. A tier pointing at the wrong
            # weights is off by 2-7x, far outside this.
            assert value == pytest.approx(claimed[key], rel=0.35), (
                f"{model_name}/{variant}: card claims {key}={claimed[key]:.4f}, "
                f"weights measure {value:.4f}")


def test_a_declared_variant_with_no_weight_file_fails_at_load(tmp_path, monkeypatch):
    """Missing weights must raise, not silently fall back to the default network."""
    import cornish_mtu
    from cornish_mtu.card import ModelCard
    from cornish_mtu.registry import bundle_dir

    card = ModelCard.from_json(str(bundle_dir("rajagopal2016") / "card.json"))
    card.variants = {"ghost": {"file": "surrogate_ghost.pt", "width": 8, "depth": 1}}
    bundle = tmp_path / "ghosted"
    bundle.mkdir()
    card.to_json(str(bundle / "card.json"))
    monkeypatch.setenv("CORNISH_MTU_MODELS", str(tmp_path))

    with pytest.raises(FileNotFoundError, match="surrogate_ghost.pt"):
        cornish_mtu.load_model("ghosted", variant="ghost")


def test_an_unknown_variant_lists_the_ones_that_exist():
    import cornish_mtu

    with pytest.raises(KeyError, match="accurate"):
        cornish_mtu.load_model("rajagopal2016", variant="turbo")
