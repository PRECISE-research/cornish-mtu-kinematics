"""The model repository: discovery, loading, and external bundles.

These are the guarantees users rely on -- `load_model("rajagopal2016")` returns a
working model, unknown names fail loudly, and a bundle placed on CORNISH_MTU_MODELS
is found. Engine-free (weights load with torch; no OpenSim).
"""

import os

import pytest

torch = pytest.importorskip("torch")

from _paths import CARD, SURROGATE  # noqa: E402

pytestmark = pytest.mark.skipif(
    not os.path.exists(SURROGATE) or not os.path.exists(CARD),
    reason="rajagopal2016 bundle not present (git-lfs pull)")


def test_available_models_includes_rajagopal():
    import cornish_mtu

    assert "rajagopal2016" in cornish_mtu.available_models()


def test_load_model_has_the_expected_shape_and_names():
    import cornish_mtu

    model = cornish_mtu.load_model("rajagopal2016")
    assert model.n_muscles == 80
    assert model.n_coordinates == 10
    # Derived from the card, not hardcoded: the scale inputs change when a segment
    # becomes per-axis (rajagopal2016's pelvis went from one factor to three).
    assert model.n_scales == len(model.card.scale_segment_names)
    assert model.n_scales > 0
    # getters and property aliases must agree, and match the card.
    assert model.coordinate_names == model.get_coordinate_names()
    assert model.muscle_names == model.get_muscle_names()
    assert model.scale_segment_names == model.get_scale_segment_names()
    assert tuple(model.info.coordinate_names) == model.coordinate_names


def test_unknown_model_raises_with_a_helpful_message():
    import cornish_mtu

    with pytest.raises(KeyError) as excinfo:
        cornish_mtu.load_model("does_not_exist")
    assert "Available" in str(excinfo.value)


def test_external_bundle_is_discovered_via_env(tmp_path, monkeypatch):
    """A bundle under CORNISH_MTU_MODELS is found and loadable.

    Reuses the shipped bundle under a new name via a symlink, so no retraining is
    needed to exercise the external-root path.
    """
    import importlib

    bundle = os.path.dirname(SURROGATE)
    external = tmp_path / "my_copy"
    os.symlink(bundle, external)
    monkeypatch.setenv("CORNISH_MTU_MODELS", str(tmp_path))

    import cornish_mtu.registry as registry
    importlib.reload(registry)
    assert "my_copy" in registry.available_models()
    model = registry.load_model("my_copy")
    assert model.n_muscles == 80


def test_register_model_session_binding():
    import cornish_mtu
    from cornish_mtu import registry

    bundle = os.path.dirname(SURROGATE)
    registry.register_model("rajagopal_alias", bundle)
    assert "rajagopal_alias" in cornish_mtu.available_models()
    assert cornish_mtu.load_model("rajagopal_alias").n_coordinates == 10
