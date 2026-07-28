"""Shared path fixtures for the surrogate battery.

The accuracy/data test modules carry their own OpenSim + surrogate fixtures
(near-verbatim from the parent platform, so their reasoning travels with them);
these session fixtures exist for the reproducibility test and skip cleanly when
an artefact is absent, so a checkout with only torch installed still runs the
pure-surrogate core.
"""

import os

import pytest

from _paths import MODEL, SAMPLES, SMOKE_SAMPLES, SURROGATE


@pytest.fixture(scope="session")
def model_path():
    if not os.path.exists(MODEL):
        pytest.skip("model not fetched -- run scripts/fetch_model.sh")
    return MODEL


@pytest.fixture(scope="session")
def surrogate_path():
    if not os.path.exists(SURROGATE):
        pytest.skip("no surrogate at data/mtu_surrogate.pt (git-lfs pull, or cornish-mtu-train)")
    return SURROGATE


@pytest.fixture(scope="session")
def samples_path():
    if not os.path.exists(SAMPLES):
        pytest.skip("no samples at data/mtu_samples.npz (git-lfs pull, or cornish-mtu-sample)")
    return SAMPLES


@pytest.fixture(scope="session")
def smoke_samples_path():
    if not os.path.exists(SMOKE_SAMPLES):
        pytest.skip("no smoke samples at data/mtu_smoke.npz (git-lfs pull)")
    return SMOKE_SAMPLES
