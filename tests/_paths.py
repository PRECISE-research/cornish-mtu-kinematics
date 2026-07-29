"""Shared paths + provenance constants for the test battery.

Kept in one importable module so each test file's module-level `pytestmark` skip
can name the same artefacts. The standalone repo has no model registry -- the
surrogate is model-generic -- so the reference model is simply the fetched
Rajagopal `.osim` and the shipped checkpoint under `data/`.
"""

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(_HERE)

#: The Rajagopal model bundle (surrogate + card + samples live here now).
MODEL_NAME = "rajagopal2016"
BUNDLE = os.path.join(REPO, "models", "rajagopal2016")

#: Reference model, fetched by scripts/fetch_model.sh (not committed).
MODEL = os.path.join(BUNDLE, "Rajagopal2016.osim")
#: Shipped grouped surrogate checkpoint (git-LFS), inside the bundle.
SURROGATE = os.path.join(BUNDLE, "surrogate.pt")
#: The bundle metadata card.
CARD = os.path.join(BUNDLE, "card.json")
#: Training samples used to fit the shipped checkpoint (git-LFS), inside the bundle.
SAMPLES = os.path.join(BUNDLE, "samples.npz")
#: Small smoke dataset for fast pipeline checks (git-LFS).
SMOKE_SAMPLES = os.path.join(REPO, "data", "mtu_smoke.npz")

#: sha256 of the reference Rajagopal2016.osim the shipped surrogate was trained on.
RAJAGOPAL_SHA256 = "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4"
