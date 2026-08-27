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

#: Reference model, fetched by cornish-mtu-fetch-model (not committed).
MODEL = os.path.join(BUNDLE, "Rajagopal2016.osim")
#: Shipped grouped surrogate checkpoint (git-LFS), inside the bundle.
SURROGATE = os.path.join(BUNDLE, "surrogate.pt")
#: The bundle metadata card.
CARD = os.path.join(BUNDLE, "card.json")
#: Training samples used to fit the shipped checkpoint (git-LFS), inside the bundle.
SAMPLES = os.path.join(BUNDLE, "samples.npz")

#: sha256 of the reference Rajagopal2016.osim the shipped surrogate was trained on.
RAJAGOPAL_SHA256 = "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4"


#: The first bytes of a git-LFS pointer stub.
_LFS_MAGIC = b"version https://git-lfs"


def have(*paths) -> bool:
    """True only if every path exists AND holds real content, not an LFS pointer.

    `os.path.exists` is not enough and the difference is not cosmetic. A clone made
    without git-LFS leaves a ~130-byte text stub in place of every `.pt` and `.npz`, so
    `exists` returns True, the skip does not fire, and the test fails deep inside
    `torch.load`. Measured on a `GIT_LFS_SKIP_SMUDGE=1` checkout of this repo: **43
    failed, 16 errors**, from skip conditions whose own reason strings say
    "(git-lfs pull)" -- they were written for exactly this case and could not detect it.

    That is also the state a CI runner is in whenever LFS is not fetched, which is the
    configuration this project's CI uses by default: the bundles are ~962 MB and
    GitHub's free LFS bandwidth is 1 GB a month.
    """
    for path in paths:
        try:
            with open(path, "rb") as fh:
                if fh.read(len(_LFS_MAGIC)) == _LFS_MAGIC:
                    return False
        except OSError:
            return False
    return True


def opensim_or_skip():
    """Return the OpenSim namespace, or skip the calling module.

    `pytest.importorskip` is not enough here. Since pytest 8.2 it deliberately re-raises
    an ImportError that the imported module raised itself, rather than treating it as
    "not installed" -- and `cornish_mtu.opensim.env` raises exactly that, to carry the
    install hint. So on a runner without OpenSim every engine-dependent test module
    failed at IMPORT, and a module-level import error is a collection error: the whole
    run stopped instead of the four modules that need the engine skipping. Both CI jobs
    that do not install OpenSim are in that state.
    """
    import pytest

    try:
        from cornish_mtu.opensim.env import osim
    except ImportError as exc:
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else "not installed"
        pytest.skip(f"OpenSim not available: {first}", allow_module_level=True)
    return osim
