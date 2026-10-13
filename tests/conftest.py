"""Shared fixtures for the surrogate battery.

Model/surrogate fixtures resolve the fetched `.osim` and the LFS-backed bundle and skip
cleanly when absent, so a checkout with only torch runs the pure-surrogate core. The
reproducibility smoke test uses a SYNTHETIC dataset built here -- no committed data file,
no git-LFS -- so it runs anywhere.
"""

import os

import numpy as np
import pytest

from _paths import MODEL, SAMPLES, SURROGATE, have


@pytest.fixture(scope="session")
def model_path():
    if not have(MODEL):
        pytest.skip("model not fetched -- run: cornish-mtu-fetch-model")
    return MODEL


@pytest.fixture(scope="session")
def surrogate_path():
    if not have(SURROGATE):
        pytest.skip("no surrogate bundle (git-lfs pull, or cornish-mtu-add-model)")
    return SURROGATE


@pytest.fixture(scope="session")
def samples_path():
    if not have(SAMPLES):
        pytest.skip("no samples (git-lfs pull, or cornish-mtu-sample)")
    return SAMPLES


@pytest.fixture
def smoke_dataset():
    """A tiny SYNTHETIC dataset with the training keys/shapes and a few muscle groups.

    Enough to exercise the grouped train -> save -> load plumbing with no OpenSim and no
    committed data. Muscles span overlapping coordinate subsets so `derive_groups` yields
    several groups; values are arbitrary (this checks plumbing, not accuracy).
    """
    rng = np.random.default_rng(0)
    n, n_coord, n_scale = 200, 4, 2
    spans = [[0], [0], [1], [1], [0, 1], [2]]   # -> groups {0},{1},{0,1},{2}
    n_muscle = len(spans)

    coords = (rng.standard_normal((n, n_coord)) * 0.3).astype("float32")
    mask = np.zeros((n_muscle, n_coord), dtype=bool)
    for m, cs in enumerate(spans):
        mask[m, cs] = True
    lmt = (0.2 + 0.1 * rng.standard_normal((n, n_muscle))).astype("float32")
    arms = (rng.standard_normal((n, n_muscle, n_coord)) * mask).astype("float32")
    raw = rng.standard_normal((n, n_muscle, 3))
    loa = (raw / np.linalg.norm(raw, axis=-1, keepdims=True)).astype("float32")

    return {
        "coordinates": coords,
        "scale_factors": np.ones((n, n_scale), "float32"),
        "lmt": lmt,
        "moment_arms": arms,
        "line_of_action": loa,
        "spanned_mask": mask,
        "coordinate_names": np.array([f"c{i}" for i in range(n_coord)]),
        "muscle_names": np.array([f"m{i}" for i in range(n_muscle)]),
        "scaled_segments": np.array([f"s{i}" for i in range(n_scale)]),
        "model_sha256": np.array("synthetic"),
        "opensim_version": np.array("synthetic"),
    }


@pytest.fixture
def pair_loa_net():
    """A small, untrained, per-(muscle, body) line-of-action network.

    Three muscles in two groups, pairs at path ends (unit) and on pass-through bodies
    (resultants), two scale inputs and non-trivial input statistics -- enough for the
    export and the C++ kernel to be checked against `forward()` without any bundle. The
    weights are random: these check that every reader computes the SAME function, not a
    good one.
    """
    torch = pytest.importorskip("torch")
    from cornish_mtu.surrogate import GroupedLineOfActionNet, SurrogateConfig, derive_groups

    torch.manual_seed(3)
    groups = derive_groups({"m0": ["c0", "c1"], "m1": ["c2"], "m2": ["c0", "c1"]})
    pairs = [("m0", "b0"), ("m0", "b1"), ("m0", "b2"), ("m1", "b0"), ("m1", "b3"),
             ("m2", "b1"), ("m2", "b2")]
    unit = [True, False, True, True, True, True, True]
    stats = {"coord_mean": torch.tensor([0.1, -0.2, 0.05]),
             "coord_std": torch.tensor([0.5, 0.7, 0.3]),
             "scale_mean": torch.tensor([1.0, 1.02]),
             "scale_std": torch.tensor([0.08, 0.1])}
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=16, activation="silu")
    net = GroupedLineOfActionNet(groups, ["c0", "c1", "c2"], ["m0", "m1", "m2"], 2, cfg,
                                 stats=stats, pairs=pairs, unit=unit,
                                 part=[0, 2, 1, 0, 1, 0, 1])
    # Labelled parts split each group into several sub-networks over the same
    # coordinates -- the case a reader must not assume away: {m0, m2} into three,
    # {m1} into two.
    assert len(net.nets) == 5
    return net.eval()


#: `joint_loa_net`'s crossings: learned and pair-served, unit and resultant, in two groups.
JOINT_CROSSINGS = [
    {"muscle": "m0", "joint": "j0", "body": "b1", "unit": False, "pair": -1},
    {"muscle": "m0", "joint": "j1", "body": "b2", "unit": True, "pair": 2},
    {"muscle": "m1", "joint": "j2", "body": "b3", "unit": True, "pair": -1},
    {"muscle": "m2", "joint": "j1", "body": "b2", "unit": True, "pair": 6},
    {"muscle": "m2", "joint": "j3", "body": "b4", "unit": True, "pair": -1},
]


@pytest.fixture
def joint_loa_net(pair_loa_net):
    """`pair_loa_net` with (muscle, joint) crossings beside its pairs.

    Its pair sub-networks are copies of `pair_loa_net`'s, so the two share every pair
    output; three crossings are learned (two groups gain a joint sub-network) and two are
    served by a pair. Five joints, one crossed by nothing. Untrained, like its base.
    """
    torch = pytest.importorskip("torch")
    from cornish_mtu.surrogate import GroupedLineOfActionNet

    base = pair_loa_net
    torch.manual_seed(4)
    stats = {"coord_mean": torch.tensor([0.1, -0.2, 0.05]),
             "coord_std": torch.tensor([0.5, 0.7, 0.3]),
             "scale_mean": torch.tensor([1.0, 1.02]),
             "scale_std": torch.tensor([0.08, 0.1])}
    net = GroupedLineOfActionNet(base.groups, base.coordinate_names, base.muscle_names,
                                 base.n_scales, base.config, stats=stats, pairs=base.pairs,
                                 unit=base.unit, part=base.part, crossings=JOINT_CROSSINGS,
                                 joints=["j0", "j1", "j2", "j3", "j4"])
    assert net.pair_subnets == base.pair_subnets and len(net.joint_subnets) == 2
    for k in net.pair_subnets:
        net.nets[k].load_state_dict(base.nets[k].state_dict())
    return net.eval()
