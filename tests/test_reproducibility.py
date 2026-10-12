"""Can the shipped grouped checkpoint be regenerated? The tidy-up's acceptance test.

Before this repo existed, `data/mtu_surrogate.pt` was a GROUPED surrogate but
`train_grouped` had no caller and `save` never wrote the `grouped`/`groups` keys,
so the artefact was produced ad hoc and could not be reproduced (recorded in the
parent platform's audit). These tests guard the fix:

* the fast one exercises the whole train_grouped -> save -> load pipeline
  engine-free on a SYNTHETIC dataset (the `smoke_dataset` fixture), so it runs with
  nothing but torch -- no OpenSim, no git-LFS, no committed data -- and proves the
  plumbing round-trips;
* the slow one (opt-in) does a full retrain from the committed samples and checks
  the held-out metrics match the shipped checkpoint -- the real "it regenerates"
  claim, gated behind CORNISH_MTU_SLOW because 300 epochs takes minutes.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cornish_mtu.surrogate import (  # noqa: E402
    SurrogateConfig,
    derive_groups,
    evaluate,
    load,
    load_dataset,
    restrict_to_coordinates,
    save,
    train_grouped,
)

SLOW = os.environ.get("CORNISH_MTU_SLOW") == "1"


def _spanned_from_dataset(data) -> dict:
    """muscle -> spanned coordinate names, from the dataset's own mask.

    The CLI gets this from `build_plan(model)` (OpenSim); recovering it from the
    npz's `spanned_mask` -- which is what `build_plan` wrote in the first place --
    lets the pipeline round-trip be checked with no engine present.
    """
    coords = [str(c) for c in data["coordinate_names"]]
    muscles = [str(m) for m in data["muscle_names"]]
    mask = np.asarray(data["spanned_mask"])
    return {m: [coords[j] for j in range(len(coords)) if mask[i, j]]
            for i, m in enumerate(muscles)}


def test_grouped_training_pipeline_round_trips(smoke_dataset, tmp_path):
    """train_grouped -> save -> load reproduces the grouped surrogate exactly.

    Correctness of the PLUMBING is under test, not accuracy, so two epochs on a
    tiny net suffice. The load must return a `GroupedMtuSurrogate` whose forward
    and moment arm match the trained model bit-for-bit (both are the same float32
    weights upcast to double), which is exactly what the `grouped`/`groups` keys
    make possible.
    """
    data = smoke_dataset
    groups = derive_groups(_spanned_from_dataset(data))
    assert len(groups) >= 2, "the smoke dataset should yield several muscle groups"

    cfg = SurrogateConfig(hidden_layers=2, hidden_width=32, activation="silu",
                          batch_size=32, epochs=2, seed=20260721)
    model, history, _split = train_grouped(data, groups, cfg, device="cpu", progress=False)
    assert len(history) == 2

    out = tmp_path / "grouped.pt"
    save(model, str(out), data, {"length_mae_m": 0.0})

    blob = torch.load(out, map_location="cpu", weights_only=False)
    assert blob.get("grouped") is True, "save must record that this is a grouped surrogate"
    assert len(blob["groups"]) == len(groups), "every group must be persisted"

    reloaded = load(str(out)).double()
    assert type(reloaded).__name__ == "GroupedMtuSurrogate"

    trained = model.double()
    q = torch.zeros(3, trained.n_coordinates, dtype=torch.float64, requires_grad=True)
    s = torch.ones(3, trained.n_scales, dtype=torch.float64)
    assert torch.allclose(trained.length(q, s).detach(),
                          reloaded.length(q, s).detach(), atol=1e-10)
    assert torch.allclose(trained.moment_arms(q, s).detach(),
                          reloaded.moment_arms(q, s).detach(), atol=1e-10)


def test_train_loa_learns_a_learnable_direction():
    """The standalone line-of-action network reduces its 1-cos loss on a learnable target.

    `train_loa` is the full-coordinate network, the right structure for a target that
    depends on every coordinate -- which a ground-frame direction does. (The shipped line
    of action is body-frame and per-group: `GroupedLineOfActionNet`, tested in
    test_line_of_action.py.) This uses a synthetic dataset whose line of action IS a
    deterministic function of every coordinate (so it is learnable) and guards that the
    net actually trains. Engine-free, no data files.
    """
    import numpy as np

    from cornish_mtu.surrogate import train_loa

    rng = np.random.default_rng(0)
    n, n_coord, n_muscle = 400, 4, 3
    coords = rng.standard_normal((n, n_coord)).astype("float32")
    mixing = rng.standard_normal((n_muscle, 3, n_coord))
    raw = np.einsum("mxc,nc->nmx", mixing, coords)
    loa = (raw / np.linalg.norm(raw, axis=-1, keepdims=True)).astype("float32")
    data = {
        "coordinates": coords,
        "scale_factors": np.ones((n, 1), "float32"),
        "line_of_action": loa,
        "coordinate_names": np.array([f"c{i}" for i in range(n_coord)]),
        "muscle_names": np.array([f"m{i}" for i in range(n_muscle)]),
    }
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=64, activation="silu",
                          batch_size=64, epochs=40, seed=1)
    _net, history, _split = train_loa(data, cfg, device="cpu", progress=False)
    assert history[-1]["loa"] < 0.5 * history[0]["loa"], (
        "the line-of-action network failed to learn a learnable target")


@pytest.mark.skipif(not SLOW,
                    reason="set CORNISH_MTU_SLOW=1 to run the full 300-epoch retrain (minutes)")
def test_shipped_checkpoint_metrics_are_reproducible(samples_path, model_path, surrogate_path):
    """A full grouped retrain from the committed samples matches the shipped metrics.

    Metrics rather than weights: CUDA reductions are not bit-deterministic, so the
    held-out length and moment-arm errors -- what the surrogate is actually judged
    on -- are the reproducibility claim. The defaults here are the shipped config
    (2 x 256 SiLU, batch 512, 300 epochs, seed 20260721).
    """
    from cornish_mtu.sampling import build_plan

    shipped = torch.load(surrogate_path, map_location="cpu",
                         weights_only=False)["metrics"]
    data = load_dataset(samples_path)
    plan = build_plan(model_path)
    data = restrict_to_coordinates(data, plan.coordinate_names)
    groups = derive_groups(plan.spanned)

    cfg = SurrogateConfig(hidden_layers=2, hidden_width=256, activation="silu",
                          batch_size=512, epochs=300, seed=20260721)
    model, _history, split = train_grouped(data, groups, cfg)
    metrics = evaluate(model, data, split["validation"].numpy())

    # Generous band: the point is "regenerable", not bit-identical. CUDA/order
    # differences move these at the few-percent level.
    for key in ("length_mae_m", "moment_arm_mae_m"):
        assert metrics[key] < shipped[key] * 1.25, (
            f"{key}: retrained {metrics[key]:.3e} vs shipped {shipped[key]:.3e}")
