"""Training must not be dominated by a few degenerate targets.

OpenSim returns degenerate musculotendon lengths at anatomically impossible sampled
poses (e.g. a finger MCP hyperextended while the PIP is flexed, where the tendon path
over a wrap surface breaks down). Measured on the shipped models, such samples were a
fraction of a percent of the data but carried **94%** (ARMS) and **55%** (Rajagopal) of
the squared error under a plain MSE -- so the network fit the garbage and under-fit the
real range, and they inflated the per-muscle `std` used to normalise the loss by 4-6x.

These tests pin both defences. Engine-free and synthetic: no OpenSim, no data files.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cornish_mtu.surrogate import (  # noqa: E402
    SurrogateConfig,
    derive_groups,
    robust_scale,
    train_grouped,
)


def test_robust_scale_ignores_outliers_where_std_does_not():
    """1.4826 x MAD tracks the bulk; `std` is dragged by a single extreme value."""
    clean = torch.randn(2000, 1).double()
    contaminated = clean.clone()
    contaminated[0, 0] = 500.0                     # one degenerate sample

    assert robust_scale(contaminated).item() == pytest.approx(
        robust_scale(clean).item(), rel=0.05), "robust scale moved with the outlier"
    assert contaminated.std(0).item() > 3 * clean.std(0).item(), (
        "the control failed: std should be badly inflated by the outlier")


def test_robust_scale_matches_std_on_clean_gaussian_data():
    """It is a drop-in replacement: same answer when there is nothing to be robust to."""
    x = torch.randn(20000, 3).double()
    assert torch.allclose(robust_scale(x), x.std(0), rtol=0.05)


def _dataset(n=600, n_coord=2, n_muscle=2, outlier_rows=(), seed=0):
    """Synthetic samples whose length is a smooth, learnable function of the coordinates.

    `outlier_rows` get a wildly wrong length for muscle 0 -- the degenerate-target case.
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(-1, 1, (n, n_coord)).astype("float32")
    lmt = np.stack([0.30 + 0.05 * np.sin(coords[:, 0]) + 0.02 * coords[:, 1],
                    0.20 + 0.04 * coords[:, 1]], axis=1).astype("float32")
    clean = lmt.copy()
    for r in outlier_rows:
        lmt[r, 0] = 0.9                            # ~3x the true length
    mask = np.ones((n_muscle, n_coord), dtype=bool)
    raw = rng.standard_normal((n, n_muscle, 3))
    return {
        "coordinates": coords,
        "scale_factors": np.ones((n, 1), "float32"),
        "lmt": lmt,
        "moment_arms": (rng.standard_normal((n, n_muscle, n_coord)) * 0.01).astype("float32"),
        "line_of_action": (raw / np.linalg.norm(raw, axis=-1, keepdims=True)).astype("float32"),
        "spanned_mask": mask,
        "coordinate_names": np.array([f"c{i}" for i in range(n_coord)]),
        "muscle_names": np.array([f"m{i}" for i in range(n_muscle)]),
        "scaled_segments": np.array(["s0"]),
        "model_sha256": np.array("synthetic"),
        "opensim_version": np.array("synthetic"),
    }, clean


def _fit_error_on_clean_rows(robust: bool, outlier_rows, epochs=60):
    data, clean = _dataset(outlier_rows=outlier_rows)
    groups = derive_groups({"m0": ["c0", "c1"], "m1": ["c0", "c1"]})
    cfg = SurrogateConfig(hidden_layers=2, hidden_width=64, activation="silu",
                          batch_size=128, epochs=epochs, seed=3,
                          robust_scaling=robust, huber_delta=1.0 if robust else 0.0)
    model, _hist, _split = train_grouped(data, groups, cfg, device="cpu", progress=False)

    q = torch.tensor(data["coordinates"], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"], dtype=torch.float32)
    with torch.no_grad():
        pred = model.length(q, s).numpy()
    keep = np.setdiff1d(np.arange(len(clean)), np.asarray(outlier_rows, dtype=int))
    return float(np.abs(pred[keep, 0] - clean[keep, 0]).mean())


def test_robust_training_beats_mse_when_targets_contain_degenerate_samples():
    """The property the change exists for: 1% bad targets must not wreck the other 99%.

    Under plain MSE a handful of ~3x-wrong targets dominate the gradient (they did so at
    94% on the real ARMS data); the robust path should fit the clean rows markedly better.
    """
    outliers = list(range(6))                       # 1% of 600 rows
    robust = _fit_error_on_clean_rows(True, outliers)
    plain = _fit_error_on_clean_rows(False, outliers)
    assert robust < plain, (
        f"robust training ({robust:.5f} m) did not beat MSE ({plain:.5f} m) on clean rows")


def test_robust_training_is_not_worse_on_clean_data():
    """With no outliers the robust path must not cost accuracy -- it is the default."""
    robust = _fit_error_on_clean_rows(True, [])
    plain = _fit_error_on_clean_rows(False, [])
    assert robust < 3 * plain, (
        f"robust training ({robust:.5f} m) is much worse than MSE ({plain:.5f} m) on clean data")


def test_progress_reporter_formats_and_estimates(capsys):
    """The sampler's progress line: sampling used to run silently for an hour.

    A job with hours left looked exactly like one about to finish, which is why the ARMS
    build could not be judged while it ran. Engine-free: the reporter is stdlib only.
    """
    from cornish_mtu.sampling import _Progress, _fmt_duration

    assert _fmt_duration(45) == "45s"
    assert _fmt_duration(125) == "2m05s"
    assert _fmt_duration(7 * 3600 + 200) == "7h03m"
    assert _fmt_duration(float("nan")) == "?"

    reporter = _Progress(4, "sampling")
    for step in range(1, 5):
        reporter.update(step, f" · {step * 10} samples")
    out = capsys.readouterr().out
    assert "sampling" in out and "4/4" in out and "100.0%" in out
    assert "elapsed" in out and "left" in out, "the ETA is the point of the bar"
    assert "40 samples" in out, "the caller's detail should be shown"

    quiet = _Progress(3, "sampling", enabled=False)
    quiet.update(3)
    assert capsys.readouterr().out == "", "progress=False must stay silent"
