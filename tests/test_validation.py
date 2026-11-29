"""The validation report generator + the line-of-action trustworthiness guard.

The aggregate figures + LoA check are engine-free (held-out samples). The
per-muscle length-vs-DOF panels are live OpenSim and gated on it being available.
"""

import os

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from _paths import CARD, SAMPLES, SURROGATE, have, opensim_or_skip  # noqa: E402
pytestmark = pytest.mark.skipif(
    not have(SURROGATE, SAMPLES, CARD),
    reason="rajagopal2016 bundle + samples not present (git-lfs pull)")


def test_aggregate_report_is_engine_free(tmp_path):
    """The aggregate figures + LoA check need no OpenSim (live section off)."""
    from cornish_mtu.validation import generate_report

    report = generate_report("rajagopal2016", out_dir=str(tmp_path), limit=2000, live=False)
    assert os.path.exists(report)

    plot_dir = tmp_path / "validation"
    for png in ("agreement.png", "loa_error_hist.png",
                "per_muscle_rmse.png", "per_muscle_loa_error.png", "error_hist.png"):
        assert (plot_dir / png).exists(), f"missing plot {png}"
    assert not (plot_dir / "rom_curves.png").exists(), "the mixed-scale ROM plot was removed"

    text = open(report, encoding="utf-8").read()
    assert "rajagopal2016" in text and "Rajagopal2016.osim" in text
    assert "## Aggregate accuracy" in text
    assert "## Line of action" in text
    assert "validation/agreement.png" in text
    # The per-pair breakdown, with the body gastrocnemius's per-muscle line of action
    # never reached.
    assert "**Per (muscle, body) pair.**" in text
    assert "| `femur_r` |" in text and "| `patella_r` |" in text
    # and per (muscle, joint) crossing, with the talus's ankle joint among them
    assert "**Per (muscle, joint) crossing.**" in text
    assert "| `ankle_r` | 11 | 11 |" in text and "| `patellofemoral_r` | 4 | 0 |" in text


def test_line_of_action_is_trustworthy():
    """Surrogate mLOA must track OpenSim -- the guard for the untrained-loa-head bug.

    On the old checkpoint this read ~89 deg (random); after training the loa head it
    is small. Engine-free: ground truth is the samples' OpenSim line_of_action.
    """
    from cornish_mtu.validation import line_of_action_error

    err = line_of_action_error("rajagopal2016", limit=4000)
    assert err["median_deg"] < 10.0, (
        f"mLOA median angular error {err['median_deg']:.1f} deg -- the line-of-action "
        f"head looks untrained (train_grouped must include the loa term)")
    # Per pair: path ends by angle, pass-through bodies by vector error (in units of
    # tension). An untrained network would sit near 90 deg and an error of order 1.
    assert err["loa_unit_median_deg"] < 1.0
    assert err["loa_resultant_median_error"] < 0.05
    # Per (muscle, joint) crossing, scored the same way.
    assert err["loa_joint_crossings"] == 136 and err["loa_joint_learned"] == 48
    assert err["loa_joint_unit_median_deg"] < 1.0
    assert err["loa_joint_resultant_median_error"] < 0.05


def test_live_per_muscle_panels(tmp_path):
    """The live per-muscle length-vs-DOF section, on a small subset for speed."""
    opensim_or_skip()  # skips if OpenSim/pyopensim absent
    from _paths import MODEL

    if not have(MODEL):
        pytest.skip("source .osim not fetched -- run cornish-mtu-fetch-model")

    from cornish_mtu.validation import generate_report

    generate_report("rajagopal2016", out_dir=str(tmp_path), limit=200, live=True,
                    live_muscles=["soleus_r", "gasmed_r"], live_n=15)
    muscles_dir = tmp_path / "validation" / "muscles"
    assert (muscles_dir / "soleus_r.png").exists()
    assert (muscles_dir / "gasmed_r.png").exists()
    # gasmed_r spans exactly knee + ankle in the surrogate group -> figure uses those.
    text = open(tmp_path / "validation.md", encoding="utf-8").read()
    assert "moment arm vs DOF" in text  # per-muscle section now shows length + moment arm
    assert "validation/muscles/gasmed_r.png" in text


def test_report_metrics_match_the_card():
    """The held-out metrics the report recomputes must match the card's stored ones."""
    import json

    from cornish_mtu.registry import load_model
    from cornish_mtu.surrogate import load_dataset, restrict_to_coordinates
    from cornish_mtu.validation import _angular_error_deg, _held_out_split, _metrics

    card = json.load(open(CARD, encoding="utf-8"))
    model = load_model("rajagopal2016")
    data = restrict_to_coordinates(load_dataset(SAMPLES), list(model.coordinate_names))
    n = data["coordinates"].shape[0]
    val = _held_out_split(n, card["samples"]["seed"], card["samples"]["validation_fraction"])

    q, scales = data["coordinates"][val], data["scale_factors"][val]
    loa_deg = _angular_error_deg(model.line_of_action(q, scales), data["line_of_action"][val])
    m = _metrics(model.length(q, scales), data["lmt"][val],
                 model.moment_arms(q, scales), data["moment_arms"][val],
                 np.asarray(data["spanned_mask"], dtype=bool), loa_deg)

    assert m["length_mae_m"] == pytest.approx(card["metrics"]["length_mae_m"], rel=1e-3)
    assert m["moment_arm_mae_m"] == pytest.approx(card["metrics"]["moment_arm_mae_m"], rel=1e-3)
    assert m["length_median_rel"] == pytest.approx(card["metrics"]["length_median_rel"], rel=1e-2)


def test_joint_metrics_score_unit_crossings_by_angle_and_resultants_as_vectors():
    """Synthetic: a learned unit crossing off by 1 deg, a pair-served resultant off by
    0.01 in units of tension, and a target OpenSim did not supply."""
    from cornish_mtu.validation import _joint_section, line_of_action_joint_metrics

    n = 50
    true = np.zeros((n, 3, 3))
    true[:, 0] = [1.0, 0.0, 0.0]
    true[:, 1] = [0.0, 0.6, 0.0]
    true[:, 2] = [0.0, 0.0, 1.0]
    pred = true.copy()
    angle = np.radians(1.0)
    pred[:, 0] = [np.cos(angle), np.sin(angle), 0.0]
    pred[:, 1] += [0.01, 0.0, 0.0]
    true[0, 2] = np.nan
    crossings = [("m0", "hip"), ("m0", "knee"), ("m1", "knee")]
    metrics = line_of_action_joint_metrics(pred, true, crossings, [True, False, True],
                                           [-1, 4, -1])
    assert (metrics["loa_joint_crossings"], metrics["loa_joint_unit_crossings"],
            metrics["loa_joint_learned"], metrics["loa_joint_n_nan"]) == (3, 2, 2, 1)
    assert metrics["loa_joint_resultant_median_error"] == pytest.approx(0.01)
    assert metrics["loa_joint_unit_p95_deg"] == pytest.approx(1.0)
    kinds = {row["kind"]: row for row in metrics["loa_joint_by_kind"]}
    assert kinds["learned"]["crossings"] == 2 and kinds["served by a pair"]["crossings"] == 1
    # 50 entries at 1 deg and 49 exact (one NaN target dropped): the median is the 1 deg.
    assert kinds["learned"]["unit_median_deg"] == pytest.approx(1.0)
    per_joint = {row["joint"]: row for row in metrics["loa_per_joint"]}
    assert (per_joint["hip"]["crossings"], per_joint["hip"]["learned"]) == (1, 1)
    assert per_joint["knee"]["unit_median_deg"] == pytest.approx(0.0, abs=1e-6)

    text = "\n".join(_joint_section(metrics))
    assert "**Per (muscle, joint) crossing.**" in text
    assert "| `hip` | 1 | 1 |" in text and "| learned | 2 | 2 |" in text
    assert _joint_section({}) == []
