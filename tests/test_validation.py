"""The validation report generator (engine-free, from cached held-out samples).

Checks it produces the Cornish-style figures + a `validation.md` whose metrics
match the surrogate's recorded accuracy. Uses a capped held-out subset for speed.
"""

import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from _paths import CARD, SAMPLES, SURROGATE  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (os.path.exists(SURROGATE) and os.path.exists(SAMPLES) and os.path.exists(CARD)),
    reason="rajagopal2016 bundle + samples not present (git-lfs pull)")


def test_generate_report_writes_markdown_and_plots(tmp_path):
    from cornish_mtu.validation import generate_report

    report = generate_report("rajagopal2016", out_dir=str(tmp_path), limit=2000)
    assert os.path.exists(report)

    plot_dir = tmp_path / "validation"
    for png in ("length_scatter.png", "moment_arm_scatter.png", "loa_error_hist.png",
                "per_muscle_rmse.png", "error_hist.png", "rom_curves.png"):
        assert (plot_dir / png).exists(), f"missing plot {png}"

    text = open(report).read()
    assert "rajagopal2016" in text
    assert "Rajagopal2016.osim" in text
    assert "## Accuracy" in text
    # embeds the figures it wrote
    assert "validation/length_scatter.png" in text


def test_report_metrics_match_the_card(tmp_path):
    """The held-out metrics the report recomputes must match the card's stored ones.

    Same held-out split (recovered from the seed), so on the full split they are
    identical; on the capped subset used here they agree closely.
    """
    import json

    from cornish_mtu.validation import (_held_out_split, _metrics)
    from cornish_mtu.registry import load_model
    from cornish_mtu.surrogate import load_dataset, restrict_to_coordinates

    card = json.load(open(CARD))
    model = load_model("rajagopal2016")
    data = restrict_to_coordinates(load_dataset(SAMPLES), list(model.coordinate_names))
    n = data["coordinates"].shape[0]
    val = _held_out_split(n, card["samples"]["seed"], card["samples"]["validation_fraction"])

    q, scales = data["coordinates"][val], data["scale_factors"][val]
    import numpy as np
    m = _metrics(model.length(q, scales), data["lmt"][val],
                 model.moment_arms(q, scales), data["moment_arms"][val],
                 np.asarray(data["spanned_mask"], dtype=bool))

    assert m["length_mae_m"] == pytest.approx(card["metrics"]["length_mae_m"], rel=1e-3)
    assert m["moment_arm_mae_m"] == pytest.approx(card["metrics"]["moment_arm_mae_m"], rel=1e-3)
    assert m["length_median_rel"] == pytest.approx(card["metrics"]["length_median_rel"], rel=1e-2)
