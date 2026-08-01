"""Numbers quoted in the README must come from a model card.

Documentation drifts silently: weights get retrained, a table is not updated, and the
README keeps quoting a figure that no longer describes anything. Worse, a number can be
written down that was never measured at all. Both happened here before this test existed:

* `arms_wrist_hand`'s no-Eigen latency for the default tier was copied from
  `rajagopal2016` (0.829 ms) and had never been run on that model. Measured, it is
  1.092 ms.
* `rajagopal2016`'s `fast` Python latency was recorded as 0.20 ms, taken from an
  *untrained* network of that shape and measured with `torch.compile`, while sitting in a
  column of eager numbers. Measured properly on the shipped weights it is 0.296 ms.

`tests/test_variants.py::test_the_declared_accuracy_matches_the_weights_that_ship`
re-measures the cards against the weights, so with this test the chain runs
weights -> card -> README and a number cannot survive anywhere in it unsupported.
"""

import json
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(REPO, "README.md")


def _card(name):
    with open(os.path.join(REPO, "models", name, "card.json")) as fh:
        return json.load(fh)


def _readme():
    with open(README) as fh:
        return fh.read()


def test_the_readme_latency_table_matches_the_cards():
    """Every millisecond figure in the single-frame table must be in a card.

    The table is `rajagopal2016`, one row per evaluation path and one column per tier.
    """
    text = _readme()
    variants = _card("rajagopal2016")["variants"]

    rows = {
        "RealtimeEvaluator": "python_fused",
        "C++ header, no Eigen": "cpp_plain",
        "C++ header, with Eigen": "cpp_eigen",
    }
    tiers = ["accurate", "fast", "extreme"]

    for label, key in rows.items():
        # Rows may be bold or wrapped in backticks; match on the label text alone.
        pattern = rf"^\|[^|]*{re.escape(label)}[^|]*\|(.+)\|\s*$"
        match = re.search(pattern, text, re.MULTILINE)
        assert match, f"row {label!r} not found in the README latency table"

        cells = [c.strip().strip("*").replace(" ms", "").strip()
                 for c in match.group(1).split("|")]
        cells = [c for c in cells if c]
        assert len(cells) == len(tiers), (
            f"row {label!r} has {len(cells)} figures for {len(tiers)} tiers: {cells}")

        for tier, cell in zip(tiers, cells):
            # Cells read "0.309 ± 0.011"; the mean is what the card must agree with.
            claimed = float(cell.split("±")[0].strip())
            measured = variants[tier]["latency_ms"][key]["mean"]
            assert claimed == pytest.approx(measured, abs=0.002), (
                f"README says {label} / {tier} = {claimed} ms, "
                f"card says {measured} ms")


def test_the_readme_p99_figures_are_not_below_the_p50():
    """A p99 quoted under its own p50 would be arithmetically impossible.

    Cheap, but it is exactly the kind of transposition that survives review.
    """
    text = _readme()
    match = re.search(r"design against the p99[^.]*?:(.+?)ms", text,
                      re.DOTALL | re.IGNORECASE)
    assert match, "the p99 sentence was not found; update this test if it was reworded"

    quoted = [float(v) for v in re.findall(r"\d+\.\d+", match.group(1))]
    variants = _card("rajagopal2016")["variants"]
    p50s = [variants[t]["latency_ms"]["cpp_eigen"]["p50"]
            for t in ("accurate", "fast", "extreme")]
    assert len(quoted) == len(p50s), f"expected {len(p50s)} p99 figures, found {quoted}"
    for p99, p50 in zip(quoted, p50s):
        assert p99 >= p50, f"quoted p99 {p99} ms is below the card's p50 {p50} ms"


@pytest.mark.parametrize("name", ["rajagopal2016", "arms_wrist_hand"])
def test_every_card_latency_figure_is_present_for_every_tier(name):
    """A tier missing a figure means an unmeasured configuration, not a default.

    The cards previously carried `python_fused` for two of six tiers, which is how a
    number copied from another model went unnoticed.
    """
    for tier, spec in _card(name)["variants"].items():
        latency = spec.get("latency_ms", {})
        for key in ("cpp_eigen", "cpp_plain", "python_fused"):
            assert key in latency, f"{name}/{tier} has no measured {key}"
            entry = latency[key]
            for stat in ("mean", "std", "p50", "p99"):
                assert stat in entry, f"{name}/{tier} {key} has no {stat}"
            assert entry["mean"] > 0, f"{name}/{tier} {key} mean is not a positive time"
            assert entry["std"] >= 0, f"{name}/{tier} {key} std is negative"
            assert entry["p99"] >= entry["p50"], (
                f"{name}/{tier} {key}: p99 {entry['p99']} below p50 {entry['p50']}")


def test_the_readme_quotes_no_model_specific_tier_tables():
    """Per-model tier tables live in the validation reports, not the README.

    Two copies of the same table drift apart; the report's is generated from the card.
    """
    text = _readme()
    assert "| `accurate` (default) |" not in text, (
        "a per-model tier table is back in the README; it belongs in the validation "
        "report, which generates it from the card")
