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
    with open(os.path.join(REPO, "models", name, "card.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _readme():
    with open(README, encoding="utf-8") as fh:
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


def test_the_readme_p99_figures_are_the_cards_p99():
    """The sentence tells a reader what to size a real-time budget against.

    Originally this asserted only `p99 >= p50`, which a README quoting p50s in a sentence
    about p99s would pass -- and every p50 satisfies it trivially. The claim is equality
    with the measured p99, so that is what is checked.
    """
    text = _readme()
    match = re.search(r"design against the p99[^.]*?:(.+?)ms", text,
                      re.DOTALL | re.IGNORECASE)
    assert match, "the p99 sentence was not found; update this test if it was reworded"

    quoted = [float(v) for v in re.findall(r"\d+\.\d+", match.group(1))]
    variants = _card("rajagopal2016")["variants"]
    tiers = ("accurate", "fast", "extreme")
    assert len(quoted) == len(tiers), f"expected {len(tiers)} p99 figures, found {quoted}"

    for tier, p99 in zip(tiers, quoted):
        entry = variants[tier]["latency_ms"]["cpp_eigen"]
        assert p99 == pytest.approx(entry["p99"], abs=0.002), (
            f"README quotes p99 {p99} ms for {tier}, card says {entry['p99']} ms")
        assert p99 >= entry["p50"]


def _bundles():
    """Every discoverable bundle, so a new model cannot ship unmeasured.

    Was a hardcoded pair, which is how `arm26` reached a commit with a card carrying
    `moment_arm_mae_m: NaN` and `moment_arm_max_m: 0.0` without any test objecting.
    """
    import cornish_mtu

    return cornish_mtu.available_models()


@pytest.mark.parametrize("name", _bundles())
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


@pytest.mark.parametrize("name", _bundles())
def test_no_card_reports_a_non_finite_or_zero_accuracy_figure(name):
    """A card is the package's accuracy claim; NaN or a zero maximum is not a claim.

    arm26's card shipped `moment_arm_mae_m: NaN` and `moment_arm_max_m: 0.0` from a
    `evaluate` that summed over targets OpenSim had not supplied. The NaN was at least
    visible. The zero was not: `max(0.0, nan)` returns 0.0, so a poisoned maximum reads as
    a perfect one, and "maximum moment-arm error: 0.000 mm" is a claim no fitted model can
    honestly make.

    Both halves are asserted, because only checking `isfinite` would have passed the more
    misleading of the two.
    """
    import math

    card = _card(name)
    for scope, metrics in [("top-level", card.get("metrics", {}))] + [
            (tier, spec.get("metrics", {}))
            for tier, spec in card.get("variants", {}).items()]:
        for key, value in metrics.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            assert math.isfinite(value), f"{name} {scope}: {key} is {value}"
            if key.endswith(("_max_m", "_p95_m", "_mae_m")):
                assert value > 0.0, (
                    f"{name} {scope}: {key} is exactly {value}, which no fitted model "
                    "achieves -- this is the signature of a NaN swallowed by max()")


def test_the_readme_lists_every_shipped_model():
    """A bundle absent from the README is a bundle nobody knows ships.

    Both places are checked: the `available_models()` output in Quick start, which a
    reader will compare against their own console, and the model table, which is where
    they look for what exists. `arm26` was added to neither on its first commit.
    """
    import cornish_mtu

    text = _readme()
    models = cornish_mtu.available_models()

    quoted = re.search(r"available_models\(\)\s*#\s*(\[[^\]]*\])", text)
    assert quoted, "the available_models() example was not found in the README"
    assert eval(quoted.group(1)) == models, (  # noqa: S307 - a literal list in our own docs
        f"README shows {quoted.group(1)}, package ships {models}")

    for name in models:
        assert f"| `{name}` |" in text, f"{name} is not a row in the README model table"


def test_the_changelog_latency_and_model_figures_match_the_cards():
    """The changelog is a release claim and drifts like any other prose.

    It was written quoting `accurate` at 0.309 ms -- a stale figure from when the tables
    reported p50 -- against the card's measured mean of 0.3155. That is the same class of
    error the README test exists for, so the changelog gets the same treatment rather than
    being trusted because it is new.
    """
    import cornish_mtu

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo, "CHANGELOG.md"), encoding="utf-8") as fh:
        text = fh.read()

    variants = _card("rajagopal2016")["variants"]
    row = re.search(r"^\|\s*C\+\+ header, Eigen\s*\|(.+)\|\s*$", text, re.MULTILINE)
    assert row, "the changelog latency row was not found; update this test if reworded"
    cells = [c.strip().replace(" ms", "") for c in row.group(1).split("|") if c.strip()]
    for tier, cell in zip(("accurate", "fast", "extreme"), cells):
        measured = variants[tier]["latency_ms"]["cpp_eigen"]["mean"]
        assert float(cell) == pytest.approx(measured, abs=0.002), (
            f"changelog says {tier} = {cell} ms, card says {measured} ms")

    # Every shipped model must appear, with the muscle count the bundle actually has.
    for name in cornish_mtu.available_models():
        entry = re.search(rf"^\|\s*`{re.escape(name)}`\s*\|\s*(\d+)\s*\|",
                          text, re.MULTILINE)
        assert entry, f"{name} is missing from the changelog model table"
        claimed = int(entry.group(1))
        # From the CARD, not by loading the model: the count is metadata, and loading
        # weights would make this fail on a checkout without git-LFS, where the card is
        # present and the `.pt` is a pointer.
        actual = len(_card(name)["muscle_names"])
        assert claimed == actual, (
            f"changelog says {name} has {claimed} muscles, the bundle has {actual}")


def test_the_readme_moment_arm_budget_percentages_match_the_cards():
    """The `extreme`-tier caveat quotes a percentage of the reference tolerance.

    It said 92% for `rajagopal2016` long after the per-axis retrain moved that tier to
    0.1901%, i.e. 76%. The latency table was pinned to the cards and this sentence was
    not, so it drifted for two releases' worth of commits while the table stayed honest.
    A number in prose is still a number.
    """
    import cornish_mtu

    text = _readme()
    sentence = re.search(r"`extreme` uses (.+?), so check it against your own tolerance",
                         text, re.DOTALL)
    assert sentence, "the extreme-tier budget sentence was not found; update this test"

    quoted = re.findall(r"(\d+)% (?:of the moment-arm budget )?on\s+`(\w+)`",
                        sentence.group(1))
    assert quoted, "the budget sentence quotes no percentages; update this test"
    for percent, name in quoted:
        measured = _card(name)["variants"]["extreme"]["moment_arm_mfe_pct"] / 0.25 * 100
        assert abs(int(percent) - measured) < 1.0, (
            f"README says {name}'s extreme tier uses {percent}% of the moment-arm "
            f"budget; the card gives {measured:.0f}%")

    # Every bundle shipping an `extreme` tier must appear. The sentence used to name two
    # models by hand, so a fifth bundle could ship the tightest margin in the package
    # while the caveat went on quoting the old worst case as if it were the limit.
    shipped = {name for name in cornish_mtu.available_models()
               if "extreme" in _card(name).get("variants", {})}
    assert shipped == {name for _, name in quoted}, (
        f"the budget sentence names {sorted(n for _, n in quoted)}, but these bundles "
        f"ship an extreme tier: {sorted(shipped)}")


def test_every_command_the_readme_documents_is_an_installed_entry_point():
    """A documented command that pip does not install is "command not found".

    `cornish-mtu-export-cpp` was documented in the command table AND used in the C++
    section's worked example, but was missing from `[project.scripts]` -- so the first
    step of the documented C++ workflow failed for anyone who installed the package
    rather than running from a checkout, which is why it went unnoticed here.

    Parsed with a regex rather than `tomllib` because the package supports Python 3.10,
    where `tomllib` does not exist.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo, "pyproject.toml"), encoding="utf-8") as fh:
        pyproject = fh.read()

    block = pyproject.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    declared = set(re.findall(r"^([\w-]+)\s*=", block, re.MULTILINE))
    assert declared, "no console scripts found; update this test if the section moved"
    assert len(declared) == len(re.findall(r"^([\w-]+)\s*=", block, re.MULTILINE)), (
        "a console script is declared twice; the later one silently wins")

    text = _readme()
    documented = set(re.findall(r"`(cornish-mtu-[\w-]+)`", text))
    documented |= set(re.findall(r"^(cornish-mtu-[\w-]+)\s", text, re.MULTILINE))

    missing = documented - declared
    assert not missing, (
        f"the README documents {sorted(missing)}, which pip does not install")

    # And the reverse: a command that installs but is documented nowhere is a feature
    # nobody can find. `cornish-mtu-fetch-model` was in that state while two other
    # documents referred readers to it by name.
    undocumented = declared - documented
    assert not undocumented, (
        f"pip installs {sorted(undocumented)}, which the README never mentions")


def test_the_cpp_header_perf_block_matches_the_card():
    """The header's table is documentation too, and nothing parsed it.

    Its figures went stale once already -- measured before the per-axis pelvis retrain
    changed the input width, so they described a network the package no longer ships. A
    C++ user reads this block and never opens the README.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo, "cpp", "cornish_mtu.hpp"), encoding="utf-8") as fh:
        header = fh.read()

    variants = _card("rajagopal2016")["variants"]
    tiers = ("accurate", "fast", "extreme")
    rows = {
        "Python, RealtimeEvaluator": "python_fused",
        "this header, no Eigen": "cpp_plain",
        "this header, with Eigen": "cpp_eigen",
    }
    for label, key in rows.items():
        line = re.search(rf"^//\s+{re.escape(label)}\s+(.+)$", header, re.MULTILINE)
        assert line, f"row {label!r} not found in the header perf block"
        quoted = [float(v) for v in line.group(1).split()]
        assert len(quoted) == len(tiers), f"{label}: expected 3 figures, got {quoted}"
        for tier, value in zip(tiers, quoted):
            measured = variants[tier]["latency_ms"][key]["mean"]
            assert value == pytest.approx(measured, abs=0.002), (
                f"header says {label} / {tier} = {value} ms, card says {measured} ms")


def test_the_readme_tier_counts_match_what_the_bundles_ship():
    """"Three tiers" was true until a model shipped fewer, and then it was a promise.

    `gait2392` ships one: `fast` reaches 0.314% moment-arm %MFE and `extreme` 0.499%
    against a 0.25% limit, so neither is shipped. A reader who assumed three would write
    `variant="fast"` and get a KeyError at runtime.
    """
    import cornish_mtu

    text = _readme()
    words = {1: "one", 2: "two", 3: "three"}

    # Search ONLY the sentence that states the counts. Scanning the whole README matched
    # "`gait2392` ... three" in an unrelated sentence about the pelvis taking three scale
    # factors, and reported a documentation error that did not exist.
    sentence = re.search(r"the count is per model:(.+?)\.", text, re.DOTALL)
    assert sentence, ("the per-model tier sentence was not found; update this test if it "
                      "was reworded")
    claims = sentence.group(1)

    for name in cornish_mtu.available_models():
        count = len(cornish_mtu.available_variants(name))
        claim = re.search(rf"`{re.escape(name)}`[^`]{{0,60}}?\b(one|two|three)\b", claims)
        assert claim, f"the tier sentence does not say how many tiers {name} ships"
        assert claim.group(1) == words[count], (
            f"README says {name} ships {claim.group(1)} tiers, it ships {count}")


@pytest.mark.parametrize("name", _bundles())
def test_every_bundle_carries_the_files_the_readme_promises(name):
    """The README's layout block is a contract about what a bundle contains.

    `rajagopal2016` shipped with no `NOTES.md` for months: its validation report therefore
    had no model-notes section, and its per-axis pelvis evidence lived in the README as
    model-specific detail instead. Nothing objected, because nothing checked.

    Weights and samples are checked for presence only, not content: on a checkout without
    git-LFS they are pointer stubs, which is a valid state for this test.
    """
    bundle = os.path.join(REPO, "models", name)
    for filename in ("surrogate.pt", "loa.pt", "card.json", "samples.npz",
                     "validation.md", "PROVENANCE.md", "NOTES.md"):
        assert os.path.exists(os.path.join(bundle, filename)), (
            f"{name} has no {filename}; the README's layout block says every bundle does")

    figures = os.path.join(bundle, "validation")
    assert os.path.isdir(figures), f"{name} has no validation/ figure directory"

    # One per-muscle figure per muscle, and every one linked from the report.
    muscles = _card(name)["muscle_names"]
    panels = os.listdir(os.path.join(figures, "muscles"))
    assert len(panels) == len(muscles), (
        f"{name}: {len(panels)} per-muscle figures for {len(muscles)} muscles")
    with open(os.path.join(bundle, "validation.md"), encoding="utf-8") as fh:
        report = fh.read()
    assert report.count("validation/muscles/") == len(muscles), (
        f"{name}: the report links {report.count('validation/muscles/')} panels of "
        f"{len(muscles)}")
