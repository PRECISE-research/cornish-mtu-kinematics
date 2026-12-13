"""`cornish-mtu-add-model` end steps that need neither OpenSim nor training."""

import pathlib

import pytest

pytest.importorskip("torch")


@pytest.mark.parametrize("name", ["my_model", "arm26"])
def test_the_report_is_written_for_the_bundle_just_built(tmp_path, monkeypatch, name):
    """A bundle under `--models-root` is reported, not missed or mistaken for another.

    The report looks its bundle up by name. One written outside the search path used to
    fail with "unknown model" after training had finished (`my_model`), and one sharing
    a built-in bundle's name would have been reported as that bundle instead (`arm26`).
    """
    import cornish_mtu.registry as registry
    import cornish_mtu.validation as validation
    from cornish_mtu.cli.add_model import _report

    monkeypatch.setattr(registry, "_REGISTERED", {})
    bundle = tmp_path / "models" / name
    bundle.mkdir(parents=True)
    (bundle / "card.json").write_text("{}", encoding="utf-8")

    reported = []
    monkeypatch.setattr(validation, "generate_report",
                        lambda n, **kwargs: reported.append(registry.bundle_dir(n)))
    _report(name, str(bundle))
    assert reported == [pathlib.Path(bundle)]
