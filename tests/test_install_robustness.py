"""First-run failures must name their actual cause.

Both cases here are things that happen on a machine where the package has never
worked, which is exactly when a cryptic error costs the most time:

* the clone was made without git-LFS, so every `.pt`/`.npz` is a ~130-byte text
  stub and `torch.load` fails deep inside unpickling, saying nothing about LFS;
* the package was installed with `pip install .` rather than `-e .`, so it lives
  under site-packages, the shipped `models/` directory is nowhere near it, and
  every model name reports "unknown model" as though the name were wrong.

Neither is hypothetical -- they are the two ways a correct clone-and-install goes
wrong on a fresh Windows or macOS machine. Engine-free; no bundle required.
"""

import pathlib

import pytest

from cornish_mtu import registry  # noqa: E402

LFS_STUB = (b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:0123456789abcdef\nsize 12345\n")


def test_an_unfetched_lfs_pointer_is_reported_as_one(tmp_path):
    """The message must say `git lfs pull`, not fail somewhere inside torch."""
    stub = tmp_path / "surrogate.pt"
    stub.write_bytes(LFS_STUB)

    with pytest.raises(RuntimeError, match="git-LFS pointer"):
        registry.check_not_lfs_pointer(stub)
    with pytest.raises(RuntimeError, match="git lfs pull"):
        registry.check_not_lfs_pointer(stub)


def test_a_real_file_and_a_missing_file_both_pass_through(tmp_path):
    """The guard must be invisible in every case except the one it is for.

    A missing file is deliberately NOT this check's error to raise -- the caller
    that opens it gives a better message than a pre-flight check can.
    """
    real = tmp_path / "surrogate.pt"
    real.write_bytes(b"PK\x03\x04" + b"\x00" * 64)          # a torch zip, near enough
    registry.check_not_lfs_pointer(real)
    registry.check_not_lfs_pointer(tmp_path / "absent.pt")


def test_the_builtin_models_root_is_found_in_this_layout():
    """Whatever layout the tests run from, discovery must resolve to a real directory."""
    assert registry._builtin_root().is_dir(), (
        "the shipped models/ directory was not found from "
        f"{pathlib.Path(registry.__file__).resolve()}")


def test_no_bundles_at_all_blames_the_install_not_the_model_name(monkeypatch):
    """With no models anywhere, "unknown model 'x'" is a misleading diagnosis.

    This is the `pip install .` case. The name is fine; the bundles are elsewhere.
    """
    monkeypatch.setattr(registry, "model_roots", lambda: [])
    monkeypatch.setattr(registry, "_REGISTERED", {})

    with pytest.raises(KeyError) as excinfo:
        registry.bundle_dir("rajagopal2016")
    message = str(excinfo.value)
    assert "NO bundles were found" in message
    assert "pip install -e ." in message
    assert "CORNISH_MTU_MODELS" in message


def test_a_wrong_name_alongside_real_bundles_still_says_so(monkeypatch, tmp_path):
    """The opposite case must not be swallowed by the new one: here the name IS wrong."""
    bundle = tmp_path / "present"
    bundle.mkdir()
    (bundle / "card.json").write_text("{}")
    monkeypatch.setattr(registry, "model_roots", lambda: [tmp_path])
    monkeypatch.setattr(registry, "_REGISTERED", {})

    with pytest.raises(KeyError, match="present"):
        registry.bundle_dir("typo_in_the_name")


def test_the_version_has_exactly_one_source():
    """`pyproject.toml` must read the version from the package, not restate it.

    Two literals drift: the packaged metadata says one thing and `cornish_mtu.__version__`
    another, and nothing in a test suite notices because each is internally consistent.
    The dynamic hook makes `cornish_mtu/__init__.py` the only place the number appears.
    """
    import re

    import cornish_mtu

    repo = pathlib.Path(__file__).resolve().parent.parent
    pyproject = (repo / "pyproject.toml").read_text()

    project = pyproject.split("[project]", 1)[1].split("\n[", 1)[0]
    assert not re.search(r"^version\s*=", project, re.MULTILINE), (
        "pyproject.toml declares a static version; it must stay dynamic so "
        "cornish_mtu.__version__ is the only source")
    assert 'version = { attr = "cornish_mtu.__version__" }' in pyproject

    # And the one source must be a version, not a placeholder.
    assert re.fullmatch(r"\d+\.\d+\.\d+([.-]\w+)?", cornish_mtu.__version__), (
        f"__version__ is {cornish_mtu.__version__!r}")
