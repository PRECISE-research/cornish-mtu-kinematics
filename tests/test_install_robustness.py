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

from _paths import opensim_or_skip  # noqa: E402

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
    (bundle / "card.json").write_text("{}", encoding="utf-8")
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
    pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8")

    project = pyproject.split("[project]", 1)[1].split("\n[", 1)[0]
    assert not re.search(r"^version\s*=", project, re.MULTILINE), (
        "pyproject.toml declares a static version; it must stay dynamic so "
        "cornish_mtu.__version__ is the only source")
    assert 'version = { attr = "cornish_mtu.__version__" }' in pyproject

    # And the one source must be a version, not a placeholder.
    assert re.fullmatch(r"\d+\.\d+\.\d+([.-]\w+)?", cornish_mtu.__version__), (
        f"__version__ is {cornish_mtu.__version__!r}")


def test_every_text_file_opened_names_its_encoding():
    """Text I/O must say `encoding="utf-8"`, not take the platform default (#11).

    On Windows that default is cp1252, and `validation.md` carries characters it cannot
    encode (the `v̂` of its vector-error note), so writing the report crashed there and
    nowhere else -- as did the tests reading the README. Checked in the source, since
    CI's runners default to UTF-8 and would never see it fail.
    """
    import ast

    repo = pathlib.Path(__file__).resolve().parent.parent
    missing = []
    for path in sorted([*(repo / "src").rglob("*.py"), *(repo / "tests").rglob("*.py")]):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "open":
                mode = node.args[1] if len(node.args) > 1 else next(
                    (k.value for k in node.keywords if k.arg == "mode"), None)
                if isinstance(mode, ast.Constant) and "b" in mode.value:
                    continue
            elif not (isinstance(func, ast.Attribute)
                      and func.attr in ("read_text", "write_text")):
                continue
            if not any(k.arg == "encoding" for k in node.keywords):
                missing.append(f"{path.relative_to(repo)}:{node.lineno}")
    assert not missing, f"text I/O without an explicit encoding: {missing}"


def test_every_declared_console_script_target_resolves():
    """`module:function` in [project.scripts] must actually import and be callable.

    A typo'd target installs cleanly and fails only when a user runs the command, with a
    traceback from inside pip's generated wrapper rather than from this package. Nothing
    else in the suite imports the CLI modules, so this is the only check that they load
    at all.

    Each is imported in a SUBPROCESS: several CLI modules legitimately import OpenSim, and
    doing that in the test process would pull the engine into a suite that asserts
    elsewhere it stays out.
    """
    import re
    import subprocess
    import sys

    repo = pathlib.Path(__file__).resolve().parent.parent
    block = (repo / "pyproject.toml").read_text(encoding="utf-8").split(
        "[project.scripts]", 1)[1].split("\n[", 1)[0]
    targets = dict(re.findall(r"^([\w-]+)\s*=\s*\"([^\"]+)\"", block, re.MULTILINE))
    assert targets, "no console scripts parsed; update this test if the section moved"

    program = "\n".join([
        "import importlib, sys",
        "bad = []",
        f"for name, target in {targets!r}.items():",
        "    module, _, func = target.partition(':')",
        "    try:",
        "        obj = getattr(importlib.import_module(module), func)",
        "    except Exception as exc:",
        # A target that needs OpenSim cannot import where OpenSim is absent, which
        # is not a broken console script -- it is the documented arrangement (the
        # engine is needed to BUILD a surrogate, never to use one). Every other
        # target is still checked, which is what this test is for.
        "        if isinstance(exc, ImportError) and 'OpenSim' in str(exc):",
        "            continue",
        "        bad.append(f'{name} -> {target}: {type(exc).__name__}: {exc}')",
        "        continue",
        "    if not callable(obj):",
        "        bad.append(f'{name} -> {target}: not callable')",
        "print('\\n'.join(bad))",
        "sys.exit(1 if bad else 0)",
    ])
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                          cwd=str(repo))
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_half_loaded_opensim_raises_the_actionable_hint():
    """`from pyopensim import simbody, ...` can succeed while the submodules are unusable.

    pyopensim catches its own shared-library load failures, prints a warning, and leaves
    the names bound to objects that are not modules. The `except ImportError` around the
    import therefore does not fire, and the first symptom was `TypeError: vars() argument
    must have __dict__` from the namespace-flattening loop -- on exactly the configuration
    the hint exists for (OpenSim installed, its runtime libraries not on the loader path,
    which on this project is what forgetting to source the env script produces).

    A TypeError from `vars()` tells a user nothing. This asserts they get the install
    guidance instead.
    """
    import types

    # Reaching `_require_real_modules` means importing the module that refuses to import
    # without OpenSim. The state under test -- pyopensim installed but its shared
    # libraries unloadable -- cannot arise where pyopensim is not installed at all.
    opensim_or_skip()

    from cornish_mtu.opensim.env import _require_real_modules

    real = types.ModuleType("real")
    _require_real_modules((real, real))          # all good: must not raise

    with pytest.raises(ImportError, match="OpenSim"):
        _require_real_modules((real, object(), real))
