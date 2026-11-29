"""The C++ kernel must be the same evaluator as the Python one.

`cpp/cornish_mtu.hpp` is a second implementation of the forward pass and the closed-form
Jacobian, written for real-time use where torch's per-call overhead is the problem. Two
implementations of one model drift -- so this compiles the header, runs it on weights
exported from a shipped bundle, and compares every length and moment arm against
`MtuModel` on the same poses.

That is not a formality. Building the kernel produced three bugs that all yielded smooth,
plausible, wrong numbers and would have passed any check that did not compare against the
reference:

* the first layer's weight rows were written contiguously while the padded input was
  `[coords | pad | scales]`, so every scale weight sat against a padding slot (74 mm);
* the hidden activations were overwritten in place while still being read as that layer's
  input, so entries below the current index came back already-activated (81 mm);
* the moment-arm scatter wrote a group's block one element at a time in the wrong order.

Both build modes are covered, because they are different code: Eigen when it is
available, and the dependency-free fallback, which is what an embedded target would use.
"""

import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import CARD, SURROGATE, have  # noqa: E402
pytestmark = [
    pytest.mark.skipif(not have(SURROGATE, CARD),
                       reason="bundle not present (git-lfs pull)"),
    pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler"),
]

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPP = os.path.join(REPO, "cpp")

#: Where Eigen might live. Absent is fine -- the fallback is then the only mode tested.
EIGEN_CANDIDATES = ("/usr/include/eigen3", "/usr/local/include/eigen3",
                    "/opt/homebrew/include/eigen3", os.environ.get("EIGEN_ROOT", ""))


def _eigen_root():
    for path in EIGEN_CANDIDATES:
        if path and os.path.isdir(os.path.join(path, "Eigen")):
            return path
    return None


def _build(tmp_path, use_eigen: bool):
    exe = str(tmp_path / ("check_eigen" if use_eigen else "check_plain"))
    cmd = ["g++", "-std=c++20", "-O2", "-DNDEBUG", "-I", CPP,
           os.path.join(CPP, "check.cpp"), "-o", exe]
    if use_eigen:
        cmd[4:4] = ["-I", _eigen_root()]
    else:
        cmd.insert(4, "-DCORNISH_MTU_NO_EIGEN")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"compilation failed:\n{result.stderr[:2000]}")
    return exe


def _run(exe, weights, poses):
    stdin = "\n".join(" ".join(f"{v:.9g}" for v in row) for row in poses)
    out = subprocess.run([exe, weights], input=stdin, capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()
    return [np.fromstring(line, sep=" ") for line in out]


MODES = [pytest.param(False, id="no-eigen"),
         pytest.param(True, id="eigen",
                      marks=pytest.mark.skipif(_eigen_root() is None,
                                               reason="Eigen not installed"))]


def _shipped_models():
    """Every discoverable bundle: C++/Python conformance is a per-model property."""
    import cornish_mtu

    return cornish_mtu.available_models()


@pytest.mark.parametrize("use_eigen", MODES)
@pytest.mark.parametrize("name", _shipped_models())
def test_the_cpp_kernel_reproduces_the_python_model(tmp_path, name, use_eigen):
    """Every length and moment arm, over random poses AND random anthropometry."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_weights

    model = cornish_mtu.load_model(name)
    weights = str(tmp_path / f"{name}.cmtu")
    write_weights(model, weights)
    exe = _build(tmp_path, use_eigen)

    rng = np.random.default_rng(0)
    q = rng.uniform(-0.4, 0.4, (12, model.n_coordinates))
    scales = rng.uniform(0.9, 1.1, (12, model.n_scales))
    rows = _run(exe, weights, np.hstack([q, scales]))
    assert len(rows) == len(q), "the kernel did not emit one row per pose"

    worst_length = worst_arms = 0.0
    for row, qi, si in zip(rows, q, scales):
        length = row[:model.n_muscles]
        arms = row[model.n_muscles:].reshape(model.n_muscles, model.n_coordinates)
        ref_length, ref_arms = model.kinematics(qi, si)
        worst_length = max(worst_length, float(np.abs(length - ref_length).max()))
        worst_arms = max(worst_arms, float(np.abs(arms - ref_arms).max()))

    # float32 weights on both sides, different summation order: ~1e-7 m is roundoff.
    assert worst_length < 1e-5, f"length differs by {worst_length:.3e} m"
    assert worst_arms < 1e-5, f"moment arm differs by {worst_arms:.3e} m"


@pytest.mark.parametrize("use_eigen", MODES)
def test_anthropometry_reaches_the_cpp_kernel(tmp_path, use_eigen):
    """The 74 mm bug: scale factors must move the output, not land on padding.

    A kernel that ignored the scale inputs entirely would pass the comparison above if it
    were ever run at scale 1.0 only, so the response to anthropometry is asserted
    separately -- and against the reference model's own sensitivity, since how much a
    10% scaling moves a length is a property of the model, not something to hard-code.
    """
    import cornish_mtu
    from cornish_mtu.cpp_export import write_weights

    model = cornish_mtu.load_model("rajagopal2016")
    weights = str(tmp_path / "m.cmtu")
    write_weights(model, weights)
    exe = _build(tmp_path, use_eigen)

    q = np.zeros(model.n_coordinates)
    unit, grown = np.ones(model.n_scales), np.ones(model.n_scales) * 1.10
    rows = _run(exe, weights, np.vstack([np.concatenate([q, unit]),
                                         np.concatenate([q, grown])]))
    base, scaled = rows[0][:model.n_muscles], rows[1][:model.n_muscles]

    ref_base, _ = model.kinematics(q, unit)
    ref_scaled, _ = model.kinematics(q, grown)
    reference_moved = float(np.abs(ref_scaled - ref_base).max())
    assert reference_moved > 1e-3, "the probe is vacuous; the reference barely moved"
    assert float(np.abs(scaled - base).max()) > 0.5 * reference_moved, (
        "the kernel barely responded to anthropometry -- scale inputs are not reaching it")
    assert float(np.abs(scaled - ref_scaled).max()) < 1e-5


@pytest.mark.parametrize("use_eigen", MODES)
def test_a_truncated_weight_file_is_rejected(tmp_path, use_eigen):
    """A short read must raise, not evaluate whatever happened to be in memory."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_weights

    model = cornish_mtu.load_model("rajagopal2016")
    weights = tmp_path / "trunc.cmtu"
    write_weights(model, str(weights))
    data = weights.read_bytes()
    weights.write_bytes(data[:len(data) // 2])

    exe = _build(tmp_path, use_eigen)
    result = subprocess.run([exe, str(weights)], input="", capture_output=True, text=True)
    assert result.returncode != 0 or "cornish_mtu" in result.stderr, (
        "a truncated model file was accepted")


def test_the_exported_header_describes_the_model(tmp_path):
    """The file is self-describing so the reader can validate rather than trust."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_weights

    model = cornish_mtu.load_model("rajagopal2016")
    summary = write_weights(model, str(tmp_path / "m.cmtu"))
    assert summary["n_muscles"] == model.n_muscles
    assert summary["n_coordinates"] == model.n_coordinates
    assert summary["groups"] == len(model.surrogate.nets)
    assert (tmp_path / "m.cmtu").read_bytes()[:8] == b"CMTUW\0\0\0"


@pytest.mark.parametrize("use_eigen", MODES)
def test_the_readme_cpp_example_compiles(tmp_path, use_eigen):
    """A code sample that cannot compile is a small lie, and readers try these first.

    The snippet is extracted from README.md rather than retyped here, so it cannot drift
    from what a reader copies. It only has to compile: running it would need a `.cmtu`
    file, which `test_the_cpp_kernel_matches_the_python_model` already covers.

    It caught one defect on being written -- the sample used `muscle` and `coordinate`
    without declaring them, so nobody had ever compiled it.
    """
    readme = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "README.md")
    with open(readme, encoding="utf-8") as fh:
        text = fh.read()

    blocks = re.findall(r"```cpp\n(.*?)```", text, re.DOTALL)
    assert blocks, "no C++ block found in the README"
    snippet = next((b for b in blocks if "model.evaluate" in b), None)
    assert snippet, "the evaluate example was not found in the README's C++ blocks"

    source = tmp_path / "readme_example.cpp"
    body = "\n".join("    " + line if line.strip() else line
                     for line in snippet.splitlines()
                     if not line.startswith("#include"))
    source.write_text(
        '#include <cstddef>\n#include <span>\n#include <vector>\n'
        '#include "cornish_mtu.hpp"\n\nint main() {\n' + body + "\n    (void) r;\n"
        "    (void) lmt;\n    (void) arms;\n    return 0;\n}\n", encoding="utf-8")

    cmd = ["g++", "-std=c++20", "-fsyntax-only", f"-I{CPP}", str(source)]
    if use_eigen:
        cmd.insert(1, f"-I{_eigen_root()}")
    else:
        cmd.insert(1, "-DCORNISH_MTU_NO_EIGEN")
    done = subprocess.run(cmd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
