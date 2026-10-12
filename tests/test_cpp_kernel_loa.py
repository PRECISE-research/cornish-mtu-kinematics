"""The C++ line-of-action kernel must be the same evaluator as the Python one.

The sibling of test_cpp_kernel.py, for LineOfActionModel rather than Model: compiles
cpp/check_loa.cpp against a bundle's exported .loa.cmtu, evaluates it on random poses,
and compares every (muscle, body) pair against MtuModel.line_of_action_by_pair on the
same poses.

Verified by hand against real MSVC (C++20) before this file existed, since this
machine's g++ cannot compile C++20 at all (see test_cpp_kernel.py's own module-level
skip for the same limitation) -- both the Eigen and no-Eigen paths reproduced the
trained network to float32 roundoff (worst absolute difference 4.2e-7 across 25 random
poses on the full rajagopal2016 bundle) and agreed with each other to 8.3e-6. This file
is what lets that be re-checked by CI on every change instead of by hand once.
"""

import os
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import BUNDLE, CARD, SURROGATE, have  # noqa: E402

LOA = os.path.join(BUNDLE, "loa.pt")
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
needs_bundle = pytest.mark.skipif(not have(SURROGATE, CARD, LOA),
                                  reason="bundle not present (git-lfs pull)")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPP = os.path.join(REPO, "cpp")

EIGEN_CANDIDATES = ("/usr/include/eigen3", "/usr/local/include/eigen3",
                    "/opt/homebrew/include/eigen3", os.environ.get("EIGEN_ROOT", ""))


def _eigen_root():
    for path in EIGEN_CANDIDATES:
        if path and os.path.isdir(os.path.join(path, "Eigen")):
            return path
    return None


def _build(tmp_path, use_eigen: bool):
    exe = str(tmp_path / ("check_loa_eigen" if use_eigen else "check_loa_plain"))
    cmd = ["g++", "-std=c++20", "-O2", "-DNDEBUG", "-I", CPP,
           os.path.join(CPP, "check_loa.cpp"), "-o", exe]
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


def _models_with_loa():
    """Every discoverable bundle that ships a line-of-action network."""
    import cornish_mtu

    names = []
    for name in cornish_mtu.available_models():
        bundle = os.path.join(REPO, "models", name)
        if have(os.path.join(bundle, "loa.pt")):
            names.append(name)
    return names


@pytest.mark.parametrize("use_eigen", MODES)
@pytest.mark.parametrize("name", _models_with_loa())
def test_the_cpp_loa_kernel_reproduces_the_python_model(tmp_path, name, use_eigen):
    """Every (muscle, body) pair, over random poses AND random anthropometry.

    One pair per muscle for a bundle whose network is still per-muscle (format 1)."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_loa_weights

    model = cornish_mtu.load_model(name)
    weights = str(tmp_path / f"{name}.loa.cmtu")
    write_loa_weights(model, weights)
    exe = _build(tmp_path, use_eigen)

    rng = np.random.default_rng(1)
    q = rng.uniform(-0.4, 0.4, (12, model.n_coordinates))
    scales = rng.uniform(0.9, 1.1, (12, model.n_scales))
    rows = _run(exe, weights, np.hstack([q, scales]))
    assert len(rows) == len(q), "the kernel did not emit one row per pose"

    unit = np.array(model.line_of_action_pair_unit)
    worst = 0.0
    worst_norm_err = 0.0
    for row, qi, si in zip(rows, q, scales):
        direction = row.reshape(model.n_line_of_action_pairs, 3)
        reference = model.line_of_action_by_pair(qi, si)
        worst = max(worst, float(np.abs(direction - reference).max()))
        norms = np.linalg.norm(direction[unit], axis=-1)
        worst_norm_err = max(worst_norm_err, float(np.abs(norms - 1.0).max()))

    # float32 weights on both sides, different summation order: ~1e-6 is roundoff.
    assert worst < 1e-4, f"direction differs by {worst:.3e}"
    assert worst_norm_err < 1e-4, f"kernel output is not unit-normalised: {worst_norm_err:.3e}"


@needs_bundle
def test_the_exported_loa_kernel_header_is_self_describing(tmp_path):
    """Mirrors test_cpp_kernel.py's header test: validate shapes rather than trust them."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_loa_weights

    model = cornish_mtu.load_model("rajagopal2016")
    summary = write_loa_weights(model, str(tmp_path / "m.loa.cmtu"))
    assert summary["n_muscles"] == model.n_muscles
    assert summary["n_coordinates"] == model.n_coordinates
    assert summary["groups"] == len(model.loa_net.nets)
    assert (tmp_path / "m.loa.cmtu").read_bytes()[:8] == b"CMLOAW\0\0"


@needs_bundle
@pytest.mark.parametrize("use_eigen", MODES)
def test_a_truncated_loa_weight_file_is_rejected(tmp_path, use_eigen):
    """A short read must raise, not evaluate whatever happened to be in memory."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_loa_weights

    model = cornish_mtu.load_model("rajagopal2016")
    weights = tmp_path / "trunc.loa.cmtu"
    write_loa_weights(model, str(weights))
    data = weights.read_bytes()
    weights.write_bytes(data[:len(data) // 2])

    exe = _build(tmp_path, use_eigen)
    result = subprocess.run([exe, str(weights)], input="", capture_output=True, text=True)
    assert result.returncode != 0 or "cornish_mtu" in result.stderr, (
        "a truncated model file was accepted")


@pytest.mark.parametrize("use_eigen", MODES)
def test_the_cpp_kernel_reads_a_per_pair_file(tmp_path, pair_loa_net, use_eigen):
    """Format 2, synthetic so it runs without a bundle: every pair against `forward()`,
    unit pairs normalised and the resultant left at the magnitude the head gives it."""
    from cornish_mtu.cpp_export import write_loa_weights

    weights = str(tmp_path / "pairs.loa.cmtu")
    write_loa_weights(pair_loa_net, weights)
    exe = _build(tmp_path, use_eigen)

    rng = np.random.default_rng(2)
    q = rng.uniform(-0.5, 0.5, (10, 3))
    scales = rng.uniform(0.9, 1.1, (10, 2))
    rows = _run(exe, weights, np.hstack([q, scales]))
    with torch.no_grad():
        reference = pair_loa_net(torch.as_tensor(q, dtype=torch.float32),
                                 torch.as_tensor(scales, dtype=torch.float32)).numpy()
    kernel = np.stack([row.reshape(pair_loa_net.n_pairs, 3) for row in rows])
    assert np.abs(kernel - reference).max() < 1e-5
    resultant = np.linalg.norm(kernel[:, 1], axis=-1)
    assert np.abs(resultant - 1.0).max() > 1e-2, "the resultant pair was normalised"
