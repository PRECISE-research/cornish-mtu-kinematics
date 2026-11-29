"""OpenSim `.mot`/`.sto` interoperability -- engine-free.

`read_storage`/`write_storage` are pure text I/O and need no surrogate; the model
methods (`compute_from_motion`, `write_muscle_analysis`, `analyze`) need the bundle.
The load-bearing check is the degree->radian conversion an IK `.mot` demands.
"""

import os

import numpy as np
import pytest

from cornish_mtu.io_osim import read_storage, write_storage

# -- pure storage I/O (no surrogate) ----------------------------------------


def test_storage_round_trips(tmp_path):
    path = str(tmp_path / "x.sto")
    time = np.linspace(0, 0.05, 6)
    cols = {"a": np.arange(6.0), "b": np.linspace(-1, 1, 6)}
    write_storage(path, time, cols, in_degrees=True, name="x")

    t, c, meta = read_storage(path)
    assert meta.in_degrees is True
    assert meta.labels == ["time", "a", "b"]
    assert np.allclose(t, time)
    assert np.allclose(c["a"], cols["a"]) and np.allclose(c["b"], cols["b"])


def test_read_parses_a_hand_written_mot(tmp_path):
    text = (
        "subject01\nversion=1\nnRows=2\nnColumns=3\ninDegrees=yes\nendheader\n"
        "time\tknee_angle_r\thip_flexion_r\n"
        "0.00\t10.0\t5.0\n0.01\t20.0\t6.0\n"
    )
    path = tmp_path / "ik.mot"
    path.write_text(text, encoding="utf-8")
    t, c, meta = read_storage(str(path))
    assert meta.in_degrees is True and meta.name == "subject01"
    assert np.allclose(t, [0.0, 0.01])
    assert np.allclose(c["knee_angle_r"], [10.0, 20.0])


# -- model methods (need the bundle) ----------------------------------------

from _paths import SURROGATE, have  # noqa: E402
needs_bundle = pytest.mark.skipif(not have(SURROGATE),
                                  reason="rajagopal2016 bundle not present (git-lfs pull)")


@pytest.fixture(scope="module")
def model():
    torch = pytest.importorskip("torch")  # noqa: F841
    import cornish_mtu

    return cornish_mtu.load_model("rajagopal2016")


@needs_bundle
def test_compute_from_motion_converts_degrees_and_ignores_extras(model, tmp_path, recwarn):
    n = 5
    time = np.linspace(0, 0.04, n)
    cols = {c: np.linspace(-10, 30, n) for c in model.coordinate_names if c != "ankle_angle_l"}
    cols["pelvis_tx"] = np.linspace(0, 0.1, n)      # extra column, must be ignored
    mot = str(tmp_path / "subject_ik.mot")
    write_storage(mot, time, cols, in_degrees=True, name="subject_ik")

    result = model.compute_from_motion(mot)
    assert result.length_array.shape == (n, model.n_muscles)
    assert np.allclose(result.time, time)
    assert any("ankle_angle_l" in str(w.message) for w in recwarn)   # missing coord warned

    # deg->rad: feeding the equivalent radian matrix must match exactly.
    q_rad = np.zeros((n, model.n_coordinates))
    for j, c in enumerate(model.coordinate_names):
        if c in cols and c != "pelvis_tx":
            q_rad[:, j] = np.deg2rad(cols[c])
    assert np.allclose(result.length_array, model.length(q_rad))


@needs_bundle
def test_analyze_writes_readable_muscle_analysis_files(model, tmp_path):
    n = 4
    time = np.linspace(0, 0.03, n)
    cols = {c: np.linspace(0, 20, n) for c in model.coordinate_names}
    mot = str(tmp_path / "trial.mot")
    write_storage(mot, time, cols, in_degrees=True, name="trial")

    result = model.compute_from_motion(mot)
    paths = model.analyze(mot, str(tmp_path / "out"), prefix="trial")

    # one Length + one MomentArm per coordinate
    assert any(p.endswith("_MuscleAnalysis_Length.sto") for p in paths)
    assert sum("_MuscleAnalysis_MomentArm_" in p for p in paths) == model.n_coordinates

    length_file = [p for p in paths if p.endswith("_Length.sto")][0]
    t, c, meta = read_storage(length_file)
    assert meta.in_degrees is False                       # lengths are metres, not angles
    assert set(model.muscle_names) <= set(c)
    back = np.column_stack([c[m] for m in model.muscle_names])
    assert np.allclose(back, result.length_array, atol=1e-6)

    ma_file = [p for p in paths if "MomentArm_knee_angle_r" in p][0]
    _t, ca, _m = read_storage(ma_file)
    j = model.coordinate_names.index("knee_angle_r")
    back_arm = np.column_stack([ca[m] for m in model.muscle_names])
    assert np.allclose(back_arm, result.moment_arm_array[:, :, j], atol=1e-6)
