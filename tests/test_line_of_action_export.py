"""Exporting the line-of-action network, and the card metadata that goes with it.

`write_weights` never carried the direction network -- it only serialised the length
surrogate. `write_loa_weights` is the sibling that does, in the same row-major, self-
describing layout, and `ModelCard.line_of_action_frame` is where the muscle-to-
attachment-body mapping travels instead of inside the weight file, since it does not
vary with pose or weights (see both docstrings for why).
"""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import BUNDLE, CARD, SURROGATE, have  # noqa: E402
from cornish_mtu.card import ModelCard  # noqa: E402

LOA = os.path.join(BUNDLE, "loa.pt")
pytestmark = pytest.mark.skipif(not have(SURROGATE, CARD, LOA),
                                reason="bundle not present (git-lfs pull)")


def _card(**overrides):
    fields = dict(
        name="t", source_osim="x.osim", source_sha256="abc", opensim_version="4.5",
        muscle_names=["soleus_r", "tibant_r"], coordinate_names=["ankle_angle_r"],
        coordinate_motion_types={"ankle_angle_r": "rotational"}, scale_segment_names=[],
    )
    fields.update(overrides)
    return ModelCard(**fields)


def test_line_of_action_frame_round_trips_through_json(tmp_path):
    card = _card(line_of_action_frame=["tibia_r", "tibia_r"])
    path = tmp_path / "card.json"
    card.to_json(str(path))
    assert ModelCard.from_json(str(path)).line_of_action_frame == ["tibia_r", "tibia_r"]


def test_a_card_written_before_this_field_existed_still_loads(tmp_path):
    """The exact gap `write_loa_weights` motivated closing: an older bundle's card.json
    has no attachment-body mapping key at all, not an empty one, and must still load."""
    path = tmp_path / "card.json"
    _card(line_of_action_frame=["tibia_r", "tibia_r"]).to_json(str(path))
    raw = json.loads(path.read_text())
    del raw["line_of_action_frame"]
    path.write_text(json.dumps(raw))

    assert ModelCard.from_json(str(path)).line_of_action_frame == []


def test_the_exported_loa_header_describes_the_network(tmp_path):
    """Mirrors `test_the_exported_header_describes_the_model` for `write_weights`."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_loa_weights

    model = cornish_mtu.load_model("rajagopal2016")
    summary = write_loa_weights(model, str(tmp_path / "m.loa.cmtu"))
    assert summary["n_muscles"] == model.n_muscles
    assert summary["n_coordinates"] == model.n_coordinates
    assert summary["groups"] == len(model.loa_net.nets)
    assert (tmp_path / "m.loa.cmtu").read_bytes()[:8] == b"CMLOAW\0\0"


def test_a_model_with_no_loa_net_is_refused_not_silently_skipped(tmp_path):
    from cornish_mtu.cpp_export import write_loa_weights

    class NoLoa:
        loa_net = None

    with pytest.raises(ValueError, match="no line-of-action network"):
        write_loa_weights(NoLoa(), str(tmp_path / "m.loa.cmtu"))


def test_the_loa_weights_reproduce_the_python_networks_direction(tmp_path):
    """Not just shapes: read the file back by hand and check it against the model that
    wrote it, on random poses -- the same failure mode `test_cpp_kernel.py`'s header
    guards against (a self-describing but WRONG file passing a shape-only check)."""
    import struct

    import cornish_mtu
    from cornish_mtu.cpp_export import write_loa_weights

    model = cornish_mtu.load_model("rajagopal2016")
    path = tmp_path / "m.loa.cmtu"
    write_loa_weights(model, str(path))
    blob = path.read_bytes()

    assert blob[:8] == b"CMLOAW\0\0"
    (version, n_coordinates, n_muscles, n_scales, n_groups,
     activation, width, depth) = struct.unpack_from("<8i", blob, 8)
    assert version == 1
    assert n_coordinates == model.n_coordinates
    assert n_muscles == model.n_muscles
    assert n_groups == len(model.loa_net.nets)

    # Walk one group's block and rebuild its direction with plain numpy, independent of
    # both `write_loa_weights` and the trained module's own forward() -- reads the file
    # the way a from-scratch reader would have to, rather than re-running the exporter.
    offset = 8 + 8 * 4
    net = model.loa_net.nets[0]
    k = len(model.loa_net.group_coordinates[0])
    m = len(model.loa_net.group_muscles[0])
    kk, mm = struct.unpack_from("<2i", blob, offset)
    assert (kk, mm) == (k, m)
    offset += 8
    offset += 4 * (kk + mm)  # coordinate + muscle indices, already checked via group sizes

    def read_f32(n):
        nonlocal offset
        out = np.frombuffer(blob, dtype="<f4", count=n, offset=offset)
        offset += 4 * n
        return out

    mean = read_f32(kk + n_scales)
    std = read_f32(kk + n_scales)
    w0 = read_f32(width * (kk + n_scales)).reshape(width, kk + n_scales)
    b0 = read_f32(width)
    ws, bs = [], []
    for _ in range(depth - 1):
        ws.append(read_f32(width * width).reshape(width, width))
        bs.append(read_f32(width))
    w_head = read_f32(mm * 3 * width).reshape(mm * 3, width)
    b_head = read_f32(mm * 3)

    rng = np.random.default_rng(1)
    coords = rng.uniform(-0.3, 0.3, kk).astype(np.float32)
    scales = np.ones(n_scales, dtype=np.float32)
    x = (np.concatenate([coords, scales]) - mean) / std
    acts = {0: lambda v: v / (1 + np.exp(-v)), 1: None, 2: np.tanh}  # silu, gelu unused here
    assert activation == 0, "this bundle's activation changed; extend the reference math"
    silu = acts[0]
    h = silu(w0 @ x + b0)
    for w, b in zip(ws, bs):
        h = silu(w @ h + b)
    raw = (w_head @ h + b_head).reshape(mm, 3)
    hand_rolled = raw / np.linalg.norm(raw, axis=-1, keepdims=True)

    with torch.no_grad():
        # `net` (the group's own sub-network) takes its already-reduced coordinate
        # vector directly -- the same `coords` this test built the header check with,
        # not the full model's coordinate vector.
        reference = net(torch.as_tensor(coords).unsqueeze(0),
                        torch.as_tensor(scales).unsqueeze(0)).numpy()[0]

    assert np.abs(hand_rolled - reference).max() < 1e-4, (
        "the exported weights do not reproduce the trained network's direction output")
