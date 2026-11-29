"""Exporting the line-of-action network, and the card metadata that goes with it.

`write_weights` never carried the direction network -- it only serialised the length
surrogate. `write_loa_weights` is the sibling that does, in the same row-major, self-
describing layout, and `ModelCard.line_of_action_frame` is where the muscle-to-
attachment-body mapping travels instead of inside the weight file, since it does not
vary with pose or weights (see both docstrings for why).

A network with one output per (muscle, body) pair writes format 2, which adds the pair
table (each pair's muscle, and whether it is a unit vector); a per-muscle network still
writes format 1. The pair NAMES travel in `ModelCard.line_of_action_pairs`, likewise.
A network with (muscle, joint) crossings writes format 3, which adds the crossing table
(each crossing's muscle, joint index, unit flag and serving pair); without them, or with
`joints=False`, the file is byte for byte format 2.
"""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _paths import BUNDLE, CARD, SURROGATE, have  # noqa: E402
from cornish_mtu.card import ModelCard  # noqa: E402

LOA = os.path.join(BUNDLE, "loa.pt")
needs_bundle = pytest.mark.skipif(not have(SURROGATE, CARD, LOA),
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
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["line_of_action_frame"]
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert ModelCard.from_json(str(path)).line_of_action_frame == []


@needs_bundle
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


def _decode(blob):
    """Decode a `.loa.cmtu` file, format 1, 2 or 3, the way a from-scratch reader must.

    Independent of both `write_loa_weights` and the trained module's own forward(), so a
    self-describing but WRONG file cannot pass by being read back the way it was written.
    A format-3 file's crossing table is in `header["crossings"]`.
    """
    import struct

    assert blob[:8] == b"CMLOAW\0\0"
    offset = 8
    (version,) = struct.unpack_from("<i", blob, offset)
    if version == 3:
        names = ("version", "n_coordinates", "n_muscles", "n_scales", "n_pairs",
                 "n_joints", "n_crossings", "n_groups", "activation", "width", "depth")
    elif version == 2:
        names = ("version", "n_coordinates", "n_muscles", "n_scales", "n_pairs",
                 "n_groups", "activation", "width", "depth")
    else:
        names = ("version", "n_coordinates", "n_muscles", "n_scales", "n_groups",
                 "activation", "width", "depth")
    header = dict(zip(names, struct.unpack_from(f"<{len(names)}i", blob, offset)))
    offset += 4 * len(names)
    header.setdefault("n_crossings", 0)
    if version >= 2:
        n_pairs = header["n_pairs"]
        pair_muscle = list(struct.unpack_from(f"<{n_pairs}i", blob, offset))
        offset += 4 * n_pairs
        unit = list(struct.unpack_from(f"<{n_pairs}i", blob, offset))
        offset += 4 * n_pairs
    else:
        header["n_pairs"] = header["n_muscles"]
        pair_muscle = list(range(header["n_muscles"]))
        unit = [1] * header["n_muscles"]
    crossings = {}
    for key in ("muscle", "joint", "unit", "pair"):
        crossings[key] = list(struct.unpack_from(f"<{header['n_crossings']}i", blob, offset))
        offset += 4 * header["n_crossings"]
    header["crossings"] = crossings

    def f32(n):
        nonlocal offset
        out = np.frombuffer(blob, dtype="<f4", count=n, offset=offset)
        offset += 4 * n
        return out

    width, depth, n_scales = header["width"], header["depth"], header["n_scales"]
    groups = []
    for _ in range(header["n_groups"]):
        k, m = struct.unpack_from("<2i", blob, offset)
        offset += 8
        coords = list(struct.unpack_from(f"<{k}i", blob, offset))
        offset += 4 * k
        outputs = list(struct.unpack_from(f"<{m}i", blob, offset))
        offset += 4 * m
        n_in = k + n_scales
        mean, std = f32(n_in), f32(n_in)
        layers = [(f32(width * n_in).reshape(width, n_in), f32(width))]
        for _ in range(depth - 1):
            layers.append((f32(width * width).reshape(width, width), f32(width)))
        head = (f32(m * 3 * width).reshape(m * 3, width), f32(m * 3))
        groups.append(dict(coords=coords, outputs=outputs, mean=mean, std=std,
                           layers=layers, head=head))
    assert offset == len(blob), "trailing or missing bytes"
    return header, pair_muscle, unit, groups


def _hand_forward(header, unit, groups, q, s):
    """Evaluate a decoded file with plain numpy: (N, n_pairs + n_crossings, 3), the pairs
    and then, for format 3, the crossings -- a pair-served one copied from its pair."""
    assert header["activation"] == 0, "extend the reference math for this activation"
    silu = lambda v: v / (1 + np.exp(-v))  # noqa: E731
    n_pairs, crossings = header["n_pairs"], header["crossings"]
    flags = list(unit) + list(crossings["unit"])
    out = np.zeros((len(q), n_pairs + header["n_crossings"], 3))
    for g in groups:
        h = (np.concatenate([q[:, g["coords"]], s], axis=1) - g["mean"]) / g["std"]
        for w, b in g["layers"]:
            h = silu(h @ w.T + b)
        raw = (h @ g["head"][0].T + g["head"][1]).reshape(len(q), -1, 3)
        for r, output in enumerate(g["outputs"]):
            v = raw[:, r]
            if flags[output]:
                v = v / np.linalg.norm(v, axis=-1, keepdims=True)
            out[:, output] = v
    for c, pair in enumerate(crossings["pair"]):
        if pair >= 0:
            out[:, n_pairs + c] = out[:, pair]
    return out


@needs_bundle
def test_the_loa_weights_reproduce_the_python_networks_direction(tmp_path):
    """Not just shapes: decode the bundle's export by hand and check it against the model
    that wrote it, on random poses and anthropometry -- the same failure mode
    `test_cpp_kernel.py`'s header guards against (a self-describing but WRONG file
    passing a shape-only check). Whichever format the bundle's network writes."""
    import cornish_mtu
    from cornish_mtu.cpp_export import write_loa_weights

    model = cornish_mtu.load_model("rajagopal2016")
    path = tmp_path / "m.loa.cmtu"
    write_loa_weights(model, str(path))
    header, pair_muscle, unit, groups = _decode(path.read_bytes())

    assert header["n_coordinates"] == model.n_coordinates
    assert header["n_muscles"] == model.n_muscles
    assert header["n_pairs"] == model.n_line_of_action_pairs
    assert header["version"] == (3 if model.has_line_of_action_by_joint else 2)
    assert header["n_crossings"] == model.n_joint_crossings
    assert header["n_groups"] == len(model.loa_net.nets)
    assert [model.muscle_names[m] for m in pair_muscle] == \
        [m for m, _b in model.line_of_action_pairs]
    assert [bool(u) for u in unit] == list(model.line_of_action_pair_unit)

    rng = np.random.default_rng(1)
    q = rng.uniform(-0.3, 0.3, (8, model.n_coordinates)).astype(np.float32)
    s = rng.uniform(0.9, 1.1, (8, model.n_scales)).astype(np.float32)
    hand = _hand_forward(header, unit, groups, q, s)
    n_pairs = header["n_pairs"]
    assert np.abs(hand[:, :n_pairs] - model.line_of_action_by_pair(q, s)).max() < 1e-4, (
        "the exported weights do not reproduce the trained network's output")
    if header["n_crossings"]:
        with torch.no_grad():
            joints = model.loa_net.forward_joints(torch.as_tensor(q), torch.as_tensor(s))
        assert np.abs(hand[:, n_pairs:] - joints.numpy()).max() < 1e-4


# -- format 2: one output per (muscle, body) pair --------------------------------------
#
# Synthetic (the `pair_loa_net` fixture), so these run without a bundle.

def test_a_pair_network_is_written_as_format_2_and_decodes_to_its_forward(
        tmp_path, pair_loa_net):
    from cornish_mtu.cpp_export import write_loa_weights

    path = tmp_path / "pairs.loa.cmtu"
    summary = write_loa_weights(pair_loa_net, str(path))
    assert summary["version"] == 2 and summary["n_pairs"] == 7
    header, pair_muscle, unit, groups = _decode(path.read_bytes())
    assert header["version"] == 2
    assert header["n_pairs"] == pair_loa_net.n_pairs
    assert pair_muscle == pair_loa_net.pair_muscle
    assert unit == [int(u) for u in pair_loa_net.unit]

    rng = np.random.default_rng(4)
    q = rng.uniform(-0.5, 0.5, (6, 3)).astype(np.float32)
    s = rng.uniform(0.9, 1.1, (6, 2)).astype(np.float32)
    with torch.no_grad():
        reference = pair_loa_net(torch.as_tensor(q), torch.as_tensor(s)).numpy()
    hand = _hand_forward(header, unit, groups, q, s)
    assert np.abs(hand - reference).max() < 1e-5
    # and the resultant really was left unnormalised
    assert not np.allclose(np.linalg.norm(hand[:, 1], axis=-1), 1.0)


def test_a_per_muscle_network_is_still_written_as_format_1(tmp_path):
    """Old bundles re-export byte-compatibly: a format-1 reader keeps working on them."""
    import struct

    from cornish_mtu.cpp_export import write_loa_weights
    from cornish_mtu.surrogate import GroupedLineOfActionNet, SurrogateConfig, derive_groups

    net = GroupedLineOfActionNet(derive_groups({"m0": ["c0"], "m1": ["c1"]}),
                                 ["c0", "c1"], ["m0", "m1"], 1,
                                 SurrogateConfig(hidden_layers=1, hidden_width=8))
    path = tmp_path / "muscles.loa.cmtu"
    summary = write_loa_weights(net, str(path))
    blob = path.read_bytes()
    assert summary["version"] == 1
    version, n_coordinates, n_muscles, n_scales, n_groups = struct.unpack_from("<5i", blob, 8)
    assert (version, n_coordinates, n_muscles, n_scales, n_groups) == (1, 2, 2, 1, 2)
    header, pair_muscle, unit, _groups = _decode(blob)
    assert pair_muscle == [0, 1] and unit == [1, 1]


# -- format 3: (muscle, joint) crossings beside the pairs --------------------------------


def test_a_network_with_crossings_is_written_as_format_3_and_decodes_to_its_forward(
        tmp_path, joint_loa_net):
    from cornish_mtu.cpp_export import write_loa_weights

    net = joint_loa_net
    path = tmp_path / "joints.loa.cmtu"
    summary = write_loa_weights(net, str(path))
    assert summary["version"] == 3
    assert (summary["n_crossings"], summary["n_joints"]) == (5, 5)
    header, pair_muscle, unit, groups = _decode(path.read_bytes())
    assert header["version"] == 3 and header["n_groups"] == len(net.nets) == 7
    assert pair_muscle == net.pair_muscle and unit == [int(u) for u in net.unit]
    crossings = header["crossings"]
    assert [net.muscle_names[m] for m in crossings["muscle"]] == \
        [c["muscle"] for c in net.crossings]
    assert [net.joint_names[j] for j in crossings["joint"]] == \
        [c["joint"] for c in net.crossings]
    assert crossings["unit"] == [int(c["unit"]) for c in net.crossings]
    assert crossings["pair"] == [c["pair"] for c in net.crossings]
    # Group outputs below n_pairs are pairs; the rest are learned crossings, n_pairs + c.
    learned = sorted(o for g in groups for o in g["outputs"] if o >= header["n_pairs"])
    assert learned == [header["n_pairs"] + c for c, p in enumerate(crossings["pair"])
                       if p < 0]

    rng = np.random.default_rng(5)
    q = rng.uniform(-0.5, 0.5, (6, 3)).astype(np.float32)
    s = rng.uniform(0.9, 1.1, (6, 2)).astype(np.float32)
    with torch.no_grad():
        pairs, joints = net.forward_all(torch.as_tensor(q), torch.as_tensor(s))
    hand = _hand_forward(header, unit, groups, q, s)
    assert np.abs(hand[:, :7] - pairs.numpy()).max() < 1e-5
    assert np.abs(hand[:, 7:] - joints.numpy()).max() < 1e-5
    assert not np.allclose(np.linalg.norm(hand[:, 7], axis=-1), 1.0)   # the resultant


def test_without_crossings_the_file_is_byte_for_byte_format_2(
        tmp_path, pair_loa_net, joint_loa_net):
    """`joints=False` -- and a network with none -- write exactly the pairs-only file."""
    from cornish_mtu.cpp_export import write_loa_weights

    pairs_only, left_out = tmp_path / "pairs.loa.cmtu", tmp_path / "left_out.loa.cmtu"
    assert write_loa_weights(pair_loa_net, str(pairs_only))["version"] == 2
    assert write_loa_weights(joint_loa_net, str(left_out), joints=False)["version"] == 2
    assert pairs_only.read_bytes() == left_out.read_bytes()
