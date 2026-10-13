"""Export a trained surrogate to the flat binary the C++ kernel reads.

The C++ kernel (`cpp/cornish_mtu.hpp`) exists for real-time use -- biofeedback rigs,
wearables, anything that wants one pose evaluated inside a control loop with no Python
and no torch runtime. It needs the weights in a form it can `mmap`-simply read, so this
writes them exactly as they sit in the trained model: **no re-fitting, no re-ordering, no
re-training**. The C++ side is an evaluator for these weights, not a second model.

Layout, little-endian throughout. Matrices are row-major `(out, in)` -- torch's own
`nn.Linear.weight` layout -- so the writer never transposes and the reader's inner loop
walks contiguous memory:

    char[8]   "CMTUW\0\0\0"
    int32     format version (1)
    int32     n_coordinates, n_muscles, n_scales, n_groups
    int32     activation (0 silu, 1 gelu, 2 tanh)
    int32     width, depth
    per group:
      int32   n_group_coordinates (k), n_group_muscles (m)
      int32   [k] coordinate indices into the global coordinate vector
      int32   [m] muscle indices into the global muscle vector
      float32 [k + n_scales] input mean, then input std
      float32 [m] length mean, then length std
      float32 [width * (k + n_scales)] W0, [width] b0
      float32 [width * width] W, [width] b          x (depth - 1)
      float32 [m * width] W_head, [m] b_head

The header is self-describing so the reader can validate shapes rather than trust them:
a silently mis-shaped weight block would produce smooth, plausible, wrong numbers, which
is the failure mode this whole package keeps having to guard against.

    cornish-mtu-export-cpp rajagopal2016 --out rajagopal2016.cmtu
"""

from __future__ import annotations

import argparse
import struct

import numpy as np
import torch
from torch import nn

MAGIC = b"CMTUW\0\0\0"
VERSION = 1
LOA_MAGIC = b"CMLOAW\0\0"
#: The newest line-of-action format: 3 carries (muscle, joint) crossings. A network
#: without them -- or written with `joints=False` -- is format 2 (pairs) or 1 (muscles).
LOA_VERSION = 3
ACTIVATIONS = {"silu": 0, "gelu": 1, "tanh": 2}


def _f32(array) -> bytes:
    return np.ascontiguousarray(array, dtype="<f4").tobytes()


def _i32(*values) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def write_weights(model, path: str) -> dict:
    """Write `model` (an `MtuModel` or `GroupedMtuSurrogate`) to `path`.

    Returns a small summary dict so a caller can report what it wrote.
    """
    surrogate = getattr(model, "surrogate", model)
    nets = list(surrogate.nets)

    activation = surrogate.config.activation
    if activation not in ACTIVATIONS:
        raise ValueError(f"the C++ kernel has no derivative for activation {activation!r}")

    depths = {sum(isinstance(l, nn.Linear) for l in net.trunk) for net in nets}
    widths = {net.config.hidden_width for net in nets}
    if len(depths) != 1 or len(widths) != 1:
        raise ValueError("export needs one trunk shape across groups; "
                         f"got depths {depths}, widths {widths}")
    depth, width = depths.pop(), widths.pop()

    blob = bytearray(MAGIC)
    blob += _i32(VERSION, surrogate.n_coordinates, surrogate.n_muscles,
                 surrogate.n_scales, len(nets), ACTIVATIONS[activation], width, depth)

    for net, coords, muscles in zip(nets, surrogate.group_coordinates,
                                    surrogate.group_muscles):
        coords = [int(c) for c in coords]
        muscles = [int(m) for m in muscles]
        blob += _i32(len(coords), len(muscles))
        blob += _i32(*coords) + _i32(*muscles)

        with torch.no_grad():
            blob += _f32(net.input_norm.mean.cpu()) + _f32(net.input_norm.std.cpu())
            blob += _f32(net.length_norm.mean.cpu()) + _f32(net.length_norm.std.cpu())
            for layer in net.trunk:
                if isinstance(layer, nn.Linear):
                    blob += _f32(layer.weight.cpu()) + _f32(layer.bias.cpu())
            blob += _f32(net.length_head.weight.cpu()) + _f32(net.length_head.bias.cpu())

    with open(path, "wb") as fh:
        fh.write(blob)

    return {"path": path, "bytes": len(blob), "groups": len(nets),
            "width": width, "depth": depth, "activation": activation,
            "n_muscles": surrogate.n_muscles, "n_coordinates": surrogate.n_coordinates}


def write_loa_weights(model, path: str, joints: bool = True) -> dict:
    """Write the line-of-action network's weights to `path`, a sibling format to `.cmtu`.

    `model` is an `MtuModel` (its `loa_net`) or a `GroupedLineOfActionNet` directly. Raises
    `ValueError` if the model has no line-of-action network -- a bundle built before
    `loa.pt` existed, or with `SurrogateConfig.loa_weight` at its default of 0.

    A network with one output per (muscle, body) pair is written as format version 2, and
    with its (muscle, joint) crossings as version 3; a per-muscle network, one output per
    muscle, as version 1, byte for byte what it always was. `joints=False` leaves the
    crossings out, and the file is then byte for byte the format-2 file of the same pairs.
    Layout, little-endian, the same row-major `(out, in)` convention as `write_weights`:

        char[8]   "CMLOAW\0\0"
        int32     format version (1, 2 or 3)
        int32     n_coordinates, n_muscles, n_scales
        int32     n_pairs                                          (versions 2, 3)
        int32     n_joints, n_crossings                            (version 3)
        int32     n_groups
        int32     activation (0 silu, 1 gelu, 2 tanh)
        int32     width, depth
        int32     [n_pairs] muscle index of each pair              (versions 2, 3)
        int32     [n_pairs] 1 if the pair is a unit vector, else 0 (versions 2, 3)
        int32     [n_crossings] muscle index of each crossing      (version 3)
        int32     [n_crossings] joint index, into card.json `topology.joints` (version 3)
        int32     [n_crossings] 1 if the crossing is a unit vector (version 3)
        int32     [n_crossings] the pair that serves it, -1 if learned (version 3)
        per group:
          int32   n_group_coordinates (k), n_group_outputs (m)
          int32   [k] coordinate indices into the global coordinate vector
          int32   [m] output indices: muscles (version 1), pairs (version 2), or, in
                      version 3, pairs (< n_pairs) and learned crossings (n_pairs + c)
          float32 [k + n_scales] input mean, then input std
          float32 [width * (k + n_scales)] W0, [width] b0
          float32 [width * width] W, [width] b          x (depth - 1)
          float32 [(m * 3) * width] W_head, [m * 3] b_head

    No `length_norm` block: this network has no length output to un-normalise. And unlike
    the length head, the direction head's raw output is not always usable as-is --
    `forward()` L2-normalises the UNIT outputs after the matrix multiply (see
    `LineOfActionNet.forward`), and that normalisation is not a trained parameter, so it
    cannot be folded into a weight. A reader must L2-normalise each output flagged unit
    (every output, in version 1) itself, and leave the others -- resultants on bodies a
    path passes through, whose magnitude is the point -- as the head produces them. A
    crossing a pair serves is in no group: a reader copies that pair's output, after
    normalising it, to the crossing.

    Names are not here: which body each pair is on, which joint each crossing is across,
    and which body each muscle's version-1 direction is expressed in, do not vary with
    pose or weights, so they belong in `card.json` (`line_of_action_pairs`,
    `joint_crossings`, `topology`, `line_of_action_frame`) alongside the other naming
    metadata this format never carries. The joint index is positional in the card's
    `topology.joints`, so that list is never re-sorted.
    """
    loa = getattr(model, "loa_net", model)
    if loa is None:
        raise ValueError("this model has no line-of-action network to export "
                         "(the bundle has no loa.pt, or was built with loa_weight=0)")
    per_pair = getattr(loa, "pairs", None) is not None
    crossings = list(getattr(loa, "crossings", None) or []) if per_pair else []
    with_joints = bool(joints and crossings)
    subnets = (list(range(len(loa.nets))) if with_joints
               else list(getattr(loa, "pair_subnets", range(len(loa.nets)))))
    nets = [loa.nets[k] for k in subnets]

    activation = loa.config.activation
    if activation not in ACTIVATIONS:
        raise ValueError(f"the C++ kernel has no derivative for activation {activation!r}")

    depths = {sum(isinstance(l, nn.Linear) for l in net.trunk) for net in nets}
    widths = {net.config.hidden_width for net in nets}
    if len(depths) != 1 or len(widths) != 1:
        raise ValueError("export needs one trunk shape across groups; "
                         f"got depths {depths}, widths {widths}")
    depth, width = depths.pop(), widths.pop()

    blob = bytearray(LOA_MAGIC)
    if with_joints:
        version = 3
        muscle_index = {m: i for i, m in enumerate(loa.muscle_names)}
        blob += _i32(version, loa.n_coordinates, loa.n_muscles, loa.n_scales, loa.n_pairs,
                     len(loa.joint_names), len(crossings), len(nets),
                     ACTIVATIONS[activation], width, depth)
        blob += _i32(*loa.pair_muscle) + _i32(*(int(u) for u in loa.unit))
        blob += _i32(*(muscle_index[c["muscle"]] for c in crossings))
        blob += _i32(*(loa.joint_names.index(c["joint"]) for c in crossings))
        blob += _i32(*(int(c["unit"]) for c in crossings))
        blob += _i32(*(int(c["pair"]) for c in crossings))
        outputs = [loa.group_pairs[k] for k in subnets]
    elif per_pair:
        version = 2
        blob += _i32(version, loa.n_coordinates, loa.n_muscles, loa.n_scales,
                     loa.n_pairs, len(nets), ACTIVATIONS[activation], width, depth)
        blob += _i32(*loa.pair_muscle) + _i32(*(int(u) for u in loa.unit))
        outputs = [loa.group_pairs[k] for k in subnets]
    else:
        version = 1
        blob += _i32(version, loa.n_coordinates, loa.n_muscles,
                     loa.n_scales, len(nets), ACTIVATIONS[activation], width, depth)
        outputs = [loa.group_muscles[k] for k in subnets]

    for net, coords, members in zip(nets, [loa.group_coordinates[k] for k in subnets],
                                    outputs):
        coords = [int(c) for c in coords]
        members = [int(m) for m in members]
        blob += _i32(len(coords), len(members))
        blob += _i32(*coords) + _i32(*members)

        with torch.no_grad():
            blob += _f32(net.input_norm.mean.cpu()) + _f32(net.input_norm.std.cpu())
            for layer in net.trunk:
                if isinstance(layer, nn.Linear):
                    blob += _f32(layer.weight.cpu()) + _f32(layer.bias.cpu())
            blob += _f32(net.head.weight.cpu()) + _f32(net.head.bias.cpu())

    with open(path, "wb") as fh:
        fh.write(blob)

    return {"path": path, "bytes": len(blob), "groups": len(nets),
            "width": width, "depth": depth, "activation": activation,
            "version": version,
            "n_muscles": loa.n_muscles, "n_coordinates": loa.n_coordinates,
            "n_pairs": loa.n_pairs if per_pair else loa.n_muscles,
            "n_crossings": len(crossings) if with_joints else 0,
            "n_joints": len(loa.joint_names) if with_joints else 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="registered model name, e.g. rajagopal2016")
    ap.add_argument("--out", default=None, help="output file (default <model>.cmtu)")
    ap.add_argument("--variant", default="accurate",
                    help="speed/accuracy tier to export (default: accurate)")
    ap.add_argument("--loa-out", default=None,
                    help="line-of-action output file (default <out stem>.loa.cmtu; "
                         "skipped with a note if the bundle has no line-of-action network)")
    ap.add_argument("--loa-format", type=int, choices=(2, 3), default=LOA_VERSION,
                    help="3 (default) writes the (muscle, joint) crossings when the network "
                         "has them; 2 leaves them out, byte for byte the pairs-only file. A "
                         "per-muscle network is format 1 either way.")
    args = ap.parse_args()

    import cornish_mtu

    model = cornish_mtu.load_model(args.model, variant=args.variant)
    out = args.out or f"{args.model}.cmtu"
    summary = write_weights(model, out)
    print(f"wrote {summary['path']} ({args.variant}): {summary['bytes']:,} bytes, "
          f"{summary['groups']} groups, {summary['n_muscles']} muscles, "
          f"width {summary['width']} x depth {summary['depth']} ({summary['activation']})")

    if model.loa_net is None:
        print("no line-of-action network in this bundle; skipping loa export")
    else:
        loa_out = args.loa_out or f"{out.rsplit('.', 1)[0]}.loa.cmtu"
        loa_summary = write_loa_weights(model, loa_out, joints=args.loa_format >= 3)
        print(f"wrote {loa_summary['path']} (format {loa_summary['version']}): "
              f"{loa_summary['bytes']:,} bytes, {loa_summary['groups']} groups, "
              f"{loa_summary['n_muscles']} muscles, {loa_summary['n_pairs']} outputs"
              + (f" + {loa_summary['n_crossings']} joint crossings"
                 if loa_summary["n_crossings"] else "")
              + f", width {loa_summary['width']} x depth {loa_summary['depth']} "
              f"({loa_summary['activation']})")


if __name__ == "__main__":
    main()
