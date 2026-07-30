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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="registered model name, e.g. rajagopal2016")
    ap.add_argument("--out", default=None, help="output file (default <model>.cmtu)")
    ap.add_argument("--variant", default="accurate",
                    help="speed/accuracy tier to export (default: accurate)")
    args = ap.parse_args()

    import cornish_mtu

    model = cornish_mtu.load_model(args.model, variant=args.variant)
    summary = write_weights(model, args.out or f"{args.model}.cmtu")
    print(f"wrote {summary['path']} ({args.variant}): {summary['bytes']:,} bytes, "
          f"{summary['groups']} groups, {summary['n_muscles']} muscles, "
          f"width {summary['width']} x depth {summary['depth']} ({summary['activation']})")


if __name__ == "__main__":
    main()
