"""Classify a muscle path's wrapping transitions (`cornish-mtu-audit`).

Wraps `cornish_mtu.wrap_audit`: sweep one coordinate over its full range, then
report C0 jumps (`lmt` stepping -- almost certainly a wrapping ARTEFACT the
surrogate should smooth) and C1 kinks (the slope breaking -- a wrap genuinely
engaging/disengaging). The rule the platform settled on is *audit first, resample
only genuine features* -- densifying artefacts trains the network to reproduce an
error, which becomes a non-physical impulse once something integrates forward.

CLI:
    python -m cornish_mtu.cli.audit models/rajagopal2016/Rajagopal2016.osim \\
        --muscle gasmed_r --coordinate knee_angle_r
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="path to an .osim file")
    ap.add_argument("--muscle", required=True)
    ap.add_argument("--coordinate", required=True)
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()

    from cornish_mtu.opensim.env import osim
    from cornish_mtu.wrap_audit import classify_transitions, sweep_path_length

    model = osim.Model(args.model)
    state = model.initSystem()
    q, length = sweep_path_length(model, state, args.muscle, args.coordinate, args.samples)
    result = classify_transitions(q, length)

    print(f"{args.muscle} vs {args.coordinate} over [{q[0]:.4f}, {q[-1]:.4f}] "
          f"rad, {args.samples} samples")
    print(f"  length range        : {length.min():.5f} .. {length.max():.5f} m")
    print(f"  C0 jumps (artefacts): {len(result['c0_jumps'])}")
    print(f"  C1 kinks (real wrap): {len(result['c1_kinks'])}")
    print(f"  worst step ratio    : {result['worst_step_ratio']:.2f}")
    print(f"  smooth              : {result['smooth']}")
    if not result["smooth"]:
        for i in result["c0_jumps"][:5]:
            print(f"    C0 jump near q = {q[i]:.4f} rad")
        for i in result["c1_kinks"][:5]:
            print(f"    C1 kink near q = {q[i]:.4f} rad")


if __name__ == "__main__":
    main()
