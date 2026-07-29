"""Command-line MuscleAnalysis: OpenSim IK `.mot` in -> lengths + moment arms `.sto` out.

Mirrors running OpenSim's MuscleAnalysis tool, but through a pre-trained surrogate
and with no OpenSim needed. Rotational columns of an `inDegrees=yes` file are
converted to radians automatically.

    cornish-mtu-analyze --model rajagopal2016 --motion subject_ik.mot --out results/
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="registered model name, e.g. rajagopal2016")
    ap.add_argument("--motion", required=True, help="OpenSim IK .mot/.sto of joint angles")
    ap.add_argument("--out", required=True, help="output directory for the .sto files")
    ap.add_argument("--prefix", default=None, help="filename prefix (default: the .mot stem)")
    args = ap.parse_args()

    from cornish_mtu import load_model

    model = load_model(args.model)
    paths = model.analyze(args.motion, args.out, prefix=args.prefix)
    for path in paths:
        print("wrote", path)


if __name__ == "__main__":
    main()
