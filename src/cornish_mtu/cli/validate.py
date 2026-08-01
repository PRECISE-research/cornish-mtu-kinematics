"""Regenerate a model bundle's validation report (`cornish-mtu-validate`).

Engine-free: uses the held-out split of the bundle's cached samples as ground
truth. Writes `models/<name>/validation.md` + the plots it embeds.

    cornish-mtu-validate rajagopal2016
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--out", default=None, help="output dir (default: the bundle itself)")
    ap.add_argument("--no-live", action="store_true",
                    help="skip the live per-muscle length-vs-DOF section (needs OpenSim)")
    ap.add_argument("--fresh-sweeps", action="store_true",
                    help="re-run the OpenSim sweeps instead of reusing the cache. The "
                         "cache is keyed on the model's sha256 and the sweep density, so "
                         "this is only needed to force a recompute of unchanged data")
    args = ap.parse_args()

    from cornish_mtu.validation import generate_report

    print("wrote", generate_report(args.name, out_dir=args.out, live=not args.no_live,
                                   fresh_sweeps=args.fresh_sweeps))


if __name__ == "__main__":
    main()
