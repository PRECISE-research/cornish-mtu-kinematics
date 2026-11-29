"""Train the GROUPED surrogate -- the command that reproduces `data/mtu_surrogate.pt`.

The shipped checkpoint is a grouped surrogate: one small sub-network per muscle
group, where a group is the set of muscles that span the exact same coordinates
(as Cornish et al. build it by hand). Before this entry point existed,
`train_grouped` had no caller and `save` did not write the `grouped`/`groups`
keys, so the shipped artefact was produced ad hoc and could not be regenerated
(recorded in the parent platform's audit). This closes that gap end to end:

    build_plan(model) -> restrict inputs to spanned coordinates
                      -> derive_groups(spanned)
                      -> train_grouped -> evaluate -> save (writes grouped keys)

The defaults are the exact hyper-parameters measured from the shipped checkpoint
(2 x 256 SiLU sub-nets, batch 512, 300 epochs, seed 20260721), so a plain run on
the same samples + model reproduces it. Determinism is seeded; on CUDA expect the
held-out metrics to match closely rather than bit-for-bit.

CLI (also installed as `cornish-mtu-train`):
    python -m cornish_mtu.cli.train data/mtu_samples.npz \\
        --model models/rajagopal2016/Rajagopal2016.osim --out data/mtu_surrogate.pt
"""

from __future__ import annotations

import argparse
import json
import os

from cornish_mtu.surrogate import (
    SurrogateConfig,
    derive_groups,
    evaluate,
    load_dataset,
    restrict_to_coordinates,
    save,
    train_grouped,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="npz written by cornish-mtu-sample")
    ap.add_argument("--model", required=True,
                    help="the .osim the samples came from; used to derive muscle "
                         "groups and restrict inputs to spanned coordinates")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--activation", default="silu", choices=["gelu", "silu", "tanh"])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20260721)
    ap.add_argument("--device", default="cuda",
                    help="falls back to cpu automatically if CUDA is unavailable")
    ap.add_argument("--out", default="data/mtu_surrogate.pt")
    args = ap.parse_args()

    # Deferred so `--help` and argument errors never dlopen OpenSim.
    from cornish_mtu.sampling import build_plan

    data = load_dataset(args.dataset)
    plan = build_plan(args.model)

    before = data["coordinates"].shape[1]
    data = restrict_to_coordinates(data, plan.coordinate_names)
    if data["coordinates"].shape[1] != before:
        print(f"restricted inputs {before} -> {data['coordinates'].shape[1]} coordinates")

    groups = derive_groups(plan.spanned)
    print(f"{len(groups)} muscle groups derived from spanned coordinates:")
    for coords, muscles in groups:
        print(f"  {len(muscles):2d} muscles span {sorted(coords)}")

    cfg = SurrogateConfig(
        hidden_layers=args.layers,
        hidden_width=args.width,
        activation=args.activation,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )
    model, history, split = train_grouped(data, groups, cfg, device=args.device)
    metrics = evaluate(model, data, split["validation"].numpy(), device=args.device)

    print("\nvalidation:")
    for key, value in metrics.items():
        print(f"  {key:24s} {value:.6e}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save(model, args.out, data, metrics)
    with open(args.out.replace(".pt", "_history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
