"""Add a new surrogate to the repository from an `.osim`, in one command.

Runs the whole pipeline and writes a self-contained bundle under `models/<name>/`:

    build_plan -> sample (OpenSim) -> derive_groups -> train_grouped -> evaluate
              -> train_loa_grouped (per (muscle, body) pair)
              -> save surrogate.pt + loa.pt + samples.npz + card.json -> validation.md

Needs OpenSim (for sampling) and is the intended way to add e.g. Gait2392 later.

    cornish-mtu-add-model --osim path/to/Gait2392.osim --name gait2392
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import shutil

import numpy as np


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _line_of_action_frame(data: dict, muscle_names: list) -> list:
    """`data["line_of_action_frame"]`, reordered to match `muscle_names`.

    The two already agree in practice -- `restrict_to_coordinates` never touches the
    muscle axis -- but going through a name lookup rather than trusting position means a
    future reordering fails loudly here instead of silently mislabelling a muscle's
    attachment body. Empty input (a dataset sampled before the attachment body was
    recorded) stays empty rather than raising, matching every other bundle-predates-this
    fallback in this file.
    """
    raw = data.get("line_of_action_frame", [])
    if len(raw) == 0:
        return []
    frame_by_muscle = dict(zip((str(m) for m in data["muscle_names"]),
                               (str(b) for b in raw)))
    return [frame_by_muscle[str(m)] for m in muscle_names]


def _line_of_action_pairs(loa_net) -> list:
    """The network's (muscle, body) outputs for the card, positional with its pair axis.

    Empty for a per-muscle network, which has one unit pair per muscle on
    `line_of_action_frame` and needs nothing more said.
    """
    if getattr(loa_net, "pairs", None) is None:
        return []
    return [{"muscle": m, "body": b, "unit": bool(u)}
            for (m, b), u in zip(loa_net.pairs, loa_net.unit)]


def _joint_crossings(loa_net) -> list:
    """The network's (muscle, joint) crossings for the card, in its crossing order -- the
    `.loa.cmtu` format-3 crossing table's. `pair` is -1 for a learned crossing."""
    return [{"muscle": c["muscle"], "joint": c["joint"], "body": c["body"],
             "unit": bool(c["unit"]), "pair": int(c["pair"])}
            for c in (getattr(loa_net, "crossings", None) or [])]


def _has_crossings(data: dict) -> bool:
    """Whether the samples carry (muscle, joint) crossings to train beside the pairs."""
    return len(data.get("joint_crossings", [])) > 0


def _line_of_action_metrics(loa_net, data: dict, rows, frame: list) -> dict:
    """Held-out line-of-action accuracy for the card, computed rather than hand-entered.

    `loa_*_deg` are each muscle's last-body pair, comparable with every earlier card;
    the pair metrics say how the rest of the pair axis did.
    """
    import torch

    from cornish_mtu.validation import (_angular_error_deg, _median_iqr,
                                        line_of_action_pair_metrics)

    net = loa_net.cpu().eval()
    q = torch.tensor(data["coordinates"][rows], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"][rows], dtype=torch.float32)
    with torch.no_grad():
        pred = torch.cat([net(q[i:i + 8192], s[i:i + 8192])
                          for i in range(0, len(rows), 8192)]).numpy()
    pairs = net.line_of_action_pairs
    if net.pairs is None:
        true = data["line_of_action"][rows]
        last = list(range(len(pairs)))
    else:
        true = data["line_of_action_by_pair"][rows]
        index = {pair: k for k, pair in enumerate(pairs)}
        last = [index[(m, b)] for m, b in zip(net.muscle_names, frame)]
    deg = _angular_error_deg(pred[:, last], true[:, last])
    metrics = {"loa_mfe_deg": _median_iqr(deg),
               "loa_median_deg": float(np.nanmedian(deg)),
               "loa_p95_deg": float(np.nanpercentile(deg, 95))}
    pair_metrics = line_of_action_pair_metrics(pred, true, pairs, net.unit)
    pair_metrics.pop("loa_per_body")
    metrics.update(pair_metrics)
    # A statistic with nothing to summarise is NaN; a card states only real figures.
    return {k: v for k, v in metrics.items()
            if not (isinstance(v, float) and not np.isfinite(v))}


#: The network label the card records for the line of action.
LOA_NETWORK = ("GroupedLineOfActionNet (per muscle group, per (muscle, body) pair; "
               "last-body pairs, other path ends and resultants on separate trunks)")
#: ... and for one with (muscle, joint) crossings.
LOA_NETWORK_JOINTS = (LOA_NETWORK[:-1] + "; learned (muscle, joint) crossings on a fourth, "
                      "the rest copied from their pairs)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osim", required=True, help="source OpenSim model file")
    ap.add_argument("--name", required=True, help="model name (the bundle directory)")
    # Defaults sized to what actually produced the shipped models (Rajagopal 120k
    # samples, ARMS 250 x 400 = 100k), NOT to what runs quickly. They were 500 x 20 =
    # 10k, an order of magnitude short, so a new model built the documented way came out
    # measurably worse than the bundled ones with nothing to indicate why. Sampling is
    # the slow step and reports progress; shrink both flags for a smoke test.
    ap.add_argument("--poses", type=int, default=400,
                    help="poses per scaled model (default 400)")
    ap.add_argument("--scales", type=int, default=250,
                    help="scaled models drawn from the anthropometric range "
                         "(default 250; poses x scales = total samples)")
    ap.add_argument("--seed", type=int, default=20260721)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--activation", default="silu", choices=["gelu", "silu", "tanh"])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--edge-fraction", type=float, default=0.0)
    ap.add_argument("--scaled-segments", default=None,
                    help="body segments to scale during sampling (anthropometry), "
                         "comma-separated. An entry is either a bare body name (its own "
                         "scale factor) or `group=bodyA+bodyB` to give several bodies ONE "
                         "shared factor -- e.g. a finger's phalanges, which realistically "
                         "scale together and would otherwise each cost an input dimension. "
                         "Default: the built-in lower-limb set. Empty string -> scale-free.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models-root", default=None,
                    help="where to write the bundle (default: the repo's models/)")
    ap.add_argument("--samples", default=None,
                    help="reuse an existing samples.npz instead of sampling OpenSim "
                         "(e.g. to retrain an existing model without re-sampling)")
    ap.add_argument("--loa-only", action="store_true",
                    help="retrofit an EXISTING bundle: keep its surrogate.pt (length + moment "
                         "arm), (re)train ONLY the line-of-action network -> loa.pt, and refresh "
                         "the card + validation report. Requires --samples.")
    args = ap.parse_args()

    # OpenSim-backed imports deferred so --help stays engine-free.
    from cornish_mtu.opensim.parse import parse_model
    from cornish_mtu.registry import default_models_root
    from cornish_mtu.sampling import build_plan, sample
    from cornish_mtu.surrogate import (
        SurrogateConfig, derive_groups, evaluate, load, load_dataset,
        restrict_to_coordinates, save, save_loa, train_grouped, train_loa_grouped,
    )
    from cornish_mtu.card import ModelCard
    from cornish_mtu.topology import topology_from_spec
    from cornish_mtu.validation import generate_report

    root = args.models_root or str(default_models_root())
    bundle = os.path.join(root, args.name)
    os.makedirs(bundle, exist_ok=True)
    print(f"bundle: {bundle}")

    spec = parse_model(args.osim)
    motion = {c.name: c.motion_type for c in spec.coordinates}

    if args.scaled_segments is None:
        plan = build_plan(args.osim)                       # built-in default segment set
    else:
        from cornish_mtu.sampling import parse_scale_groups, split_axis_entries

        groups = parse_scale_groups(args.scaled_segments)
        plan = build_plan(args.osim, scaled_segments=groups)   # '' -> {} -> scale-free
        if groups:
            shared = {k: v for k, v in groups.items() if len(v) > 1}
            # Report the EXPANDED input count, not the number of group specs: `pelvis:xyz`
            # is one spec but three surrogate inputs. The old wording said "12 factors"
            # for a spec list that expands to 14, which read as self-consistent while the
            # pelvis was in fact being dropped entirely.
            expanded, _axes = split_axis_entries(groups)
            bodies = {body for members in groups.values() for body in members}
            print(f"scaling {len(expanded)} factors over {len(bodies)} bodies"
                  + (f"; shared: {shared}" if shared else ""))
        else:
            print("scaled segments: (none -- scale-free)")
    print(plan.summary())
    if not args.samples:
        print(f"sampling {args.poses} poses x {args.scales} scaled models = "
              f"{args.poses * args.scales:,} samples")

    samples_path = os.path.join(bundle, "samples.npz")
    if args.samples:
        # Announce what is actually being used. This previously printed the --poses and
        # --scales DEFAULTS first ("400 x 250 = 100,000") and only then said it was
        # reusing a file, so a reused 120,000-sample dataset was announced as a 100,000
        # -sample one it had nothing to do with.
        data = load_dataset(args.samples)
        print(f"reusing existing samples: {args.samples} "
              f"({len(data['lmt']):,} samples, "
              f"{len(np.unique(data['scale_factors'], axis=0)):,} scaled models)")
        # Ensure the bundle carries its own samples.npz (copy if reusing an external one).
        if os.path.abspath(args.samples) != os.path.abspath(samples_path):
            shutil.copy2(args.samples, samples_path)
    else:
        print("sampling OpenSim (this is the slow, engine-dependent step)...")
        data = sample(args.osim, args.poses, args.scales, args.seed, plan,
                      edge_fraction=args.edge_fraction)
        np.savez_compressed(samples_path, **data)

    data = restrict_to_coordinates(data, plan.coordinate_names)
    groups = derive_groups(plan.spanned)

    cfg = SurrogateConfig(hidden_layers=args.layers, hidden_width=args.width,
                          activation=args.activation, batch_size=args.batch_size,
                          epochs=args.epochs, seed=args.seed)

    # -- retrofit an existing bundle with just the line-of-action network ----
    if args.loa_only:
        surrogate_path = os.path.join(bundle, "surrogate.pt")
        card_path = os.path.join(bundle, "card.json")
        if not (os.path.exists(surrogate_path) and os.path.exists(card_path)):
            raise SystemExit("--loa-only needs an existing bundle (surrogate.pt + card.json)")
        primary = load(surrogate_path)
        # Group exactly as the shipped surrogate does, rather than re-deriving the spans:
        # a retrofit must not quietly regroup the muscles it was built with.
        if list(primary.coordinate_names) != list(data["coordinate_names"]):
            raise SystemExit("the plan's coordinates differ from the bundle's surrogate: "
                             f"{list(data['coordinate_names'])} vs "
                             f"{list(primary.coordinate_names)}")
        groups = [(list(c), list(m)) for c, m in primary.groups]
        print("training line-of-action network (retrofit; keeping length + moment arm)...")
        joints = _has_crossings(data)
        loa_net, _lh, loa_split = train_loa_grouped(data, groups, cfg, device=args.device,
                                                    joints=joints)
        save_loa(loa_net, os.path.join(bundle, "loa.pt"), data)

        card = ModelCard.from_json(card_path)
        card.loa = {"trained": True, "network": LOA_NETWORK_JOINTS if joints else LOA_NETWORK,
                    "training": {**cfg.__dict__}}
        card.line_of_action_frame = _line_of_action_frame(data, card.muscle_names)
        card.line_of_action_pairs = _line_of_action_pairs(loa_net)
        card.joint_crossings = _joint_crossings(loa_net)
        card.topology = topology_from_spec(spec)
        # The samples may have changed under the bundle (a line-of-action migration
        # rewrites them), and the card's checksum is what says which ones it was built on.
        card.samples["sha256"] = _sha256(samples_path)
        card.metrics = {k: v for k, v in card.metrics.items() if not k.startswith("loa_")}
        card.metrics.update(_line_of_action_metrics(
            loa_net, data, loa_split["validation"].numpy(), card.line_of_action_frame))
        card.to_json(card_path)
        print("writing validation report...")
        generate_report(args.name)
        print(f"done (loa-only): {bundle}")
        return

    # -- full build: length + moment arm, then line of action ----------------
    print(f"{len(groups)} muscle groups; training length + moment arm...")
    model, _history, split = train_grouped(data, groups, cfg, device=args.device)
    metrics = evaluate(model, data, split["validation"].numpy(), device=args.device)
    print("validation:", {k: round(v, 6) for k, v in metrics.items()})
    save(model, os.path.join(bundle, "surrogate.pt"), data, metrics)

    print("training line-of-action network (grouped, own trunk)...")
    joints = _has_crossings(data)
    loa_net, _lh, loa_split = train_loa_grouped(data, groups, cfg, device=args.device,
                                                joints=joints)
    save_loa(loa_net, os.path.join(bundle, "loa.pt"), data)
    frame = _line_of_action_frame(data, list(model.muscle_names))
    metrics.update(_line_of_action_metrics(loa_net, data, loa_split["validation"].numpy(),
                                           frame))

    card = ModelCard(
        name=args.name,
        source_osim=os.path.basename(args.osim),
        source_sha256=str(data["model_sha256"]),
        opensim_version=str(data["opensim_version"]),
        muscle_names=list(model.muscle_names),
        coordinate_names=list(model.coordinate_names),
        coordinate_motion_types={c: motion.get(c, "rotational")
                                 for c in model.coordinate_names},
        scale_segment_names=[str(s) for s in data["scaled_segments"]],
        training={**cfg.__dict__},
        metrics=metrics,
        samples={"filename": "samples.npz", "sha256": _sha256(samples_path),
                 "seed": cfg.seed, "validation_fraction": cfg.validation_fraction},
        created=datetime.date.today().isoformat(),
        notes="Built by cornish-mtu-add-model.",
        loa={"trained": True, "network": LOA_NETWORK_JOINTS if joints else LOA_NETWORK,
             "training": {**cfg.__dict__}},
        line_of_action_frame=frame,
        line_of_action_pairs=_line_of_action_pairs(loa_net),
        joint_crossings=_joint_crossings(loa_net),
        topology=topology_from_spec(spec),
    )
    card.to_json(os.path.join(bundle, "card.json"))

    # Keep the source model beside the bundle for provenance (gitignored by pattern).
    try:
        shutil.copy2(args.osim, os.path.join(bundle, os.path.basename(args.osim)))
    except shutil.SameFileError:
        pass

    print("writing validation report...")
    generate_report(args.name)
    print(f"done: {bundle}")


if __name__ == "__main__":
    main()
