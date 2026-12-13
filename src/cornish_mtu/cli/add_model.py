"""Add a new surrogate to the repository from an `.osim`, in one command.

Runs the whole pipeline and writes a self-contained bundle under `models/<name>/`:

    build_plan -> sample (OpenSim) -> derive_groups -> train_grouped -> evaluate
              -> train_loa_grouped (per (muscle, body) pair, and (muscle, joint) crossing)
              -> save surrogate.pt + loa.pt + samples.npz + card.json -> validation.md

Needs OpenSim (for sampling) and is the intended way to add e.g. Gait2392 later.

    cornish-mtu-add-model --osim path/to/Gait2392.osim --name gait2392

    # an existing bundle whose samples gained crossings (cornish-mtu-sample --joints-only):
    # train only the crossings, on a frozen copy of its line-of-action pairs
    cornish-mtu-add-model --osim path/to/Rajagopal2016.osim --name rajagopal2016 \\
        --samples models/rajagopal2016/samples.npz --loa-joints-only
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


def _save_samples(data: dict, path: str) -> dict:
    """Write freshly drawn samples to `path` and read them back as `--samples` would.

    `sample` returns the on-disk layout: the topology as a JSON string in a 0-d array,
    only the learned crossings, no per-muscle line of action. Training reads the layout
    `load_dataset` rebuilds from it, so a fresh build trained on `sample`'s own dict
    crashed in `dataset_crossings` where a rebuild from the saved file did not (#11).
    """
    from cornish_mtu.surrogate import load_dataset

    np.savez_compressed(path, **data)
    return load_dataset(path)


def _line_of_action_metrics(loa_net, data: dict, rows, frame: list) -> dict:
    """Held-out line-of-action accuracy for the card, computed rather than hand-entered.

    `loa_*_deg` are each muscle's last-body pair, comparable with every earlier card;
    the pair metrics say how the rest of the pair axis did.
    """
    import torch

    from cornish_mtu.validation import (_angular_error_deg, _median_iqr, _true_joints,
                                        line_of_action_joint_metrics,
                                        line_of_action_pair_metrics)

    net = loa_net.cpu().eval()
    q = torch.tensor(data["coordinates"][rows], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"][rows], dtype=torch.float32)
    with torch.no_grad():
        pred = torch.cat([net(q[i:i + 8192], s[i:i + 8192])
                          for i in range(0, len(rows), 8192)]).numpy()
    crossings = list(getattr(net, "crossings", None) or [])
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
    if crossings:
        with torch.no_grad():
            pred_joints = torch.cat([net.forward_joints(q[i:i + 8192], s[i:i + 8192])
                                     for i in range(0, len(rows), 8192)]).numpy()
        names = [(c["muscle"], c["joint"]) for c in crossings]
        joint_metrics = line_of_action_joint_metrics(
            pred_joints, _true_joints(data, names, rows), names,
            [c["unit"] for c in crossings], [c["pair"] for c in crossings])
        _report_learned_crossings(joint_metrics, metrics)
        joint_metrics.pop("loa_joint_by_kind")
        joint_metrics.pop("loa_per_joint")
        metrics.update(joint_metrics)
    # A statistic with nothing to summarise is NaN; a card states only real figures.
    return {k: v for k, v in metrics.items()
            if not (isinstance(v, float) and not np.isfinite(v))}


#: How much worse than the unit pairs the learned unit crossings may be before it is worth
#: saying: past this, giving them a sub-network of their own per kind (a part 4, as the
#: pairs' parts are split) is the next thing to measure.
LEARNED_CROSSING_RATIO = 1.5


def _report_learned_crossings(joint_metrics: dict, metrics: dict) -> None:
    """Print how the learned crossings did against the pairs, flagging a wide gap."""
    learned = next(row for row in joint_metrics["loa_joint_by_kind"]
                   if row["kind"] == "learned")
    unit_pairs = metrics.get("loa_unit_median_deg", float("nan"))
    print(f"  learned crossings: {learned['crossings']} ({learned['unit_crossings']} unit), "
          f"unit median {learned['unit_median_deg']:.4f} deg (p95 "
          f"{learned['unit_p95_deg']:.4f}) against the unit pairs' {unit_pairs:.4f} deg")
    if np.isfinite(learned["unit_median_deg"]) and \
            learned["unit_median_deg"] > LEARNED_CROSSING_RATIO * unit_pairs:
        print(f"  NOTE: the learned unit crossings' median is "
              f"{learned['unit_median_deg'] / unit_pairs:.2f}x the unit pairs' "
              f"(> {LEARNED_CROSSING_RATIO}x)")


#: The network label the card records for the line of action.
LOA_NETWORK = ("GroupedLineOfActionNet (per muscle group, per (muscle, body) pair; "
               "last-body pairs, other path ends and resultants on separate trunks)")
#: ... and for one with (muscle, joint) crossings.
LOA_NETWORK_JOINTS = (LOA_NETWORK[:-1] + "; learned (muscle, joint) crossings on a fourth, "
                      "the rest copied from their pairs)")


def _report(name: str, bundle: str) -> None:
    """Write `bundle`'s validation report.

    The report finds its bundle by name, and one written under `--models-root` is on no
    search path, so the build failed at this last step. Registering the bundle first also
    keeps a built-in bundle of the same name from being reported in its place.
    """
    from cornish_mtu.registry import register_model
    from cornish_mtu.validation import generate_report

    register_model(name, bundle)
    generate_report(name)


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
    ap.add_argument("--loa-joints-only", action="store_true",
                    help="retrofit an EXISTING bundle whose samples carry (muscle, joint) "
                         "crossings (cornish-mtu-sample --joints-only): copy its loa.pt's "
                         "pair sub-networks, frozen, and train ONLY the crossings' with that "
                         "network's own training config; then refresh the card's crossings, "
                         "topology, metrics and samples checksum, and the validation report. "
                         "The pair outputs and metrics must come out unchanged. Requires "
                         "--samples.")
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
        data = _save_samples(sample(args.osim, args.poses, args.scales, args.seed, plan,
                                    edge_fraction=args.edge_fraction), samples_path)

    if args.loa_joints_only:
        # Nothing below reads a moment arm, and they are the largest array a dataset holds
        # (1.8 GB of catelli2018's): restricting them would copy them once more.
        data.pop("moment_arms")
    data = restrict_to_coordinates(data, plan.coordinate_names)
    groups = derive_groups(plan.spanned)

    cfg = SurrogateConfig(hidden_layers=args.layers, hidden_width=args.width,
                          activation=args.activation, batch_size=args.batch_size,
                          epochs=args.epochs, seed=args.seed)

    # -- retrofit an existing bundle with its (muscle, joint) crossings -------
    if args.loa_joints_only:
        _train_joints_only(args, bundle, data, spec, samples_path)
        # The report loads the samples again, moment arms and all: release these first.
        del data
        print("writing validation report...")
        _report(args.name, bundle)
        print(f"done (loa-joints-only): {bundle}")
        return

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
        _report(args.name, bundle)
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
    _report(args.name, bundle)
    print(f"done: {bundle}")


#: How far a recomputed per-pair metric may sit from the card's and still be the same
#: network: see `_train_joints_only`.
PAIR_METRIC_RTOL = 1e-5


def _metric_difference(before: dict, after: dict) -> float:
    """Largest relative difference between two metric dicts; inf if their keys differ."""
    if set(before) != set(after):
        return float("inf")
    worst = 0.0
    for key in before:
        a, b = np.atleast_1d(before[key]).astype(float), np.atleast_1d(after[key]).astype(float)
        if a.shape != b.shape:
            return float("inf")
        scale = np.maximum(np.abs(a), np.abs(b))
        relative = np.where(scale > 0, np.abs(a - b) / np.where(scale > 0, scale, 1.0), 0.0)
        worst = max(worst, float(relative.max()) if relative.size else 0.0)
    return worst


def _train_joints_only(args, bundle: str, data: dict, spec, samples_path: str) -> None:
    """`--loa-joints-only`: the crossings on a frozen copy of the bundle's pair network.

    Groups come from the shipped surrogate and every pair sub-network from the shipped
    `loa.pt`, so nothing a 1.3.0 consumer reads can move: the pair outputs are checked
    `torch.equal` to the base's on the held-out rows, and the per-pair card metrics,
    recomputed, must equal the ones the card already states -- which it keeps. The
    validation report is the caller's to write, once the samples are released.

    "Equal" up to `PAIR_METRIC_RTOL`, not bit for bit, and only because of the CPU: the
    same weights on the same rows give float32 predictions whose last bits depend on how
    many threads the matrix products are split over. Measured on rajagopal2016, the
    recomputed metrics are bit-identical to the card at 4 threads and differ by up to
    2e-6 relative at 1 or 32; a changed pair network moves them by orders of magnitude
    more.
    """
    import json

    import torch

    from cornish_mtu.card import ModelCard
    from cornish_mtu.sampling import _check_crossing_coordinates, _coupled_coordinates
    from cornish_mtu.surrogate import (dataset_crossings, load, load_loa, save_loa,
                                       train_loa_grouped)
    from cornish_mtu.topology import topology_from_spec

    paths = {name: os.path.join(bundle, name)
             for name in ("surrogate.pt", "card.json", "loa.pt")}
    if not all(os.path.exists(path) for path in paths.values()):
        raise SystemExit("--loa-joints-only needs an existing bundle "
                         "(surrogate.pt + card.json + loa.pt)")
    if not _has_crossings(data):
        raise SystemExit("the samples carry no (muscle, joint) crossings; add them with "
                         "`cornish-mtu-sample <osim> --joints-only --samples <samples>`")
    primary = load(paths["surrogate.pt"])
    if list(primary.coordinate_names) != list(data["coordinate_names"]):
        raise SystemExit("the plan's coordinates differ from the bundle's surrogate")
    groups = [(list(c), list(m)) for c, m in primary.groups]
    spans = {muscle: list(coords) for coords, muscles in groups for muscle in muscles}
    crossings, _joints = dataset_crossings(data)
    _check_crossing_coordinates(crossings, data["topology"], spans,
                                list(data["coordinate_names"]), _coupled_coordinates(spec))

    base = load_loa(paths["loa.pt"])
    print(f"training the (muscle, joint) crossings beside a frozen copy of "
          f"{paths['loa.pt']} ({base.config.hidden_layers}x{base.config.hidden_width} "
          f"{base.config.activation}, {base.config.epochs} epochs)...")
    loa_net, _history, split = train_loa_grouped(data, groups, base.config,
                                                 device=args.device, joints=True, base=base)
    loa_net = loa_net.cpu().eval()
    rows = split["validation"].numpy()
    q = torch.tensor(data["coordinates"][rows], dtype=torch.float32)
    s = torch.tensor(data["scale_factors"][rows], dtype=torch.float32)
    with torch.no_grad():
        if not torch.equal(loa_net(q, s), base(q, s)):
            raise RuntimeError("the pair outputs moved: the frozen copy is not the base")

    card = ModelCard.from_json(paths["card.json"])
    topology = topology_from_spec(spec)
    if loa_net.joint_names != [j["name"] for j in topology["joints"]]:
        raise RuntimeError("the samples' joints are not the model's, in its order")
    frame = _line_of_action_frame(data, card.muscle_names)
    # Through JSON, as the card stores them: an IQR is a tuple here and a list there.
    metrics = json.loads(json.dumps(_line_of_action_metrics(loa_net, data, rows, frame)))
    before = {k: v for k, v in card.metrics.items()
              if k.startswith("loa_") and not k.startswith("loa_joint")}
    after = {k: v for k, v in metrics.items() if not k.startswith("loa_joint")}
    worst = _metric_difference(before, after)
    if worst > PAIR_METRIC_RTOL:
        raise RuntimeError(f"the per-pair line-of-action metrics changed (relative "
                           f"difference {worst:.2e}): the frozen copy is not the base")
    print(f"  per-pair metrics recomputed: {len(after)} of them, equal to the card's "
          + ("bit for bit" if worst == 0.0 else f"to {worst:.1e} relative (CPU threading)"))
    save_loa(loa_net, paths["loa.pt"], data)

    card.metrics = {k: v for k, v in card.metrics.items() if not k.startswith("loa_joint")}
    card.metrics.update({k: v for k, v in metrics.items() if k.startswith("loa_joint")})
    card.loa = {**card.loa, "trained": True, "network": LOA_NETWORK_JOINTS,
                "joints": {"trained": "the joint sub-networks only; the pair sub-networks "
                                      "are the previous loa.pt's, frozen",
                           "training": {**base.config.__dict__}}}
    card.joint_crossings = _joint_crossings(loa_net)
    card.topology = topology
    card.samples["sha256"] = _sha256(samples_path)
    card.to_json(paths["card.json"])


if __name__ == "__main__":
    main()
