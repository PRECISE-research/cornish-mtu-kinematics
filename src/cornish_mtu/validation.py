"""Generate a per-model validation report (Cornish et al. style).

Two halves:

* **Aggregate accuracy (engine-free)** on the held-out split of the cached OpenSim
  samples -- recovered exactly from the card's seed -- for length, moment arm and
  line of action. No OpenSim needed. This is where the trustworthiness numbers
  come from, so a checkout with only torch can still validate.
* **Per-muscle length & moment arm vs DOF (live OpenSim, single scale)** -- for every
  muscle, one column per spanned coordinate (length on top, moment arm below), the
  surrogate overlaid on a live-OpenSim sweep at scale=1 with the other coordinates held
  at their defaults. Needs OpenSim and the bundle's `.osim`; skipped with a note otherwise.

The line of action is checked explicitly (surrogate mLOA vs OpenSim), expressed in each
muscle's ATTACHMENT BODY frame as Cornish et al. report it -- in ground it would rotate with
the whole proximal chain, including joints the muscle does not cross.
"""

from __future__ import annotations

import os

import numpy as np

from cornish_mtu.registry import bundle_dir, load_model
from cornish_mtu.surrogate import load_dataset, restrict_to_coordinates


def _held_out_split(n: int, seed: int, fraction: float) -> np.ndarray:
    """The exact indices `train_grouped` held out (CPU RNG -> device-independent)."""
    import torch
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(n, generator=generator)
    n_val = int(n * float(fraction))
    return order[:n_val].numpy()


def _sampling_summary(data: dict, validation_fraction: float) -> dict:
    """What the surrogate was fitted on: dataset size, pose/scale split, scale range.

    The pose and anthropometry counts are not stored anywhere, so they are recovered from
    the dataset itself: every distinct row of `scale_factors` is one scaled model, and the
    dataset is that many anthropometries x the pose set, so the pose count follows. A
    model built scale-free (`n_scales == 0`) reports no anthropometric range.

    The held-out count comes from the recorded validation FRACTION, not from however many
    rows a caller chose to score, so a capped run still reports the real training split.
    """
    total = int(data["coordinates"].shape[0])
    scales = np.asarray(data["scale_factors"])
    n_scale_inputs = int(scales.shape[1])
    held_out = int(total * float(validation_fraction))

    summary = {
        "total": total,
        "train": total - held_out,
        "held_out": held_out,
        "n_scale_inputs": n_scale_inputs,
        "segments": [str(s) for s in data.get("scaled_segments", [])],
    }
    if n_scale_inputs == 0:
        summary["anthropometries"] = 1
        summary["poses"] = total
        summary["scale_range"] = None
        return summary

    draws = np.unique(scales, axis=0)
    summary["anthropometries"] = int(draws.shape[0])
    summary["poses"] = total // max(int(draws.shape[0]), 1)
    summary["scale_range"] = (float(scales.min()), float(scales.max()))

    # Per-segment ranges, from the distinct scaled models rather than from every row (a
    # row repeats its anthropometry once per pose, which would not change min/max but
    # makes the median meaningless).
    names = [str(s) for s in data.get("scaled_segments", [])]
    if len(names) == n_scale_inputs:
        summary["per_segment"] = [                       # (name, min, median, max)
            (names[j], float(draws[:, j].min()), float(np.median(draws[:, j])),
             float(draws[:, j].max()))
            for j in range(n_scale_inputs)
        ]
    return summary


def _angular_error_deg(pred_loa: np.ndarray, true_loa: np.ndarray) -> np.ndarray:
    """Angle between the predicted and reference lines of action, in degrees.

    `atan2(|a x b|, a . b)` as in Cornish et al., rather than `arccos(a . b)`: the two
    agree mathematically for unit vectors, but arccos is ill-conditioned exactly where
    these errors live -- its derivative diverges as the angle approaches zero, so a
    near-perfect prediction is where it loses the most precision.

    Deliberately NOT normalised: this is an orientation error, and a dimensionless
    denominator has no meaning for it.
    """
    cross = np.linalg.norm(np.cross(pred_loa, true_loa), axis=-1)
    dot = (pred_loa * true_loa).sum(-1)
    return np.degrees(np.arctan2(cross, dot))


#: Below this magnitude (in units of tension) a resultant pair's direction is not scored:
#: as a wrap disengages its resultant goes continuously to zero, and the angle of a
#: vanishing vector is noise that would dominate the statistic without meaning anything.
RESULTANT_DIRECTION_FLOOR = 0.1


def _pair_errors(pred: np.ndarray, true: np.ndarray, unit) -> tuple:
    """Per-entry errors on a (N, P, 3) pair axis: (angle in degrees, |v_hat - v|).

    The angle is NaN where it is undefined -- a resultant below
    `RESULTANT_DIRECTION_FLOOR` -- and both are NaN where OpenSim supplied no target.
    """
    unit = np.asarray(unit, dtype=bool)
    angle = _angular_error_deg(pred, true)
    vector = np.linalg.norm(pred - true, axis=-1)
    magnitude = np.linalg.norm(true, axis=-1)
    angle = np.where(unit | (magnitude > RESULTANT_DIRECTION_FLOOR), angle, np.nan)
    return angle, vector


def _nan_stats(x: np.ndarray) -> tuple:
    """(median, p95) over the finite entries, or (nan, nan) when there are none."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    return float(np.median(x)), float(np.percentile(x, 95))


def line_of_action_pair_metrics(pred: np.ndarray, true: np.ndarray, pairs, unit) -> dict:
    """Held-out accuracy per (muscle, body) pair, overall and per body.

    Unit pairs (path ends) are scored by angle, as the per-muscle line of action always
    was. Resultant pairs (bodies a path passes through) are scored by vector error in
    units of tension, since their magnitude is part of the answer, and by angle where
    they are large enough for a direction to mean something.
    """
    unit = np.asarray(unit, dtype=bool)
    angle, vector = _pair_errors(pred, true, unit)
    resultant = ~unit
    out = {
        "loa_pairs": int(len(unit)),
        "loa_unit_pairs": int(unit.sum()),
        "loa_n_nan": int(np.count_nonzero(~np.isfinite(true).all(-1))),
    }
    out["loa_unit_median_deg"], out["loa_unit_p95_deg"] = _nan_stats(angle[:, unit])
    if resultant.any():
        out["loa_resultant_median_error"], out["loa_resultant_p95_error"] = \
            _nan_stats(vector[:, resultant])
        out["loa_resultant_median_deg"], out["loa_resultant_p95_deg"] = \
            _nan_stats(angle[:, resultant])

    per_body = []
    bodies = sorted({b for _m, b in pairs})
    for body in bodies:
        on = np.array([b == body for _m, b in pairs])
        row = {"body": body, "pairs": int(on.sum()),
               "unit_pairs": int((on & unit).sum())}
        row["unit_median_deg"] = _nan_stats(angle[:, on & unit])[0]
        row["resultant_median_error"] = _nan_stats(vector[:, on & resultant])[0]
        per_body.append(row)
    out["loa_per_body"] = per_body
    return out


def line_of_action_joint_metrics(pred: np.ndarray, true: np.ndarray, crossings, unit,
                                 pair) -> dict:
    """Held-out accuracy per (muscle, joint) crossing: overall, by kind, and per joint.

    Scored as the pairs are (`line_of_action_pair_metrics`): unit crossings -- one path
    segment across the joint -- by angle, resultants by vector error in units of tension
    and by angle where they are large enough. A crossing a pair serves (`pair` >= 0) is
    that pair's output and repeats its error; the learned ones are what the joint
    sub-networks add, so `loa_joint_by_kind` separates the two.
    """
    unit = np.asarray(unit, dtype=bool)
    learned = np.asarray(pair) < 0
    angle, vector = _pair_errors(pred, true, unit)
    resultant = ~unit
    out = {
        "loa_joint_crossings": int(len(unit)),
        "loa_joint_unit_crossings": int(unit.sum()),
        "loa_joint_learned": int(learned.sum()),
        "loa_joint_n_nan": int(np.count_nonzero(~np.isfinite(true).all(-1))),
    }
    out["loa_joint_unit_median_deg"], out["loa_joint_unit_p95_deg"] = \
        _nan_stats(angle[:, unit])
    if resultant.any():
        out["loa_joint_resultant_median_error"], out["loa_joint_resultant_p95_error"] = \
            _nan_stats(vector[:, resultant])
        out["loa_joint_resultant_median_deg"], out["loa_joint_resultant_p95_deg"] = \
            _nan_stats(angle[:, resultant])

    def summary(on) -> dict:
        row = {"crossings": int(on.sum()), "unit_crossings": int((on & unit).sum())}
        row["unit_median_deg"], row["unit_p95_deg"] = _nan_stats(angle[:, on & unit])
        row["resultant_median_error"], row["resultant_p95_error"] = \
            _nan_stats(vector[:, on & resultant])
        return row

    out["loa_joint_by_kind"] = [{"kind": "served by a pair", **summary(~learned)},
                                {"kind": "learned", **summary(learned)}]
    joints = list(dict.fromkeys(j for _m, j in crossings))
    out["loa_per_joint"] = [
        {"joint": joint, "learned": int((learned & on).sum()), **summary(on)}
        for joint, on in ((joint, np.array([j == joint for _m, j in crossings]))
                          for joint in joints)]
    return out


def _true_joints(data: dict, crossings, rows) -> np.ndarray:
    """The dataset's per-crossing targets at `rows`, reordered to the model's crossings."""
    index = {tuple(c): k for k, c in enumerate(data["joint_crossings"])}
    missing = [c for c in crossings if tuple(c) not in index]
    if missing:
        raise ValueError(f"the dataset has no samples for crossings {missing[:5]}")
    return data["line_of_action_by_joint"][rows][:, [index[tuple(c)] for c in crossings]]


def _joint_metrics(model, data: dict, q, scales, rows) -> dict:
    """`line_of_action_joint_metrics` for a model with crossings; empty otherwise."""
    if not model.has_line_of_action_by_joint:
        return {}
    crossings = list(model.joint_crossings)
    return line_of_action_joint_metrics(
        model.line_of_action_by_joint(q, scales), _true_joints(data, crossings, rows),
        crossings, model.joint_crossing_unit,
        [c["pair"] for c in model.loa_net.crossings])


def _mfe_row(label, absolute, percent, scale, unit, reference) -> str:
    """One `| quantity | MFE (IQR) | %MFE (IQR) | reference |` row."""
    med, lo, hi = absolute
    pmed, plo, phi = percent
    return (f"| {label} | {med*scale:.3f} ({lo*scale:.3f}–{hi*scale:.3f}) {unit} "
            f"| {pmed:.3f}% ({plo:.3f}–{phi:.3f}) | {reference} |")


def _median_iqr(x: np.ndarray):
    """Median with interquartile range -- the paper's summary, chosen because these
    residuals are not normally distributed, so mean +- SD would misdescribe them.

    NaN-aware, like every reduction in `_metrics`: see the note there.
    """
    return (float(np.nanmedian(x)), float(np.nanpercentile(x, 25)),
            float(np.nanpercentile(x, 75)))


def _metrics(pred_len, true_len, pred_arm, true_arm, mask, loa_deg) -> dict:
    # Every reduction below is NaN-aware, because OpenSim legitimately returns no value
    # at some poses: measured on arm26, `BIClong` yields a NaN moment arm at 1.05% of its
    # targets (2,102 of 200,000) while its length stays valid at every one of them.
    # `BIClong` is the only muscle in that model whose sole wrap object is an ellipsoid --
    # but `TRIlong` wraps the same ellipsoid, plus two cylinders, and produces no NaN at
    # all, so the geometry is where to look and "ellipsoids fail" is not the finding. A single such target made
    # `np.mean` return NaN for the whole model, which surfaced as `MA %MFE nan` and an
    # automatic FAIL against the reference tolerance for two arm26 tiers that had in fact
    # trained fine. A wrap failure is real data about the model, not corruption, so the
    # samples keep it and the metrics step over it -- and `n_arm_nan` below reports how
    # many were stepped over, since silently excluding data is how a metric flatters a
    # model.
    err_len = np.abs(pred_len - true_len)
    rel = err_len / np.clip(np.abs(true_len), 1e-6, None)
    arm_err = np.abs(pred_arm - true_arm)[:, mask]

    # Relative errors follow Cornish et al.: each output is normalised by its RANGE
    # (peak-to-peak over the samples), which is the normalisation their reference
    # implementation also uses for the training loss weights
    # (`np.max(output_ranges) / output_ranges`). Reporting it their way is what makes the
    # comparison against their published ~0.1% (length) and <0.4% (moment arm) legitimate.
    #
    # It is also the only definition that works for BOTH quantities: a pointwise |dr|/|r|
    # is unbounded where a moment arm crosses zero, which it legitimately does.
    # nanmax - nanmin, not ptp: ptp propagates, so one NaN would make a whole column's
    # range NaN and take every sample of that muscle with it.
    length_range = np.clip(np.nanmax(true_len, axis=0) - np.nanmin(true_len, axis=0),
                           1e-9, None)
    arm_range = np.clip(np.nanmax(true_arm, axis=0) - np.nanmin(true_arm, axis=0),
                        1e-9, None)
    length_rel_range = np.abs(pred_len - true_len) / length_range
    arm_rel_range = (np.abs(pred_arm - true_arm) / arm_range)[:, mask]
    return {
        "n_val": int(true_len.shape[0]),
        # How many targets OpenSim did not supply, so an exclusion is never silent.
        "n_arm_nan": int(np.count_nonzero(~np.isfinite(true_arm[:, mask]))),
        "n_length_nan": int(np.count_nonzero(~np.isfinite(true_len))),
        "length_mae_m": float(np.nanmean(err_len)),
        # p95 alongside mean/max deliberately: a fraction of a percent of samples sit at
        # anatomically impossible poses where OpenSim's path degenerates, and they set the
        # max (and skew the mean). p95 says what the model does on the data you will use.
        "length_p95_m": float(np.nanpercentile(err_len, 95)),
        "length_max_m": float(np.nanmax(err_len)),
        "length_median_rel": float(np.nanmedian(rel)),
        "moment_arm_mae_m": float(np.nanmean(arm_err)),
        "moment_arm_p95_m": float(np.nanpercentile(arm_err, 95)),
        "moment_arm_max_m": float(np.nanmax(arm_err)),
        # Cornish-comparable (normalised by each output's range); `length_median_rel`
        # above stays pointwise because that is what the model card records.
        "length_median_rel_range": float(np.nanmedian(length_rel_range)),
        "moment_arm_median_rel_range": float(np.nanmedian(arm_rel_range)),
        # MFE / %MFE with IQR, as the paper reports them: the MEDIAN fitting error, in mm
        # and as a percentage of the quantity's range. Median rather than mean because
        # these residuals are not normally distributed.
        "length_mfe_m": _median_iqr(err_len),
        "length_mfe_pct": _median_iqr(length_rel_range * 100.0),
        "moment_arm_mfe_m": _median_iqr(arm_err),
        "moment_arm_mfe_pct": _median_iqr(arm_rel_range * 100.0),
        "loa_mfe_deg": _median_iqr(loa_deg),
        "loa_median_deg": float(np.nanmedian(loa_deg)),
        "loa_p95_deg": float(np.nanpercentile(loa_deg, 95)),
    }


def line_of_action_error(name: str, limit: int | None = None) -> dict:
    """Surrogate mLOA vs OpenSim ground truth on the held-out split (engine-free).

    Returns median / mean / p95 angular error in degrees and the per-muscle mean.
    Exposed separately so a test can assert the line of action is trustworthy
    without generating the whole report.
    """
    model = load_model(name)
    card = model.info
    bundle = bundle_dir(name)
    samples_path = os.path.join(str(bundle), card.samples.get("filename", "samples.npz"))
    data = restrict_to_coordinates(load_dataset(samples_path), list(model.coordinate_names))
    n = data["coordinates"].shape[0]
    val = _held_out_split(n, card.samples.get("seed", card.training.get("seed", 0)),
                          card.samples.get("validation_fraction",
                                           card.training.get("validation_fraction", 0.15)))
    if limit is not None:
        val = val[:limit]
    q, scales = data["coordinates"][val], data["scale_factors"][val]
    loa_deg = _angular_error_deg(model.line_of_action(q, scales), data["line_of_action"][val])
    pairs = list(model.line_of_action_pairs)
    return {
        "median_deg": float(np.nanmedian(loa_deg)),
        "mean_deg": float(np.nanmean(loa_deg)),
        "p95_deg": float(np.nanpercentile(loa_deg, 95)),
        "per_muscle_deg": np.nanmean(loa_deg, axis=0),
        "muscle_names": list(model.muscle_names),
        **line_of_action_pair_metrics(model.line_of_action_by_pair(q, scales),
                                      _true_pairs(data, pairs, val), pairs,
                                      model.line_of_action_pair_unit),
        **_joint_metrics(model, data, q, scales, val),
    }


def _true_pairs(data: dict, pairs, rows) -> np.ndarray:
    """The dataset's per-pair targets at `rows`, reordered to the model's pairs.

    By name rather than position, so a per-muscle model scored against a per-pair dataset
    picks out exactly its last-body pairs.
    """
    index = {tuple(p): k for k, p in enumerate(data["line_of_action_pairs"])}
    missing = [p for p in pairs if tuple(p) not in index]
    if missing:
        raise ValueError(f"the dataset has no samples for pairs {missing[:5]}")
    return data["line_of_action_by_pair"][rows][:, [index[tuple(p)] for p in pairs]]


def generate_report(name: str, out_dir: str | None = None, max_scatter: int = 6000,
                    seed: int = 0, limit: int | None = None, live: bool = True,
                    live_muscles=None, live_n: int = 60,
                    fresh_sweeps: bool = False) -> str:
    """Build `validation.md` + plots for a model bundle. Returns the report path.

    `limit` caps the held-out rows evaluated (tests use it). `live` toggles the
    per-muscle live-OpenSim section; `live_muscles` restricts it to a subset (tests).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = load_model(name)
    card = model.info
    bundle = bundle_dir(name)
    out_dir = out_dir or str(bundle)
    plot_dir = os.path.join(out_dir, "validation")
    os.makedirs(plot_dir, exist_ok=True)

    samples_path = os.path.join(str(bundle), card.samples.get("filename", "samples.npz"))
    data = restrict_to_coordinates(load_dataset(samples_path), list(model.coordinate_names))
    assert [str(m) for m in data["muscle_names"]] == list(model.muscle_names), \
        "sample muscle order differs from the surrogate"

    n = data["coordinates"].shape[0]
    val = _held_out_split(n, card.samples.get("seed", card.training.get("seed", 0)),
                          card.samples.get("validation_fraction",
                                           card.training.get("validation_fraction", 0.15)))
    if limit is not None:
        val = val[:limit]

    q, scales = data["coordinates"][val], data["scale_factors"][val]
    true_len, true_arm, true_loa = data["lmt"][val], data["moment_arms"][val], data["line_of_action"][val]
    mask = np.asarray(data["spanned_mask"], dtype=bool)

    pred_len = model.length(q, scales)
    pred_arm = model.moment_arms(q, scales)
    pred_loa = model.line_of_action(q, scales)
    loa_deg = _angular_error_deg(pred_loa, true_loa)
    metrics = _metrics(pred_len, true_len, pred_arm, true_arm, mask, loa_deg)
    pairs = list(model.line_of_action_pairs)
    metrics.update(line_of_action_pair_metrics(
        model.line_of_action_by_pair(q, scales), _true_pairs(data, pairs, val), pairs,
        model.line_of_action_pair_unit))
    metrics.update(_joint_metrics(model, data, q, scales, val))

    rng = np.random.default_rng(seed)

    def _sub(*arrays):
        if arrays[0].size <= max_scatter:
            return arrays
        idx = rng.choice(arrays[0].size, max_scatter, replace=False)
        return tuple(a.ravel()[idx] for a in arrays)

    _agreement_figure(
        plt, plot_dir,
        length=(_sub(true_len, pred_len),
                "Musculotendon length",
                f"MFE {metrics['length_mfe_m'][0]*1e3:.3f} mm · "
                f"%MFE {metrics['length_mfe_pct'][0]:.3f}% · "
                f"RMSE {np.sqrt(((pred_len - true_len) ** 2).mean())*1e3:.2f} mm",
                "length (mm)", 1e3),
        moment_arm=(_sub(true_arm[:, mask], pred_arm[:, mask]),
                    "Moment arm (spanned)",
                    f"MFE {metrics['moment_arm_mfe_m'][0]*1e3:.3f} mm · "
                    f"%MFE {metrics['moment_arm_mfe_pct'][0]:.3f}% · "
                    f"RMSE {np.sqrt(((pred_arm[:, mask] - true_arm[:, mask]) ** 2).mean())*1e3:.2f} mm",
                    "moment arm (mm)", 1e3))

    _per_muscle_bar(plt, plot_dir, "per_muscle_rmse.png",
                    np.sqrt(((pred_len - true_len) ** 2).mean(0)) * 1e3,
                    model.muscle_names, "length RMSE (mm)", "Per-muscle length RMSE")
    _per_muscle_bar(plt, plot_dir, "per_muscle_loa_error.png", np.nanmean(loa_deg, axis=0),
                    model.muscle_names, "mLOA angular error (deg)",
                    "Per-muscle line-of-action error")

    _error_hists(plt, plot_dir, np.abs(pred_len - true_len).ravel() * 1e3,
                 np.abs(pred_arm - true_arm)[:, mask].ravel() * 1e3)
    _loa_hist(plt, plot_dir, loa_deg[np.isfinite(loa_deg)])

    # -- live per-muscle length vs DOF -------------------------------------
    live_done = False
    live_note = "live per-muscle section disabled"
    osim_path = os.path.join(str(bundle), card.source_osim)
    if live and os.path.exists(osim_path):
        try:
            _plot_per_muscle(model, data, osim_path, plot_dir, plt,
                             muscles=live_muscles, n=live_n,
                             fresh_sweeps=fresh_sweeps)
            live_done = True
        except Exception as exc:  # noqa: BLE001 -- report, don't crash the whole report
            live_note = f"live per-muscle section skipped: {exc}"
    elif live:
        live_note = (f"live per-muscle section skipped: source model "
                     f"{card.source_osim} not present (run cornish-mtu-fetch-model)")

    sampling = _sampling_summary(
        data, card.samples.get("validation_fraction",
                               card.training.get("validation_fraction", 0.15)))
    return _write_markdown(name, card, metrics, out_dir, model, live_done, live_note, sampling)


# -- plot helpers -----------------------------------------------------------


def _agreement_figure(plt, plot_dir, length, moment_arm):
    """Surrogate vs OpenSim for both quantities in one 2x1 figure.

    They answer the same question of the same model, so they belong side by side; each
    panel's subtitle carries that quantity's MFE, %MFE and RMSE.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    for ax, ((x, y), title, stats, unit, scale) in zip(axes, (length, moment_arm)):
        ax.scatter(x * scale, y * scale, s=3, alpha=0.25, edgecolors="none")
        lim = [min(x.min(), y.min()) * scale, max(x.max(), y.max()) * scale]
        ax.plot(lim, lim, "k--", lw=1, label="identity")
        ax.set_xlabel(f"OpenSim {unit}")
        ax.set_ylabel(f"surrogate {unit}")
        ax.set_title(f"{title}\n{stats}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "agreement.png"), dpi=120)
    plt.close(fig)


def _per_muscle_bar(plt, plot_dir, fname, values, muscle_names, ylabel, title,
                    break_factor: float = 5.0):
    """Per-muscle bar chart, with a broken y axis when a few muscles dwarf the rest.

    One or two muscles can be an order of magnitude worse than every other (on the hand
    model FDPI/ECRL were ~30x the rest), which on a single axis flattens the other forty
    into an unreadable strip. When the largest value exceeds `break_factor` x the 90th
    percentile, the axis is split: a short upper panel carrying the extremes and a taller
    lower panel resolving the bulk, with the conventional diagonal break marks between.
    """
    order = np.argsort(values)[::-1]
    ranked = values[order]
    colours = ["#c44e52" if k < 4 else "#4c72b0" for k in range(len(order))]

    # "Outlier" = far above the bulk of the distribution. The threshold comes from the
    # 90th percentile rather than the max, so it is set by the many well-fitted muscles
    # and not by the handful the break exists to accommodate.
    bulk_level = float(np.percentile(values, 90))
    outlier = ranked > break_factor * bulk_level if bulk_level > 0 else np.zeros_like(ranked, bool)
    split = bool(outlier.any()) and not outlier.all()

    def _annotate(ax, lo, hi):
        """Name the worst muscles, on whichever panel actually displays their bar."""
        for k in range(min(4, len(order))):
            if lo <= ranked[k] <= hi:
                ax.text(k, ranked[k], muscle_names[order[k]], rotation=90,
                        va="bottom", ha="center", fontsize=7)

    if not split:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.bar(range(len(order)), ranked, color=colours)
        ax.set_ylabel(ylabel); ax.set_xlabel("muscle (sorted, worst first)")
        ax.set_title(title)
        _annotate(ax, -np.inf, np.inf)
    else:
        # Lower panel resolves everything that is NOT an outlier; upper panel carries the
        # outliers. Splitting on the outlier set (rather than a fixed percentile) is what
        # keeps the bulk readable when two muscles are 30x the rest.
        lower_top = float(ranked[~outlier].max()) * 1.15
        upper_bottom = float(ranked[outlier].min()) * 0.85
        fig, (ax_hi, ax_lo) = plt.subplots(
            2, 1, sharex=True, figsize=(9, 4.8),
            gridspec_kw={"height_ratios": [1, 2.0], "hspace": 0.06})
        for ax in (ax_hi, ax_lo):
            ax.bar(range(len(order)), ranked, color=colours)
        ax_hi.set_ylim(upper_bottom, float(ranked[0]) * 1.18)
        ax_lo.set_ylim(0, lower_top)

        ax_hi.spines["bottom"].set_visible(False)
        ax_lo.spines["top"].set_visible(False)
        ax_hi.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # Conventional diagonal break marks straddling the cut (axes coordinates).
        kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=8, linestyle="none",
                  color="k", mec="k", mew=1, clip_on=False)
        ax_hi.plot([0, 1], [0, 0], transform=ax_hi.transAxes, **kw)
        ax_lo.plot([0, 1], [1, 1], transform=ax_lo.transAxes, **kw)

        _annotate(ax_hi, upper_bottom, np.inf)
        _annotate(ax_lo, -np.inf, lower_top)
        ax_lo.set_xlabel("muscle (sorted, worst first)")
        ax_hi.set_title(title)
        ax_lo.set_ylabel(ylabel)
        ax_lo.yaxis.set_label_coords(-0.075, 0.75)

    if not split:
        fig.tight_layout()
    else:
        # tight_layout cannot handle the broken pair; place it explicitly.
        fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.12)
    fig.savefig(os.path.join(plot_dir, fname), dpi=120); plt.close(fig)


def _draw_hist(fig, spec, values, xlabel, colour, unit="", break_factor: float = 5.0):
    """Histogram into one grid slot, with a broken VALUE axis when the tail is extreme.

    Error distributions here are heavy-tailed: a handful of anatomically impossible poses
    put the maximum hundreds of times beyond the bulk, so a single linear axis renders one
    spike at zero and nothing else. When the max exceeds `break_factor` x the 99.5th
    percentile the x axis is split -- a wide left panel resolving the bulk and a narrow
    right panel carrying the tail -- with diagonal break marks between. The shared y axis
    goes logarithmic in that case, which is what makes a 5-sample tail bin visible next to
    a 100 000-sample bulk bin without inventing a second scale.
    """
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    median, p95 = float(np.median(values)), float(np.percentile(values, 95))
    bulk_top = float(np.percentile(values, 99.5))
    top = float(values.max())
    split = bulk_top > 0 and top > break_factor * bulk_top

    def _markers(ax_left, ax_right):
        kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=8, linestyle="none",
                  color="k", mec="k", mew=1, clip_on=False)
        ax_left.plot([1, 1], [0, 1], transform=ax_left.transAxes, **kw)
        ax_right.plot([0, 0], [0, 1], transform=ax_right.transAxes, **kw)

    if not split:
        ax = fig.add_subplot(spec)
        ax.hist(values, bins=60, color=colour)
        ax.axvline(median, color="k", ls="--", lw=1, label=f"median {median:.3f}{unit}")
        ax.axvline(p95, color="r", ls=":", lw=1, label=f"p95 {p95:.3f}{unit}")
        ax.set_xlabel(xlabel); ax.set_ylabel("count"); ax.legend(fontsize=7)
        return

    inner = spec.subgridspec(1, 2, width_ratios=[3, 1], wspace=0.06)
    ax_lo = fig.add_subplot(inner[0, 0])
    ax_hi = fig.add_subplot(inner[0, 1], sharey=ax_lo)

    tail = values[values > bulk_top]
    ax_lo.hist(values[values <= bulk_top], bins=60, color=colour)
    ax_hi.hist(tail, bins=12, color="#c44e52")
    ax_lo.set_yscale("log")

    ax_lo.set_xlim(0, bulk_top)
    ax_hi.set_xlim(float(tail.min()) * 0.98, top * 1.02)
    ax_lo.axvline(median, color="k", ls="--", lw=1, label=f"median {median:.3f}{unit}")
    ax_lo.axvline(p95, color="r", ls=":", lw=1, label=f"p95 {p95:.3f}{unit}")
    ax_lo.legend(fontsize=7)

    ax_lo.spines["right"].set_visible(False)
    ax_hi.spines["left"].set_visible(False)
    ax_hi.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax_hi.set_title(f"tail: {tail.size} of {values.size}", fontsize=7)
    _markers(ax_lo, ax_hi)

    ax_lo.set_ylabel("count (log)")
    ax_lo.set_xlabel(xlabel)
    ax_lo.xaxis.set_label_coords(0.68, -0.16)


def _error_hists(plt, plot_dir, length_err_mm, arm_err_mm):
    fig = plt.figure(figsize=(10, 3.6))
    outer = fig.add_gridspec(1, 2, wspace=0.30)
    _draw_hist(fig, outer[0, 0], length_err_mm, "length abs error (mm)", "#55a868")
    _draw_hist(fig, outer[0, 1], arm_err_mm, "moment arm abs error (mm)", "#55a868")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.20)
    fig.savefig(os.path.join(plot_dir, "error_hist.png"), dpi=120); plt.close(fig)


def _loa_hist(plt, plot_dir, loa_deg):
    fig = plt.figure(figsize=(5.6, 3.8))
    outer = fig.add_gridspec(1, 1)
    _draw_hist(fig, outer[0, 0], loa_deg, "line-of-action angular error (deg)",
               "#4c72b0", unit=" deg")
    fig.suptitle("Line of action (surrogate vs OpenSim)", fontsize=11)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.20)
    fig.savefig(os.path.join(plot_dir, "loa_error_hist.png"), dpi=120); plt.close(fig)


def _group_spanned_mask(model) -> np.ndarray:
    """Per-muscle spanned DOFs = the coordinates of the muscle's surrogate GROUP.

    This is the authoritative set: a grouped sub-network only takes its group's
    coordinates as input, so those are exactly the DOFs the surrogate treats each
    muscle as spanning. It is preferred over the samples' `spanned_mask`, which can
    be over-inclusive (e.g. the shipped Rajagopal samples mark gasmed_r as spanning
    the hip, where its length is actually flat) and would draw meaningless panels.
    """
    mask = np.zeros((model.n_muscles, model.n_coordinates), dtype=bool)
    cidx = {c: i for i, c in enumerate(model.coordinate_names)}
    midx = {m: i for i, m in enumerate(model.muscle_names)}
    for coords, muscles in model.surrogate.groups:
        for muscle in muscles:
            for coord in coords:
                mask[midx[muscle], cidx[coord]] = True
    return mask


def _file_sha256(path: str) -> str:
    """Digest of the source model, so a cache cannot outlive the model it describes."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sweep_cache(model, osim_path, plot_dir, muscle_names, coordinate_names, mask, n):
    """The by-coordinate OpenSim sweep, cached beside the figures.

    Sweeping is the expensive half of a report: 60 poses per coordinate through OpenSim's
    path solver, for every muscle. Nothing about it depends on the surrogate or on how the
    figures are drawn, yet it was recomputed on every regeneration, so changing an axis
    label cost a full re-sweep of every muscle. The arrays are cached here and reused when
    the source model and the sweep shape are unchanged.

    Keyed on the model's sha256 and on `n`: a different `.osim`, or a different sweep
    density, is different data and must not be silently reused. Delete the file, or pass
    `fresh_sweeps=True`, to force a re-sweep.
    """
    from cornish_mtu.opensim.reference import sweep_by_coordinate

    path = os.path.join(plot_dir, "sweeps.npz")
    digest = _file_sha256(osim_path)
    if os.path.exists(path):
        blob = np.load(path, allow_pickle=False)
        same = (str(blob["model_sha256"]) == digest and int(blob["n"]) == n
                and list(blob["coordinate_names"]) == list(coordinate_names)
                and list(blob["muscle_names"]) == list(muscle_names))
        if same:
            sweeps = {c: {"q": blob[f"q::{c}"], "lmt": blob[f"lmt::{c}"],
                          "moment_arm": blob[f"arm::{c}"],
                          "muscles": [str(x) for x in blob[f"mus::{c}"]]}
                      for c in coordinate_names}
            defaults = dict(zip(coordinate_names, blob["defaults"]))
            return sweeps, defaults, True

    sweeps, defaults = sweep_by_coordinate(osim_path, coordinate_names, muscle_names,
                                           mask, n=n)
    store = {"model_sha256": np.array(digest), "n": np.array(n),
             "coordinate_names": np.array(coordinate_names),
             "muscle_names": np.array(muscle_names),
             "defaults": np.array([defaults[c] for c in coordinate_names], dtype=float)}
    for c in coordinate_names:
        store[f"q::{c}"] = np.asarray(sweeps[c]["q"])
        store[f"lmt::{c}"] = np.asarray(sweeps[c]["lmt"])
        store[f"arm::{c}"] = np.asarray(sweeps[c]["moment_arm"])
        store[f"mus::{c}"] = np.array(sweeps[c]["muscles"])
    np.savez_compressed(path, **store)
    return sweeps, defaults, False


def _plot_per_muscle(model, data, osim_path, plot_dir, plt, muscles=None, n=60,
                     fresh_sweeps=False):
    """One PNG per muscle: length (top row) and moment arm (bottom row) vs each spanned DOF.

    Surrogate overlaid on a live-OpenSim single-scale sweep, one column per coordinate the
    muscle spans. Both quantities come from the same by-coordinate sweep (OpenSim `lmt` and
    `moment_arm`) and the surrogate's own `length` / `moment_arms`, so there is no extra
    OpenSim work for the moment-arm row.
    """
    coordinate_names = list(model.coordinate_names)
    muscle_names = list(model.muscle_names)
    mask = _group_spanned_mask(model)

    if fresh_sweeps:
        cache = os.path.join(plot_dir, "sweeps.npz")
        if os.path.exists(cache):
            os.remove(cache)
    sweeps, defaults, reused = _sweep_cache(model, osim_path, plot_dir, muscle_names,
                                            coordinate_names, mask, n)
    print("  per-muscle sweeps: "
          + ("reused from cache (no OpenSim)" if reused else "computed and cached"))
    default_vec = np.array([defaults[c] for c in coordinate_names], dtype=float)

    muscles_dir = os.path.join(plot_dir, "muscles")
    os.makedirs(muscles_dir, exist_ok=True)

    # Evaluate the surrogate ONCE per coordinate, not once per (muscle, panel). The grid
    # depends only on which coordinate is being swept, and every call returns all muscles,
    # so the per-muscle version recomputed the same 60-pose grid up to eighty times --
    # measured at 3.75 s per figure, which was the whole cost of a report and had nothing
    # to do with OpenSim or with matplotlib.
    predicted = {}
    for ci, cname in enumerate(coordinate_names):
        qv = sweeps[cname]["q"]
        grid = np.tile(default_vec, (len(qv), 1))
        grid[:, ci] = qv
        predicted[ci] = model.kinematics(grid)          # one forward for both quantities

    # Plot rotational coordinates in DEGREES. The model works in radians and the
    # surrogate is fed radians throughout; this is a presentation choice, because a hip
    # angle reads as 30 deg to anyone in the field and as 0.52 to nobody. Translational
    # coordinates stay in metres, which is why the unit comes from the card's motion type
    # rather than being applied to every axis alike.
    motion_types = dict(model.card.coordinate_motion_types)

    def axis_units(name):
        if motion_types.get(name, "rotational") == "rotational":
            return np.degrees, "deg"
        return (lambda v: v), "m"

    for muscle in (muscles or muscle_names):
        mi = muscle_names.index(muscle)
        spanned = [ci for ci, _c in enumerate(coordinate_names) if mask[mi, ci]]
        if not spanned:
            continue
        k = len(spanned)
        fig, axes = plt.subplots(2, k, figsize=(3.3 * k, 5.4), squeeze=False)
        for panel, ci in enumerate(spanned):
            cname = coordinate_names[ci]
            sweep = sweeps[cname]
            col = sweep["muscles"].index(muscle)
            qv = sweep["q"]
            pred_lmt, pred_arms = predicted[ci]
            convert, unit = axis_units(cname)
            qplot = convert(qv)          # the surrogate still receives qv, in radians

            # top: length
            ax_l = axes[0][panel]
            ax_l.plot(qplot, sweep["lmt"][:, col], "-", color="#4c72b0", lw=2.4,
                      label="OpenSim")
            ax_l.plot(qplot, pred_lmt[:, mi], "--", color="#c44e52", lw=1.6,
                      label="surrogate")
            ax_l.set_xlabel(f"{cname} ({unit})")
            if panel == 0:
                ax_l.set_ylabel("length (m)")
                ax_l.legend(fontsize=7)

            # bottom: moment arm about the same coordinate
            ax_r = axes[1][panel]
            ax_r.plot(qplot, sweep["moment_arm"][:, col], "-", color="#4c72b0", lw=2.4)
            ax_r.plot(qplot, pred_arms[:, mi, ci], "--", color="#c44e52", lw=1.6)
            ax_r.axhline(0.0, color="0.7", lw=0.6)
            ax_r.set_xlabel(f"{cname} ({unit})")
            if panel == 0:
                ax_r.set_ylabel("moment arm (m)")
        fig.suptitle(muscle, fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(muscles_dir, f"{muscle}.png"), dpi=110)
        plt.close(fig)


# -- markdown ---------------------------------------------------------------


def _variant_table(card) -> list:
    """Speed/accuracy tiers, if the bundle ships more than the default.

    The figures below are for the default (most accurate) network. A user picking a
    faster tier is choosing a different, smaller model, so its accuracy belongs in the
    same report rather than only in the card.
    """
    variants = getattr(card, "variants", None)
    if not variants:
        return []

    # Rendered even for a single tier. Skipping it there meant gait2392's report -- the
    # one bundle that ships only `accurate` -- stated no measured latency anywhere, which
    # is the figure a reader comes to this section for.
    if len(variants) > 1:
        intro = ("`load_model(name, variant=...)` selects one of these. The accuracy "
                 "figures below the table are for the default tier.")
    else:
        intro = ("This model ships one network. `load_model(name)` returns it; there is "
                 "no faster tier, because none met the reference (see the notes below).")

    lines = [
        "## Speed and accuracy tiers",
        "",
        intro,
        "",
        "| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) "
        "| C++ plain (ms) | Python fused (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, spec in variants.items():
        latency = spec.get("latency_ms", {})

        def ms(key):
            """mean +/- std, the pair a reader expects for a timing."""
            value = latency.get(key)
            if value is None:
                return "-"
            if isinstance(value, dict):
                return f"{value['mean']:.3f} ± {value['std']:.3f}"
            return f"{value:.3f}"

        lines.append(
            f"| `{label}` | {spec.get('width', '?')}×{spec.get('depth', '?')} "
            f"| {spec.get('length_mfe_pct', float('nan')):.4f} "
            f"| {spec.get('moment_arm_mfe_pct', float('nan')):.4f} "
            f"| {ms('cpp_eigen')} | {ms('cpp_plain')} | {ms('python_fused')} |")
    tails = [(label, spec.get("latency_ms", {}).get("cpp_eigen"))
             for label, spec in variants.items()]
    tails = [(label, v) for label, v in tails if isinstance(v, dict)]
    lines += [
        "",
        "Latency is one pose on a single pinned core, mean ± standard deviation over "
        "20000 frames. The distribution is right-skewed, so the p99 is the figure a "
        "real-time budget must accommodate: "
        + ", ".join(f"`{label}` {v['p99']:.3f} ms" for label, v in tails) + ".",
        "",
    ]
    lines += [f"- `{label}`: {spec['note']}"
              for label, spec in variants.items() if spec.get("note")]
    lines += [
        "",
        "Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.",
        "",
    ]
    return lines


def _model_notes(name: str) -> list:
    """Verbatim contents of the bundle's `NOTES.md`, if it has one.

    Model-specific commentary -- how this model was sampled, what its known limitations
    are -- belongs with the model rather than in the top-level README, which should stay
    about the package. But `validation.md` is GENERATED, so anything written into it
    directly is destroyed by the next `cornish-mtu-validate`. `NOTES.md` is the
    hand-written part, included here so it survives regeneration and sits next to the
    numbers it explains.
    """
    from cornish_mtu.registry import bundle_dir

    try:
        notes = (bundle_dir(name) / "NOTES.md").read_text(encoding="utf-8").strip()
    except (OSError, KeyError):
        return []
    return ["## Notes on this model", "", notes, ""]


def _pair_section(metrics: dict, n_muscles: int) -> list:
    """The per-(muscle, body) part of the line-of-action section, or nothing for a
    per-muscle network."""
    n_pairs, n_unit = metrics.get("loa_pairs", 0), metrics.get("loa_unit_pairs", 0)
    if n_pairs <= n_muscles and n_unit == n_pairs:
        return []

    def deg(value):
        return "—" if not np.isfinite(value) else f"{value:.3f}°"

    def vec(value):
        return "—" if not np.isfinite(value) else f"{value:.4f}"

    lines = [
        f"**Per (muscle, body) pair.** The network gives the force per unit tension each "
        f"muscle applies to every body it loads, in that body's frame: {n_pairs} pairs "
        f"over {n_muscles} muscles. {n_unit} sit at one end of their muscle's path and are "
        f"unit vectors; {n_pairs - n_unit} are on a body the path passes through (a "
        f"patella, a wrap surface's bone), where the path's entry and exit sum to a "
        f"resultant whose magnitude is generally not 1.",
        "",
        "| pairs | n | angle median (p95) | vector error median (p95) |",
        "|---|---|---|---|",
        f"| path ends (unit) | {n_unit} | {deg(metrics['loa_unit_median_deg'])} "
        f"({deg(metrics['loa_unit_p95_deg'])}) | — |",
    ]
    if n_pairs > n_unit:
        lines.append(
            f"| passed through (resultant) | {n_pairs - n_unit} "
            f"| {deg(metrics['loa_resultant_median_deg'])} "
            f"({deg(metrics['loa_resultant_p95_deg'])}) "
            f"| {vec(metrics['loa_resultant_median_error'])} "
            f"({vec(metrics['loa_resultant_p95_error'])}) |")
    lines += [
        "",
        f"Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is "
        f"scored only where |v| > {RESULTANT_DIRECTION_FLOOR}: it goes to zero as a wrap "
        f"disengages, and the direction of a vanishing vector means nothing. "
        f"{metrics['loa_n_nan']:,} held-out targets OpenSim did not supply (a failed wrap "
        f"solve) are excluded.",
        "",
        "| body | pairs | of which unit | unit angle median | resultant error median |",
        "|---|---|---|---|---|",
    ]
    for row in metrics["loa_per_body"]:
        lines.append(f"| `{row['body']}` | {row['pairs']} | {row['unit_pairs']} "
                     f"| {deg(row['unit_median_deg'])} "
                     f"| {vec(row['resultant_median_error'])} |")
    lines.append("")
    return lines


def _joint_section(metrics: dict) -> list:
    """The per-(muscle, joint) part of the line-of-action section, or nothing for a
    network without crossings."""
    n = metrics.get("loa_joint_crossings", 0)
    if not n:
        return []

    def deg(value):
        return "—" if not np.isfinite(value) else f"{value:.3f}°"

    def vec(value):
        return "—" if not np.isfinite(value) else f"{value:.4f}"

    n_unit, n_learned = metrics["loa_joint_unit_crossings"], metrics["loa_joint_learned"]
    per_joint = metrics.get("loa_per_joint", [])
    lines = [
        f"**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force "
        f"its path applies to everything below the joint, per unit tension, in the "
        f"joint's child frame: the joint's contact force is minus the sum, over the "
        f"crossings on it, of muscle force times this vector. {n} crossings over "
        f"{len(per_joint)} joints. {n - n_learned} are a pair -- the muscle touches only "
        f"the joint's child below it -- and repeat that pair's figure; {n_learned} are "
        f"learned, on a sub-network of their own per muscle group. {n_unit} cross the "
        f"joint once and are unit vectors; {n - n_unit} cross it more than once -- into "
        f"and out of a body the path passes through, or back over a wrap -- and are "
        f"resultants.",
        "",
        "| crossings | n | angle median (p95) | vector error median (p95) |",
        "|---|---|---|---|",
        f"| one segment across (unit) | {n_unit} "
        f"| {deg(metrics['loa_joint_unit_median_deg'])} "
        f"({deg(metrics['loa_joint_unit_p95_deg'])}) | — |",
    ]
    if n > n_unit:
        lines.append(
            f"| resultant | {n - n_unit} "
            f"| {deg(metrics['loa_joint_resultant_median_deg'])} "
            f"({deg(metrics['loa_joint_resultant_p95_deg'])}) "
            f"| {vec(metrics['loa_joint_resultant_median_error'])} "
            f"({vec(metrics['loa_joint_resultant_p95_error'])}) |")
    lines += [
        "",
        "| kind | crossings | of which unit | unit angle median (p95) "
        "| resultant error median (p95) |",
        "|---|---|---|---|---|",
    ]
    for row in metrics.get("loa_joint_by_kind", []):
        lines.append(f"| {row['kind']} | {row['crossings']} | {row['unit_crossings']} "
                     f"| {deg(row['unit_median_deg'])} ({deg(row['unit_p95_deg'])}) "
                     f"| {vec(row['resultant_median_error'])} "
                     f"({vec(row['resultant_p95_error'])}) |")
    lines += [
        "",
        f"{metrics['loa_joint_n_nan']:,} held-out targets OpenSim did not supply are "
        f"excluded.",
        "",
        "| joint | crossings | learned | unit angle median | resultant error median |",
        "|---|---|---|---|---|",
    ]
    for row in per_joint:
        lines.append(f"| `{row['joint']}` | {row['crossings']} | {row['learned']} "
                     f"| {deg(row['unit_median_deg'])} "
                     f"| {vec(row['resultant_median_error'])} |")
    lines.append("")
    return lines


def _write_markdown(name, card, metrics, out_dir, model, live_done, live_note,
                    sampling) -> str:
    if sampling["scale_range"] is None:
        anthropometry = ("- Anthropometric scaling: **none** (scale-free model; "
                         "trained at the source model's own dimensions)")
    else:
        lo, hi = sampling["scale_range"]
        # "(uniform per segment)" was the second place this claim was hardcoded, and it
        # was equally wrong once a segment could be scaled per axis.
        n_axis = sum(1 for s in sampling["segments"]
                     if str(s).rsplit("_", 1)[-1] in ("x", "y", "z"))
        shape = (f"{len(sampling['segments'])} factors"
                 + (f", {n_axis} of them per-axis" if n_axis else ", one per segment"))
        anthropometry = (
            f"- Anthropometric scaling: **{sampling['anthropometries']} scaled models**, "
            f"factors spanning **{lo:.3f}-{hi:.3f}** over {shape}")

    training = card.training or {}
    lines = [
        f"# Validation: `{name}`",
        "",
        "Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached "
        "samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim "
        "sweeps at scale=1 with other coordinates held at their defaults. Figures follow "
        "Cornish et al. (2024).",
        "",
        "## Provenance",
        "",
        f"- Source model: `{card.source_osim}` (sha256 `{card.source_sha256[:12]}…`)",
        f"- OpenSim: {card.opensim_version}",
        f"- Muscles: {card.n_muscles} · Coordinates: {card.n_coordinates} · "
        f"Scale segments: {card.n_scales}",
        "",
        "### Training data",
        "",
        f"- Samples: **{sampling['total']:,}** total, {sampling['train']:,} for training, "
        f"{sampling['held_out']:,} held out "
        f"({100 * sampling['held_out'] / max(sampling['total'], 1):.0f}%, "
        f"seed {card.samples.get('seed', training.get('seed', '?'))})",
        f"- Poses: **{sampling['poses']:,}**"
        + (" per scaled model" if sampling["scale_range"] else "")
        + ", Latin-hypercube sampled across each coordinate's range of motion",
        anthropometry,
        f"- Network: {training.get('hidden_layers', '?')}×{training.get('hidden_width', '?')} "
        f"{training.get('activation', '?')} sub-networks per muscle group, "
        f"{training.get('epochs', '?')} epochs",
        "",
    ]

    per_segment = sampling.get("per_segment")
    if per_segment:
        # Say which kind of scaling this model actually has. The text was fixed at
        # "uniform within a segment (the same factor on x, y and z)", which stopped being
        # true when per-axis factors were added and was then contradicted by the table
        # printed directly beneath it, listing `pelvis_x`, `pelvis_y` and `pelvis_z`.
        axis_split = sorted({n.rsplit("_", 1)[0] for n, *_ in per_segment
                             if n.rsplit("_", 1)[-1] in ("x", "y", "z")})
        if axis_split:
            how = ("Most segments take one isotropic factor, applied equally to x, y and "
                   f"z. {', '.join('`' + s + '`' for s in axis_split)} "
                   f"{'takes' if len(axis_split) == 1 else 'take'} one factor per axis, "
                   "listed separately below, because "
                   f"{'its' if len(axis_split) == 1 else 'their'} proportions vary "
                   "independently between people.")
        else:
            how = ("Every segment takes one isotropic factor, applied equally to x, y "
                   "and z.")
        lines += [
            how + " The surrogate takes the factors as inputs, so a subject is "
            "represented by choosing them rather than by refitting.",
            "",
            "| segment | scale factor: min | median | max |",
            "|---|---|---|---|",
        ]
        lines += [f"| `{name}` | {lo:.3f} | {mid:.3f} | {hi:.3f} |"
                  for name, lo, mid, hi in per_segment]
        lines.append("")

    lines += [
        *_variant_table(card),
        "## Aggregate accuracy (held-out)",
        "",
        f"Scored on {metrics['n_val']:,} held-out samples "
        f"({'the full held-out split' if metrics['n_val'] >= sampling['held_out'] else 'a capped subset'}).",
        "",
        "Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, "
        "with its interquartile range, in absolute units and as **%MFE**: the same error "
        "relative to the **range** the quantity spans over the sampled poses. Median rather "
        "than mean because these residuals are not normally distributed.",
        "",
        "| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |",
        "|---|---|---|---|",
        _mfe_row("length", metrics["length_mfe_m"], metrics["length_mfe_pct"], 1e3, "mm",
                 "0.10% (0.05–0.18)"),
        _mfe_row("moment arm", metrics["moment_arm_mfe_m"], metrics["moment_arm_mfe_pct"],
                 1e3, "mm", "0.25% (0.11–0.47)"),
        "",
        f"Line of action is an orientation error, so **not** normalised. Measured as "
        f"`atan2(|a×b|, a·b)`: **{metrics['loa_mfe_deg'][0]:.3f}°** "
        f"({metrics['loa_mfe_deg'][1]:.3f}–{metrics['loa_mfe_deg'][2]:.3f}°). "
        f"Reference: 0.03–0.09° per attachment body.",
        "",
        "Tail behaviour, which the medians above deliberately do not show:",
        "",
        "| quantity | mean | p95 | max |",
        "|---|---|---|---|",
        f"| length | {metrics['length_mae_m']*1e3:.3f} mm "
        f"| {metrics['length_p95_m']*1e3:.3f} mm | {metrics['length_max_m']*1e3:.2f} mm |",
        f"| moment arm | {metrics['moment_arm_mae_m']*1e3:.3f} mm "
        f"| {metrics['moment_arm_p95_m']*1e3:.3f} mm "
        f"| {metrics['moment_arm_max_m']*1e3:.2f} mm |",
        "",
        "A fraction of a percent of sampled poses are anatomically impossible, and "
        "OpenSim's muscle path degenerates there; those samples set `max` and inflate the "
        "mean, which is why the median is the headline and the mean is shown beside it. "
        "They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x "
        "a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that "
        "factor relative to a model whose sampled grid contains no such poses.",
        "",
        "![surrogate vs OpenSim](validation/agreement.png)",
        "![per-muscle length RMSE](validation/per_muscle_rmse.png)",
        "![error distributions](validation/error_hist.png)",
        "",
        "## Line of action",
        "",
        f"Surrogate mLOA vs OpenSim on the held-out split: **median "
        f"{metrics['loa_median_deg']:.2f}°**, p95 {metrics['loa_p95_deg']:.2f}°. "
        "(An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) "
        "This is each muscle's pull on the body its path ends on.",
        "",
        *_pair_section(metrics, model.n_muscles),
        *_joint_section(metrics),
        "![line of action](validation/loa_error_hist.png)",
        "![per-muscle mLOA error](validation/per_muscle_loa_error.png)",
        "",
        "## Per-muscle length & moment arm vs DOF (live OpenSim, scale=1)",
        "",
    ]
    if live_done:
        lines.append("Surrogate (dashed) vs live OpenSim (solid), one column per spanned "
                     "coordinate: **musculotendon length on top, moment arm below**. Other "
                     "coordinates held at their defaults.")
        lines.append("")
        for coords, muscles in model.surrogate.groups:
            lines.append(f"<details><summary><b>group: {', '.join(sorted(coords))}</b> "
                         f"({len(muscles)} muscles)</summary>")
            lines.append("")
            for muscle in sorted(muscles):
                lines.append(f"![{muscle}](validation/muscles/{muscle}.png)")
            lines.append("")
            lines.append("</details>")
            lines.append("")
    else:
        lines.append(f"_{live_note}_")
        lines.append("")

    # Model-specific notes sit here, next to the generic limitation and after the
    # numbers. They used to precede the accuracy figures, which put 85 lines of gait2392
    # commentary between a reader and the headline they came for.
    lines += _model_notes(name)

    lines += [
        "## Known limitation",
        "",
        # Phrased for every model, not just wrapping ones: gait2392 has NO wrap objects
        # at all and switches path topology through 26 conditional and 8 moving
        # via-points instead, so the previous wording made a claim about wrapping that
        # was false for the bundle it would have been printed in.
        "Typical accuracy is excellent (see the median above), but the worst-case error is "
        "larger and concentrated in two places: **muscles whose path topology changes** at "
        "range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate "
        "space. A path changes topology when a wrap surface engages or disengages, or when "
        "a conditional or moving via-point switches; which mechanism applies depends on the "
        "model, and this bundle's provenance file records which it has. OpenSim is only "
        "piecewise smooth across such a transition and the surrogate smooths it, which is "
        "the intended behaviour rather than a defect. The per-muscle RMSE figure identifies "
        "which muscles dominate for this model; more training poses shrink the sampling "
        "tail.",
        "",
        # `card.notes` is boilerplate on most bundles ("Built by
        # cornish-mtu-add-model."); print it only when it says something.
        f"_{card.notes}_" if card.notes and "cornish-mtu-add-model" not in card.notes
        else "",
    ]
    path = os.path.join(out_dir, "validation.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--out", default=None, help="output dir (default: the bundle)")
    ap.add_argument("--no-live", action="store_true", help="skip the live per-muscle section")
    args = ap.parse_args()
    print("wrote", generate_report(args.name, out_dir=args.out, live=not args.no_live))
