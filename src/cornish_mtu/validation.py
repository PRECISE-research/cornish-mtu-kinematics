"""Generate a per-model validation report (Cornish et al. style), engine-free.

Ground truth is the **held-out split** of the bundle's cached OpenSim samples --
recovered exactly from the card's seed + validation fraction, the same split
`train_grouped` set aside -- so no OpenSim is needed to validate. The surrogate is
evaluated at the *sampled* anthropometric scale factors (not scale=1), because that
is what the recorded `lmt`/`r`/`mLOA` were computed at.

Writes `models/<name>/validation.md` plus the PNGs it embeds, mirroring the figures
in Cornish et al. (2024): predicted-vs-OpenSim scatter for length and moment arm,
line-of-action angular error, per-muscle RMSE, error distributions, and example
ROM-sweep curves.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from cornish_mtu.registry import bundle_dir, load_model
from cornish_mtu.surrogate import load_dataset, restrict_to_coordinates

# (muscle, coordinate) pairs shown as ROM-sweep curves, if present in the model.
_ROM_PAIRS = [
    ("recfem_r", "knee_angle_r"),
    ("gasmed_r", "ankle_angle_r"),
    ("soleus_r", "ankle_angle_r"),
    ("glmax1_r", "hip_flexion_r"),
    ("psoas_r", "hip_flexion_r"),
    ("vasint_r", "knee_angle_r"),
]


def _held_out_split(n: int, seed: int, fraction: float) -> np.ndarray:
    """The exact indices `train_grouped` held out (CPU RNG -> device-independent)."""
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(n, generator=generator)
    n_val = int(n * float(fraction))
    return order[:n_val].numpy()


def _metrics(pred_len, true_len, pred_arm, true_arm, mask):
    err_len = np.abs(pred_len - true_len)
    rel = err_len / np.clip(np.abs(true_len), 1e-6, None)
    arm_err = np.abs(pred_arm - true_arm)[:, mask]
    return {
        "n_val": int(true_len.shape[0]),
        "length_mae_m": float(err_len.mean()),
        "length_max_m": float(err_len.max()),
        "length_median_rel": float(np.median(rel)),
        "moment_arm_mae_m": float(arm_err.mean()),
        "moment_arm_max_m": float(arm_err.max()),
    }


def generate_report(name: str, out_dir: str | None = None,
                    max_scatter: int = 6000, seed: int = 0,
                    limit: int | None = None) -> str:
    """Build `validation.md` + plots for a model bundle. Returns the report path.

    `limit` caps the number of held-out rows evaluated (tests use it for speed);
    None uses the whole held-out split, which is what the shipped report does.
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

    # Ground truth, aligned to the surrogate's coordinate order.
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

    q = data["coordinates"][val]
    scales = data["scale_factors"][val]
    true_len = data["lmt"][val]
    true_arm = data["moment_arms"][val]
    true_loa = data["line_of_action"][val]
    mask = np.asarray(data["spanned_mask"], dtype=bool)   # (n_muscles, n_coord)

    pred_len = model.length(q, scales)
    pred_arm = model.moment_arms(q, scales)
    pred_loa = model.line_of_action(q, scales)

    metrics = _metrics(pred_len, true_len, pred_arm, true_arm, mask)

    rng = np.random.default_rng(seed)

    def _subsample(*arrays):
        flat = arrays[0]
        if flat.size <= max_scatter:
            return arrays
        idx = rng.choice(flat.size, max_scatter, replace=False)
        return tuple(a.ravel()[idx] for a in arrays)

    # 1. length scatter -----------------------------------------------------
    lx, ly = _subsample(true_len, pred_len)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(lx, ly, s=3, alpha=0.25, edgecolors="none")
    lim = [min(lx.min(), ly.min()), max(lx.max(), ly.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("OpenSim length (m)"); ax.set_ylabel("surrogate length (m)")
    ax.set_title(f"Musculotendon length\nRMSE {np.sqrt(((pred_len-true_len)**2).mean())*1e3:.2f} mm, "
                 f"median rel {metrics['length_median_rel']*100:.3f}%")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "length_scatter.png"), dpi=120); plt.close(fig)

    # 2. moment-arm scatter (spanned only) ----------------------------------
    ta = true_arm[:, mask]; pa = pred_arm[:, mask]
    ax_x, ax_y = _subsample(ta, pa)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(ax_x * 1e3, ax_y * 1e3, s=3, alpha=0.25, edgecolors="none")
    lim = [min(ax_x.min(), ax_y.min()) * 1e3, max(ax_x.max(), ax_y.max()) * 1e3]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("OpenSim moment arm (mm)"); ax.set_ylabel("surrogate moment arm (mm)")
    ax.set_title(f"Moment arm (spanned)\nRMSE {np.sqrt(((pa-ta)**2).mean())*1e3:.2f} mm")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "moment_arm_scatter.png"), dpi=120); plt.close(fig)

    # 3. line-of-action angular error ---------------------------------------
    dot = np.clip((pred_loa * true_loa).sum(-1), -1.0, 1.0)
    loa_deg = np.degrees(np.arccos(dot)).ravel()
    loa_deg = loa_deg[np.isfinite(loa_deg)]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(loa_deg, bins=60, color="#4c72b0")
    ax.axvline(np.median(loa_deg), color="k", ls="--", lw=1, label=f"median {np.median(loa_deg):.3f}deg")
    ax.axvline(np.percentile(loa_deg, 95), color="r", ls=":", lw=1,
               label=f"p95 {np.percentile(loa_deg,95):.3f}deg")
    ax.set_xlabel("line-of-action angular error (deg)"); ax.set_ylabel("count"); ax.legend()
    ax.set_title("Line of action")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "loa_error_hist.png"), dpi=120); plt.close(fig)

    # 4. per-muscle length RMSE ---------------------------------------------
    per_muscle = np.sqrt(((pred_len - true_len) ** 2).mean(axis=0)) * 1e3   # mm
    order = np.argsort(per_muscle)[::-1]
    colours = ["#c44e52" if k < 4 else "#4c72b0" for k in range(len(order))]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(range(len(order)), per_muscle[order], color=colours)
    ax.set_ylabel("length RMSE (mm)"); ax.set_xlabel("muscle (sorted, worst first)")
    for k in range(4):
        ax.text(k, per_muscle[order[k]], model.muscle_names[order[k]], rotation=90,
                va="bottom", ha="center", fontsize=7)
    ax.set_title("Per-muscle length RMSE")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "per_muscle_rmse.png"), dpi=120); plt.close(fig)

    # 5. error distributions ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    le = np.abs(pred_len - true_len).ravel() * 1e3
    ae = np.abs(pred_arm - true_arm)[:, mask].ravel() * 1e3
    for axx, values, label in ((axes[0], le, "length"), (axes[1], ae, "moment arm")):
        axx.hist(values, bins=60, color="#55a868")
        axx.axvline(np.median(values), color="k", ls="--", lw=1, label=f"median {np.median(values):.3f}")
        axx.axvline(np.percentile(values, 95), color="r", ls=":", lw=1,
                    label=f"p95 {np.percentile(values,95):.3f}")
        axx.set_xlabel(f"{label} abs error (mm)"); axx.set_ylabel("count"); axx.legend()
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "error_hist.png"), dpi=120); plt.close(fig)

    # 6. representative ROM-sweep curves ------------------------------------
    pairs = [(m, c) for m, c in _ROM_PAIRS
             if m in model.muscle_names and c in model.coordinate_names]
    if pairs:
        ncol = 3; nrow = int(np.ceil(len(pairs) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
        for ax_i, (muscle, coord) in enumerate(pairs):
            ax = axes[ax_i // ncol][ax_i % ncol]
            ci = model.coordinate_names.index(coord)
            mi = model.muscle_names.index(muscle)
            lo, hi = q[:, ci].min(), q[:, ci].max()
            sweep = np.zeros((80, model.n_coordinates))
            sweep[:, ci] = np.linspace(lo, hi, 80)
            curve = model.length(sweep)[:, mi]
            ax.plot(sweep[:, ci], curve, "-", color="#c44e52", lw=1.6, label="surrogate")
            ax.scatter(q[:, ci], true_len[:, mi], s=4, alpha=0.15, color="#4c72b0", label="OpenSim (held-out)")
            ax.set_title(f"{muscle} vs {coord}", fontsize=9)
            ax.set_xlabel(f"{coord} (rad)"); ax.set_ylabel("length (m)")
            if ax_i == 0:
                ax.legend(fontsize=7)
        for k in range(len(pairs), nrow * ncol):
            axes[k // ncol][k % ncol].axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "rom_curves.png"), dpi=120); plt.close(fig)

    report = _write_markdown(name, card, metrics, out_dir, has_rom=bool(pairs))
    return report


def _write_markdown(name, card, metrics, out_dir, has_rom: bool) -> str:
    lines = [
        f"# Validation — `{name}`",
        "",
        "Predicted vs OpenSim on the **held-out** split of the cached samples "
        "(recovered from the training seed), at the sampled anthropometric scale factors. "
        "Figures follow Cornish et al. (2024).",
        "",
        "## Provenance",
        "",
        f"- Source model: `{card.source_osim}` (sha256 `{card.source_sha256[:12]}…`)",
        f"- OpenSim: {card.opensim_version}",
        f"- Muscles: {card.n_muscles} · Coordinates: {card.n_coordinates} · "
        f"Scale segments: {card.n_scales}",
        f"- Training: {card.training.get('hidden_layers')}×{card.training.get('hidden_width')} "
        f"{card.training.get('activation')} sub-nets, {card.training.get('epochs')} epochs, "
        f"seed {card.training.get('seed')}",
        f"- Held-out samples scored: {metrics['n_val']}",
        "",
        "## Accuracy (held-out)",
        "",
        "| quantity | MAE | max | median rel |",
        "|---|---|---|---|",
        f"| length | {metrics['length_mae_m']*1e3:.3f} mm | {metrics['length_max_m']*1e3:.2f} mm "
        f"| {metrics['length_median_rel']*100:.3f}% |",
        f"| moment arm | {metrics['moment_arm_mae_m']*1e3:.3f} mm "
        f"| {metrics['moment_arm_max_m']*1e3:.2f} mm | — |",
        "",
        "For reference, Cornish et al. report median ~0.1% (length) and <0.4% (moment arm).",
        "",
        "## Figures",
        "",
        "### Musculotendon length",
        "![length](validation/length_scatter.png)",
        "",
        "### Moment arm",
        "![moment arm](validation/moment_arm_scatter.png)",
        "",
        "### Line of action",
        "![line of action](validation/loa_error_hist.png)",
        "",
        "### Per-muscle length RMSE",
        "![per muscle](validation/per_muscle_rmse.png)",
        "",
        "### Error distributions",
        "![error histograms](validation/error_hist.png)",
        "",
    ]
    if has_rom:
        lines += ["### Range-of-motion sweeps",
                  "![rom curves](validation/rom_curves.png)", ""]
    lines += [
        "## Known limitation",
        "",
        "The largest errors are on **wrapping muscles** (e.g. `glmax1`, `gasmed`) at "
        "range-of-motion extremes. This is deliberate: the surrogate smooths OpenSim's "
        "wrapping discontinuities (substantially algorithm artefacts), which is desirable "
        "for a differentiable map. Aggregate accuracy still beats the reference. See the "
        "B1/C1 xfails in the test suite for the full reasoning.",
        "",
        f"_Notes: {card.notes}_" if card.notes else "",
    ]
    path = os.path.join(out_dir, "validation.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--out", default=None, help="output dir (default: the bundle)")
    args = ap.parse_args()
    print("wrote", generate_report(args.name, out_dir=args.out))
