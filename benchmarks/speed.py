"""OpenSim vs the surrogate: musculotendon length + moment arm over a motion, on ONE core.

Answers the question a user actually has -- *can this keep up with my data?* -- rather
than reporting a synthetic per-call microbenchmark:

    given N seconds of continuously varying coordinates at a sample rate, how long does
    it take to produce lmt and moment arms for every muscle, and is that faster than
    real time?

**Both sides are pinned to one core** (`OMP/MKL/OPENBLAS_NUM_THREADS=1`,
`torch.set_num_threads(1)`; run under `taskset -c 0` to enforce it at the OS level).
Threads are the easiest way to make this comparison meaningless: torch will happily
spread across every core while OpenSim's path solver is single-threaded, which measures
the machine rather than the method.

**Both sides compute the same thing**, which is the other easy way to get a flattering
number. The surrogate returns the full (muscle x coordinate) moment-arm matrix in one
pass, but the entries for coordinates a muscle does not span are structurally zero and
cost nothing -- so OpenSim is asked only for the spanned pairs, not all of them. The
accuracy of the two outputs is reported alongside the timings: a speedup is only
meaningful if the answers agree.

    python benchmarks/speed.py --model rajagopal2016 --seconds 10 --rate 100
"""

from __future__ import annotations

import argparse
import os

# Single-threaded, and set BEFORE numpy/torch are imported or the env vars are ignored.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)


def smooth_trajectory(n_frames, ranges, seed=0):
    """A continuous, non-repeating sweep of every coordinate inside its own range.

    Each coordinate gets its own frequency and phase, so the pose is always changing and
    no two frames repeat -- which matters because OpenSim caches: replaying one pose, or
    a short loop, would time the cache rather than the path solver.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_frames)
    q = np.empty((n_frames, len(ranges)))
    for j, (lo, hi) in enumerate(ranges):
        centre, half = 0.5 * (lo + hi), 0.45 * (hi - lo)
        freq = 0.7 + 1.9 * rng.random()          # cycles over the clip
        q[:, j] = centre + half * np.sin(2 * np.pi * freq * t + 2 * np.pi * rng.random())
    return q


def run_opensim(osim_path, coordinate_names, muscle_names, spanned, q,
                with_arms: bool = True):
    """Per frame: set coordinates, realize, read length and the spanned moment arms."""
    from cornish_mtu.opensim.env import osim

    model = osim.Model(osim_path)
    state = model.initSystem()
    coords = model.getCoordinateSet()
    muscles = model.getMuscles()

    coord_objs = [coords.get(n) for n in coordinate_names]
    paths, pairs = [], []
    by_name = {muscles.get(i).getName(): i for i in range(muscles.getSize())}
    for m_index, name in enumerate(muscle_names):
        path = muscles.get(by_name[name]).getGeometryPath()
        paths.append(path)
        for c_index in np.nonzero(spanned[m_index])[0]:
            pairs.append((m_index, path, int(c_index)))

    lmt = np.empty((len(q), len(muscle_names)))
    arms = np.zeros((len(q), len(muscle_names), len(coordinate_names)))

    start = time.perf_counter()
    for row in range(len(q)):
        for c_index, coord in enumerate(coord_objs):
            coord.setValue(state, float(q[row, c_index]), False)
        model.realizePosition(state)
        for m_index, path in enumerate(paths):
            lmt[row, m_index] = path.getLength(state)
        if with_arms:
            for m_index, path, c_index in pairs:
                arms[row, m_index, c_index] = path.computeMomentArm(
                    state, coord_objs[c_index])
    elapsed = time.perf_counter() - start
    return elapsed, lmt, arms, len(pairs)


def run_surrogate(model, q, batched: bool, with_arms: bool = True):
    """`batched=False` is the streaming case: one frame in, one frame out.

    Both are reported because they answer different questions. Streaming is what a
    real-time or in-the-loop user gets; batched is the throughput ceiling when a whole
    trial is available at once, and is how `compute_from_motion` runs.
    """
    if batched:
        start = time.perf_counter()
        lmt = model.length(q)
        arms = model.moment_arms(q) if with_arms else None
        return time.perf_counter() - start, lmt, arms

    lmt = np.empty((len(q), model.n_muscles))
    arms = np.empty((len(q), model.n_muscles, model.n_coordinates)) if with_arms else None
    start = time.perf_counter()
    for row in range(len(q)):
        lmt[row] = model.length(q[row])
        if with_arms:
            arms[row] = model.moment_arms(q[row])
    return time.perf_counter() - start, lmt, arms


def _fmt(seconds: float) -> str:
    return f"{seconds*1e3:.3f} ms" if seconds < 1 else f"{seconds:.2f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="rajagopal2016")
    ap.add_argument("--seconds", type=float, default=10.0, help="duration of motion")
    ap.add_argument("--rate", type=float, default=100.0, help="sample rate (Hz)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-opensim", action="store_true")
    args = ap.parse_args()

    import cornish_mtu
    from cornish_mtu.registry import bundle_dir
    from cornish_mtu.surrogate import load_dataset

    n_frames = int(round(args.seconds * args.rate))
    model = cornish_mtu.load_model(args.model)
    bundle = bundle_dir(args.model)

    data = load_dataset(str(bundle / "samples.npz"))
    names = [str(c) for c in data["coordinate_names"]]
    keep = [names.index(c) for c in model.coordinate_names]
    spanned = np.asarray(data["spanned_mask"])[:, keep]
    # Sweep over the range the surrogate was TRAINED on -- taken from the sampled poses
    # themselves rather than the .osim, so the benchmark cannot wander outside it and
    # time the surrogate on extrapolation it was never fitted for.
    sampled = np.asarray(data["coordinates"])[:, keep]
    ranges = list(zip(sampled.min(0).tolist(), sampled.max(0).tolist()))

    q = smooth_trajectory(n_frames, ranges, seed=args.seed)

    print(f"model {args.model}: {model.n_muscles} muscles, {model.n_coordinates} "
          f"coordinates, {int(spanned.sum())} spanned pairs")
    print(f"motion: {args.seconds:g} s at {args.rate:g} Hz = {n_frames} frames, "
          f"every frame a different pose")
    print("one core: OMP/MKL/OPENBLAS=1, torch.set_num_threads(1)\n")

    model.length(q[0]); model.moment_arms(q[0])            # warm up lazy init
    stream, lmt_s, arms_s = run_surrogate(model, q, batched=False)
    batch, _lb, _ab = run_surrogate(model, q, batched=True)
    stream_len, _l, _a = run_surrogate(model, q, batched=False, with_arms=False)
    batch_len, _l, _a = run_surrogate(model, q, batched=True, with_arms=False)

    rows = [("surrogate (streaming, 1 frame at a time)", stream),
            ("surrogate (batched, whole trial at once)", batch)]
    length_rows = [("surrogate (streaming)", stream_len),
                   ("surrogate (batched)", batch_len)]

    if not args.skip_opensim:
        osim_files = list(bundle.glob("*.osim"))
        if not osim_files:
            print("no .osim beside the bundle -- skipping the OpenSim arm")
        else:
            elapsed, lmt_o, arms_o, n_pairs = run_opensim(
                str(osim_files[0]), list(model.coordinate_names),
                list(model.muscle_names), spanned, q)
            rows.insert(0, (f"OpenSim ({n_pairs} moment arms/frame)", elapsed))
            len_elapsed, _lo, _ao, _n = run_opensim(
                str(osim_files[0]), list(model.coordinate_names),
                list(model.muscle_names), spanned, q, with_arms=False)
            length_rows.insert(0, ("OpenSim", len_elapsed))

            m = spanned.astype(bool)
            print("agreement (surrogate vs OpenSim, over the whole motion):")
            print(f"  length     median {np.median(np.abs(lmt_s-lmt_o))*1e3:.4f} mm   "
                  f"max {np.abs(lmt_s-lmt_o).max()*1e3:.3f} mm")
            d = np.abs(arms_s - arms_o)[:, m]
            print(f"  moment arm median {np.median(d)*1e3:.4f} mm   max {d.max()*1e3:.3f} mm\n")

    def table(title, entries):
        width = max(len(label) for label, _ in entries)
        baseline = entries[0][1]
        print(f"\n{title}")
        print(f"{'':{width}}  {'total':>10}  {'per frame':>11}  "
              f"{'vs real time':>13}  speedup")
        for label, elapsed in entries:
            print(f"{label:{width}}  {_fmt(elapsed):>10}  "
                  f"{_fmt(elapsed / n_frames):>11}  "
                  f"{args.seconds/elapsed:>10.1f}x  {baseline/elapsed:>8.1f}x")

    table("LENGTH + MOMENT ARM", rows)
    table("LENGTH ONLY (no moment arm -- shows what the Jacobian costs)", length_rows)


if __name__ == "__main__":
    main()
