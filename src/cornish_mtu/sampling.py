"""Generate musculotendon-kinematics training data from OpenSim.

Groups B and C need `lmt`, moment arm `r` and line of action `mLOA` as functions
of generalised coordinates and anthropometric scale factors -- the inputs the
Cornish et al. (2024) surrogate is trained on. OpenSim is the only source of that
data, and it is slow, so this runs once and writes to disk; everything after it
is engine-free (plan Section 3).

Two things this deliberately does NOT do:

- It does not sample every coordinate for every muscle. A muscle's `lmt` depends
  only on the coordinates it actually spans, and sampling the rest wastes the
  budget and dilutes the training signal. Spanned coordinates are *measured*
  (does moving this coordinate move this muscle?) rather than taken from a table.
- It does not sample constraint-driven or locked coordinates. Those are set by
  the model, and sampling them would generate poses OpenSim itself cannot reach.

CLI (also installed as the `cornish-mtu-sample` console script):
    python -m cornish_mtu.sampling models/rajagopal2016/Rajagopal2016.osim \\
        --poses 500 --scales 20 --out data/mtu_samples.npz
"""

from __future__ import annotations

import os
import sys
import time as _time
from dataclasses import dataclass, field

import numpy as np

from cornish_mtu.opensim.env import osim, opensim_version_and_date
from cornish_mtu.opensim.parse import file_sha256, parse_model

# Anthropometric range. Cornish et al. scaled a base model across a plausible
# population; these bounds are per-segment uniform scale factors around the
# generic model, wide enough to cover adult variation without producing models
# OpenSim would refuse to assemble.
DEFAULT_SCALE_RANGE = (0.85, 1.15)

# Segments worth scaling for lower-limb musculotendon kinematics. The upper body
# is torque-actuated in this model (D8) and does not affect the muscles we learn.
#: `pelvis:xyz` gives the pelvis three factors, one per axis, instead of one isotropic
#: factor. Pelvis width, height and depth vary largely independently between people, and
#: the pelvis carries ten wrap cylinders (gluteus maximus, psoas and iliacus at the brim),
#: so its shape drives the moment arms of the hip muscles more than a single factor can
#: express. Everything else stays isotropic.
DEFAULT_SCALED_SEGMENTS = (
    "pelvis:xyz",
    "femur_r", "tibia_r", "talus_r", "calcn_r", "toes_r", "patella_r",
    "femur_l", "tibia_l", "talus_l", "calcn_l", "toes_l", "patella_l",
    "torso",
)

#: Which axes a scale factor drives, keyed by input name. "xyz" is the isotropic default.
AXES = "xyz"


@dataclass
class SamplingPlan:
    """What will be sampled, resolved before any OpenSim work happens."""

    coordinate_names: list[str]
    coordinate_ranges: list[tuple]
    muscle_names: list[str]
    # muscle -> the coordinates it actually spans
    spanned: dict[str, list[str]]
    #: One scale factor per entry -- these are the NAMES the surrogate takes as inputs.
    scaled_segments: list[str]
    #: name -> the bodies that factor is applied to. Usually one body per name, but
    #: several bodies can share a factor (e.g. a finger's phalanges scaling together),
    #: which keeps the input dimension down where separate factors are not meaningful.
    scale_groups: dict[str, list[str]]
    #: name -> the axes that factor drives, as a subset of "xyz". Isotropic entries drive
    #: all three; an anisotropic segment appears as several entries, one per axis, so the
    #: surrogate sees `pelvis_x`, `pelvis_y`, `pelvis_z` as separate inputs.
    scale_axes: dict[str, str] = field(default_factory=dict)
    scale_range: tuple = DEFAULT_SCALE_RANGE

    @property
    def n_coordinates(self) -> int:
        return len(self.coordinate_names)

    def summary(self) -> str:
        counts = [len(v) for v in self.spanned.values()]
        return (
            f"{len(self.muscle_names)} muscles, {self.n_coordinates} sampled "
            f"coordinates, {len(self.scaled_segments)} scaled segments; "
            f"muscles span {min(counts)}-{max(counts)} coordinates "
            f"(mean {np.mean(counts):.1f})"
        )


def _scale_set(plan: "SamplingPlan", factors) -> "osim.ScaleSet":
    """One `Scale` per body, carrying that body's three axis factors.

    Aggregating per body is required, not tidiness: OpenSim keeps the FIRST `Scale` entry
    it finds for a body and ignores any later one. Measured on the pelvis, appending
    (2,1,1) then (1,3,4) applies (2,1,1) and silently discards the second. Emitting one
    entry per axis would therefore apply only the first axis and leave the rest at 1.
    """
    per_body: dict[str, list[float]] = {}
    for index, name in enumerate(plan.scaled_segments):
        factor = float(factors[index])
        for axis in plan.scale_axes.get(name, AXES):
            for body in plan.scale_groups[name]:
                per_body.setdefault(body, [1.0, 1.0, 1.0])[AXES.index(axis)] = factor

    scales = osim.ScaleSet()
    for body, (fx, fy, fz) in per_body.items():
        entry = osim.Scale()
        entry.setSegmentName(body)
        entry.setScaleFactors(osim.Vec3(fx, fy, fz))
        entry.setApply(True)
        scales.cloneAndAppend(entry)
    return scales


def latin_hypercube(n: int, bounds: list[tuple], seed: int) -> np.ndarray:
    """Stratified sample: one draw per stratum per dimension, then shuffled.

    Better coverage than independent uniforms at the same cost, which matters
    because the surrogate has to be accurate across the whole ROM rather than
    near its middle.
    """
    rng = np.random.default_rng(seed)
    d = len(bounds)
    out = np.empty((n, d))
    for j, (lo, hi) in enumerate(bounds):
        strata = (rng.permutation(n) + rng.random(n)) / n
        out[:, j] = lo + strata * (hi - lo)
    return out


def edge_weighted(n: int, bounds: list[tuple], seed: int) -> np.ndarray:
    """Draws concentrated toward BOTH ends of each range, via the arcsine map.

    A Latin hypercube is uniform per dimension, which in 20-odd dimensions leaves
    the corners of the box thinly covered -- and that is measurably where the
    surrogate is worst. `glmax1_r`'s error has a p95/median of ~12, and its worst
    decile sits at deep hip flexion (see `osim_convert/wrap_audit.py` and the
    audit tests).

    This is NOT the wrap-transition densification the plan originally called for
    and the user ruled out. Those transitions are OpenSim artefacts the surrogate
    should smooth. This adds samples where the function is smooth but sparsely
    observed, which is a different thing and the one the audit actually
    indicated.

    `x = (1 - cos(pi*u)) / 2` sends uniform u to an arcsine density: still full
    coverage, weighted toward the extremes rather than replacing the interior.
    """
    rng = np.random.default_rng(seed)
    d = len(bounds)
    out = np.empty((n, d))
    for j, (lo, hi) in enumerate(bounds):
        strata = (rng.permutation(n) + rng.random(n)) / n
        warped = 0.5 * (1.0 - np.cos(np.pi * strata))
        out[:, j] = lo + warped * (hi - lo)
    return out


class _Progress:
    """Minimal progress reporter for the long OpenSim passes -- stdlib only.

    Sampling is the slowest step in the package by a wide margin (a scaled build plus a
    moment arm for every spanned muscle-coordinate pair at every pose), and it used to run
    silently, so a job that had hours left looked exactly like one about to finish.

    Writes over a single line on a terminal and one line per update to a log file, which
    is where these runs actually go.
    """

    def __init__(self, total: int, label: str, enabled: bool = True, every: int = 1):
        self.total, self.label, self.enabled, self.every = total, label, enabled, every
        self.start = _time.perf_counter()
        self.tty = sys.stdout.isatty()

    def update(self, done: int, detail: str = "") -> None:
        if not self.enabled or (done % self.every and done != self.total):
            return
        elapsed = _time.perf_counter() - self.start
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = (self.total - done) / rate if rate > 0 else float("nan")
        bar_width = 24
        filled = int(bar_width * done / max(self.total, 1))
        bar = "#" * filled + "-" * (bar_width - filled)
        line = (f"  {self.label} [{bar}] {done}/{self.total} "
                f"({100 * done / max(self.total, 1):5.1f}%) "
                f"{_fmt_duration(elapsed)} elapsed, ~{_fmt_duration(remaining)} left{detail}")
        end = "" if self.tty else "\n"
        print(("\r" + line) if self.tty else line, end=end, flush=True)
        if self.tty and done == self.total:
            print(flush=True)


def _fmt_duration(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "?"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def normalise_scale_groups(scaled_segments) -> dict:
    """Accept either a flat sequence of bodies or a `name -> [bodies]` mapping.

    A flat sequence gives every body its own scale factor, which is the natural default
    for a lower-limb model. It stops being natural for a hand: scaling each of a finger's
    three phalanges independently adds input dimensions for freedom nobody wants, when a
    finger realistically scales as a unit. Grouping keeps the anthropometry meaningful and
    the input space small enough to sample.
    """
    if isinstance(scaled_segments, dict):
        return {name: list(bodies) for name, bodies in scaled_segments.items()}
    # A flat entry may carry an axis suffix ("pelvis:xyz"); the BODY is the part before
    # it. Keeping the suffix here would look for a body called "pelvis:xyz" and drop the
    # segment, which the missing-segment warning reports but which is easy to misread as
    # a typo in the model rather than a parsing bug.
    return {entry: [entry.partition(":")[0]] for entry in scaled_segments}


def split_axis_entries(groups: dict) -> tuple[dict, dict]:
    """Expand `name:axes` entries into one input per axis.

    `pelvis:xyz` becomes `pelvis_x`, `pelvis_y`, `pelvis_z`, each driving the pelvis on
    one axis. A bare name keeps a single isotropic factor. Returns the expanded
    `name -> bodies` mapping and a matching `name -> axes` mapping.

    Anisotropy exists because a body's proportions are not one number. It is worth the
    extra input dimensions only where shape genuinely varies independently and something
    depends on it, which for these models means the pelvis: its width, height and depth
    differ between people, and the ten wrap cylinders it carries put that shape directly
    into the hip muscles' moment arms.
    """
    expanded: dict[str, list[str]] = {}
    axes: dict[str, str] = {}
    for name, bodies in groups.items():
        base, sep, requested = name.partition(":")
        if not sep:
            expanded[name] = list(bodies)
            axes[name] = AXES
            continue
        requested = requested.strip().lower()
        unknown = set(requested) - set(AXES)
        if unknown or not requested:
            raise ValueError(
                f"scale segment {name!r}: axes must be a non-empty subset of 'xyz', "
                f"got {requested!r}")
        if len(set(requested)) != len(requested):
            raise ValueError(f"scale segment {name!r}: repeated axis in {requested!r}")
        for axis in requested:
            expanded[f"{base}_{axis}"] = list(bodies)
            axes[f"{base}_{axis}"] = axis
    return expanded, axes


def parse_scale_groups(spec: str) -> dict:
    """Parse a CLI scaling spec into `name -> [bodies]`.

    Comma-separated entries; an entry is either a bare body name (its own factor) or
    `group=body1+body2+...` (one factor shared by those bodies). For example:

        "humerus,ulna,radius,digit2=secondmc+2proxph+2midph+2distph"
    """
    groups: dict = {}
    for entry in (part.strip() for part in spec.split(",")):
        if not entry:
            continue
        if "=" in entry:
            name, _, members = entry.partition("=")
            bodies = [b.strip() for b in members.split("+") if b.strip()]
            if bodies:
                groups[name.strip()] = bodies
        else:
            # The body is the part before any axis suffix: "pelvis:xyz" scales the body
            # "pelvis" on three axes. normalise_scale_groups already did this for the
            # programmatic path; this is the CLI path, and it did NOT, so every
            # `--scaled-segments "pelvis:xyz"` silently dropped the pelvis and sampled
            # without it. The test for the suffix covered the other function.
            groups[entry] = [entry.partition(":")[0]]
    return groups


def measure_spanned_coordinates(model, state, threshold: float = 1e-5) -> dict[str, list[str]]:
    """Which coordinates actually change each muscle's length.

    Measured rather than taken from anatomy, and measured on the LENGTH rather
    than on the moment arm. The moment arm looks like the natural test -- it is
    the derivative, so zero means no dependence -- but OpenSim reports moment
    arms of order 1e-5 about the pelvis tilt, list and rotation coordinates,
    which rotate the entire skeleton and therefore cannot change any muscle
    length. Sweeping the coordinate and watching the length settles it directly:
    those come out at 2e-06 m, i.e. assembly noise.

    Real lengths here span 0.02 to 0.7 m, so 1e-5 m is far below anything that
    could matter while staying clear of the noise floor.
    """
    muscles = model.getMuscles()
    coordinates = model.getCoordinateSet()

    candidates = []
    for c in range(coordinates.getSize()):
        coord = coordinates.get(c)
        if coord.get_locked():
            continue
        lo, hi = coord.getRangeMin(), coord.getRangeMax()
        if abs(lo) > 1e4 or abs(hi) > 1e4:
            continue  # constraint-driven sentinel range
        candidates.append((coord, lo, hi))

    paths = [muscles.get(m).getGeometryPath() for m in range(muscles.getSize())]
    names = [muscles.get(m).getName() for m in range(muscles.getSize())]

    model.realizePosition(state)
    baseline = np.array([p.getLength(state) for p in paths])

    spanned: dict[str, list[str]] = {name: [] for name in names}
    for coord, lo, hi in candidates:
        default = coord.getDefaultValue()
        excursion = np.zeros(len(paths))
        # A few points across the range: a length can be flat near the default
        # and move sharply elsewhere, particularly once wrapping engages.
        for fraction in (0.1, 0.35, 0.65, 0.9):
            coord.setValue(state, float(lo + fraction * (hi - lo)), True)
            model.assemble(state)
            model.realizePosition(state)
            lengths = np.array([p.getLength(state) for p in paths])
            excursion = np.maximum(excursion, np.abs(lengths - baseline))

        coord.setValue(state, float(default), True)
        model.assemble(state)
        model.realizePosition(state)

        for index, name in enumerate(names):
            if excursion[index] > threshold:
                spanned[name].append(coord.getName())

    return spanned


def build_plan(model_path: str,
               scaled_segments=DEFAULT_SCALED_SEGMENTS,
               scale_range=DEFAULT_SCALE_RANGE) -> SamplingPlan:
    spec = parse_model(model_path)
    model = osim.Model(model_path)
    state = model.initSystem()

    dependent = {c.dependent_coordinate for c in spec.constraints if c.dependent_coordinate}
    sampled = [
        c for c in spec.coordinates
        if not c.locked and c.name not in dependent and c.is_usable_range
    ]

    spanned = measure_spanned_coordinates(model, state)
    available = {c.name for c in sampled}
    spanned = {k: [n for n in v if n in available] for k, v in spanned.items()}

    # Drop coordinates no muscle spans. The pelvis six-DOF ground joint is the
    # case that matters here: it translates and rotates the whole skeleton, so
    # every musculotendon length is invariant to it -- verified at 2e-06 m, which
    # is assembly noise. Sampling them anyway spends the pose budget spreading a
    # Latin hypercube over 29 dimensions when 23 carry signal, and hands the
    # network six inputs it has to learn to ignore.
    used = {name for names in spanned.values() for name in names}
    dropped = [c.name for c in sampled if c.name not in used]
    sampled = [c for c in sampled if c.name in used]

    body_names = {b.name for b in spec.bodies}
    groups, axes = split_axis_entries(normalise_scale_groups(scaled_segments))
    requested = len(groups)
    # Keep only bodies this model has, then drop groups left with no members.
    groups = {name: [b for b in bodies if b in body_names] for name, bodies in groups.items()}
    groups = {name: bodies for name, bodies in groups.items() if bodies}
    axes = {name: axes[name] for name in groups}
    segments = list(groups)

    # Say so when the requested segments do not exist in this model. The default set is
    # named for a lower-limb model, so pointing `build_plan` at any other one silently
    # matched nothing and produced a SCALE-FREE surrogate -- which trains and validates
    # perfectly well, and whose scale-factor inputs simply do nothing. That is only
    # discoverable much later, by which point hours of sampling have been spent.
    if requested and not groups:
        print(f"  WARNING: none of the {requested} requested scale segments exist in this "
              f"model, so it will be sampled SCALE-FREE (scale factors will have no "
              f"effect). Pass --scaled-segments with names from this model's bodies: "
              f"{', '.join(sorted(body_names))}")
    elif requested > len(groups):
        missing = requested - len(groups)
        print(f"  WARNING: {missing} of {requested} requested scale segments do not exist "
              f"in this model and were dropped; sampling {len(groups)}.")

    if dropped:
        print(f"  dropped {len(dropped)} coordinates no muscle spans: "
              f"{', '.join(dropped)}")

    return SamplingPlan(
        coordinate_names=[c.name for c in sampled],
        coordinate_ranges=[(c.range_min, c.range_max) for c in sampled],
        muscle_names=[m.name for m in spec.muscles],
        spanned=spanned,
        scaled_segments=segments,
        scale_groups=groups,
        scale_axes=axes,
        scale_range=scale_range,
    )


# The line-of-action definition lives in cornish_mtu.opensim.reference (it is also
# what the validation sweeps use); imported here so sampling and validation share one
# definition rather than two copies that could drift.
from cornish_mtu.opensim.reference import line_of_action  # noqa: E402

_line_of_action = line_of_action


def _report_non_finite(lmt, arms, loa, muscle_names) -> None:
    """Say so when OpenSim returned no value, and for which muscle.

    A wrap solve can fail: measured on arm26, `BIClong` -- the only muscle there whose
    sole wrap object is an ELLIPSOID -- yields NaN moment arms for about 1% of poses
    while its length stays perfectly valid. Training then produces a NaN loss at the
    first step and never recovers, which is a long way from the cause. The samples are
    kept as they are, because the failure is real data about the model; training excludes
    the non-finite entries and this says how many there were.
    """
    for label, array, axis in (("lmt", lmt, (0,)), ("moment arm", arms, (0, 2)),
                               ("line of action", loa, (0, 2))):
        bad = ~np.isfinite(array)
        if not bad.any():
            continue
        per_muscle = bad.sum(axis=axis)
        worst = int(np.argmax(per_muscle))
        print(f"  WARNING: {int(bad.sum())} non-finite {label} values "
              f"({100 * bad.mean():.2f}% of entries), worst muscle "
              f"{muscle_names[worst]} with {int(per_muscle[worst])}. OpenSim returned no "
              f"value at those poses; training will exclude them.")


def sample(model_path: str, n_poses: int = 500, n_scales: int = 20,
           seed: int = 20260721, plan: SamplingPlan | None = None,
           edge_fraction: float = 0.0, progress: bool = True) -> dict:
    """Sample lmt, r and mLOA over poses x anthropometries.

    Returns arrays keyed for np.savez. `moment_arms` is dense (muscle x
    coordinate) with zeros where a muscle does not span a coordinate, which keeps
    it a plain array; `spanned_mask` records where the real values are.
    """
    plan = plan or build_plan(model_path)
    n_coords = plan.n_coordinates
    n_muscles = len(plan.muscle_names)

    scale_draws = latin_hypercube(
        n_scales, [plan.scale_range] * len(plan.scaled_segments), seed
    )
    # A fraction of poses are drawn toward the range extremes rather than
    # uniformly. The audit found the surrogate's worst error concentrated at deep
    # hip flexion -- a thinly covered corner of a uniform hypercube, not a
    # discontinuity.
    n_edge = int(round(edge_fraction * n_poses))
    n_bulk = n_poses - n_edge
    pose_draws = latin_hypercube(n_bulk, plan.coordinate_ranges, seed + 1)
    if n_edge:
        pose_draws = np.concatenate(
            [pose_draws, edge_weighted(n_edge, plan.coordinate_ranges, seed + 2)])

    mask = np.zeros((n_muscles, n_coords), dtype=bool)
    index_of = {name: i for i, name in enumerate(plan.coordinate_names)}
    for m, name in enumerate(plan.muscle_names):
        for coord in plan.spanned[name]:
            mask[m, index_of[coord]] = True

    total = n_scales * n_poses
    out_scales = np.zeros((total, len(plan.scaled_segments)), dtype=np.float32)
    out_coords = np.zeros((total, n_coords), dtype=np.float32)
    out_lmt = np.zeros((total, n_muscles), dtype=np.float32)
    out_r = np.zeros((total, n_muscles, n_coords), dtype=np.float32)
    out_loa = np.zeros((total, n_muscles, 3), dtype=np.float32)
    # The body each muscle's line of action is expressed in (its most distal attachment).
    # Recorded so a consumer can transform back to ground, and so the frame the surrogate
    # was trained in is never in doubt.
    attachment = [""] * n_muscles

    reporter = _Progress(n_scales, "sampling", enabled=progress)
    row = 0
    for s_index in range(n_scales):
        model = osim.Model(model_path)
        state = model.initSystem()

        scales = _scale_set(plan, scale_draws[s_index])
        if not model.scale(state, scales, True, -1.0):
            raise RuntimeError(f"OpenSim refused to scale draw {s_index}")
        state = model.initSystem()

        muscles = model.getMuscles()
        coordinates = model.getCoordinateSet()
        ground = model.getGround()
        coord_objects = [coordinates.get(n) for n in plan.coordinate_names]
        paths = [muscles.get(n).getGeometryPath() for n in plan.muscle_names]

        for p_index in range(n_poses):
            pose = pose_draws[p_index]
            for c_index, coord in enumerate(coord_objects):
                coord.setValue(state, float(pose[c_index]), False)
            model.assemble(state)
            model.realizePosition(state)

            out_scales[row] = scale_draws[s_index]
            out_coords[row] = [c.getValue(state) for c in coord_objects]
            for m_index, path in enumerate(paths):
                out_lmt[row, m_index] = path.getLength(state)
                out_loa[row, m_index], body = _line_of_action(path, state, ground)
                attachment[m_index] = body
                for c_index, coord in enumerate(coord_objects):
                    if mask[m_index, c_index]:
                        out_r[row, m_index, c_index] = path.computeMomentArm(state, coord)
            row += 1
        reporter.update(s_index + 1, f" · {row:,}/{total:,} samples")

    _report_non_finite(out_lmt, out_r, out_loa, plan.muscle_names)

    return {
        "scale_factors": out_scales,
        "coordinates": out_coords,
        "lmt": out_lmt,
        "moment_arms": out_r,
        "line_of_action": out_loa,
        "line_of_action_frame": np.array(attachment),
        "spanned_mask": mask,
        "coordinate_names": np.array(plan.coordinate_names),
        "muscle_names": np.array(plan.muscle_names),
        "scaled_segments": np.array(plan.scaled_segments),
        "model_sha256": np.array(file_sha256(model_path)),
        "opensim_version": np.array(opensim_version_and_date()),
        "seed": np.array(seed),
    }


def recompute_line_of_action(model_path: str, data: dict, plan: "SamplingPlan | None" = None,
                             progress: bool = True) -> dict:
    """Refill an existing dataset's `line_of_action` in the ATTACHMENT BODY frame.

    Re-poses OpenSim over the samples already recorded, so lengths and moment arms are
    untouched (and no moment arm is recomputed, which is what makes this far cheaper than
    re-sampling). Use it to migrate a dataset built when the line of action was stored in
    the ground frame -- see `opensim.reference.line_of_action` for why the frame matters.
    """
    plan = plan or build_plan(model_path)
    coords_out = data["coordinates"]
    scale_rows = data["scale_factors"]
    total = coords_out.shape[0]
    muscle_names = [str(m) for m in data["muscle_names"]]
    coord_names = [str(c) for c in data["coordinate_names"]]
    segments = [str(s) for s in data.get("scaled_segments", [])]

    out_loa = np.zeros((total, len(muscle_names), 3), dtype=np.float32)
    attachment = [""] * len(muscle_names)

    # Group rows by their anthropometry: building a scaled model is the expensive step, so
    # each distinct scale draw is built once and all of its poses are swept under it.
    draws, inverse = np.unique(scale_rows, axis=0, return_inverse=True)
    reporter = _Progress(int(draws.shape[0]), "line of action", enabled=progress)
    for d_index in range(draws.shape[0]):
        rows = np.flatnonzero(inverse == d_index)
        model = osim.Model(model_path)
        state = model.initSystem()
        if segments:
            scales = _scale_set(plan, draws[d_index])
            if not model.scale(state, scales, True, -1.0):
                raise RuntimeError(f"OpenSim refused to scale draw {d_index}")
            state = model.initSystem()

        ground = model.getGround()
        coord_objects = [model.getCoordinateSet().get(n) for n in coord_names]
        paths = [model.getMuscles().get(n).getGeometryPath() for n in muscle_names]

        for row in rows:
            for c_index, coord in enumerate(coord_objects):
                coord.setValue(state, float(coords_out[row, c_index]), False)
            model.assemble(state)
            model.realizePosition(state)
            for m_index, path in enumerate(paths):
                out_loa[row, m_index], body = line_of_action(path, state, ground)
                attachment[m_index] = body
        reporter.update(d_index + 1)

    updated = dict(data)
    updated["line_of_action"] = out_loa
    updated["line_of_action_frame"] = np.array(attachment)
    return updated


def main() -> None:
    import argparse
    import time

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--poses", type=int, default=500)
    ap.add_argument("--scales", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260721)
    ap.add_argument("--out", default="data/mtu_samples.npz")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--edge-fraction", type=float, default=0.0,
                    help="fraction of poses drawn toward the range extremes "
                         "rather than uniformly; the audit found the surrogate's "
                         "worst error in thinly-covered corners, not at wrap "
                         "transitions")
    args = ap.parse_args()

    plan = build_plan(args.model)
    print(plan.summary())
    if args.plan_only:
        raise SystemExit(0)

    start = time.perf_counter()
    data = sample(args.model, args.poses, args.scales, args.seed, plan,
                  edge_fraction=args.edge_fraction)
    elapsed = time.perf_counter() - start

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **data)
    rows = data["lmt"].shape[0]
    print(f"{rows} samples in {elapsed:.1f}s ({1000 * elapsed / rows:.2f} ms/sample)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
