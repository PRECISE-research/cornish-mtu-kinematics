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

    # refill an existing dataset's line of action per (muscle, body) pair
    python -m cornish_mtu.sampling models/rajagopal2016/Rajagopal2016.osim \\
        --line-of-action-only --samples models/rajagopal2016/samples.npz --jobs 16

    # add the line of action per (muscle, joint) to a dataset that has its pairs
    python -m cornish_mtu.sampling models/rajagopal2016/Rajagopal2016.osim \\
        --joints-only --samples models/rajagopal2016/samples.npz --jobs 8
"""

from __future__ import annotations

import contextlib
import json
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
from cornish_mtu.opensim.reference import (  # noqa: E402
    express_by_joint,
    joint_frames,
    line_of_action_by_body,
    line_of_action_by_body_and_joint,
    line_of_action_by_joint,
)
from cornish_mtu.topology import joint_crossings, topology_from_spec  # noqa: E402

#: How far from 1 an end pair's magnitude may stray and still count as a unit vector. An
#: end pair is a single segment end, unit by construction to float64 roundoff; this only
#: has to absorb the float32 the samples are stored in.
UNIT_TOLERANCE = 1e-4


def _always_unit(norms: np.ndarray) -> bool:
    """True when every finite sample of one vector's magnitude is 1 to `UNIT_TOLERANCE`."""
    finite = norms[np.isfinite(norms)]
    return bool(finite.size > 0 and np.all(np.abs(finite - 1.0) <= UNIT_TOLERANCE))


def _report_non_finite_array(label: str, array: np.ndarray, axis: tuple, names) -> None:
    """Report one array's non-finite entries, naming the worst item on its second axis."""
    bad = ~np.isfinite(array)
    if not bad.any():
        return
    per_item = bad.sum(axis=axis)
    worst = int(np.argmax(per_item))
    print(f"  WARNING: {int(bad.sum())} non-finite {label} values "
          f"({100 * bad.mean():.2f}% of entries), worst "
          f"{names[worst]} with {int(per_item[worst])}. OpenSim returned no "
          f"value at those poses; training will exclude them.")


def _report_non_finite(lmt, arms, loa, muscle_names, pair_names=None) -> None:
    """Say so when OpenSim returned no value, and for which muscle.

    A wrap solve can fail: measured on arm26, `BIClong` -- the only muscle there whose
    sole wrap object is an ELLIPSOID -- yields NaN moment arms for about 1% of poses
    while its length stays perfectly valid. Training then produces a NaN loss at the
    first step and never recovers, which is a long way from the cause. The samples are
    kept as they are, because the failure is real data about the model; training excludes
    the non-finite entries and this says how many there were.

    `loa` is indexed by (muscle, body) pair when `pair_names` labels its second axis, and
    by muscle otherwise.
    """
    for label, array, axis, names in (
            ("lmt", lmt, (0,), muscle_names),
            ("moment arm", arms, (0, 2), muscle_names),
            ("line of action", loa, (0, 2), pair_names or muscle_names)):
        _report_non_finite_array(label, array, axis, names)


def line_of_action_candidates(model, muscle_names) -> tuple[list, list]:
    """Every (muscle, body) pair a muscle's path can load, and which are its two ends.

    A muscle loads the bodies its path points sit on, and also any body that only carries
    one of its WRAP surfaces -- gastrocnemius on the tibia, the quadriceps on the femur --
    which no path point names. Both are read from the live model: a wrap object is
    resolved through the path's own `PathWrap` rather than by name, because names are not
    unique (`catelli2018` has a `Flex_at_femhead_r` on each femur), and every frame is
    resolved to the body it moves with (`findBaseFrame`).

    The END flag marks the first and last path-point body: one segment end each, so a
    unit vector -- unless a wrap sends the path back onto that body, which only the
    samples can show (`_finalise_pairs` checks). Everything else is a body the path
    passes through. A candidate is only a candidate -- one the path never actually
    reaches inside the sampled range of motion is dropped once the samples have been
    seen.
    """
    # Frames are only connected once the system is built; asking an unbuilt model's path
    # point for its body crashes the process rather than raising.
    model.initSystem()
    muscles = model.getMuscles()
    pairs, ends = [], []
    for name in muscle_names:
        path = muscles.get(name).getGeometryPath()
        points = path.getPathPointSet()
        on_path = [points.get(i).getParentFrame().findBaseFrame().getName()
                   for i in range(points.getSize())]
        wraps = path.getWrapSet()
        on_wraps = [wraps.get(i).getWrapObject().getFrame().findBaseFrame().getName()
                    for i in range(wraps.getSize())]
        bodies = list(dict.fromkeys(on_path + on_wraps))
        if len(set(on_path)) < 2:
            print(f"  WARNING: every path point of {name} is on one body "
                  f"({on_path[0] if on_path else 'none'}); its force is internal to that "
                  f"body and it has no line of action to report.")
        terminal = {on_path[0], on_path[-1]} if on_path else set()
        for body in bodies:
            # A body the path visits twice is not a single segment end, even if it is
            # also where the path starts or ends.
            runs = sum(1 for i, b in enumerate(on_path)
                       if b == body and (i == 0 or on_path[i - 1] != body))
            pairs.append((name, body))
            ends.append(body in terminal and runs == 1)
    return pairs, ends


class _PairRecorder:
    """Writes one pose's per-body vectors into the pair axis, and keeps the bookkeeping
    that is only settled once every pose has been seen: where along the path each body
    sits (wrap-only bodies come and go), and which body each muscle ends on."""

    def __init__(self, pairs):
        self.pairs = list(pairs)
        self.index = {pair: k for k, pair in enumerate(self.pairs)}
        self.position_sum = np.zeros(len(self.pairs))
        self.position_count = np.zeros(len(self.pairs), dtype=np.int64)
        self.last_body: dict[str, set] = {}

    def record(self, muscle: str, by_body: dict, out_row: np.ndarray) -> None:
        bodies = list(by_body)
        for k, body in enumerate(bodies):
            p = self.index.get((muscle, body))
            if p is None:
                raise RuntimeError(
                    f"{muscle} loads {body}, which is not one of its candidate bodies "
                    f"(path points and wrap surfaces). The candidate list is incomplete "
                    f"for this model; see `line_of_action_candidates`.")
            out_row[p] = by_body[body]
            self.position_sum[p] += k / max(len(bodies) - 1, 1)
            self.position_count[p] += 1
        if bodies:
            self.last_body.setdefault(muscle, set()).add(bodies[-1])

    def merge(self, other: "_PairRecorder") -> None:
        self.position_sum += other.position_sum
        self.position_count += other.position_count
        for muscle, bodies in other.last_body.items():
            self.last_body.setdefault(muscle, set()).update(bodies)


def _finalise_pairs(by_pair: np.ndarray, recorder: _PairRecorder, ends: list,
                    muscle_names: list) -> dict:
    """Settle the pair axis once every pose has been sampled.

    * An END pair always carries at least one segment end, so an exactly-zero vector
      there is not a small force but a failed wrap solve -- the case `catelli2018`'s
      ellipsoid-wrapped `glmax2` produced, which the old per-muscle scan returned as a
      zero vector and validation then scored as a perfect prediction. Those rows become
      NaN, so training excludes them.
    * A pair is UNIT when it is an end pair and every finite sample confirms it. An end
      pair can fail that legitimately: Rajagopal's `glmax1`/`glmax2` run pelvis -> femur,
      then back over a wrap cylinder on the PELVIS, then to the femur insertion, so when
      that wrap engages both end bodies are pulled at two points and carry a resultant
      (|v| ~ 1.5). Such a pair is learned as a resultant, which is what it is.
    * A candidate the path never reached is dropped and reported.
    * Pairs are ordered by muscle, then by where the body sits along the path on average
      -- so gastrocnemius reads femur, tibia, calcaneus -- and each muscle's last body
      becomes its `line_of_action_frame`, which must be the same body at every pose.
    """
    pairs = recorder.pairs
    norms = np.linalg.norm(by_pair, axis=-1)                        # (N, P), NaN-aware
    failed = np.zeros(len(pairs), dtype=np.int64)
    for p, is_end in enumerate(ends):
        if is_end:
            bad = np.isfinite(norms[:, p]) & (norms[:, p] < 1e-6)
            if bad.any():
                by_pair[bad, p] = np.nan
                norms[bad, p] = np.nan
                failed[p] = int(bad.sum())
    for p in np.flatnonzero(failed):
        muscle, body = pairs[p]
        print(f"  WARNING: {failed[p]} poses where {muscle} pulled on {body}, one of its "
              f"ends, with no force at all -- a failed wrap solve; stored as NaN.")

    unit = []
    for p, is_end in enumerate(ends):
        finite = norms[:, p][np.isfinite(norms[:, p])]
        ok = is_end and _always_unit(norms[:, p])
        if is_end and not ok:
            muscle, body = pairs[p]
            reentered = int(np.count_nonzero(np.abs(finite - 1.0) > UNIT_TOLERANCE))
            print(f"  {muscle} on {body}: an end of its path, but the path comes back "
                  f"to it at {reentered:,} poses (a wrap on this body between points on "
                  f"another); learned as a resultant.")
        unit.append(bool(ok))

    frame = []
    for muscle in muscle_names:
        last = recorder.last_body.get(muscle, set())
        if len(last) > 1:
            raise RuntimeError(f"{muscle}'s path ends on different bodies at different "
                               f"poses: {sorted(last)}")
        frame.append(next(iter(last)) if last else "")

    # A muscle's last-body pair is kept whatever its values: `line_of_action_frame` names
    # it, so it must exist even for a path whose force never leaves one body.
    named = set(zip(muscle_names, frame))
    reached = np.nan_to_num(norms, nan=0.0).max(axis=0) > 0.0
    reached |= np.array([pair in named for pair in pairs])
    for p in np.flatnonzero(~reached):
        muscle, body = pairs[p]
        print(f"  {muscle} never loads {body} in the sampled range (a wrap that never "
              f"engages); dropped.")

    muscle_rank = {m: i for i, m in enumerate(muscle_names)}
    mean_position = recorder.position_sum / np.maximum(recorder.position_count, 1)
    keep = sorted(np.flatnonzero(reached),
                  key=lambda p: (muscle_rank[pairs[p][0]], mean_position[p]))

    labels = [f"{pairs[p][0]} on {pairs[p][1]}" for p in keep]
    print(f"  line of action: {len(keep)} (muscle, body) pairs over {len(muscle_names)} "
          f"muscles, {sum(unit[p] for p in keep)} of them unit (path ends)")
    return {
        "line_of_action_by_pair": by_pair[:, keep].astype(np.float32, copy=False),
        "line_of_action_pairs": np.array([list(pairs[p]) for p in keep], dtype=str),
        "line_of_action_pair_unit": np.array([unit[p] for p in keep], dtype=bool),
        "line_of_action_frame": np.array(frame),
        "_pair_labels": labels,
    }


def _coupled_coordinates(spec) -> dict:
    """``{dependent: [independent, ...]}`` from the model's coordinate couplers -- the
    patella's `knee_angle_r_beta` is a function of `knee_angle_r`."""
    return {c.dependent_coordinate: list(c.independent_coordinates)
            for c in spec.constraints if c.dependent_coordinate}


def _muscle_joint_columns(crossings, muscle_names) -> dict:
    """``{muscle: [(column, joint), ...]}``: where each muscle's crossings go on the axis."""
    columns: dict[str, list] = {str(m): [] for m in muscle_names}
    for k, crossing in enumerate(crossings):
        columns[crossing["muscle"]].append((k, crossing["joint"]))
    return columns


def _joint_tables(model, topology, crossings, muscle_names) -> dict:
    """Per muscle, the ``{joint: (child frame, bodies)}`` `line_of_action_by_joint` takes
    and the columns its answer goes in, built once per (scaled) model."""
    frames = joint_frames(model, topology, {c["joint"] for c in crossings})
    return {muscle: ({joint: frames[joint] for _k, joint in columns}, columns)
            for muscle, columns in _muscle_joint_columns(crossings, muscle_names).items()}


def _record_path(recorder, muscle, path, state, ground, table, pair_row, joint_row) -> None:
    """One path solve, written into both axes: its pairs, and its joint crossings."""
    joints, columns = table
    if joints:
        by_body, by_joint = line_of_action_by_body_and_joint(path, state, ground, joints)
        for column, joint in columns:
            joint_row[column] = by_joint[joint]
    else:
        by_body = line_of_action_by_body(path, state, ground)
    recorder.record(muscle, by_body, pair_row)


def _finalise_joints(by_joint: np.ndarray, candidates: list, loa: dict, topology: dict,
                     muscle_names: list) -> dict:
    """Settle the (muscle, joint) axis once the pair axis is settled (`_finalise_pairs`).

    `by_joint` was filled for the crossings the CANDIDATE pairs imply. Then:

    * A crossing is kept only if it still crosses with the pairs that were kept: a
      candidate body the path never reached may have been all it had on one side.
    * A crossing whose only body inside is the joint's child IS that body's pair
      (`topology.joint_crossings`). It is asserted equal to the pair, bit for bit, wherever
      the pair has a value, and takes the pair's unit flag; it is not stored again, so it
      is NaN exactly where its pair is.
    * Every other crossing is learned. On a row where any of its muscle's pairs is NaN --
      a failed wrap solve, or a re-posed path that took another branch
      (`_drop_diverged`) -- it is NaN too: a sum over the same path, and one unknown term
      makes it unknown. It is UNIT by the same rule as a path end: every finite sample
      within `UNIT_TOLERANCE` of 1. One segment crossing the subtree's boundary always
      is; a path that leaves and comes back (`glmax1`/`glmax2` over a pelvis wrap, at
      the hip) is a resultant.
    """
    pairs = [(str(m), str(b)) for m, b in loa["line_of_action_pairs"]]
    by_pair = loa["line_of_action_by_pair"]
    pair_unit = np.asarray(loa["line_of_action_pair_unit"], dtype=bool)
    column = {(c["muscle"], c["joint"]): k for k, c in enumerate(candidates)}
    final = joint_crossings(pairs, topology, muscle_names)
    values = by_joint[:, [column[(c["muscle"], c["joint"])] for c in final]]
    values = values.astype(np.float32, copy=True)

    pair_muscle = np.array([m for m, _b in pairs])
    unknown: dict[str, np.ndarray] = {}
    unit = []
    for k, crossing in enumerate(final):
        if crossing["pair"] is not None:
            pair = by_pair[:, crossing["pair"]]
            known = np.isfinite(pair).all(-1)
            if not np.array_equal(values[known, k], pair[known]):
                raise RuntimeError(f"{crossing['muscle']} across {crossing['joint']} "
                                   f"touches only {crossing['body']} below it, but its "
                                   f"vector is not that pair's: the subtree sum is not the "
                                   f"per-body sum")
            unit.append(bool(pair_unit[crossing["pair"]]))
            continue
        muscle = crossing["muscle"]
        if muscle not in unknown:
            unknown[muscle] = ~np.isfinite(
                by_pair[:, np.flatnonzero(pair_muscle == muscle)]).all(axis=(1, 2))
        values[unknown[muscle], k] = np.nan
        unit.append(_always_unit(np.linalg.norm(values[:, k], axis=-1)))

    learned = [k for k, c in enumerate(final) if c["pair"] is None]
    joints = {c["joint"] for c in final}
    print(f"  line of action by joint: {len(final)} (muscle, joint) crossings over "
          f"{len(joints)} joints, {len(final) - len(learned)} of them served by a pair, "
          f"{len(learned)} learned ({sum(unit[k] for k in learned)} unit)")
    resultant = [f"{final[k]['muscle']} across {final[k]['joint']}" for k in learned
                 if not unit[k]]
    if resultant:
        print(f"  learned as resultants (the path crosses the boundary more than once): "
              f"{', '.join(resultant)}")
    return {
        "joint_crossings": np.array([[c["muscle"], c["joint"]] for c in final],
                                    dtype=str).reshape(-1, 2),
        "joint_crossing_unit": np.array(unit, dtype=bool),
        "joint_crossing_pair": np.array([-1 if c["pair"] is None else c["pair"]
                                         for c in final], dtype=np.int32),
        "line_of_action_by_joint_learned": values[:, learned],
        "topology": np.array(json.dumps(topology)),
    }


def _check_crossing_coordinates(crossings, topology: dict, spanned: dict, sampled,
                                coupled: dict) -> None:
    """Refuse a crossing whose joint moves with a coordinate its muscle's group cannot see.

    A muscle's line-of-action sub-network takes only its group's coordinates. A crossed
    joint's vector turns with that joint's coordinates (in the child's frame, the bodies
    above it move), so each of them -- a constraint-driven one through the coordinates
    that drive it, as the patella's through the knee -- must be among those the muscle
    spans, or the target is unlearnable per group in exactly the way a ground-frame line
    of action was. Coordinates that are not sampled at all (locked, or moving no muscle)
    are constant in the data and are skipped.
    """
    joint_coordinates = {j["name"]: j["coordinates"] for j in topology.get("joints", [])}
    sampled = set(sampled)
    problems = []
    for crossing in crossings:
        needed = set()
        for coordinate in joint_coordinates[crossing["joint"]]:
            needed |= set(coupled.get(coordinate, [coordinate]))
        missing = sorted((needed & sampled) - set(spanned.get(crossing["muscle"], [])))
        if missing:
            problems.append(f"{crossing['muscle']} across {crossing['joint']} "
                            f"(needs {', '.join(missing)})")
    if problems:
        raise RuntimeError(
            f"{len(problems)} joint crossings move with a coordinate their muscle does not "
            f"span, so its group's network could not learn them: "
            + "; ".join(problems[:10]) + ("; ..." if len(problems) > 10 else ""))


def sample(model_path: str, n_poses: int = 500, n_scales: int = 20,
           seed: int = 20260721, plan: SamplingPlan | None = None,
           edge_fraction: float = 0.0, progress: bool = True) -> dict:
    """Sample lmt, r and mLOA over poses x anthropometries.

    Returns arrays keyed for np.savez. `moment_arms` is dense (muscle x
    coordinate) with zeros where a muscle does not span a coordinate, which keeps
    it a plain array; `spanned_mask` records where the real values are. The line of
    action is per (muscle, body) pair -- see `line_of_action_candidates` and
    `opensim.reference.line_of_action_by_body` -- and per (muscle, joint) crossing, from
    the same path solve (`opensim.reference.line_of_action_by_joint`, `_finalise_joints`).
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

    pairs, ends = line_of_action_candidates(osim.Model(model_path), plan.muscle_names)
    recorder = _PairRecorder(pairs)
    spec = parse_model(model_path)
    topology = topology_from_spec(spec)
    crossings = joint_crossings(pairs, topology, plan.muscle_names)

    total = n_scales * n_poses
    out_scales = np.zeros((total, len(plan.scaled_segments)), dtype=np.float32)
    out_coords = np.zeros((total, n_coords), dtype=np.float32)
    out_lmt = np.zeros((total, n_muscles), dtype=np.float32)
    out_r = np.zeros((total, n_muscles, n_coords), dtype=np.float32)
    out_loa = np.zeros((total, len(pairs), 3), dtype=np.float32)
    out_joint = np.zeros((total, len(crossings), 3), dtype=np.float32)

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
        tables = _joint_tables(model, topology, crossings, plan.muscle_names)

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
                muscle = plan.muscle_names[m_index]
                _record_path(recorder, muscle, path, state, ground, tables[muscle],
                             out_loa[row], out_joint[row])
                for c_index, coord in enumerate(coord_objects):
                    if mask[m_index, c_index]:
                        out_r[row, m_index, c_index] = path.computeMomentArm(state, coord)
            row += 1
        reporter.update(s_index + 1, f" · {row:,}/{total:,} samples")

    loa = _finalise_pairs(out_loa, recorder, ends, plan.muscle_names)
    _report_non_finite(out_lmt, out_r, loa["line_of_action_by_pair"], plan.muscle_names,
                       loa.pop("_pair_labels"))
    joints = _finalise_joints(out_joint, crossings, loa, topology, plan.muscle_names)
    del out_joint
    _check_crossing_coordinates(
        joint_crossings(loa["line_of_action_pairs"], topology, plan.muscle_names),
        topology, plan.spanned, plan.coordinate_names, _coupled_coordinates(spec))

    return {
        "scale_factors": out_scales,
        "coordinates": out_coords,
        "lmt": out_lmt,
        "moment_arms": out_r,
        **loa,
        **joints,
        "spanned_mask": mask,
        "coordinate_names": np.array(plan.coordinate_names),
        "muscle_names": np.array(plan.muscle_names),
        "scaled_segments": np.array(plan.scaled_segments),
        "model_sha256": np.array(file_sha256(model_path)),
        "opensim_version": np.array(opensim_version_and_date()),
        "seed": np.array(seed),
    }


def _line_of_action_draw(task) -> tuple:
    """One anthropometry's poses, re-posed for the line of action. A worker task.

    Returns the rows it filled, their per-pair and per-crossing vectors (one path solve
    for both), the lengths OpenSim gives at the same poses (checked against the stored
    ones by the caller), and the recorder's bookkeeping. Top-level so a process pool can
    pickle it.
    """
    (model_path, plan, factors, rows, coords, coord_names, muscle_names, pairs,
     topology, crossings) = task
    model = osim.Model(model_path)
    state = model.initSystem()
    if plan.scaled_segments:
        if not model.scale(state, _scale_set(plan, factors), True, -1.0):
            raise RuntimeError(f"OpenSim refused to scale the draw {list(factors)}")
        state = model.initSystem()

    ground = model.getGround()
    coord_objects = [model.getCoordinateSet().get(n) for n in coord_names]
    paths = [model.getMuscles().get(n).getGeometryPath() for n in muscle_names]
    tables = _joint_tables(model, topology, crossings, muscle_names)
    recorder = _PairRecorder(pairs)
    block = np.zeros((len(rows), len(pairs), 3), dtype=np.float32)
    joint_block = np.zeros((len(rows), len(crossings), 3), dtype=np.float32)
    lengths = np.zeros((len(rows), len(muscle_names)), dtype=np.float64)
    for k in range(len(rows)):
        for c_index, coord in enumerate(coord_objects):
            coord.setValue(state, float(coords[k, c_index]), False)
        model.assemble(state)
        model.realizePosition(state)
        for m_index, path in enumerate(paths):
            lengths[k, m_index] = path.getLength(state)
            muscle = muscle_names[m_index]
            _record_path(recorder, muscle, path, state, ground, tables[muscle], block[k],
                         joint_block[k])
    return rows, block, joint_block, lengths, recorder


def recompute_line_of_action(model_path: str, data: dict, plan: "SamplingPlan | None" = None,
                             progress: bool = True, jobs: int = 1, chunk: int = 400) -> dict:
    """Refill an existing dataset's line of action per (muscle, body) pair.

    Re-poses OpenSim over the samples already recorded, so lengths and moment arms are
    untouched (and no moment arm is recomputed, which is what makes this far cheaper than
    re-sampling). It migrates a dataset built with one direction per muscle -- or, older
    still, in the ground frame -- to the per-pair form `sample` now writes, with the
    per-joint crossings from the same path solves.

    `plan` must scale the bodies the dataset was sampled with: its `scaled_segments` are
    checked against the dataset's, and the lengths OpenSim gives at the re-posed rows are
    checked against the stored ones, so a wrong body grouping fails here rather than
    quietly producing directions for a different anthropometry. Where the dataset carries
    the old per-muscle `line_of_action`, every muscle's last-body pair is checked against
    it too: the same quantity, so it must agree to storage precision.

    `jobs` > 1 spreads the anthropometries over worker processes. Each is recycled after
    a few draws, which also bounds the memory the OpenSim Python bindings leak (a few
    hundred bytes per call, a few GB over a full dataset in one process).
    """
    plan = plan or build_plan(model_path)
    coords_out = data["coordinates"]
    scale_rows = data["scale_factors"]
    muscle_names = [str(m) for m in data["muscle_names"]]
    coord_names = [str(c) for c in data["coordinate_names"]]
    segments = [str(s) for s in data.get("scaled_segments", [])]
    if segments != list(plan.scaled_segments):
        raise ValueError(f"the dataset was scaled over {segments} but the plan scales "
                         f"{list(plan.scaled_segments)}; pass the --scaled-segments the "
                         f"dataset was sampled with")

    pairs, ends = line_of_action_candidates(osim.Model(model_path), muscle_names)
    recorder = _PairRecorder(pairs)
    spec = parse_model(model_path)
    topology = topology_from_spec(spec)
    crossings = joint_crossings(pairs, topology, muscle_names)
    by_pair = np.zeros((coords_out.shape[0], len(pairs), 3), dtype=np.float32)
    by_joint = np.zeros((coords_out.shape[0], len(crossings), 3), dtype=np.float32)
    lengths = np.zeros((coords_out.shape[0], len(muscle_names)), dtype=np.float64)

    # Group rows by their anthropometry: building a scaled model is the expensive step, so
    # each distinct scale draw is built once and its poses are swept under it -- in chunks,
    # so a dataset with few anthropometries (one, for a single-subject bundle) still
    # spreads over the workers.
    if scale_rows.shape[1]:
        draws, inverse = np.unique(scale_rows, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
    else:
        draws, inverse = np.zeros((1, 0)), np.zeros(scale_rows.shape[0], dtype=int)
    tasks = []
    for d_index in range(draws.shape[0]):
        rows = np.flatnonzero(inverse == d_index)
        for start in range(0, len(rows), chunk):
            part = rows[start:start + chunk]
            tasks.append((model_path, plan, draws[d_index], part, coords_out[part],
                          coord_names, muscle_names, pairs, topology, crossings))

    reporter = _Progress(len(tasks), "line of action", enabled=progress)
    if jobs > 1:
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        with context.Pool(jobs, maxtasksperchild=4) as pool:
            results = pool.imap_unordered(_line_of_action_draw, tasks)
            for done, (rows, block, joint_block, lmt, part) in enumerate(results, 1):
                by_pair[rows], by_joint[rows], lengths[rows] = block, joint_block, lmt
                recorder.merge(part)
                reporter.update(done)
    else:
        for done, task in enumerate(tasks, 1):
            rows, block, joint_block, lmt, part = _line_of_action_draw(task)
            by_pair[rows], by_joint[rows], lengths[rows] = block, joint_block, lmt
            recorder.merge(part)
            reporter.update(done)

    _drop_diverged(by_pair, lengths, data["lmt"], pairs, muscle_names)
    loa = _finalise_pairs(by_pair, recorder, ends, muscle_names)
    labels = loa.pop("_pair_labels")
    del by_pair, lengths
    # Lengths and moment arms are untouched here, and were reported when sampled.
    _report_non_finite_array("line of action", loa["line_of_action_by_pair"], (0, 2), labels)
    joints = _finalise_joints(by_joint, crossings, loa, topology, muscle_names)
    del by_joint
    _check_crossing_coordinates(
        joint_crossings(loa["line_of_action_pairs"], topology, muscle_names), topology,
        plan.spanned, coord_names, _coupled_coordinates(spec))

    if "line_of_action" in data:
        _check_against_per_muscle(loa, data["line_of_action"], muscle_names)

    updated = {k: v for k, v in data.items() if k != "line_of_action"}
    updated.update(loa)
    updated.update(joints)
    updated["line_of_action_opensim_version"] = np.array(opensim_version_and_date())
    return updated


#: A re-posed path whose length is further than this from the stored one is not the path
#: the stored length and moment arm came from.
REPOSE_LENGTH_TOLERANCE = 1e-5          # m
#: More diverged entries than this is not wrap-solver noise but the wrong model or scaling.
REPOSE_DIVERGED_LIMIT = 1e-3


def _drop_diverged(by_pair: np.ndarray, lengths: np.ndarray, stored: np.ndarray,
                   pairs: list, muscle_names: list) -> None:
    """Keep a re-posed line of action only where the path is the one originally sampled.

    Re-posing reproduces a stored length to ~1e-3 mm almost everywhere. The exceptions
    are isolated poses where a wrap solve lands on a different solution than it did the
    first time -- one arm26 pose of `TRIlong`, on its ELLIPSOID (the surface whose
    moment-arm solves fail outright elsewhere), 14 mm off; three hand-model finger
    flexors, 0.01-0.1 mm. The line of action there would belong to a different path than the stored length
    and moment arm, so it is stored as NaN instead, and counted. A widespread mismatch is
    not that: it means the plan's anthropometry or the model is not the one the dataset
    was sampled with, and is refused.
    """
    error = np.abs(lengths - stored)
    finite = np.isfinite(error)
    diverged = finite & (error > REPOSE_LENGTH_TOLERANCE)
    agreeing = error[finite & ~diverged]
    print(f"  re-posed lengths vs stored: max |error| "
          f"{(agreeing.max() if agreeing.size else 0.0) * 1e3:.2e} mm where they agree; "
          f"{int(diverged.sum())} of {int(finite.sum()):,} entries diverged")
    if diverged.sum() > REPOSE_DIVERGED_LIMIT * max(int(finite.sum()), 1):
        raise RuntimeError(
            f"re-posing does not reproduce the stored lengths ({int(diverged.sum())} "
            f"entries off by more than {REPOSE_LENGTH_TOLERANCE * 1e3:.2f} mm, worst "
            f"{np.nanmax(error) * 1e3:.3f} mm): the plan's scaling or the model is not "
            f"the one this dataset was sampled with")
    if not diverged.any():
        return
    pair_muscle = np.array([muscle_names.index(m) for m, _b in pairs])
    for m in np.flatnonzero(diverged.any(0)):
        rows = np.flatnonzero(diverged[:, m])
        by_pair[np.ix_(rows, np.flatnonzero(pair_muscle == m))] = np.nan
        print(f"    {muscle_names[m]}: {len(rows)} poses where the wrap solve took another "
              f"branch (up to {error[rows, m].max() * 1e3:.3f} mm); line of action stored "
              f"as NaN there")


def _check_against_per_muscle(loa: dict, legacy: np.ndarray, muscle_names: list) -> None:
    """Where a muscle's last body is pulled at one point, its pair IS the old per-muscle
    line of action.

    The same OpenSim call at the same poses, so there they must agree to storage and
    re-solve precision. Compared muscle by muscle, over the muscles whose last-body pair is
    a unit vector at every pose. A muscle whose path comes back to its last body at some
    poses (a wrap on another body between two of its points: Rajagopal's `glmax1`/`glmax2`,
    LaiUhlrich2022's `semiten`/`grac`) is left out: its pair is the resultant of every
    segment end on that body, where the old scan kept only the final one -- different by
    design, and a resultant can even come out unit-length by coincidence, so a magnitude
    test cannot separate the two pose by pose. Entries the old scan returned as a zero
    vector (a failed wrap solve it did not recognise; NaN now) are counted, not compared.
    """
    pairs = [tuple(p) for p in loa["line_of_action_pairs"]]
    index = {p: k for k, p in enumerate(pairs)}
    last = [index[(m, str(b))] for m, b in zip(muscle_names, loa["line_of_action_frame"])]
    single = np.asarray(loa["line_of_action_pair_unit"], dtype=bool)[last]
    compared = np.flatnonzero(single)
    new = loa["line_of_action_by_pair"][:, [last[m] for m in compared]]
    old = legacy[:, compared]
    old_zero = np.linalg.norm(old, axis=-1) == 0.0
    usable = ~old_zero & np.isfinite(new).all(-1) & np.isfinite(old).all(-1)
    error = np.abs(new - old).max(-1)[usable]
    worst = float(error.max()) if error.size else 0.0
    typical = float(np.percentile(error, 99.99)) if error.size else 0.0
    skipped = [muscle_names[m] for m in np.flatnonzero(~single)]
    print(f"  last-body pair vs the old per-muscle line of action: |difference| p99.99 "
          f"{typical:.2e}, max {worst:.2e} over {int(usable.sum()):,} entries of "
          f"{len(compared)} muscles; not compared: {int(old_zero.sum())} old zero vectors "
          f"(failed solves)"
          + (f", and {len(skipped)} muscles whose path comes back to its last body "
             f"({', '.join(skipped)})" if skipped else ""))
    # Not float32 roundoff: wrap solves iterate, so re-posing reproduces a path only to
    # ~1e-3 mm (the length check above; 6e-3 mm on catelli2018, the densest wrapping in
    # the package), and a tangent point that moves by microns turns a short segment's
    # direction by ~1e-4 (catelli2018: 2.7e-4 at worst). 1e-3 (0.06 deg) allows that and is
    # still an order of magnitude below what a wrong anthropometry or model produces.
    if worst > 1e-3:
        raise RuntimeError("the last-body pairs do not reproduce the stored per-muscle "
                           "line of action; the re-posing is not the original sampling")


def _joints_draw(task) -> tuple:
    """A block of rows' learned crossings, from their stored pairs. A worker task.

    Poses the UNSCALED model at each row -- assembly and position only, so no path and no
    wrap is solved -- and rotates each muscle's stored body-frame pairs into the child
    frame of every joint it crosses (`opensim.reference.express_by_joint`). The rotation
    between two bodies does not depend on the anthropometry: scaling moves frames but
    never turns them, and every bundle's constraints are coordinate couplers, which make
    the driven coordinates the same functions of the sampled ones at any scale.
    `_check_joints_against_live` holds the result to a full path solve on the scaled
    model. Top-level so a process pool can pickle it.
    """
    model_path, rows, coords, coord_names, vectors, pairs, topology, learned = task
    model = osim.Model(model_path)
    state = model.initSystem()
    coord_objects = [model.getCoordinateSet().get(n) for n in coord_names]
    bodies = model.getBodySet()
    frames = {body: model.getGround() if body == "ground" else bodies.get(body)
              for _muscle, body in pairs}
    joints = joint_frames(model, topology, {c["joint"] for c in learned})

    # Per muscle: its pair columns in `vectors`, and the learned crossings it owns.
    work: dict[str, tuple] = {}
    for k, crossing in enumerate(learned):
        muscle = crossing["muscle"]
        if muscle not in work:
            work[muscle] = ([p for p, (m, _b) in enumerate(pairs) if m == muscle], [], {})
        work[muscle][1].append((k, crossing["joint"]))
        work[muscle][2][crossing["joint"]] = joints[crossing["joint"]]

    block = np.zeros((len(rows), len(learned), 3), dtype=np.float32)
    for r in range(len(rows)):
        for c_index, coord in enumerate(coord_objects):
            coord.setValue(state, float(coords[r, c_index]), False)
        model.assemble(state)
        model.realizePosition(state)
        for columns, outputs, table in work.values():
            by_body = {pairs[p][1]: vectors[r, p] for p in columns}
            by_joint = express_by_joint(by_body, state, frames, table)
            for k, joint in outputs:
                block[r, k] = by_joint[joint]
    return rows, block


@contextlib.contextmanager
def _one_blas_thread_per_worker():
    """Spawned workers inherit this environment: one BLAS thread each, for their lifetime.

    `_joints_draw` is assembly (`Model.assemble`) and little else, and assembly is a
    small dense solve, measured at 12.7 ms per pose on rajagopal2016 -- no faster on four
    BLAS threads than on one. Left to its default, each worker's BLAS starts a thread per
    core, and `--jobs 8` on a 32-core machine then ran at ~390% CPU per worker and finished
    no task of 2,000 rows in 4.5 minutes, where one thread per worker takes ~28 s.
    """
    keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {key: os.environ.get(key) for key in keys}
    os.environ.update({key: "1" for key in keys})
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def recompute_joints(model_path: str, data: dict, plan: "SamplingPlan | None" = None,
                     progress: bool = True, jobs: int = 1, chunk: int = 2000,
                     live_rows: int = 200) -> dict:
    """Add the line of action per (muscle, joint) to a dataset that has its pairs.

    Nothing about a path is re-solved: the crossings are rotations and sums of the STORED
    pairs (`_joints_draw`), so this is a pass over the skeleton alone, and lengths, moment
    arms and pairs are untouched. A crossing that is one of its muscle's pairs
    (`topology.joint_crossings`) is not stored again; the learned ones are, and are then
    held to `line_of_action_by_joint` on the scaled model at `live_rows` rows
    (`_check_joints_against_live`).

    `plan` must scale the bodies the dataset was sampled with, as for
    `recompute_line_of_action`: the live check builds those scaled models.
    """
    plan = plan or build_plan(model_path)
    segments = [str(s) for s in data.get("scaled_segments", [])]
    if segments != list(plan.scaled_segments):
        raise ValueError(f"the dataset was scaled over {segments} but the plan scales "
                         f"{list(plan.scaled_segments)}; pass the --scaled-segments the "
                         f"dataset was sampled with")
    if "line_of_action_by_pair" not in data:
        raise ValueError("the dataset has no line of action per (muscle, body) pair; "
                         "migrate it with --line-of-action-only first")

    muscle_names = [str(m) for m in data["muscle_names"]]
    coord_names = [str(c) for c in data["coordinate_names"]]
    pairs = [(str(m), str(b)) for m, b in data["line_of_action_pairs"]]
    by_pair = data["line_of_action_by_pair"]
    pair_unit = np.asarray(data["line_of_action_pair_unit"], dtype=bool)
    spec = parse_model(model_path)
    topology = topology_from_spec(spec)
    crossings = joint_crossings(pairs, topology, muscle_names)
    _check_crossing_coordinates(crossings, topology, plan.spanned, coord_names,
                                _coupled_coordinates(spec))
    learned = [c for c in crossings if c["pair"] is None]

    # Only the pairs of muscles that own a learned crossing travel to the workers.
    owners = {c["muscle"] for c in learned}
    columns = [p for p, (m, _b) in enumerate(pairs) if m in owners]
    sub_pairs = [pairs[p] for p in columns]
    n = data["coordinates"].shape[0]
    values = np.zeros((n, len(learned), 3), dtype=np.float32)
    tasks = [(model_path, np.arange(start, min(start + chunk, n)),
              data["coordinates"][start:start + chunk], coord_names,
              by_pair[start:start + chunk][:, columns], sub_pairs, topology, learned)
             for start in range(0, n, chunk)]

    reporter = _Progress(len(tasks), "line of action by joint", enabled=progress)
    if jobs > 1:
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        with _one_blas_thread_per_worker(), context.Pool(jobs, maxtasksperchild=4) as pool:
            for done, (rows, block) in enumerate(pool.imap_unordered(_joints_draw, tasks), 1):
                values[rows] = block
                reporter.update(done)
    else:
        for done, task in enumerate(tasks, 1):
            rows, block = _joints_draw(task)
            values[rows] = block
            reporter.update(done)

    unit = []
    learned_index = 0
    for crossing in crossings:
        if crossing["pair"] is None:
            unit.append(_always_unit(np.linalg.norm(values[:, learned_index], axis=-1)))
            learned_index += 1
        else:
            unit.append(bool(pair_unit[crossing["pair"]]))
    print(f"  line of action by joint: {len(crossings)} (muscle, joint) crossings over "
          f"{len({c['joint'] for c in crossings})} joints, "
          f"{len(crossings) - len(learned)} of them served by a pair, {len(learned)} "
          f"learned ({sum(u for u, c in zip(unit, crossings) if c['pair'] is None)} unit)")
    resultant = [f"{c['muscle']} across {c['joint']}" for u, c in zip(unit, crossings)
                 if c["pair"] is None and not u]
    if resultant:
        print(f"  learned as resultants (the path crosses the boundary more than once): "
              f"{', '.join(resultant)}")
    _report_non_finite_array("line of action by joint", values, (0, 2),
                             [f"{c['muscle']} across {c['joint']}" for c in learned])

    _check_joints_against_live(model_path, plan, data, topology, learned, values,
                               n_rows=live_rows)
    return {
        "joint_crossings": np.array([[c["muscle"], c["joint"]] for c in crossings],
                                    dtype=str).reshape(-1, 2),
        "joint_crossing_unit": np.array(unit, dtype=bool),
        "joint_crossing_pair": np.array([-1 if c["pair"] is None else c["pair"]
                                         for c in crossings], dtype=np.int32),
        "line_of_action_by_joint_learned": values,
        "topology": np.array(json.dumps(topology)),
        "line_of_action_by_joint_opensim_version": np.array(opensim_version_and_date()),
    }


#: How far a migrated crossing may sit from a full path solve on the scaled model. The
#: same bound, for the same reason, as `_check_against_per_muscle`: wrap solves iterate,
#: so a re-solved tangent point moves by microns and a short segment's direction by
#: ~1e-4; a wrong rotation, frame or anthropometry is orders of magnitude beyond it.
JOINT_LIVE_TOLERANCE = 1e-3


def _check_joints_against_live(model_path: str, plan: "SamplingPlan", data: dict,
                               topology: dict, learned: list, values: np.ndarray,
                               n_rows: int = 200, seed: int = 0) -> None:
    """Hold migrated crossings to `line_of_action_by_joint` on the scaled model.

    `n_rows` rows over up to eight anthropometries, each scaled model built as the
    dataset's was, every learned crossing re-solved from the path. This is what makes the
    unscaled posing in `_joints_draw` a checked claim rather than an assumption. A muscle
    whose re-posed length is not the stored one (a wrap that re-solved on another branch,
    `_drop_diverged`) is skipped at that row; NaN on either side is not compared.
    """
    if not learned or n_rows <= 0:
        return
    rng = np.random.default_rng(seed)
    scale_rows = data["scale_factors"]
    if scale_rows.shape[1]:
        draws, inverse = np.unique(scale_rows, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
    else:
        draws, inverse = np.zeros((1, 0)), np.zeros(scale_rows.shape[0], dtype=int)
    chosen = rng.choice(draws.shape[0], min(8, draws.shape[0]), replace=False)
    per_draw = max(n_rows // len(chosen), 1)

    muscle_names = [str(m) for m in data["muscle_names"]]
    coord_names = [str(c) for c in data["coordinate_names"]]
    worst, compared, diverged = 0.0, 0, 0
    for d_index in chosen:
        candidates = np.flatnonzero(inverse == d_index)
        rows = rng.choice(candidates, min(per_draw, len(candidates)), replace=False)
        model = osim.Model(model_path)
        state = model.initSystem()
        if plan.scaled_segments:
            if not model.scale(state, _scale_set(plan, draws[d_index]), True, -1.0):
                raise RuntimeError(f"OpenSim refused to scale the draw {list(draws[d_index])}")
            state = model.initSystem()
        ground = model.getGround()
        coord_objects = [model.getCoordinateSet().get(n) for n in coord_names]
        frames = joint_frames(model, topology, {c["joint"] for c in learned})
        owned: dict[str, list] = {}
        for k, crossing in enumerate(learned):
            owned.setdefault(crossing["muscle"], []).append((k, crossing["joint"]))
        paths = {m: model.getMuscles().get(m).getGeometryPath() for m in owned}
        for row in rows:
            for c_index, coord in enumerate(coord_objects):
                coord.setValue(state, float(data["coordinates"][row, c_index]), False)
            model.assemble(state)
            model.realizePosition(state)
            for muscle, outputs in owned.items():
                path = paths[muscle]
                stored = float(data["lmt"][row, muscle_names.index(muscle)])
                if abs(path.getLength(state) - stored) > REPOSE_LENGTH_TOLERANCE:
                    diverged += 1
                    continue
                live = line_of_action_by_joint(path, state, ground,
                                               {j: frames[j] for _k, j in outputs})
                for k, joint in outputs:
                    error = np.abs(live[joint] - values[row, k])
                    if np.all(np.isfinite(error)):
                        worst = max(worst, float(error.max()))
                        compared += 1
    print(f"  migrated vs a full path solve on the scaled model: max |difference| "
          f"{worst:.2e} over {compared:,} crossings at {len(chosen)} anthropometries"
          + (f"; {diverged} (muscle, row) re-posed onto another wrap branch, skipped"
             if diverged else ""))
    if compared == 0:
        raise RuntimeError("no migrated crossing could be compared with a live path solve")
    if worst > JOINT_LIVE_TOLERANCE:
        raise RuntimeError(
            f"migrated crossings differ from a full path solve by {worst:.2e} (> "
            f"{JOINT_LIVE_TOLERANCE:.0e}): the rotations are not the scaled model's, or the "
            f"plan's anthropometry is not the dataset's")


def _write_npz_from(out: str, source, replace: dict, drop=()) -> None:
    """Write `source`'s arrays (an open `np.load`) with `replace` added or substituted and
    `drop` left out, as `np.savez_compressed` would -- but one array at a time, read from
    the source just before it is written, so a dataset never has to sit in memory whole
    (catelli2018's is several GB). Written beside `out` and renamed into place, so an
    interrupted write never leaves a truncated dataset where the good one was.
    """
    import zipfile

    partial = out + ".partial.npz"
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED,
                         allowZip64=True) as archive:
        for key in source.files:
            if key in replace or key in drop:
                continue
            with archive.open(f"{key}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(source[key]),
                                          allow_pickle=False)
        for key, value in replace.items():
            with archive.open(f"{key}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(value), allow_pickle=False)
    os.replace(partial, out)


def main() -> None:
    import argparse
    import time

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--poses", type=int, default=500)
    ap.add_argument("--scales", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260721)
    ap.add_argument("--out", default=None,
                    help="output .npz (default data/mtu_samples.npz; with "
                         "--line-of-action-only or --joints-only, the --samples file "
                         "itself)")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--edge-fraction", type=float, default=0.0,
                    help="fraction of poses drawn toward the range extremes "
                         "rather than uniformly; the audit found the surrogate's "
                         "worst error in thinly-covered corners, not at wrap "
                         "transitions")
    ap.add_argument("--scaled-segments", default=None,
                    help="body segments to scale, as for cornish-mtu-add-model "
                         "(default: the built-in lower-limb set)")
    ap.add_argument("--line-of-action-only", action="store_true",
                    help="re-pose an EXISTING dataset (--samples) and refill only its line "
                         "of action, per (muscle, body) pair. Lengths and moment arms are "
                         "kept; the re-posed lengths are checked against them.")
    ap.add_argument("--samples", default=None,
                    help="the dataset to migrate, with --line-of-action-only or "
                         "--joints-only")
    ap.add_argument("--joints-only", action="store_true",
                    help="add the line of action per (muscle, joint) to an EXISTING "
                         "dataset (--samples) that has its per-pair line of action: the "
                         "stored pairs are rotated into each crossed joint's child frame "
                         "on the posed model, nothing is re-solved, and a sample of rows "
                         "is checked against a full path solve")
    ap.add_argument("--jobs", type=int, default=1,
                    help="worker processes for --line-of-action-only / --joints-only "
                         "(default 1)")
    args = ap.parse_args()

    if args.scaled_segments is None:
        plan = build_plan(args.model)
    else:
        plan = build_plan(args.model, scaled_segments=parse_scale_groups(args.scaled_segments))
    print(plan.summary())
    if args.plan_only:
        raise SystemExit(0)

    start = time.perf_counter()
    if args.joints_only:
        if not args.samples:
            raise SystemExit("--joints-only needs --samples")
        out = args.out or args.samples
        with np.load(args.samples, allow_pickle=False) as raw:
            needed = ("coordinates", "scale_factors", "lmt", "muscle_names",
                      "coordinate_names", "scaled_segments", "line_of_action_by_pair",
                      "line_of_action_pairs", "line_of_action_pair_unit")
            data = {key: raw[key] for key in needed if key in raw.files}
            new = recompute_joints(args.model, data, plan, jobs=args.jobs)
            _write_npz_from(out, raw, new)
        print(f"{data['lmt'].shape[0]} samples in {time.perf_counter() - start:.1f}s")
        print(f"wrote {out}")
        return
    if args.line_of_action_only:
        if not args.samples:
            raise SystemExit("--line-of-action-only needs --samples")
        out = args.out or args.samples
        with np.load(args.samples, allow_pickle=False) as raw:
            # Only what re-posing needs: the moment arms are the bulk of a dataset and are
            # copied across untouched by `_write_npz_from` instead.
            needed = [key for key in ("coordinates", "scale_factors", "lmt", "muscle_names",
                                      "coordinate_names", "scaled_segments", "line_of_action")
                      if key in raw.files]
            data = recompute_line_of_action(args.model, {key: raw[key] for key in needed},
                                            plan, jobs=args.jobs)
            new = {key: value for key, value in data.items()
                   if key not in needed or key == "line_of_action"}
            new.pop("line_of_action", None)
            _write_npz_from(out, raw, new, drop={"line_of_action"})
        print(f"{data['lmt'].shape[0]} samples in {time.perf_counter() - start:.1f}s")
        print(f"wrote {out}")
        return
    else:
        data = sample(args.model, args.poses, args.scales, args.seed, plan,
                      edge_fraction=args.edge_fraction)
        out = args.out or "data/mtu_samples.npz"
    elapsed = time.perf_counter() - start

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    # Write beside the target and rename, so an interrupted write never leaves a
    # truncated dataset where the good one was (the migration writes over its input).
    partial = out + ".partial.npz"
    np.savez_compressed(partial, **data)
    os.replace(partial, out)
    rows = data["lmt"].shape[0]
    print(f"{rows} samples in {elapsed:.1f}s ({1000 * elapsed / rows:.2f} ms/sample)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
