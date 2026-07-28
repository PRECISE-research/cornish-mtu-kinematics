"""The neutral model description -- dataclasses only, and deliberately OpenSim-free.

Split out of `parse_osim.py` on 2026-07-26. That module imports `osim_convert.opensim_env`,
whose module scope dlopens the OpenSim runtime, so **importing a type annotation from it
loaded the whole engine**. `build_newton_skeleton.py` and `coupling.py` imported these
dataclasses for types only and paid that cost; the absurd end of the chain was that reading
`FOOT_CONTACT_SPHERES` -- a tuple of six numbers -- started OpenSim.

CLAUDE.md requires the opposite: *"OpenSim is the only engine-dependent step -- cache its
outputs to disk so training/fitting run engine-free."* Everything here is plain
`str`/`float`/`bool`/`list`/`dict`, which is what makes `to_json`/`from_json` a faithful
round trip and the spec cache possible.

`FunctionSpec` was already designed for exactly this -- see its own note about storing spline
knots BY VALUE rather than by reference, "so the description is self-contained once OpenSim is
gone". This module is that intent, applied to the rest of the description.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any

@dataclass
class FunctionSpec:
    """A scalar function of one coordinate, as used by joints and constraints.

    Stored by value (spline knots, polynomial coefficients) rather than by
    reference, so the description is self-contained once OpenSim is gone.
    """

    type: str
    # SimmSpline / GCVSpline / PiecewiseLinearFunction
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    # Second derivatives at the knots, read from OpenSim rather than recomputed.
    # SimmSpline is SIMM's own cubic, not a textbook natural spline: recomputing
    # with natural end conditions is wrong by ~3e-4, and even not-a-knot is off by
    # ~2e-6. Taking OpenSim's own coefficients makes evaluation exact by
    # construction instead of a reverse-engineering exercise.
    y2: list[float] = field(default_factory=list)
    # Constant
    value: float | None = None
    # LinearFunction: y = slope * x + intercept
    slope: float | None = None
    intercept: float | None = None
    # PolynomialFunction, highest order first
    coefficients: list[float] = field(default_factory=list)
    # MultiplierFunction wraps another function and scales it
    scale: float | None = None
    inner: "FunctionSpec | None" = None
    # Set when the concrete type is not one we decompose; the function is then
    # sampled so it can still be reproduced numerically.
    sampled_x: list[float] = field(default_factory=list)
    sampled_y: list[float] = field(default_factory=list)

    def is_identity_like(self) -> bool:
        """True when this is y = x, the common trivial coupling."""
        return (
            self.type == "LinearFunction"
            and self.slope is not None
            and abs(self.slope - 1.0) < 1e-12
            and abs((self.intercept or 0.0)) < 1e-12
        )


@dataclass
class OffsetSpec:
    """A PhysicalOffsetFrame: a fixed pose relative to a base frame.

    `orientation` is OpenSim's body-fixed XYZ Euler sequence in radians. Getting
    this sequence wrong silently changes what every joint angle means (R8), so it
    is recorded explicitly rather than converted here.
    """

    name: str
    base_frame: str
    translation: list[float]
    orientation: list[float]
    euler_convention: str = "body-fixed XYZ (radians)"


@dataclass
class CoordinateSpec:
    name: str
    motion_type: str
    range_min: float
    range_max: float
    default_value: float
    locked: bool
    clamped: bool
    prescribed: bool

    @property
    def is_usable_range(self) -> bool:
        """False for constraint-driven coordinates carrying a sentinel range.

        The patella coordinates report +/-99999.9 because they are driven by a
        coupler constraint, not actuated. Sampling poses from that range would
        produce nonsense.
        """
        return abs(self.range_min) < 1e4 and abs(self.range_max) < 1e4


@dataclass
class TransformAxisSpec:
    """One axis of a CustomJoint's SpatialTransform."""

    name: str
    axis: list[float]
    coordinates: list[str]
    function: FunctionSpec | None

    @property
    def is_driven(self) -> bool:
        return bool(self.coordinates) and self.function is not None


@dataclass
class JointSpec:
    name: str
    type: str
    parent_body: str
    child_body: str
    parent_offset: OffsetSpec | None
    child_offset: OffsetSpec | None
    coordinates: list[CoordinateSpec]
    spatial_transform: list[TransformAxisSpec] = field(default_factory=list)

    @property
    def coupled_axes(self) -> list[TransformAxisSpec]:
        """Axes driven by a non-trivial function -- the conversion risk (R6)."""
        return [
            a for a in self.spatial_transform
            if a.is_driven and not (a.function and a.function.is_identity_like())
        ]


@dataclass
class ConstraintSpec:
    name: str
    type: str
    enforced: bool
    independent_coordinates: list[str] = field(default_factory=list)
    dependent_coordinate: str | None = None
    function: FunctionSpec | None = None


@dataclass
class MarkerSpec:
    name: str
    parent_frame: str
    location: list[float]
    fixed: bool


@dataclass
class BodySpec:
    name: str
    mass: float
    mass_center: list[float]
    inertia_moments: list[float]   # Ixx, Iyy, Izz about the COM, body frame
    inertia_products: list[float]  # Ixy, Ixz, Iyz


@dataclass
class MusclePathPointSpec:
    name: str
    type: str
    body: str
    location: list[float]


@dataclass
class WrapObjectSpec:
    name: str
    type: str
    body: str
    translation: list[float]
    orientation: list[float]
    dimensions: dict[str, float]
    quadrant: str


@dataclass
class MuscleSpec:
    """Geometry and STATIC parameters only.

    The force-generating behaviour of whichever OpenSim Muscle subclass this came
    from is deliberately not read: ceinms-nn owns muscle dynamics (D8).
    """

    name: str
    max_isometric_force: float
    optimal_fiber_length: float
    tendon_slack_length: float
    pennation_angle: float
    max_contraction_velocity: float
    path_points: list[MusclePathPointSpec]
    wrap_objects: list[str]
    osim_class: str


@dataclass
class ModelSpec:
    name: str
    source_file: str
    source_sha256: str
    opensim_version: str
    total_mass: float
    bodies: list[BodySpec]
    joints: list[JointSpec]
    constraints: list[ConstraintSpec]
    coordinates: list[CoordinateSpec]
    markers: list[MarkerSpec]
    muscles: list[MuscleSpec]
    wrap_objects: list[WrapObjectSpec]
    coordinate_actuators: list[str]

    # -- derived summaries, useful for the conversion report ----------------

    @property
    def locked_coordinates(self) -> list[str]:
        return [c.name for c in self.coordinates if c.locked]

    @property
    def independent_dof(self) -> int:
        """Coordinates that are neither locked nor constraint-driven.

        Not the same as the paper's DOF count: the distributed file locks
        coordinates the paper counts (see models/*/PROVENANCE.md).
        """
        dependent = {c.dependent_coordinate for c in self.constraints if c.dependent_coordinate}
        return sum(1 for c in self.coordinates if not c.locked and c.name not in dependent)

    @property
    def coupled_joints(self) -> list[JointSpec]:
        return [j for j in self.joints if j.coupled_axes]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------




def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()



# ---------------------------------------------------------------------------
# deserialisation -- the half that was missing
# ---------------------------------------------------------------------------

def _rebuild(cls, value):
    """Rebuild `value` (plain JSON types) into `cls`, recursing through dataclasses.

    Handles the three shapes this description actually uses: a dataclass, a `list[...]` of
    dataclasses, and an optional nested dataclass. `FunctionSpec.inner` is the recursive case
    and the reason this cannot be a flat `cls(**d)` -- a MultiplierFunction wraps another
    function, and a spline's `x`/`y`/`y2` knot lists must come back as lists of float, not as
    whatever a shallow constructor would leave them.
    """
    if value is None or not is_dataclass(cls):
        return value
    kwargs = {}
    for f in fields(cls):
        raw = value.get(f.name)
        ann = f.type
        # Annotations are strings under `from __future__ import annotations`. Strip surrounding
        # quotes: a FORWARD reference is written `inner: "FunctionSpec | None"`, so the
        # annotation text arrives as '"FunctionSpec | None"' -- quote characters included --
        # and the name lookup then silently missed, leaving `inner` a raw dict. That is exactly
        # what happened: the coupled knee's MultiplierFunction came back undecomposed and blew
        # up in `osim_convert/coupling.py` with "'dict' object has no attribute 'type'".
        text = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
        text = text.strip().strip('"').strip("'")
        inner_name = None
        if text.startswith("list[") and text.endswith("]"):
            inner_name = text[5:-1]
        elif "|" in text:                       # `FunctionSpec | None`
            inner_name = text.split("|")[0].strip()
        else:
            inner_name = text
        inner_cls = globals().get(inner_name)
        if inner_cls is not None and is_dataclass(inner_cls):
            if text.startswith("list["):
                kwargs[f.name] = [_rebuild(inner_cls, v) for v in (raw or [])]
            else:
                kwargs[f.name] = _rebuild(inner_cls, raw)
        else:
            kwargs[f.name] = raw
    return cls(**kwargs)


def model_spec_from_dict(data: dict) -> "ModelSpec":
    """Inverse of `asdict(spec)`. Pinned by a round-trip test including spline knots."""
    return _rebuild(ModelSpec, data)


def model_spec_from_json(text: str) -> "ModelSpec":
    """Inverse of `ModelSpec.to_json`."""
    return model_spec_from_dict(json.loads(text))
