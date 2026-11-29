"""Parse an OpenSim model into a neutral, engine-independent description.

Phase 0.5 step one. Everything the Newton skeleton builder needs is read here,
once, into plain dataclasses -- so the rest of the pipeline never calls OpenSim
and can run engine-free (plan Section 3: OpenSim is the only engine-dependent
step, cache its outputs).

Read through OpenSim's own API rather than the XML. The file is a serialisation
of a component tree whose semantics (offset frames, spatial transforms, coupler
constraints, clamping) live in the library; re-implementing that from XML is how
frame and sign errors get in, which is risk R8.

Scope is deliberately geometry and static parameters only. Muscle *dynamics* are
`ceinms-nn`'s (D8, Golden Rule 6), so muscle entries here carry paths and
parameters, never force-generating behaviour.

CLI:
    python -m cornish_mtu.opensim.parse models/rajagopal2016/Rajagopal2016.osim
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from cornish_mtu.opensim.env import osim, opensim_version_and_date

# OpenSim reports Coordinate::MotionType as an enum; 1 == Rotational,
# 2 == Translational, 3 == Coupled. Recorded so downstream code never has to
# guess whether a value is radians or metres.
MOTION_TYPES = {0: "undefined", 1: "rotational", 2: "translational", 3: "coupled"}

# The six axes of a CustomJoint's SpatialTransform, in OpenSim's fixed order.
SPATIAL_AXES = (
    "rotation1", "rotation2", "rotation3",
    "translation1", "translation2", "translation3",
)


# The neutral description lives in `spec`, which imports NOTHING from OpenSim, so that
# a module needing only the dataclasses (or `file_sha256`) does not dlopen the engine. Names
# are re-exported here because this module was their home for a long time.
from cornish_mtu.opensim.spec import (  # noqa: F401
    BodySpec,
    ConstraintSpec,
    CoordinateSpec,
    FunctionSpec,
    JointSpec,
    MarkerSpec,
    ModelSpec,
    MusclePathPointSpec,
    MuscleSpec,
    OffsetSpec,
    TransformAxisSpec,
    WrapObjectSpec,
    file_sha256,
    model_spec_from_dict,
    model_spec_from_json,
)


def _vec3(v) -> list[float]:
    """OpenSim Vec3 -> list. Stays here: it touches the OpenSim API."""
    return [v.get(i) for i in range(3)]


def _parse_function(fn) -> FunctionSpec | None:
    if fn is None:
        return None
    kind = fn.getConcreteClassName()

    spline = osim.SimmSpline.safeDownCast(fn)
    if spline:
        n = spline.getSize()
        xs = [spline.getX(i) for i in range(n)]
        second = osim.StdVectorInt()
        second.push_back(0)
        second.push_back(0)
        return FunctionSpec(
            type=kind,
            x=xs,
            y=[spline.getY(i) for i in range(n)],
            y2=[fn.calcDerivative(second, osim.Vector(1, float(x))) for x in xs],
        )

    constant = osim.Constant.safeDownCast(fn)
    if constant:
        return FunctionSpec(type=kind, value=constant.getValue())

    linear = osim.LinearFunction.safeDownCast(fn)
    if linear:
        return FunctionSpec(type=kind, slope=linear.getSlope(),
                            intercept=linear.getIntercept())

    poly = osim.PolynomialFunction.safeDownCast(fn)
    if poly:
        coeffs = poly.getCoefficients()
        return FunctionSpec(type=kind,
                            coefficients=[coeffs.get(i) for i in range(coeffs.size())])

    multiplier = osim.MultiplierFunction.safeDownCast(fn)
    if multiplier:
        return FunctionSpec(type=kind, scale=multiplier.getScale(),
                            inner=_parse_function(multiplier.getFunction()))

    # Unrecognised: sample it so it can still be reproduced numerically rather
    # than silently dropped.
    xs = [i / 50.0 * 4.0 - 2.0 for i in range(51)]
    ys = []
    for x in xs:
        try:
            ys.append(fn.calcValue(osim.Vector(1, x)))
        except Exception:  # noqa: BLE001
            ys.append(float("nan"))
    return FunctionSpec(type=kind, sampled_x=xs, sampled_y=ys)


def _parse_offset(frame) -> OffsetSpec | None:
    pof = osim.PhysicalOffsetFrame.safeDownCast(frame)
    if not pof:
        return None
    return OffsetSpec(
        name=pof.getName(),
        base_frame=pof.getParentFrame().getName(),
        translation=_vec3(pof.get_translation()),
        orientation=_vec3(pof.get_orientation()),
    )


def _parse_coordinate(coord) -> CoordinateSpec:
    return CoordinateSpec(
        name=coord.getName(),
        motion_type=MOTION_TYPES.get(int(coord.getMotionType()), "unknown"),
        range_min=coord.getRangeMin(),
        range_max=coord.getRangeMax(),
        default_value=coord.getDefaultValue(),
        locked=bool(coord.get_locked()),
        clamped=bool(coord.get_clamped()),
        prescribed=bool(coord.get_prescribed()),
    )


def _parse_joint(joint) -> JointSpec:
    parent_frame = joint.getParentFrame()
    child_frame = joint.getChildFrame()

    axes: list[TransformAxisSpec] = []
    custom = osim.CustomJoint.safeDownCast(joint)
    if custom:
        st = custom.getSpatialTransform()
        for axis_name in SPATIAL_AXES:
            axis = getattr(st, "get_" + axis_name)()
            names = axis.getCoordinateNamesInArray()
            axes.append(TransformAxisSpec(
                name=axis_name,
                axis=_vec3(axis.get_axis()),
                coordinates=[names.get(i) for i in range(names.getSize())],
                function=_parse_function(axis.get_function()) if axis.hasFunction() else None,
            ))

    return JointSpec(
        name=joint.getName(),
        type=joint.getConcreteClassName(),
        parent_body=parent_frame.findBaseFrame().getName(),
        child_body=child_frame.findBaseFrame().getName(),
        parent_offset=_parse_offset(parent_frame),
        child_offset=_parse_offset(child_frame),
        coordinates=[_parse_coordinate(joint.get_coordinates(i))
                     for i in range(joint.numCoordinates())],
        spatial_transform=axes,
    )


def _parse_constraint(constraint, state) -> ConstraintSpec:
    spec = ConstraintSpec(
        name=constraint.getName(),
        type=constraint.getConcreteClassName(),
        enforced=bool(constraint.isEnforced(state)),
    )
    coupler = osim.CoordinateCouplerConstraint.safeDownCast(constraint)
    if coupler:
        names = coupler.getIndependentCoordinateNames()
        spec.independent_coordinates = [names.get(i) for i in range(names.getSize())]
        spec.dependent_coordinate = coupler.getDependentCoordinateName()
        try:
            spec.function = _parse_function(coupler.getFunction())
        except Exception:  # noqa: BLE001 - accessor name varies across versions
            spec.function = None
    return spec


def _parse_muscle(muscle) -> MuscleSpec:
    path = muscle.getGeometryPath()
    points = []
    pset = path.getPathPointSet()
    for i in range(pset.getSize()):
        p = pset.get(i)
        points.append(MusclePathPointSpec(
            name=p.getName(),
            type=p.getConcreteClassName(),
            body=p.getParentFrame().getName(),
            location=_vec3(osim.PathPoint.safeDownCast(p).get_location())
            if osim.PathPoint.safeDownCast(p) else [float("nan")] * 3,
        ))

    wraps = []
    wset = path.getWrapSet()
    for i in range(wset.getSize()):
        wraps.append(wset.get(i).getWrapObject().getName())

    return MuscleSpec(
        name=muscle.getName(),
        max_isometric_force=muscle.getMaxIsometricForce(),
        optimal_fiber_length=muscle.getOptimalFiberLength(),
        tendon_slack_length=muscle.getTendonSlackLength(),
        pennation_angle=muscle.getPennationAngleAtOptimalFiberLength(),
        max_contraction_velocity=muscle.getMaxContractionVelocity(),
        path_points=points,
        wrap_objects=wraps,
        osim_class=muscle.getConcreteClassName(),
    )


def _parse_wrap_objects(model) -> list[WrapObjectSpec]:
    out: list[WrapObjectSpec] = []
    bodies = model.getBodySet()
    for b in range(bodies.getSize()):
        body = bodies.get(b)
        wset = body.getWrapObjectSet()
        for i in range(wset.getSize()):
            w = wset.get(i)
            dims: dict[str, float] = {}
            cyl = osim.WrapCylinder.safeDownCast(w)
            if cyl:
                dims = {"radius": cyl.get_radius(), "length": cyl.get_length()}
            sph = osim.WrapSphere.safeDownCast(w)
            if sph:
                dims = {"radius": sph.get_radius()}
            ell = osim.WrapEllipsoid.safeDownCast(w)
            if ell:
                dims = {"dimensions": _vec3(ell.get_dimensions())}
            out.append(WrapObjectSpec(
                name=w.getName(),
                type=w.getConcreteClassName(),
                body=body.getName(),
                translation=_vec3(w.get_translation()),
                orientation=_vec3(w.get_xyz_body_rotation()),
                dimensions=dims,
                quadrant=w.get_quadrant(),
            ))
    return out



def parse_model(path: str) -> ModelSpec:
    """Read an .osim into a neutral description. OpenSim is used only here."""
    model = osim.Model(path)
    state = model.initSystem()
    model.realizePosition(state)

    bodies = []
    bset = model.getBodySet()
    for i in range(bset.getSize()):
        body = bset.get(i)
        inertia = body.getInertia()
        bodies.append(BodySpec(
            name=body.getName(),
            mass=body.getMass(),
            mass_center=_vec3(body.getMassCenter()),
            inertia_moments=[inertia.getMoments().get(k) for k in range(3)],
            inertia_products=[inertia.getProducts().get(k) for k in range(3)],
        ))

    jset = model.getJointSet()
    joints = [_parse_joint(jset.get(i)) for i in range(jset.getSize())]

    cset = model.getConstraintSet()
    constraints = [_parse_constraint(cset.get(i), state) for i in range(cset.getSize())]

    coords = model.getCoordinateSet()
    coordinates = [_parse_coordinate(coords.get(i)) for i in range(coords.getSize())]

    mset = model.getMarkerSet()
    markers = []
    for i in range(mset.getSize()):
        m = mset.get(i)
        markers.append(MarkerSpec(
            name=m.getName(),
            parent_frame=m.getParentFrame().getName(),
            location=_vec3(m.get_location()),
            fixed=bool(m.get_fixed()),
        ))

    muscles = model.getMuscles()
    muscle_specs = [_parse_muscle(muscles.get(i)) for i in range(muscles.getSize())]

    actuators = []
    fset = model.getForceSet()
    for i in range(fset.getSize()):
        force = fset.get(i)
        if force.getConcreteClassName() == "CoordinateActuator":
            actuators.append(force.getName())

    return ModelSpec(
        name=model.getName(),
        source_file=path,
        source_sha256=file_sha256(path),
        opensim_version=opensim_version_and_date(),
        total_mass=model.getTotalMass(state),
        bodies=bodies,
        joints=joints,
        constraints=constraints,
        coordinates=coordinates,
        markers=markers,
        muscles=muscle_specs,
        wrap_objects=_parse_wrap_objects(model),
        coordinate_actuators=actuators,
    )


def _summary(spec: ModelSpec) -> str:
    lines = [
        f"model            : {spec.name}",
        f"opensim          : {spec.opensim_version}",
        f"sha256           : {spec.source_sha256[:16]}...",
        f"total mass       : {spec.total_mass:.4f} kg",
        f"bodies           : {len(spec.bodies)}",
        f"joints           : {len(spec.joints)}",
        f"coordinates      : {len(spec.coordinates)} "
        f"(locked {len(spec.locked_coordinates)}, independent DOF {spec.independent_dof})",
        f"constraints      : {len(spec.constraints)}",
        f"muscles          : {len(spec.muscles)}",
        f"wrap objects     : {len(spec.wrap_objects)}",
        f"markers          : {len(spec.markers)}",
        f"torque actuators : {len(spec.coordinate_actuators)}",
        "",
        "coupled joints (Group A4 / R6 targets):",
    ]
    for joint in spec.coupled_joints:
        lines.append(f"  {joint.name} [{joint.type}]")
        for axis in joint.coupled_axes:
            fn = axis.function.type if axis.function else "none"
            lines.append(f"      {axis.name:12s} <- {axis.coordinates} via {fn}")
    lines.append("")
    lines.append("constraints:")
    for c in spec.constraints:
        lines.append(f"  {c.name} [{c.type}] {c.independent_coordinates} -> {c.dependent_coordinate}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="path to an .osim file")
    ap.add_argument("--json", help="write the full parsed description here")
    args = ap.parse_args()

    parsed = parse_model(args.model)
    print(_summary(parsed))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(parsed.to_json())
        print(f"\nwrote {args.json}")
