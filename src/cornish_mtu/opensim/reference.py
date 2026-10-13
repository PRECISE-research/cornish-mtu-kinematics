"""Live OpenSim reference sweeps for validation -- confined to `cornish_mtu.opensim`.

Produces clean, single-scale reference curves: for each independent coordinate,
sweep it across its ROM with every other coordinate held at its OpenSim default,
and read `lmt`, moment arm and line of action for each muscle that spans it.

Iterating **by coordinate** (not per muscle x DOF) is what keeps this cheap: the
whole reference is `n_coord x n` realizations (~600 for Rajagopal), a few seconds,
rather than one sweep per (muscle, DOF) pair.
"""

from __future__ import annotations

import numpy as np

from cornish_mtu.opensim.env import osim


def _path_forces(path, state) -> dict:
    """Force per unit tension the path applies to each body it touches, in GROUND.

    Returns ``{body_name: (body, total)}`` in path order, by where along the current path
    each body is reached LAST (see `line_of_action_by_body`). One `getPointForceDirections`
    call: `line_of_action_by_body` and `line_of_action_by_joint` are both re-expressions
    of these totals, so a caller that wants both pays for the path once.
    """
    directions = osim.ArrayPointForceDirection()
    path.getPointForceDirections(state, directions)
    bodies: dict[str, list] = {}
    for index in range(directions.getSize()):
        entry = directions.get(index)
        direction = entry.direction()
        body = entry.frame().findBaseFrame()
        name = body.getName()
        if name not in bodies:
            bodies[name] = [body, np.zeros(3), index]
        bodies[name][1] += [direction.get(i) for i in range(3)]
        bodies[name][2] = index
    return {name: (body, total)
            for name, (body, total, _last) in sorted(bodies.items(), key=lambda kv: kv[1][2])}


def _by_body(forces: dict, state, ground) -> dict:
    """`_path_forces` totals, each expressed in its own body's frame."""
    out: dict[str, np.ndarray] = {}
    for name, (body, total) in forces.items():
        if not np.all(np.isfinite(total)):
            out[name] = np.full(3, np.nan)
            continue
        local = ground.expressVectorInAnotherFrame(state, osim.Vec3(*total), body)
        out[name] = np.array([local.get(i) for i in range(3)], dtype=float)
    return out


def _by_joint(forces: dict, state, ground, joints) -> dict:
    """`_path_forces` totals summed over each joint's subtree, in the joint's child frame.

    `joints` is ``{joint: (child_frame, bodies)}``. The sum is taken in ground, where every
    total already is, and rotated once into the child; a subtree whose only touched body
    is the child therefore gets exactly that body's `_by_body` vector, bit for bit.
    """
    failed = any(not np.all(np.isfinite(total)) for _body, total in forces.values())
    out: dict[str, np.ndarray] = {}
    for name, (child, bodies) in joints.items():
        if failed:
            out[name] = np.full(3, np.nan)
            continue
        total, touched = np.zeros(3), False
        for body, (_frame, force) in forces.items():
            if body in bodies:
                total = total + force
                touched = True
        if not touched:
            out[name] = np.zeros(3)
            continue
        local = ground.expressVectorInAnotherFrame(state, osim.Vec3(*total), child)
        out[name] = np.array([local.get(i) for i in range(3)], dtype=float)
    return out


def line_of_action_by_body(path, state, ground):
    """Force per unit tension that a path applies to each body it touches, in that body's frame.

    Returns ``{body_name: vector}`` in path order: by where along the current path each
    body is reached LAST, so the final key is always the body the path ends on -- even
    when a wrap on another body sits between two of its points (LaiUhlrich2022's
    gracilis crosses a `tibia` wrap between two `dummyTibia` points), which ordering by
    first appearance would get wrong.

    `getPointForceDirections` gives one entry per point of the CURRENT path -- wrap
    tangent points and active conditional points included -- each carrying the unit
    direction(s) of the path segments that leave it for a point on ANOTHER body: `+d` at
    the start of a segment, `-d` at its end, nothing between two points on the same body.
    Summing a body's entries therefore gives the net force the path exerts on that body
    per unit of tension:

    * at the body where the path starts or ends it is one segment end, a unit vector --
      the line of action as it has always been defined here;
    * on a body the path passes through (the patella under the quadriceps, the tibia
      under the gastrocnemius shank wrap) it is the entry and exit directions summed, so
      its magnitude is generally NOT 1 and goes continuously to zero as a wrap disengages;
    * a body that carries no active point at this pose is simply absent.

    The magnitude is kept rather than normalised because it is part of the physics: a
    joint contact force sums `F_m u_(b,m)` over muscles, and a unit vector on the patella
    would get that sum wrong. Each entry's frame is resolved to its BODY
    (`findBaseFrame`), so a point on an offset frame still lands on the body it moves
    with, and the sum is expressed in that body's frame for the reason
    `line_of_action` gives. A NaN entry -- a failed wrap solve, or coincident points --
    makes its body's vector NaN rather than being skipped, so a failure is never
    mistaken for a smaller force.
    """
    return _by_body(_path_forces(path, state), state, ground)


def line_of_action_by_joint(path, state, ground, joints):
    """Net force per unit tension the path applies below each joint, in the joint's child
    frame.

    `joints` is ``{joint: (child_frame, bodies)}`` -- the child body (an OpenSim frame) and
    every body below the joint (`topology.joint_subtrees`). Returns ``{joint: vector}`` in
    the same order:

        w_(m,j) = sum over b below j of R(child <- b) v_(m,b)

    the per-body vectors of `line_of_action_by_body` summed over the subtree, which is the
    muscle's share of the joint's contact force: `J_j = -sum_m F_m w_(m,j)`. Segments
    between two bodies inside the subtree cancel in that sum, so what remains are the
    segments that cross its boundary. One crossing (the usual case) is that segment's
    direction, a unit vector; a path that leaves and comes back (rajagopal2016's
    `glmax1`/`glmax2` over a pelvis wrap) gives a resultant.

    Zero for a joint whose subtree the path does not touch at this pose. NaN for every
    joint when any of the path's entries is non-finite: a failed wrap solve leaves the
    whole path unknown, and a sum that silently dropped one term would read as a smaller
    force.
    """
    return _by_joint(_path_forces(path, state), state, ground, joints)


def line_of_action_by_body_and_joint(path, state, ground, joints) -> tuple:
    """Both `line_of_action_by_body` and `line_of_action_by_joint`, from one path solve."""
    forces = _path_forces(path, state)
    return _by_body(forces, state, ground), _by_joint(forces, state, ground, joints)


def express_by_joint(by_body: dict, state, frames: dict, joints) -> dict:
    """`line_of_action_by_joint` from body-frame vectors already in hand, with no path solve.

    `by_body` is ``{body: vector in that body's frame}`` -- one muscle's stored pairs at a
    pose; `frames` is ``{body: OpenSim frame}`` for those bodies; `joints` is as for
    `line_of_action_by_joint`. Each body inside a joint's subtree is rotated into the
    child's frame and summed. The model need only be posed (assembled and realized to
    position): rotations come from the skeleton, and no wrap is re-solved. A body that is
    the child itself is taken as it is, unrotated. Zero where no body of the subtree is
    present; NaN for every joint when any vector is non-finite, as there.
    """
    failed = any(not np.all(np.isfinite(vector)) for vector in by_body.values())
    out: dict[str, np.ndarray] = {}
    for name, (child, bodies) in joints.items():
        if failed:
            out[name] = np.full(3, np.nan)
            continue
        child_name = child.getName()
        total = np.zeros(3)
        for body, vector in by_body.items():
            if body not in bodies:
                continue
            if body == child_name:
                total = total + np.asarray(vector, dtype=float)
                continue
            local = frames[body].expressVectorInAnotherFrame(
                state, osim.Vec3(*(float(v) for v in vector)), child)
            total = total + [local.get(i) for i in range(3)]
        out[name] = total
    return out


def joint_frames(model, topology: dict, names=None) -> dict:
    """``{joint: (child body, bodies below)}`` on a live model, as `line_of_action_by_joint`
    and `express_by_joint` take them; `names` limits it to those joints, in model order."""
    from cornish_mtu.topology import joint_subtrees

    bodies = model.getBodySet()
    return {joint: (bodies.get(child), below)
            for joint, (child, below) in joint_subtrees(topology).items()
            if names is None or joint in names}


def line_of_action(path, state, ground):
    """Line of action on the body the path ends on, in that body's frame.

    Returns ``(vector, body_name)``: the last body's entry of `line_of_action_by_body`.
    That is one segment end, so it is a unit vector -- the direction the muscle pulls the
    body it inserts on, following the path off its wrap surfaces rather than the straight
    line between defined points.

    **The frame matters, and it is the attachment body's -- not ground.** OpenSim reports
    the direction in ground, where it rotates with the whole proximal chain: measured on
    `gasmed_r`, flexing the KNEE by 1.2 rad swings the ground-frame vector 68.6 deg and the
    hip swings it 51.5 deg, even though gastrocnemius crosses neither of those joints in a
    way that alters its path relative to the calcaneus. Expressed in the calcaneus frame
    the same vector is unchanged by hip and knee and moves only with the ankle.

    That makes the body-frame quantity a function of the coordinates the muscle actually
    spans, which is what a per-muscle-group surrogate can represent -- and it is how
    Cornish et al. report line of action (per attachment body).
    """
    by_body = line_of_action_by_body(path, state, ground)
    if not by_body:
        return np.zeros(3), ""
    body = next(reversed(by_body))
    return by_body[body], body


def sweep_by_coordinate(osim_path: str, coordinate_names, muscle_names, spanned_mask,
                        n: int = 60, scale: float = 1.0) -> dict:
    """Live OpenSim `lmt` / moment arm / mLOA along each coordinate's ROM.

    Returns ``(sweeps, defaults)`` where `sweeps` is
    ``{coordinate: {"q", "muscles", "lmt", "moment_arm", "mLOA"}}`` (arrays shaped
    (n,), (n, n_span), (n, n_span), (n, n_span, 3); `muscles` in column order) and
    `defaults` is ``{coordinate: default_value}`` -- the pose the other coordinates
    are held at, so the surrogate can be evaluated at the identical operating point.
    `scale=1.0` (the unscaled model) is the supported single-scale reference.
    """
    if scale != 1.0:
        raise NotImplementedError(
            "live reference supports scale=1.0 (unscaled model) only; "
            "per-segment scaling is a preprocessing step, not applied here")

    coordinate_names = list(coordinate_names)
    muscle_names = list(muscle_names)
    spanned_mask = np.asarray(spanned_mask, dtype=bool)   # (n_muscles, n_coord)

    model = osim.Model(osim_path)
    state = model.initSystem()
    coords = model.getCoordinateSet()
    muscles = model.getMuscles()
    ground = model.getGround()          # line of action is expressed per attachment body

    defaults = {name: coords.get(name).getDefaultValue() for name in coordinate_names}

    out: dict = {}
    for ci, cname in enumerate(coordinate_names):
        coord = coords.get(cname)
        lo, hi = coord.getRangeMin(), coord.getRangeMax()
        span_names = [muscle_names[mi] for mi in range(len(muscle_names))
                      if spanned_mask[mi, ci]]
        paths = [muscles.get(m).getGeometryPath() for m in span_names]
        qvals = np.linspace(lo, hi, n)

        lmt = np.zeros((n, len(span_names)))
        arm = np.zeros((n, len(span_names)))
        mloa = np.zeros((n, len(span_names), 3))

        # every sampled coordinate at its default before sweeping this one
        for name in coordinate_names:
            coords.get(name).setValue(state, float(defaults[name]), False)

        for k, value in enumerate(qvals):
            coord.setValue(state, float(value), False)
            model.assemble(state)
            model.realizePosition(state)
            for j, path in enumerate(paths):
                lmt[k, j] = path.getLength(state)
                arm[k, j] = path.computeMomentArm(state, coord)
                mloa[k, j] = line_of_action(path, state, ground)[0]

        coord.setValue(state, float(defaults[cname]), False)
        out[cname] = {"q": qvals, "muscles": span_names,
                      "lmt": lmt, "moment_arm": arm, "mLOA": mloa}
    return out, defaults
