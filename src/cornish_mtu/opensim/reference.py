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


def line_of_action(path, state, ground=None):
    """Unit line of action at the most distal active point, in its ATTACHMENT BODY frame.

    Returns ``(unit_vector, body_name)``.

    `getPointForceDirections` returns MORE entries than the path has active points,
    with trailing zeros; the last NON-ZERO direction is where force is actually
    applied and respects wrapping (the pull leaves the wrap surface, not the straight
    line between defined points). Taking "the last" would give zero for most muscles.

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
    directions = osim.ArrayPointForceDirection()
    path.getPointForceDirections(state, directions)
    for index in range(directions.getSize() - 1, -1, -1):
        entry = directions.get(index)
        direction = entry.direction()
        vector = np.array([direction.get(i) for i in range(3)], dtype=float)
        norm = np.linalg.norm(vector)
        if norm > 1e-9:
            frame = entry.frame()
            if ground is not None:
                local = ground.expressVectorInAnotherFrame(state, direction, frame)
                vector = np.array([local.get(i) for i in range(3)], dtype=float)
                norm = np.linalg.norm(vector)
            return vector / norm, frame.getName()
    return np.zeros(3), ""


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
