"""The source model's skeleton as plain data, and which muscles cross which joints.

A joint's contact force is carried by every muscle whose path runs from one side of it to
the other. Downstream (biospine/ceinms-nn#67) that force is `J_j = -Σ_m F_m w_(m,j)`, where
`w_(m,j)` is the net force muscle m's path applies to everything DISTAL to joint j -- the
joint's child body and all of that body's descendants -- per unit tension, in the child's
frame. The consumer has no kinematics, so which bodies lie below a joint, and which
muscles cross it, are settled here from names alone:

* `joint_subtrees` -- the bodies below each joint, from the parent/child pairs of the
  model's joints;
* `joint_crossings` -- each (muscle, joint) whose (muscle, body) pairs lie both inside and
  outside that joint's subtree. A muscle whose pairs are all on one side contributes
  nothing there: its tension is internal to that side.

The topology also carries each joint's transforms -- its offset frames on the parent and
child, and a CustomJoint's spatial transform with the functions that drive it -- with the
model's coordinates and constraints, so the skeleton can be posed from the card alone
(`topology_specs` rebuilds the `opensim.spec` dataclasses). They are the GENERIC model's;
a scaled subject's offsets and translations differ.

Stdlib only, like `card`: reading a bundle's topology must never require torch or OpenSim.
"""

from __future__ import annotations

import math
from dataclasses import asdict

#: How to read a topology's transforms without knowing OpenSim.
CONVENTIONS = {
    "orientation": "an offset frame's orientation is a body-fixed X-Y-Z Euler sequence, "
                   "in radians",
    "translation": "an offset frame's translation is in metres, in its base frame",
    "joint_frames": "parent_offset and child_offset are the joint's frames on its parent "
                    "and child bodies; null means the joint frame is the body frame itself",
    "PinJoint": "one rotation about the common z axis of the two joint frames",
    "UniversalJoint": "a rotation about the joint frames' X axis, then about the new Y axis",
    "WeldJoint": "identity: the child's joint frame coincides with the parent's",
    "CustomJoint": "spatial_transform, as OpenSim's SpatialTransform: rotation1-3 then "
                   "translation1-3, each about or along its axis by function(coordinates)",
    "coordinates": "rotational coordinates in radians, translational in metres",
    "model": "the generic, unscaled model: its offsets, axis translations and function "
             "values are the .osim's own, and a scaled subject's differ",
}


def _json_safe(value):
    """`value` with every non-finite float as None: strict JSON has no NaN."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def topology_from_spec(spec) -> dict:
    """Bodies, joints with their transforms, coordinates and constraints of a parsed model.

    Each joint keeps `name`, `type`, `parent` and `child` (resolved to bodies, "ground"
    included) and its `coordinates` by name, and adds `parent_offset` and `child_offset`
    (`opensim.spec.OffsetSpec` as a dict, or null) and `spatial_transform` (a
    CustomJoint's six `TransformAxisSpec`s with their functions; empty for any other
    joint type). `coordinates` and `constraints` are every `CoordinateSpec` (locked and
    constraint-driven ones included) and `ConstraintSpec` of the model, and `conventions`
    says how to read them (`CONVENTIONS`). Non-finite floats become null.
    """
    return _json_safe({
        "bodies": [b.name for b in spec.bodies],
        "joints": [{"name": j.name, "type": j.type, "parent": j.parent_body,
                    "child": j.child_body, "coordinates": [c.name for c in j.coordinates],
                    "parent_offset": asdict(j.parent_offset) if j.parent_offset else None,
                    "child_offset": asdict(j.child_offset) if j.child_offset else None,
                    "spatial_transform": [asdict(a) for a in j.spatial_transform]}
                   for j in spec.joints],
        "coordinates": [asdict(c) for c in spec.coordinates],
        "constraints": [asdict(c) for c in spec.constraints],
        "conventions": dict(CONVENTIONS),
    })


def topology_specs(topology: dict) -> tuple:
    """``(joints, coordinates, constraints)`` as `opensim.spec` dataclasses, from a topology.

    The inverse of `topology_from_spec`, up to its non-finite floats, which come back as
    None. Each `JointSpec`'s coordinates are the topology's `CoordinateSpec`s, looked up
    by name.
    """
    from cornish_mtu.opensim.spec import (ConstraintSpec, CoordinateSpec, JointSpec,
                                          OffsetSpec, TransformAxisSpec, _rebuild)

    coordinates = [_rebuild(CoordinateSpec, c) for c in topology.get("coordinates", [])]
    by_name = {c.name: c for c in coordinates}
    joints = [JointSpec(name=j["name"], type=j["type"], parent_body=j["parent"],
                        child_body=j["child"],
                        parent_offset=_rebuild(OffsetSpec, j.get("parent_offset")),
                        child_offset=_rebuild(OffsetSpec, j.get("child_offset")),
                        coordinates=[by_name[name] for name in j["coordinates"]],
                        spatial_transform=[_rebuild(TransformAxisSpec, a)
                                           for a in j.get("spatial_transform", [])])
              for j in topology.get("joints", [])]
    constraints = [_rebuild(ConstraintSpec, c) for c in topology.get("constraints", [])]
    return joints, coordinates, constraints


def joint_subtrees(topology: dict) -> dict:
    """``{joint: (child, frozenset(bodies))}``: each joint's child and every body below it.

    The child is included, `ground` never is. Built from the joints' parent -> child links
    by a walk down from the child, so a body reached through a joint that is not in a
    chain from ground (the patella, a child of the femur beside the tibia) is placed by
    its own joint and nothing else: `patella_r` lies below `hip_r` and
    `patellofemoral_r`, not below `walker_knee_r`.

    Refuses a body with two parent joints. That is a closed kinematic loop, where "the
    bodies distal to a joint" has no meaning; every bundle's skeleton is a tree, with
    any loop closed by a constraint instead.
    """
    children: dict[str, list[str]] = {}
    parent_joint: dict[str, str] = {}
    for joint in topology.get("joints", []):
        child = joint["child"]
        if child == "ground":
            raise ValueError(f"joint {joint['name']} has ground as its child")
        if child in parent_joint:
            raise ValueError(f"{child} is the child of two joints ({parent_joint[child]} "
                             f"and {joint['name']}): the skeleton is not a tree, so the "
                             f"bodies below a joint are not defined")
        parent_joint[child] = joint["name"]
        children.setdefault(joint["parent"], []).append(child)

    subtrees = {}
    for joint in topology.get("joints", []):
        child = joint["child"]
        below, stack = {child}, [child]
        while stack:
            for body in children.get(stack.pop(), []):
                if body not in below:
                    below.add(body)
                    stack.append(body)
        subtrees[joint["name"]] = (child, frozenset(below))
    return subtrees


def joint_crossings(pairs, topology: dict, muscle_names) -> list[dict]:
    """Every (muscle, joint) a path crosses, ordered by muscle, then by the model's joints.

    `pairs` is the line-of-action pair axis, ``[(muscle, body), ...]``: the bodies each
    muscle's path loads. A muscle crosses joint j when its pairs lie both inside and
    outside j's subtree. Each crossing is

        {"muscle", "joint", "body": the joint's child, "inside": [bodies], "pair"}

    where `inside` lists the muscle's bodies within the subtree, in pair order. `pair` is
    the index of the muscle's pair on the child itself when that is the ONLY body it
    touches inside: then `w_(m,j)` is exactly that pair's vector, already in the child's
    frame, and nothing needs learning (88 of rajagopal2016's 136 crossings). Otherwise
    `pair` is None: the vector is a sum over several bodies, or a body below the child
    rotated into the child's frame, and is learned.
    """
    subtrees = joint_subtrees(topology)
    bodies_of: dict[str, dict[str, int]] = {}
    for p, (muscle, body) in enumerate(pairs):
        bodies_of.setdefault(str(muscle), {})[str(body)] = p

    crossings = []
    for muscle in muscle_names:
        touched = bodies_of.get(str(muscle), {})
        for joint in topology.get("joints", []):
            child, below = subtrees[joint["name"]]
            inside = [body for body in touched if body in below]
            if not inside or len(inside) == len(touched):
                continue
            crossings.append({
                "muscle": str(muscle), "joint": joint["name"], "body": child,
                "inside": inside,
                "pair": touched[child] if inside == [child] else None,
            })
    return crossings
