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

Stdlib only, like `card`: reading a bundle's topology must never require torch or OpenSim.
"""

from __future__ import annotations


def topology_from_spec(spec) -> dict:
    """Bodies and joints of the parsed model, parent and child resolved to bodies."""
    return {
        "bodies": [b.name for b in spec.bodies],
        "joints": [{"name": j.name, "type": j.type, "parent": j.parent_body,
                    "child": j.child_body, "coordinates": [c.name for c in j.coordinates]}
                   for j in spec.joints],
    }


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
