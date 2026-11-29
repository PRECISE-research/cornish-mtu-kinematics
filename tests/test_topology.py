"""Which bodies lie below each joint, and which muscles cross it -- from names alone.

A joint's contact force sums, over the muscles crossing it, the force each path applies
to everything distal to the joint. These pin the two name-level facts that sum rests on,
on rajagopal2016's card (plain JSON, so present without git-LFS or OpenSim):

* the subtree below a joint follows the joints, not the chain a reader expects -- the
  patella is a child of the femur, beside the tibia, so it is NOT below the knee;
* a muscle crosses a joint when its (muscle, body) pairs lie on both sides, and where the
  only body it touches inside is the joint's child, the crossing IS that pair.

Stdlib only.
"""

import json
import os

import pytest

from cornish_mtu.topology import joint_crossings, joint_subtrees

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _card(name="rajagopal2016"):
    with open(os.path.join(REPO, "models", name, "card.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _rajagopal():
    card = _card()
    pairs = [(p["muscle"], p["body"]) for p in card["line_of_action_pairs"]]
    return card, pairs


def test_the_patella_is_below_the_hip_but_not_below_the_knee():
    card, _pairs = _rajagopal()
    subtrees = joint_subtrees(card["topology"])
    child, below = subtrees["walker_knee_r"]
    assert child == "tibia_r"
    assert below == {"tibia_r", "talus_r", "calcn_r", "toes_r"}
    assert subtrees["patellofemoral_r"] == ("patella_r", frozenset({"patella_r"}))
    assert "patella_r" in subtrees["hip_r"][1]
    # ground is never inside, even below the joint that carries the whole skeleton
    child, below = subtrees["ground_pelvis"]
    assert child == "pelvis" and "ground" not in below
    assert below == set(card["topology"]["bodies"])


def test_a_body_with_two_parent_joints_is_refused():
    topology = {"bodies": ["a", "b", "c"],
                "joints": [{"name": "j0", "parent": "ground", "child": "a"},
                           {"name": "j1", "parent": "a", "child": "b"},
                           {"name": "j2", "parent": "ground", "child": "b"}]}
    with pytest.raises(ValueError, match="child of two joints"):
        joint_subtrees(topology)


def test_rajagopal_right_leg_crossings():
    """The counts the consumer was told to expect, joint by joint."""
    card, pairs = _rajagopal()
    crossings = joint_crossings(pairs, card["topology"], card["muscle_names"])
    per_joint = {}
    for crossing in crossings:
        per_joint[crossing["joint"]] = per_joint.get(crossing["joint"], 0) + 1
    assert {j: n for j, n in per_joint.items() if j.endswith("_r")} == {
        "hip_r": 25, "walker_knee_r": 13, "patellofemoral_r": 4, "ankle_r": 11,
        "subtalar_r": 11, "mtp_r": 4}
    assert len(crossings) == 136
    assert sum(c["pair"] is not None for c in crossings) == 88


def test_crossings_are_ordered_by_muscle_then_by_the_models_joints():
    card, pairs = _rajagopal()
    crossings = joint_crossings(pairs, card["topology"], card["muscle_names"])
    muscle_rank = {m: i for i, m in enumerate(card["muscle_names"])}
    joint_rank = {j["name"]: i for i, j in enumerate(card["topology"]["joints"])}
    keys = [(muscle_rank[c["muscle"]], joint_rank[c["joint"]]) for c in crossings]
    assert keys == sorted(keys)


def test_a_muscle_internal_to_a_subtree_does_not_cross_its_joint():
    """Soleus runs tibia -> calcaneus: it crosses the ankle and the subtalar joint, and is
    internal to everything above (the hip and the knee see none of its tension)."""
    card, pairs = _rajagopal()
    crossings = joint_crossings(pairs, card["topology"], card["muscle_names"])
    soleus = [c for c in crossings if c["muscle"] == "soleus_r"]
    assert [c["joint"] for c in soleus] == ["ankle_r", "subtalar_r"]
    ankle, subtalar = soleus
    # The ankle's child is the talus, which soleus never touches: its vector is the
    # calcaneus pair rotated into the talus frame, so it is learned.
    assert ankle["body"] == "talus_r" and ankle["inside"] == ["calcn_r"]
    assert ankle["pair"] is None
    # Below the subtalar joint the calcaneus is the child: the crossing is its pair.
    assert subtalar["body"] == "calcn_r"
    assert pairs[subtalar["pair"]] == ("soleus_r", "calcn_r")


def test_the_quadriceps_cross_the_patellofemoral_joint_on_their_patella_pair():
    card, pairs = _rajagopal()
    crossings = joint_crossings(pairs, card["topology"], card["muscle_names"])
    patellar = [c for c in crossings if c["joint"] == "patellofemoral_r"]
    assert sorted(c["muscle"] for c in patellar) == ["recfem_r", "vasint_r", "vaslat_r",
                                                     "vasmed_r"]
    for crossing in patellar:
        assert pairs[crossing["pair"]] == (crossing["muscle"], "patella_r")
    recfem = [c["joint"] for c in crossings if c["muscle"] == "recfem_r"]
    assert recfem == ["hip_r", "walker_knee_r", "patellofemoral_r"]


def test_gastrocnemius_crosses_the_knee_but_not_the_hip():
    """Its pairs are femur, tibia and calcaneus: all below the hip, so internal there."""
    card, pairs = _rajagopal()
    crossings = joint_crossings(pairs, card["topology"], card["muscle_names"])
    gasmed = {c["joint"]: c for c in crossings if c["muscle"] == "gasmed_r"}
    assert set(gasmed) == {"walker_knee_r", "ankle_r", "subtalar_r"}
    assert gasmed["walker_knee_r"]["inside"] == ["tibia_r", "calcn_r"]
    assert gasmed["walker_knee_r"]["pair"] is None


def _bundles():
    return sorted(name for name in os.listdir(os.path.join(REPO, "models"))
                  if os.path.isfile(os.path.join(REPO, "models", name, "card.json")))


@pytest.mark.parametrize("name", _bundles())
def test_a_cards_crossings_are_the_ones_its_pairs_and_topology_imply(name):
    """The card's crossing list -- positional with the `.loa.cmtu` crossing table -- must
    be exactly what its own pairs and joints derive, served pairs included."""
    card = _card(name)
    if not card.get("joint_crossings"):
        pytest.skip(f"{name}'s card predates joint crossings")
    pairs = [(p["muscle"], p["body"]) for p in card["line_of_action_pairs"]]
    derived = joint_crossings(pairs, card["topology"], card["muscle_names"])
    listed = card["joint_crossings"]
    assert [(c["muscle"], c["joint"], c["body"]) for c in listed] == \
        [(c["muscle"], c["joint"], c["body"]) for c in derived]
    assert [c["pair"] for c in listed] == \
        [-1 if c["pair"] is None else c["pair"] for c in derived]
    for crossing in listed:
        if crossing["pair"] >= 0:
            assert crossing["unit"] == card["line_of_action_pairs"][crossing["pair"]]["unit"]


# -- joint transforms ---------------------------------------------------------------------


def _synthetic_spec():
    """A two-joint model, one CustomJoint driven by a spline and one PinJoint."""
    from types import SimpleNamespace

    from cornish_mtu.opensim.spec import (ConstraintSpec, CoordinateSpec, FunctionSpec,
                                          JointSpec, OffsetSpec, TransformAxisSpec)

    knee = CoordinateSpec("knee", "rotational", -2.0, 0.1, 0.0, False, True, False)
    beta = CoordinateSpec("beta", "rotational", -99999.9, 99999.9, 0.0, False, False, False)
    spline = FunctionSpec("SimmSpline", x=[-2.0, 0.0], y=[0.01, 0.02], y2=[0.0, 0.0])
    sampled = FunctionSpec("Unknown", sampled_x=[0.0, 1.0], sampled_y=[0.5, float("nan")])
    axes = [TransformAxisSpec("rotation1", [0, 0, 1], ["knee"], FunctionSpec(
                "LinearFunction", slope=1.0, intercept=0.0)),
            TransformAxisSpec("translation1", [1, 0, 0], ["knee"], spline),
            TransformAxisSpec("translation2", [0, 1, 0], [], sampled)]
    joints = [
        JointSpec("knee_j", "CustomJoint", "femur", "tibia",
                  OffsetSpec("femur_offset", "femur", [0, -0.4, 0], [0.1, 0, 0]),
                  OffsetSpec("tibia_offset", "tibia", [0, 0, 0], [0, 0, 0]), [knee], axes),
        JointSpec("pf_j", "PinJoint", "femur", "patella", None, None, [beta]),
    ]
    constraints = [ConstraintSpec("couple", "CoordinateCouplerConstraint", True, ["knee"],
                                  "beta", FunctionSpec("LinearFunction", slope=0.5,
                                                       intercept=0.0))]
    bodies = [SimpleNamespace(name=n) for n in ("femur", "tibia", "patella")]
    return SimpleNamespace(bodies=bodies, joints=joints, coordinates=[knee, beta],
                           constraints=constraints)


def test_the_transforms_survive_strict_json_and_rebuild_the_specs():
    from cornish_mtu.topology import CONVENTIONS, topology_from_spec, topology_specs

    spec = _synthetic_spec()
    topology = topology_from_spec(spec)
    text = json.dumps(topology, allow_nan=False)            # strict JSON: no NaN anywhere
    back = json.loads(text)
    assert back["conventions"] == CONVENTIONS
    knee = back["joints"][0]
    assert knee["coordinates"] == ["knee"] and knee["parent_offset"]["translation"] == \
        [0, -0.4, 0]
    assert knee["spatial_transform"][1]["function"]["x"] == [-2.0, 0.0]
    assert knee["spatial_transform"][2]["function"]["sampled_y"] == [0.5, None]
    assert back["joints"][1]["parent_offset"] is None
    assert back["joints"][1]["spatial_transform"] == []

    joints, coordinates, constraints = topology_specs(back)
    assert coordinates == spec.coordinates and constraints == spec.constraints
    assert joints[1] == spec.joints[1]
    rebuilt = joints[0]
    assert rebuilt.parent_offset == spec.joints[0].parent_offset
    assert rebuilt.spatial_transform[:2] == spec.joints[0].spatial_transform[:2]
    assert rebuilt.spatial_transform[2].function.sampled_y == [0.5, None]
    assert rebuilt.coordinates[0] is coordinates[0]
    # what the crossings rest on is unchanged by the transforms
    assert joint_subtrees(back) == {"knee_j": ("tibia", frozenset({"tibia"})),
                                    "pf_j": ("patella", frozenset({"patella"}))}


def _osim(name):
    bundle = os.path.join(REPO, "models", name)
    card = _card(name)
    path = os.path.join(bundle, card["source_osim"])
    return path if os.path.isfile(path) else None


@pytest.mark.parametrize("name", _bundles())
def test_a_cards_topology_is_its_source_models(name):
    """Bodies, joints, parents, children and coordinates, against the .osim itself."""
    from _paths import opensim_or_skip

    opensim_or_skip()
    if _osim(name) is None:
        pytest.skip(f"{name}'s source model is not fetched")
    from cornish_mtu.opensim.parse import parse_model
    from cornish_mtu.topology import topology_from_spec

    live = json.loads(json.dumps(topology_from_spec(parse_model(_osim(name)))))
    card = _card(name)["topology"]
    keys = ("name", "type", "parent", "child", "coordinates")
    assert card["bodies"] == live["bodies"]
    assert [{k: j[k] for k in keys} for j in card["joints"]] == \
        [{k: j[k] for k in keys} for j in live["joints"]]


@pytest.mark.parametrize("name", _bundles())
def test_a_cards_joint_transforms_are_its_source_models(name):
    """The whole topology -- offsets, spatial transforms with their functions, coordinates
    and constraints -- equals the parsed .osim after a JSON round trip."""
    from _paths import opensim_or_skip

    opensim_or_skip()
    card = _card(name)["topology"]
    if "conventions" not in card:
        pytest.skip(f"{name}'s card topology predates joint transforms")
    if _osim(name) is None:
        pytest.skip(f"{name}'s source model is not fetched")
    from cornish_mtu.opensim.parse import parse_model
    from cornish_mtu.topology import topology_from_spec, topology_specs

    live = json.loads(json.dumps(topology_from_spec(parse_model(_osim(name)))))
    assert card == live
    joints, coordinates, _constraints = topology_specs(card)
    assert [j.name for j in joints] == [j["name"] for j in card["joints"]]
    assert {c.name for j in joints for c in j.coordinates} <= {c.name for c in coordinates}
