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
    with open(os.path.join(REPO, "models", name, "card.json")) as fh:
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

