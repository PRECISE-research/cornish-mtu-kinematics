# ARMS Wrist & Hand Model, provenance and structure

Second reference model for cornish-mtu: an OpenSim **upper-extremity wrist and hand** model. Model files are not committed; this file plus the
checksum below are the record.

## Source

| | |
|---|---|
| File | `Hand_Wrist_Model_for_development.osim` (the development model) |
| SHA-256 | `9a88909ca27da9397abe22599e51ae9699162bdf274f65d2a83d7b02793b24cc` |
| Distribution | `ARMS_Wrist_Hand_Model_4.3` (ARMS Wrist & Hand Model, version 4.3) |
| Internal path | `ARMS_Wrist_Hand_Model_4.3/Hand_Wrist_Model_for_development.osim` |
| Read with | OpenSim `4.5.2` via `pyopensim` (auto-upgraded from file format `40000` on load) |

> **Citation:** McFarland DC, Binder-Markey BI, Nichols JA, Wohlman SJ, de Bruin M, Murray WM
> (2023). A musculoskeletal model of the hand and wrist capable of simulating functional
> tasks. *IEEE Transactions on Biomedical Engineering* 70(5):1424-1435,
> doi:10.1109/TBME.2022.3217722. Its licence also requires citing the preprint: McFarland
> et al. (2021), bioRxiv, doi:10.1101/2021.12.28.474357. Distributed at
> <https://simtk.org/projects/arms_hand_model> under the BSD 3-Clause licence **for
> non-commercial use only**; the full notice is in `LICENSE.txt` beside this file. This
> bundle records only the geometry and parameters cornish-mtu consumes; the model itself is
> the upstream authors' work.

The distribution also contains task-specific variants (Grip, Pinch, Sign Language,
Tenodesis); the **development** model is used here as the most complete (43 muscles,
matching the Sign Language variant).

## Structure, as measured

- **30 bodies** (clavicle, scapula, humerus, ulna, radius, carpal bones, five metacarpals,
  and the phalanges of all five digits).
- **26 coordinates**; 3 are coupler-driven (`CMC5_r1`, `wrist_hand_r1`, `wrist_hand_r3`) and
  none are locked, leaving **23 independent coordinates** sampled: wrist deviation/flexion,
  thumb CMC/MP/IP, and MCP (abduction + flexion), PM and MD flexion for digits 2–5.
- **43 `Millard2012EquilibriumMuscle`** actuators; each spans 2–7 coordinates (mean 3.9).
- **6 `CoordinateCouplerConstraint`s.**
- Path points: 255 fixed `PathPoint`, 0 `ConditionalPathPoint`, 2 `MovingPathPoint`.
- Wrap objects: 20 `WrapCylinder`, 8 `WrapEllipsoid`, 9 `WrapTorus`.

None of these affect the surrogate approach: `lmt`, moment arm and line of action are read
from OpenSim and learned, so wrap type, moving via-points and coordinate coupling are all
handled by OpenSim at sampling time.

## Scaling and accuracy

Ten grouped scale factors cover all 30 bodies. The grouping, why it is required, and the
measured accuracy are in [NOTES.md](NOTES.md), which the validation report includes.

## Line of action per (muscle, body) pair (1.3.0)

The samples' line of action was refilled per (muscle, body) pair on 2026-10-12 by re-posing
the stored rows, lengths and moment arms untouched, with OpenSim `4.5.2` (the version they
were sampled with):

```bash
cornish-mtu-sample models/arms_wrist_hand/Hand_Wrist_Model_for_development.osim --line-of-action-only \
    --samples models/arms_wrist_hand/samples.npz \
    --scaled-segments "clavicle,scapula,humerus,forearm=ulna+radius,carpus=proximal_row+capitate+trapezium+trapezoid+hamate,thumb=firstmc1+firstmc+proximal_thumb+distal_thumb,digit2=secondmc+2proxph+2midph+2distph,digit3=thirdmc+3proxph+3midph+3distph,digit4=fourthmc+4proxph+4midph+4distph,digit5=fifthmc+5proxph+5midph+5distph"
cornish-mtu-add-model --osim models/arms_wrist_hand/Hand_Wrist_Model_for_development.osim --name arms_wrist_hand \
    --samples models/arms_wrist_hand/samples.npz --loa-only \
    --scaled-segments "clavicle,scapula,humerus,forearm=ulna+radius,carpus=proximal_row+capitate+trapezium+trapezoid+hamate,thumb=firstmc1+firstmc+proximal_thumb+distal_thumb,digit2=secondmc+2proxph+2midph+2distph,digit3=thirdmc+3proxph+3midph+3distph,digit4=fourthmc+4proxph+4midph+4distph,digit5=fifthmc+5proxph+5midph+5distph"
```

200 pairs over 43 muscles, 86 of them unit vectors (path ends). Re-posed lengths agreed
with the stored ones to 8.0e-3 mm; diverged: 3 entries (`FDSL`, `FDSM`, `FDPM`, 0.01–0.1
mm), stored as NaN. The last-body pairs agreed with the old per-muscle line of action to
2.6e-5.

The scale grouping above was not recorded when the bundle was built; it is reconstructed
from `NOTES.md` and this model's bodies, and confirmed by the re-posed lengths reproducing
the stored ones.

## Line of action per (muscle, joint) (1.4.0)

The samples gained the line of action per (muscle, joint) crossing on 2026-10-13 -- for
each joint a muscle crosses, the net force its path applies below the joint per unit
tension, in the joint's child frame -- by rotating the stored pairs on the posed unscaled
model, no path re-solved, with OpenSim `4.5.2`; then only the crossings were trained,
beside a frozen copy of the 1.3.0 pair network, with the scaled segments it was sampled
with:

```bash
cornish-mtu-sample models/arms_wrist_hand/Hand_Wrist_Model_for_development.osim --joints-only \
    --samples models/arms_wrist_hand/samples.npz --jobs 4 \
    --scaled-segments "clavicle,scapula,humerus,forearm=ulna+radius,carpus=proximal_row+capitate+trapezium+trapezoid+hamate,thumb=firstmc1+firstmc+proximal_thumb+distal_thumb,digit2=secondmc+2proxph+2midph+2distph,digit3=thirdmc+3proxph+3midph+3distph,digit4=fourthmc+4proxph+4midph+4distph,digit5=fifthmc+5proxph+5midph+5distph"
cornish-mtu-add-model --osim models/arms_wrist_hand/Hand_Wrist_Model_for_development.osim --name arms_wrist_hand \
    --samples models/arms_wrist_hand/samples.npz --loa-joints-only \
    --scaled-segments "clavicle,scapula,humerus,forearm=ulna+radius,carpus=proximal_row+capitate+trapezium+trapezoid+hamate,thumb=firstmc1+firstmc+proximal_thumb+distal_thumb,digit2=secondmc+2proxph+2midph+2distph,digit3=thirdmc+3proxph+3midph+3distph,digit4=fourthmc+4proxph+4midph+4distph,digit5=fifthmc+5proxph+5midph+5distph"
```

199 crossings over 25 joints (`elbow` 13, `radioulnar` 21, `radiocarpal` 24, `wrist_hand`
24, `CMC3` 8, `CMC4` 8, `CMC5` 5, `_5MCP` 8, `_5prox-midph_b` 4, `_4MCP` 6,
`_4prox-midph_b` 3, `_3MCP` 6, `_3prox-midph_b` 3, `CMC2` 5, `_2MCP` 8, `_2prox-midph_b`
4, `_5mid-distph` 3, `_4mid-distph` 2, `_3mid-distph` 2, `_2mid-distph` 3, `cap_trpzm` 10,
`CMC1a` 10, `CMC1b` 10, `MCP` 7, `IP` 2). 51 touch only the joint's child below it and are
that pair; 148 are learned, 141 of them unit vectors. Resultants: served by a pair, `FDSL`
across `CMC4`, `FDSR` across `CMC3`, `FDPL` across `CMC4`, `FDPR` across `CMC3`; learned,
`ECRL` across `radiocarpal`, `ECRB` across `radiocarpal`, `FDPI` across `radiocarpal`,
`FDPI` across `wrist_hand`, `FDPI` across `CMC2`, `FDPI` across `_2MCP`, `FPL` across
`wrist_hand`. Held to a full path solve on the scaled model (29,600 learned-crossing
values over 8 anthropometries): 2.4e-07 at worst. 51 learned entries are NaN, where a pair
of the same muscle has no value. The pair outputs are `torch.equal` to 1.3.0's on every
sample, and the per-pair metrics, recomputed, equal the card's bit for bit. Held out, the
learned unit crossings' median is 0.029 deg (p95 0.202), against the unit pairs' 0.010
deg. That is 3.0x, past the 1.5x at which giving the learned crossings more than one
sub-network per group would be the next thing to measure.
