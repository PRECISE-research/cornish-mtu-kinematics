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

> **Citation:** to be completed from the ARMS distribution's own documentation. This bundle
> records only the geometry/parameters cornish-mtu consumes; the model itself is the
> upstream authors' work and should be cited per their instructions.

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
