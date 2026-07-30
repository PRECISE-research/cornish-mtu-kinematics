# ARMS Wrist & Hand Model — provenance and structure

Second reference model for cornish-mtu: an OpenSim **upper-extremity wrist & hand** model.
Model files are **not committed** (they belong to upstream); this file plus the checksum
below are the record.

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

## Scaling

Ten scale factors over all 30 bodies, each applied isotropically (the same factor on x, y
and z). Bodies that move as a unit share a factor:

| factor | bodies |
|---|---|
| `clavicle`, `scapula`, `humerus` | one each |
| `forearm` | ulna + radius |
| `carpus` | proximal_row + capitate + trapezium + trapezoid + hamate |
| `thumb` | firstmc1 + firstmc + proximal_thumb + distal_thumb |
| `digit2`–`digit5` | each finger's metacarpal + proximal, middle and distal phalanx |

**Grouping is required, not a convenience.** Scaling all 30 bones independently was built
and measured first: wrap surfaces scale with the body they attach to, so independent
factors leave a tendon's wrap geometry inconsistent with the bones it passes between, and
OpenSim's path solver breaks down. That build returned musculotendon lengths up to **715 m**,
with 2.17% of rows above 1 m and **78 of 200 scaled models (39%) degenerate**. With grouped
factors it is **0 of 250**, and the largest sampled length is a physiological 0.87 m.

Grouping also made the fit easier rather than harder: the input space fell from 53 to 33
dimensions, and the length training loss went from ~0.40 (30 factors) to 0.026 — below even
the scale-free build's ~0.052.

## Accuracy

100 000 samples over 250 scaled models, held out 15%. Reported as Cornish et al. do: MFE is
the median fitting error, %MFE the same error relative to the quantity's range.

| quantity | MFE | %MFE | reference |
|---|---|---|---|
| length | 0.0079 mm | **0.011%** | 0.10% |
| moment arm | 0.0110 mm | **0.114%** | 0.25% |
| line of action | **0.012°** (IQR 0.006–0.027) | — | 0.03–0.09° |

All three are at or inside the published figures. The line of action is expressed in each
muscle's attachment-body frame; in the ground frame the same model measured 1.12°. It is
fitted by a network grouped by spanning coordinates, like the length surrogate: a single
network over all coordinates gave 0.032° on the same held-out rows.

### Remaining limitation

The *maximum* length error is still large (0.46 m) while p95 is 1.2 mm. That tail is
anatomically impossible **poses** — uniform Latin-hypercube sampling over 23 finger and
wrist coordinates generates hand postures a hand cannot adopt, where OpenSim's tendon path
degenerates. The training objective is deliberately robust to them and the surrogate does
not follow them, so read the median and p95. This is a separate issue from the scaling
degeneracy above, which is fixed.
