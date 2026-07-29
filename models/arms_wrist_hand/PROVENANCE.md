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

Onboarded **scale-free** (`n_scales = 0`): the built-in anthropometric segment set is
lower-limb (Rajagopal), so no arm segments are scaled. To add anthropometric scaling later,
re-run `cornish-mtu-add-model` with `--scaled-segments <arm bodies>`.

## Accuracy & known limitation (first pass, 3000 poses)

Held-out accuracy is excellent in the median (length median-relative ~0.013%, line of action
median ~3°), but two multi-articular muscles carry a large **systematic** error:

| muscle | length bias | span |
|---|---|---|
| FDPI (flexor digitorum profundus, index) | ~+13 mm | 6 DOF |
| ECRL (extensor carpi radialis longus) | ~+9 mm | wrist |

An audit (fine live-OpenSim sweeps + `classify_transitions`) shows their length curves are
**smooth** — no C0 jumps, no C1 kinks — and the surrogate error is a near-**constant offset**
(std ≈ 0 across every spanned coordinate), i.e. the sub-networks for the 6–7-DOF finger/wrist
groups learned the right *shape* but the wrong absolute *level*. This is **undersampling /
under-fit of the high-dimensional groups**, not a wrap artefact (only `FPL`/`cmc_flexion` shows
genuine wrap kinks, and its error there is small).

**Fix:** rebuild with many more poses (e.g. `cornish-mtu-add-model --poses 15000 … --scaled-segments ""`);
the smooth, learnable target means added coverage of the high-DOF groups removes the bias. This
first pass is retained as a working scale-free demonstration.
