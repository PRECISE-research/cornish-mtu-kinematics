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

## Accuracy

Built from **15 000 poses**, trained with the robust (median/MAD scaling + Huber) objective.
Held-out: length MAE **0.64 mm** (**0.026%** of range), moment-arm MAE **0.13 mm**
(**0.43%** of range), line of action median **1.1°**. Relative figures are normalised by each
output's range, following Cornish et al.; on that basis the length error is well inside their
~0.1% and the moment arm is marginally outside their <0.4%, which is consistent with this being
a 23-DOF model sampled at 15 000 poses against their lower-limb models.

### The degenerate-pose caveat (why `max` is large and should stay large)

Uniform Latin-hypercube sampling over 23 independent wrist/finger coordinates inevitably
produces **anatomically impossible hand postures** — e.g. the index MCP hyperextended while the
PIP is flexed and abducted to its limit — and OpenSim's tendon path over the carpal wrap
surfaces degenerates there, returning musculotendon lengths up to **2.5× the muscle's median**
(FDPI ranges 338–926 mm about a 377 mm median). Those samples are ~0.2% of the dataset.

They are the reason the reported `max` error is hundreds of millimetres while p95 is small: the
surrogate deliberately does **not** follow the degenerate excursions. That is the desired
behaviour — the poses cannot be reached by a hand — so `max` is not a meaningful accuracy figure
for this model; use median / p95.

### Why the training objective had to change

Under a plain MSE those ~0.2% of entries carried **93.7%** of the total squared error, and they
inflated the per-muscle `std` used to normalise the loss by ~4× (FDPI 61.7 mm against 15.9 mm
without them). The network therefore spent its capacity on unreachable poses and under-fit the
usable range. Two facts established this rather than the initially-assumed undersampling:

- rebuilding at **5× the poses** (3 000 → 15 000) left FDPI/ECRL untouched and made `max` *worse*
  (uniform sampling adds proportionally more degenerate poses);
- the fix — robust scaling + Huber, discarding no data — improved them by more than an order of
  magnitude at identical sample count:

| muscle | before (MSE) | after (robust) |
|---|---|---|
| FDPI median error | 12.3 mm | **0.68 mm** |
| ECRL median error | 10.3 mm | **0.38 mm** |

(An earlier note in this file attributed the error to a constant bias from undersampling. That
was measured on a single default-slice sweep and is **withdrawn**: over the full held-out set the
signed mean error was only +1.1 mm, i.e. the error was pose-dependent, not an offset.)
