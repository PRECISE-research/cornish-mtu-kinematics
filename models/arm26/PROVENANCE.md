# arm26, provenance and structure

OpenSim's distributed two-degree-of-freedom arm model. Model files are not committed; this
file plus the checksum below are the record.

## Source

| | |
|---|---|
| File | `arm26.osim` |
| SHA-256 | `e2224d0044eb393b05d64926c3fa1682c451a9adc7f510e5517ef9958d3d41b9` |
| Distribution | Shipped with OpenSim as an example model |
| Read with | OpenSim `4.5.2` via `pyopensim` (auto-upgraded from file format `40000` on load) |

> **Citation:** the model is the OpenSim project's; cite it per their instructions. This
> bundle records only the geometry and parameters cornish-mtu consumes.

## Structure, as measured

- **2 sampled coordinates**: `r_shoulder_elev`, `r_elbow_flex`.
- **6 `Thelen2003Muscle` actuators**: `TRIlong`, `TRIlat`, `TRImed`, `BIClong`,
  `BICshort`, `BRA`. Each spans 1–2 coordinates.
- **3 scaled segments**: `base`, `r_humerus`, `r_ulna_radius_hand`, isotropic (the model
  has no pelvis, so the per-axis treatment rajagopal2016 uses does not apply).
- Wrap objects: **2 `WrapCylinder`** (`TRI`, `TRIlongglen`) and **2 `WrapEllipsoid`**
  (`TRIlonghh`, `BIClonghh`). Per muscle: `TRIlong` uses all three of
  cylinder/ellipsoid/cylinder, `TRIlat`, `TRImed` and `BRA` use the `TRI` cylinder,
  `BIClong` uses only the `BIClonghh` ellipsoid, and `BICshort` wraps nothing.

This is the smallest bundle in the package and it earns its place two ways: it is the only
one carrying an **ellipsoid-only** muscle path, and it is small enough that the default
tier already meets the real-time latency budget (see `NOTES.md`).

## Sampling

100,000 samples: 400 poses × 250 scaled models, Latin hypercube over the two coordinates
and the three scale factors (sampled range 0.850–1.150), `seed = 20260721`, 15% held out.

## Line of action per (muscle, body) pair (1.3.0)

The samples' line of action was refilled per (muscle, body) pair on 2026-10-12 by re-posing
the stored rows, lengths and moment arms untouched, with OpenSim `4.5.2` (the version they
were sampled with):

```bash
cornish-mtu-sample models/arm26/arm26.osim --line-of-action-only \
    --samples models/arm26/samples.npz \
    --scaled-segments "base,r_humerus,r_ulna_radius_hand"
cornish-mtu-add-model --osim models/arm26/arm26.osim --name arm26 \
    --samples models/arm26/samples.npz --loa-only \
    --scaled-segments "base,r_humerus,r_ulna_radius_hand"
```

15 pairs over 6 muscles, 11 of them unit vectors (path ends). Re-posed lengths agreed with
the stored ones to 4.2e-3 mm; diverged: 1 entry (`TRIlong`, whose ellipsoid wrap re-solved
14 mm away), stored as NaN. The last-body pairs agreed with the old per-muscle line of
action to 8.0e-6.

`TRIlong`'s path comes back to `base` at 26 poses, so that pair is a resultant.

## Line of action per (muscle, joint) (1.4.0)

The samples gained the line of action per (muscle, joint) crossing on 2026-10-13 -- for
each joint a muscle crosses, the net force its path applies below the joint per unit
tension, in the joint's child frame -- by rotating the stored pairs on the posed unscaled
model, no path re-solved, with OpenSim `4.5.2`; then only the crossings were trained,
beside a frozen copy of the 1.3.0 pair network, with the scaled segments it was sampled
with:

```bash
cornish-mtu-sample models/arm26/arm26.osim --joints-only \
    --samples models/arm26/samples.npz --jobs 4 \
    --scaled-segments "base,r_humerus,r_ulna_radius_hand"
cornish-mtu-add-model --osim models/arm26/arm26.osim --name arm26 \
    --samples models/arm26/samples.npz --loa-joints-only \
    --scaled-segments "base,r_humerus,r_ulna_radius_hand"
```

9 crossings over 2 joints (`r_shoulder` 3, `r_elbow` 6). 6 touch only the joint's child
below it and are that pair; 3 are learned, 2 of them unit vectors. Resultants: learned,
`TRIlong` across `r_shoulder`. Held to a full path solve on the scaled model (600
learned-crossing values over 8 anthropometries): 1.0e-07 at worst. 18 learned entries are
NaN, where a pair of the same muscle has no value. The pair outputs are `torch.equal` to
1.3.0's on every sample, and the per-pair metrics, recomputed, equal the card's bit for
bit. Held out, the learned unit crossings' median is 0.171 deg (p95 3.053), against the
unit pairs' 0.089 deg. That is 1.9x, past the 1.5x at which giving the learned crossings
more than one sub-network per group would be the next thing to measure.
