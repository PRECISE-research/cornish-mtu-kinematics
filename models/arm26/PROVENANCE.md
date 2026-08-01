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
