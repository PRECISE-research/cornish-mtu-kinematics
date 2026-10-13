# catelli2018, provenance and structure

A Rajagopal2016/LaiArnold2017-lineage full-body model with reworked wrapping surfaces,
customised for movements that reach deep hip flexion — squatting, in the source paper.
The model file is committed beside this one, as `laiuhlrich2022_acl`'s is: it is a local
variant, not something `cornish-mtu-fetch-model` can reach, so the checksum alone would
leave the bundle impossible to re-sample or re-audit.

## Source

| | |
|---|---|
| File | `Catelli-V3.0.osim_tda_qas_biospine.osim` (committed) |
| SHA-256 | `261b1ebbbe48af3048d7d9174fac00eb649b5c806c317c37b1dfb920646f48e0` |
| Size | 771,835 bytes |
| Model name | `Catelli_high_hip_flexion` |
| Format | OpenSim document version 30000; upgraded to the 4.x schema on load |
| Distribution | Local; supplied for this bundle, not fetchable |
| Read with | OpenSim `4.5.2` via `pyopensim` |

> **Citation:** the model's publications field names Catelli, D.S.; Wesseling, M.;
> Jonkers, I.; Lamontagne, M. *A Musculoskeletal Model Customized for Squatting Task*,
> Computer Methods in Biomechanics and Biomedical Engineering (2018). Its credits field
> reads "Rajagopal2016 LaiArnold2017 Model w/ updated wrapping surfaces, modified for
> movements involving high hip flexion". This bundle records only the geometry and
> parameters cornish-mtu consumes.

The filename carries `tda_qas_biospine`, which does not correspond to anything in the
model's structure: there is no separate spine chain, the trunk is a single `torso` body
on three lumbar coordinates, exactly as in `rajagopal2016`. The checksum above, not the
filename, identifies what was sampled.

## Structure, as measured

- **22 bodies.** Pelvis, and per side femur, tibia, patella, talus, calcaneus and toes;
  torso; and per side humerus, ulna, radius and hand. The standard Rajagopal body set —
  no auxiliary bodies.
- **39 coordinates, 6 of them locked** (`mtp_angle_r/l`, `wrist_flex_r/l`,
  `wrist_dev_r/l`), and two `CoordinateCouplerConstraint`s driving
  `knee_angle_r/l_beta`, which also carry ±99999.9 sentinel ranges. The planner drops the
  beta coordinates as constraint-dependent rather than sampling poses OpenSim could not
  reach.
- **80 `Millard2012EquilibriumMuscle`** actuators, all lower limb, 40 per side. Muscle
  paths touch `pelvis`, `femur`, `tibia`, `patella`, `calcn` and `toes`. Nothing reaches
  the torso, the arms or the head, so those coordinates are dropped.
- **288 fixed `PathPoint`; no `ConditionalPathPoint` and no `MovingPathPoint`.** Path
  topology is fixed; every path deviation comes from wrapping.
- **51 wrap objects: 49 `WrapCylinder` and 2 `WrapEllipsoid`**, used by **68** `PathWrap`
  entries — the densest wrapping of any bundle in the package (`laiuhlrich2022_acl`, the
  next closest, has 45 objects and 46 uses). That density is the point of the model: the
  reworked surfaces are what keep muscle paths well behaved through deep hip flexion.
- **17 `CoordinateActuator`s**, torque-driving the trunk and arms. They carry no path and
  are not part of the surrogate.

**12 sampled coordinates:** hip flexion/adduction/rotation, knee, ankle and subtalar, per
side. MTP is locked in this model, so unlike `gait2392` and `laiuhlrich2022_acl` it is not
sampled. Muscles span 1–4 of the twelve, mean 2.8, giving 10 muscle groups.

Coordinate ranges are the Rajagopal ones except at the ankle, which this model narrows to
±0.6981 rad (±40°) from the ±1.309/0.785 of `laiuhlrich2022_acl`. The knee starts at 0
rather than allowing slight hyperextension.

## Scaling

**16 factors over 14 bodies**, the package default (`DEFAULT_SCALED_SEGMENTS`) taken
unmodified — every segment it names exists in this model. The scale RANGE is not the
default: this bundle samples **0.80–1.25**, where the package default and every other
scaled bundle use 0.85–1.15. The pelvis takes three
(`pelvis_x`, `pelvis_y`, `pelvis_z`) for the same reason as `rajagopal2016` and
`gait2392`; the rest are isotropic, one per body.

Each factor was checked against the muscles attached to it before sampling, at a 1.15
draw: `tibia_r` moves `soleus_r` by +45.9 mm, `femur_r` moves `recfem_r` by +64.0 mm,
`pelvis` moves `glmax1_r` by +19.9 mm, `toes_r` moves `edl_r` by +7.3 mm and `patella_r`
moves `vasmed_r` by +1.2 mm. The one exception is `torso`, which moves nothing; see
`NOTES.md`.

## Sampling

480,000 samples over **12,000 distinct poses and 1,200 scaled models**, Latin hypercube
over the 12 coordinates and the 16 scale factors, scale factors spanning **0.80–1.25**.

The file is the merge of two draws, in this order:

| rows | scale range | scale draws | seeds | built for |
|---|---|---|---|---|
| 240,000 | 0.85–1.15 | 600 | `20260721 + 1000k`, k = 0–14 | 1.2.0 |
| 240,000 | 0.80–1.25 | 600 | `20280721 + 1000k`, k = 0–14 | 1.2.1 |

Each draw is 15 independent shards of 400 poses × 40 scaled models, merged — the same
construction as `rajagopal2016` and `laiuhlrich2022_acl`, whose datasets are also merges.
The 1.2.0 draw was retained rather than discarded when the range widened: its rows all lie
inside 0.80–1.25 and remain valid samples of it, so the merged set is denser in the middle
of the range than at its edges. `NOTES.md` measures what that was worth.

Seeds are spaced so the two draws share neither a pose nor an anthropometry: `sample()`
consumes `seed`, `seed+1` and `seed+2`, and the merge asserts that the unique-pose counts
of the parts add up to the unique-pose count of the whole.

## Line of action per (muscle, body) pair (1.3.0)

The samples' line of action was refilled per (muscle, body) pair on 2026-10-12 by re-posing
the stored rows, lengths and moment arms untouched, with OpenSim `4.5.2` (the version they
were sampled with):

```bash
cornish-mtu-sample models/catelli2018/Catelli-V3.0.osim_tda_qas_biospine.osim --line-of-action-only \
    --samples models/catelli2018/samples.npz
cornish-mtu-add-model --osim models/catelli2018/Catelli-V3.0.osim_tda_qas_biospine.osim --name catelli2018 \
    --samples models/catelli2018/samples.npz --loa-only
```

186 pairs over 80 muscles, 152 of them unit vectors (path ends). Re-posed lengths agreed
with the stored ones to 5.8e-3 mm; diverged: none. The last-body pairs agreed with the old
per-muscle line of action to 2.7e-4 at worst, 1.3e-6 at the 99.99th percentile (76
muscles).

`glmax1` and `glmax2` come back to the pelvis as in Rajagopal2016. The 66 line-of-action
entries OpenSim did not supply are `glmax2`'s ellipsoid-wrap failures, which the
per-muscle scan had stored as zero vectors.

## Line of action per (muscle, joint) (1.4.0)

The samples gained the line of action per (muscle, joint) crossing on 2026-10-13 -- for
each joint a muscle crosses, the net force its path applies below the joint per unit
tension, in the joint's child frame -- by rotating the stored pairs on the posed unscaled
model, no path re-solved, with OpenSim `4.5.2`; then only the crossings were trained,
beside a frozen copy of the 1.3.0 pair network. Default scaled segments, as sampled:

```bash
cornish-mtu-sample models/catelli2018/Catelli-V3.0.osim_tda_qas_biospine.osim --joints-only \
    --samples models/catelli2018/samples.npz --jobs 4
cornish-mtu-add-model --osim models/catelli2018/Catelli-V3.0.osim_tda_qas_biospine.osim --name catelli2018 \
    --samples models/catelli2018/samples.npz --loa-joints-only
```

136 crossings over 12 joints (`hip_r` 25, `walker_knee_r` 13, `ankle_r` 11, `subtalar_r`
11, `mtp_r` 4, `patellofemoral_r` 4, `hip_l` 25, `walker_knee_l` 13, `ankle_l` 11,
`subtalar_l` 11, `mtp_l` 4, `patellofemoral_l` 4). 88 touch only the joint's child below
it and are that pair; 48 are learned, all unit vectors. Resultants: served by a pair,
`glmax1_r` across `hip_r`, `glmax2_r` across `hip_r`, `recfem_r` across
`patellofemoral_r`, `vasint_r` across `patellofemoral_r`, `vaslat_r` across
`patellofemoral_r`, `vasmed_r` across `patellofemoral_r`, `glmax1_l` across `hip_l`,
`glmax2_l` across `hip_l`, `recfem_l` across `patellofemoral_l`, `vasint_l` across
`patellofemoral_l`, `vaslat_l` across `patellofemoral_l`, `vasmed_l` across
`patellofemoral_l`. Held to a full path solve on the scaled model (9,600 learned-crossing
values over 8 anthropometries): 9.3e-08 at worst. The pair outputs are `torch.equal` to
1.3.0's on every sample, and the per-pair metrics, recomputed, equal the card's bit for
bit. Held out, the learned unit crossings' median is 0.007 deg (p95 0.173), against the
unit pairs' 0.050 deg.
