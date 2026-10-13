# laiuhlrich2022_acl, provenance and structure

A Rajagopal2016-lineage full-body model with the Lai (2017) and Uhlrich (2022) lower-limb
muscle updates, carrying an additional six-degree-of-freedom knee chain added for
ACL-force work. The model file is committed beside this one, unlike the other bundles: it
is not distributed anywhere `cornish-mtu-fetch-model` can reach, so the checksum alone
would not let anyone re-sample or re-audit the surrogate.

## Source

| | |
|---|---|
| File | `LaiUhlrich2022.osim` (committed) |
| SHA-256 | `ef1fd0b629046d4535806e8503790f1361e1fdd36a25d4d53f5baef3dd827f67` |
| Size | 1,095,990 bytes |
| Model name | `LaiUhlrich2022_Jin_ACL_force` |
| Distribution | Local; supplied for this bundle, not fetchable |
| Read with | OpenSim `4.5.2` via `pyopensim` |

> **Citation:** the model's own credits field reads "Rajagopal et al. (2016), Lai et al.
> (2017), Uhlrich et al. (2022)"; its publications field names Rajagopal, A., Dembia,
> C.L., DeMers, M.S., Delp, D.D., Hicks, J.L., Delp, S.L. (2016) *Full-body musculoskeletal
> model for muscle-driven simulation of human gait*, IEEE TBME. This bundle records only
> the geometry and parameters cornish-mtu consumes.

**Despite the name, the file contains no ACL, ligament or contact force element.** Its
`ForceSet` holds 80 muscles and 13 `CoordinateActuator`s and nothing else. What the ACL
work contributes here is *kinematic*: the extra knee degrees of freedom described below,
which move muscle paths and are therefore part of the surrogate's input space. This is a
surrogate of the model's musculotendon **geometry**, as every bundle in this package is.

## Structure, as measured

- **35 bodies.** Pelvis, and per side femur, tibia, patella, talus, calcaneus and toes;
  head, neck, thorax and abdomen; per side clavicle, scapula, humerus, ulna, radius and
  hand; and per side the three extra shank bodies `medialTibia`, `lateralTibia` and
  `dummyTibia`.
- **86 coordinates, 31 of them locked**, and four `CoordinateCouplerConstraint`s
  (`patellofemoral_knee_angle_r/l_con`, `thoracolumbar_rotation_con`,
  `head_neck_rotation_con`). `knee_angle_r/l_beta` is driven by the patellofemoral coupler
  and carries a ±99999.9 sentinel range, so the planner drops it as constraint-dependent
  rather than sampling poses OpenSim could not reach.
- **80 `Millard2012EquilibriumMuscle`** actuators, all lower limb, 40 per side. Muscle
  paths touch only `pelvis`, `femur`, `patella`, `dummyTibia`, `calcn` and `toes`. No
  muscle reaches the trunk, the arms or the head, so those coordinates are dropped.
- **288 fixed `PathPoint`; no `ConditionalPathPoint` and no `MovingPathPoint`.** Path
  topology is fixed and every path deviation comes from wrapping.
- **45 wrap objects: 44 `WrapCylinder` and 1 `WrapEllipsoid`**, used by 46 `PathWrap`
  entries.
- **13 `CoordinateActuator`s**, torque-driving the trunk and arms. They carry no path and
  are not part of the surrogate.

### The knee chain, and why it matters here

The shank is reached through four bodies, not one:

```
femur -> tibia -> medialTibia -> lateralTibia -> dummyTibia -> talus -> calcn -> toes
         (walker_knee,   (3 pivot     (3 pivot      (6 dummy
          knee_angle)     coords)      coords)       coords)
```

**Every shank muscle path point sits on `dummyTibia`, not on `tibia`.** That is the single
fact that shapes this bundle: it decides both which coordinates are sampled and how the
model must be scaled. See `NOTES.md`.

Of the fifteen coordinates in that chain, seven per side are locked at zero and eight are
free with a ±0.1 rad range: `medialTibiaPivotPoint_add`, `lateralTibiaPivotPoint_add`,
`dummyTibiofemoral_add` and `dummyTibiofemoral_int`, on each side. They are secondary knee
kinematics — abduction/adduction and internal/external rotation of the tibia relative to
the femur — and they move muscle lengths by up to 13 mm over their range, so the planner
measures them as spanned and they are sampled.

**22 sampled coordinates:** hip flexion/adduction/rotation, knee, ankle, subtalar and MTP
per side (14), plus those eight. Muscles span 2–8 of them, mean 4.2, giving 12 muscle
groups.

## Scaling

**15 factors over 15 bodies.** The pelvis takes three (`pelvis_x`, `pelvis_y`, `pelvis_z`)
for the same reason as `rajagopal2016` and `gait2392`: width, height and depth vary
independently between people, and the pelvis carries the wrap cylinders that set the hip
muscles' moment arms. Femur, tibia, talus, calcaneus, toes and patella take one isotropic
factor each, per side.

The `tibia` factor is a **group**: it drives `tibia` and `dummyTibia` together, because the
shank's muscle attachments live on the latter. `medialTibia` and `lateralTibia` are
deliberately left unscaled, to match the scaled subject models this surrogate is built to
serve. `NOTES.md` gives the measured consequence.

There is no `torso` body in this model — the trunk is `abdomen` and `thorax` — and no
muscle spans a trunk coordinate, so the default `torso` factor is dropped rather than
retargeted.

## Sampling

240,000 samples: **400 poses × 600 scaled models**, Latin hypercube over the 22
coordinates and the 15 scale factors, scale factors drawn from 0.85–1.15.

Sampled as 15 independent shards of 400 poses × 40 scaled models, seeds `20260721 +
1000k`, then merged — the same construction as `rajagopal2016`, whose dataset is a merge
of two draws. Sharding is what buys the pose diversity: `sample()` reuses one pose set
across every anthropometry, so a single draw of this size would have covered 400 distinct
poses of a 22-dimensional space. The merged file covers **6,000**.

## Line of action per (muscle, body) pair (1.3.0)

The samples' line of action was refilled per (muscle, body) pair on 2026-10-12 by re-posing
the stored rows, lengths and moment arms untouched, with OpenSim `4.5.2` (the version they
were sampled with):

```bash
cornish-mtu-sample models/laiuhlrich2022_acl/LaiUhlrich2022.osim --line-of-action-only \
    --samples models/laiuhlrich2022_acl/samples.npz \
    --scaled-segments "pelvis:xyz,femur_r,tibia_r=tibia_r+dummyTibia_r,talus_r,calcn_r,toes_r,patella_r,femur_l,tibia_l=tibia_l+dummyTibia_l,talus_l,calcn_l,toes_l,patella_l"
cornish-mtu-add-model --osim models/laiuhlrich2022_acl/LaiUhlrich2022.osim --name laiuhlrich2022_acl \
    --samples models/laiuhlrich2022_acl/samples.npz --loa-only \
    --scaled-segments "pelvis:xyz,femur_r,tibia_r=tibia_r+dummyTibia_r,talus_r,calcn_r,toes_r,patella_r,femur_l,tibia_l=tibia_l+dummyTibia_l,talus_l,calcn_l,toes_l,patella_l"
```

194 pairs over 80 muscles, 150 of them unit vectors (path ends). Re-posed lengths agreed
with the stored ones to 1.3e-3 mm; diverged: none. The last-body pairs agreed with the old
per-muscle line of action to 2.1e-5 (73 muscles).

`semiten` and `grac` cross the `tibia` condyle wraps between two `dummyTibia` points (at
up to 11% of poses), and `glmax1`/`glmax2` come back to the pelvis as in Rajagopal2016, so
on 7 muscles an end body sometimes carries a resultant. Bodies are ordered by where the
path reaches them last, so `dummyTibia` stays these muscles' last body.

## Line of action per (muscle, joint) (1.4.0)

The samples gained the line of action per (muscle, joint) crossing on 2026-10-13 -- for
each joint a muscle crosses, the net force its path applies below the joint per unit
tension, in the joint's child frame -- by rotating the stored pairs on the posed unscaled
model, no path re-solved, with OpenSim `4.5.2`; then only the crossings were trained,
beside a frozen copy of the 1.3.0 pair network, with the scaled segments it was sampled
with:

```bash
cornish-mtu-sample models/laiuhlrich2022_acl/LaiUhlrich2022.osim --joints-only \
    --samples models/laiuhlrich2022_acl/samples.npz --jobs 4 \
    --scaled-segments "pelvis:xyz,femur_r,tibia_r=tibia_r+dummyTibia_r,talus_r,calcn_r,toes_r,patella_r,femur_l,tibia_l=tibia_l+dummyTibia_l,talus_l,calcn_l,toes_l,patella_l"
cornish-mtu-add-model --osim models/laiuhlrich2022_acl/LaiUhlrich2022.osim --name laiuhlrich2022_acl \
    --samples models/laiuhlrich2022_acl/samples.npz --loa-joints-only \
    --scaled-segments "pelvis:xyz,femur_r,tibia_r=tibia_r+dummyTibia_r,talus_r,calcn_r,toes_r,patella_r,femur_l,tibia_l=tibia_l+dummyTibia_l,talus_l,calcn_l,toes_l,patella_l"
```

214 crossings over 18 joints (`hip_r` 25, `walker_knee_r` 13, `medialTibia_r` 13,
`lateralTibia_r` 13, `dummyTibiofemoral_r` 13, `ankle_r` 11, `subtalar_r` 11, `mtp_r` 4,
`patellofemoral_r` 4, `hip_l` 25, `walker_knee_l` 13, `medialTibia_l` 13, `lateralTibia_l`
13, `dummyTibiofemoral_l` 13, `ankle_l` 11, `subtalar_l` 11, `mtp_l` 4, `patellofemoral_l`
4). 88 touch only the joint's child below it and are that pair; 126 are learned, 118 of
them unit vectors. Resultants: served by a pair, `glmax1_r` across `hip_r`, `glmax2_r`
across `hip_r`, `grac_r` across `dummyTibiofemoral_r`, `recfem_r` across
`patellofemoral_r`, `semiten_r` across `dummyTibiofemoral_r`, `vasint_r` across
`patellofemoral_r`, `vaslat_r` across `patellofemoral_r`, `vasmed_r` across
`patellofemoral_r`, `glmax1_l` across `hip_l`, `grac_l` across `dummyTibiofemoral_l`,
`recfem_l` across `patellofemoral_l`, `semiten_l` across `dummyTibiofemoral_l`, `vasint_l`
across `patellofemoral_l`, `vaslat_l` across `patellofemoral_l`, `vasmed_l` across
`patellofemoral_l`; learned, `grac_r` across `medialTibia_r`, `grac_r` across
`lateralTibia_r`, `semiten_r` across `medialTibia_r`, `semiten_r` across `lateralTibia_r`,
`grac_l` across `medialTibia_l`, `grac_l` across `lateralTibia_l`, `semiten_l` across
`medialTibia_l`, `semiten_l` across `lateralTibia_l`. Held to a full path solve on the
scaled model (25,200 learned-crossing values over 8 anthropometries): 1.1e-07 at worst.
The pair outputs are `torch.equal` to 1.3.0's on every sample, and the per-pair metrics,
recomputed, equal the card's bit for bit. Held out, the learned unit crossings' median is
0.033 deg (p95 0.191), against the unit pairs' 0.047 deg.
