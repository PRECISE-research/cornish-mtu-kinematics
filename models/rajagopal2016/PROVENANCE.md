# Rajagopal et al. (2016) full-body model

Model files are not committed; `cornish-mtu-fetch-model` re-fetches them and verifies the
checksum below.

## Source

| | |
|---|---|
| File | `Rajagopal2016.osim` |
| SHA-256 | `3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4` |
| Origin | `opensim-org/opensim-models`, `Models/Rajagopal/`, ref `master`, fetched 2026-07-21 |
| Upstream | https://simtk.org/projects/full_body |
| Paper | Rajagopal A, Dembia CL, DeMers MS, Delp DD, Hicks JL, Delp SL (2016), *IEEE TBME* 63(10):2068-2079, doi:10.1109/TBME.2016.2586891 |
| Read with | OpenSim `4.5.2-2025-06-25-ee2f2a2`, via `pyopensim` |

Differences from the SimTK distribution, per the upstream README: the XML is updated to
the OpenSim 4.5 format, and `fiber_damping` is set to 0.1 on all
`Millard2012EquilibriumMuscle`. The second is a contraction-dynamics parameter and does
not affect this package, which takes only path geometry; it is recorded as provenance.

Not used: `RajagopalLaiUhlrich2023.osim` in the same directory, which adds Lai et al.
(2017) high-flexion knee changes and Uhlrich et al. (2022) passive curves. A different
model, and a candidate for a separate bundle.

## What the surrogate samples

80 `Millard2012EquilibriumMuscle` paths over **10 lower-limb coordinates**. The upper body
is driven by 17 `CoordinateActuator`s rather than muscles and is not sampled.

The model defines 39 coordinates. Two are constraint-dependent patella coordinates
(39 - 2 = the paper's 37 DOF), and the distributed file **locks eight by default**:

    subtalar_angle_r/l   mtp_angle_r/l   wrist_flex_r/l   wrist_dev_r/l

leaving 29 independent. Locked and constraint-driven coordinates are excluded from
sampling, as are coordinates no muscle spans.

### The knee is coupled in two stages

```
walker_knee_r/l        driven by: knee_angle_r/l
    rotation2, rotation3, translation1, translation2   <- knee_angle via SimmSpline

knee_angle_r  --[CoordinateCouplerConstraint]-->  knee_angle_r_beta

patellofemoral_r/l     driven by: knee_angle_r/l_beta
    rotation1, translation1, translation2              <- knee_angle_beta via SimmSpline
```

`knee_angle` is therefore the only independent coordinate of the group, and
`knee_angle_*_beta` carries a nominal range of +/-99999.9 because it is constraint-driven;
neither is treated as an independent range when sampling poses.

### Path geometry

| | |
|---|---|
| muscles with wrapping | 42 / 80 |
| wrap objects | 46, all `WrapCylinder` |
| path points | 288, all plain `PathPoint` |

No `WrapSphere`, `WrapEllipsoid` or `WrapTorus`, and no `ConditionalPathPoint` or
`MovingPathPoint` anywhere in the model. The only path-topology change is cylinder wrap
engage and disengage, which is where the surrogate's largest residual errors sit; see the
validation report.

## Line of action per (muscle, body) pair (1.3.0)

The samples' line of action was refilled per (muscle, body) pair on 2026-10-12 by re-posing
the stored rows, lengths and moment arms untouched, with OpenSim `4.5.2` (the version they
were sampled with):

```bash
cornish-mtu-sample models/rajagopal2016/Rajagopal2016.osim --line-of-action-only \
    --samples models/rajagopal2016/samples.npz
cornish-mtu-add-model --osim models/rajagopal2016/Rajagopal2016.osim --name rajagopal2016 \
    --samples models/rajagopal2016/samples.npz --loa-only
```

186 pairs over 80 muscles, 154 of them unit vectors (path ends). Re-posed lengths agreed
with the stored ones to 9.2e-4 mm; diverged: none. The last-body pairs agreed with the old
per-muscle line of action to 1.8e-5.

`glmax1_r`, `glmax2_r` and `glmax1_l` run pelvis → femur, back over the `Gmax*_at_pelvis`
wrap cylinders on the pelvis, then to the femur insertion; at the poses where that wrap
engages (145, 2 and 106 of 240,000), both end bodies carry a resultant, so those two pairs
per muscle are learned as resultants.

## Line of action per (muscle, joint) (1.4.0)

The samples gained the line of action per (muscle, joint) crossing on 2026-10-13 -- for
each joint a muscle crosses, the net force its path applies below the joint per unit
tension, in the joint's child frame -- by rotating the stored pairs on the posed unscaled
model, no path re-solved, with OpenSim `4.5.2`; then only the crossings were trained,
beside a frozen copy of the 1.3.0 pair network. Default scaled segments, as sampled:

```bash
cornish-mtu-sample models/rajagopal2016/Rajagopal2016.osim --joints-only \
    --samples models/rajagopal2016/samples.npz --jobs 8
cornish-mtu-add-model --osim models/rajagopal2016/Rajagopal2016.osim --name rajagopal2016 \
    --samples models/rajagopal2016/samples.npz --loa-joints-only
```

136 crossings over 12 joints (per leg: hip 25, knee 13, patellofemoral 4, ankle 11,
subtalar 11, mtp 4). 88 touch only the joint's child below it and are that pair; the 48
learned ones are all unit vectors. The resultants are pairs: the four quadriceps' patella
pairs per leg, and `glmax1_r`, `glmax2_r`, `glmax1_l`'s femur pairs across the hip. Held to
a full path solve on the scaled model at 200 rows over 8 anthropometries: 8.7e-8 at worst.
The pair outputs are `torch.equal` to 1.3.0's on every sample, and the per-pair metrics,
recomputed, equal the card's bit for bit.
