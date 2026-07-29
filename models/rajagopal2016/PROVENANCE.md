# Rajagopal et al. (2016) full-body model — provenance and structure

Target model for Phase 0.5 (decision D8). Model files are **not committed**;
`cornish-mtu-fetch-model` re-fetches them and verifies the checksum below.

## Source

| | |
|---|---|
| File | `Rajagopal2016.osim` |
| SHA-256 | `3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4` |
| Origin | `opensim-org/opensim-models`, `Models/Rajagopal/`, ref `master`, fetched 2026-07-21 |
| Upstream | https://simtk.org/projects/full_body |
| Paper | Rajagopal A, Dembia CL, DeMers MS, Delp DD, Hicks JL, Delp SL (2016), *IEEE TBME* 63(10):2068–2079, doi:10.1109/TBME.2016.2586891 |
| Read with | OpenSim `4.5.2-2025-06-25-ee2f2a2` (build 2025-10-23), via `pyopensim` |
| File format | `40000`; OpenSim auto-upgrades on load (logged as "Updating Model file from 40000 to latest format") |

**Modifications from the original SimTK distribution**, per the upstream README:
XML updated to the OpenSim 4.5 format, and `fiber_damping` set to 0.1 on all
`Millard2012EquilibriumMuscle` (Millard et al. 2013). The second is a *muscle
dynamics* parameter and is therefore **irrelevant to this platform** — per D8 we
take geometry and static parameters only, and `ceinms-nn` owns contraction
dynamics. Recorded because provenance, not because it is used.

Not chosen: `RajagopalLaiUhlrich2023.osim`, in the same directory, which adds
Lai et al. (2017) high-flexion knee changes and Uhlrich et al. (2022) calibrated
passive curves. A candidate for later, but a different model.

## Structure, as measured from the file

| quantity | value |
|---|---|
| bodies | 22 |
| joints | 22 — 10 `CustomJoint`, 10 `PinJoint`, 2 `UniversalJoint` |
| coordinates | 39 (multibody system: 39 q, 39 u) |
| locked coordinates | 8 |
| coupler constraints | 2 |
| muscles | 80 `Millard2012EquilibriumMuscle` |
| torque actuators | 17 `CoordinateActuator` |
| markers | 66 |
| total mass | 75.3370 kg |

### The "37 DOF" in the paper is not the coordinate count

39 coordinates − 2 constraint-dependent patella coordinates = **37**, which is
the paper's figure. But the distributed file additionally **locks 8 coordinates**
by default:

    subtalar_angle_r/l   mtp_angle_r/l   wrist_flex_r/l   wrist_dev_r/l

so **as shipped the model has 29 independent DOF**, not 37. Group A5 ("locked
coordinates stay locked") must reproduce this exactly; silently freeing the
subtalar or mtp joints changes ankle and foot behaviour and would corrupt any
GRF-dependent validation.

### Coupled coordinates — broader than D8 assumed

D8 named the patellofemoral joint as the primary Group A4 / R6 target. Measured,
**`walker_knee` is the larger coupling**, and the patella is a *two-stage* chain:

```
walker_knee_r/l        own coord: knee_angle_r/l
    rotation2      <- knee_angle   via SimmSpline
    rotation3      <- knee_angle   via SimmSpline
    translation1   <- knee_angle   via SimmSpline
    translation2   <- knee_angle   via SimmSpline      (4 coupled axes)

knee_angle_r  --[CoordinateCouplerConstraint: patellofemoral_knee_angle_r_con]-->
knee_angle_r_beta

patellofemoral_r/l     own coord: knee_angle_r/l_beta
    rotation1      <- knee_angle_beta   via SimmSpline
    translation1   <- knee_angle_beta   via SimmSpline
    translation2   <- knee_angle_beta   via SimmSpline (3 coupled axes)
```

So converting the knee needs **both** mechanisms: `SpatialTransform` functions
*and* an explicit `CoordinateCouplerConstraint`. `knee_angle_*_beta` carries a
nominal range of ±99999.9 because it is constraint-driven, not independently
actuated — do not treat that as a real ROM when sampling poses.

### Path geometry — simpler than the plan feared

| | |
|---|---|
| muscles with wrapping | 42 / 80 |
| wrap objects | 46, **all `WrapCylinder`** |
| path points | 288, **all plain `PathPoint`** |

No `WrapSphere`, `WrapEllipsoid` or `WrapTorus`; and **no `ConditionalPathPoint`
or `MovingPathPoint` anywhere in the model**. This materially de-risks Section
2.4.9 and test K1: there are no via-point activation events to reproduce, so the
only path topology change is cylinder wrap engage/disengage (K2). The surrogate
still needs dense sampling near wrap transitions, but not near via-point
switches, because there are none.

## Scope

Per D8, this platform takes from the model **only**:

- bodies, joints, frames, inertia (Group A, D)
- `GeometryPath` — path points and wrap cylinders — to generate `lmt`, `r`,
  `mLOA` training data for the Cornish surrogate (Groups B, C)
- static MTU parameters (`F_max`, `l_opt`, tendon slack length, pennation,
  `v_max`) as numbers to carry across
- the marker set (Group F)

It does **not** take OpenSim's muscle contraction dynamics. `ceinms-nn` is the
dynamics source of truth (Golden Rule 6).

## Upper body is out of scope for the surrogate

The 17 `CoordinateActuator`s drive head/torso and both arms; those segments are
not muscle-driven in this model. They are in scope for skeleton conversion
(Groups A/D) and out of scope for Groups B/C.
