# gait2392, provenance and structure

OpenSim's standard 23-degree-of-freedom gait model. Model files are not committed; this
file plus the checksum below are the record.

## Source

| | |
|---|---|
| File | `gait2392.osim` |
| SHA-256 | `9c28e8043cde59bb1354342d6f3ce0ca6a0ea416f08695c0db5387e46a8d464c` |
| Distribution | Shipped with OpenSim (`gait2392_simbody`) |
| Read with | OpenSim `4.5.2` via `pyopensim` |

> **Citation:** Delp et al. (1990) and Anderson & Pandy (1999, 2001), per the OpenSim
> project's own documentation for this model. This bundle records only the geometry and
> parameters cornish-mtu consumes.

## Structure, as measured

- **12 bodies**: pelvis, and per side femur, tibia, talus, calcaneus and toes, plus torso.
- **23 coordinates**, none locked and no `CoordinateCouplerConstraint`s. Six are the
  pelvis's free-body degrees of freedom (`pelvis_tilt/list/rotation/tx/ty/tz`), which no
  muscle spans and which are therefore dropped from the surrogate's inputs, leaving
  **17 sampled coordinates**: hip flexion/adduction/rotation, knee, ankle, subtalar and
  MTP per side, and lumbar extension/bending/rotation.
- **92 `Millard2012EquilibriumMuscle`** actuators, each spanning 1–4 coordinates (mean 2.8).
- Path points: **288 fixed `PathPoint`, 26 `ConditionalPathPoint`, 8 `MovingPathPoint`**.
- Wrap objects: **none**.

The via-points are concentrated at one joint. All 8 moving points and 22 of the 26
conditional points are driven by `knee_angle` (11 conditional per side, plus 4 per side
moving); the remaining 4 are driven by `hip_flexion` (2 per side, on `psoas` and
`iliacus`). The muscles carrying them are the vasti, `rect_fem`, both gastrocnemii,
`grac`, `semimem`, `semiten`, `psoas` and `iliacus`.

The last two lines are why this model is in the package. Every other bundle routes muscle
paths over wrap surfaces; this one has no wrap objects at all and instead switches path
topology at coordinate thresholds. It is the only bundle exercising conditional and moving
via-points, and the surrogate handles them the same way it handles wrapping: OpenSim
resolves the path at sampling time and the network learns the resulting map. See
`NOTES.md`.

## Scaling

**14 factors over 12 bodies.** The pelvis takes three (`pelvis_x`, `pelvis_y`, `pelvis_z`)
for the same reason as `rajagopal2016`: its width, height and depth vary independently
between people. The remaining eleven bodies take one isotropic factor each. The torso is
scaled; the six pelvis free-body coordinates are not sampled but the pelvis *body* is
scaled, since it carries muscle attachments.

## Sampling

120,000 samples: 400 poses × 300 scaled models, Latin hypercube over the 17 coordinates
and the 14 scale factors.

## Line of action per (muscle, body) pair (1.3.0)

The samples' line of action was refilled per (muscle, body) pair on 2026-10-12 by re-posing
the stored rows, lengths and moment arms untouched, with OpenSim `4.5.2` (the version they
were sampled with):

```bash
cornish-mtu-sample models/gait2392/gait2392.osim --line-of-action-only \
    --samples models/gait2392/samples.npz
cornish-mtu-add-model --osim models/gait2392/gait2392.osim --name gait2392 \
    --samples models/gait2392/samples.npz --loa-only
```

198 pairs over 92 muscles, 184 of them unit vectors (path ends). Re-posed lengths agreed
with the stored ones to 6.2e-5 mm; diverged: none. The last-body pairs agreed with the old
per-muscle line of action to 7.9e-6.
