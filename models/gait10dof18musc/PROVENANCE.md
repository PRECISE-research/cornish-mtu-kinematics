# gait10dof18musc, provenance and structure

OpenSim's reduced planar gait model, scaled to subject01 — ten coordinates and eighteen
muscles, the lower-limb topology of gait2392 at a fraction of the size. Model files are not
committed; this file plus the checksum below are the record.

## Source

| | |
|---|---|
| File | `gait10dof18musc_subject01.osim` |
| SHA-256 | `6b8c9773752f772c944ddc7cd42b974f1de9c7e4c4ac57aec2d736d73a23aaa9` |
| Distribution | `opensim-org/opensim-models`, `Models/Gait10dof18musc/subject01.osim`, ref `master` |
| Read with | OpenSim `4.5.2` via `pyopensim` |

> Distributed with OpenSim as a teaching and benchmarking model, already scaled to its
> subject01. This bundle records only the geometry and parameters cornish-mtu consumes.

## Structure, as measured

- **12 bodies**: pelvis, and per side femur, tibia, talus, calcaneus and toes, plus torso.
- **10 coordinates**, of which **6 are muscle-spanned and sampled**: hip flexion, knee and
  ankle per side. The pelvis's three planar degrees of freedom (`pelvis_tilt/tx/ty`) and
  `lumbar_extension` are spanned by no muscle and are dropped from the surrogate's inputs.
- **18 `Millard2012EquilibriumMuscle`** actuators.
- Path points: **48 fixed `PathPoint`, 8 `ConditionalPathPoint`, 4 `MovingPathPoint`**.
- Wrap objects: **none** — every `WrapObjectSet` and `PathWrapSet` in the file is empty.

## Training

| | |
|---|---|
| Poses | 40,000, Latin-hypercube over each sampled coordinate's range of motion |
| Anthropometric scaling | none (`--scales 1`, `--scaled-segments ""`) — trained at the source model's own dimensions |
| Split | 34,000 train / 6,000 held out (15%, seed `20260721`) |
| Network | 2×256 `silu` sub-networks per muscle group, 300 epochs |
| Tool | `cornish-mtu-add-model`, 2026-08-31 |

The exact command:

```
cornish-mtu-add-model --osim models/gait10dof18musc/gait10dof18musc_subject01.osim \
    --name gait10dof18musc --scaled-segments "" --poses 40000 --scales 1
```

## Downstream consumer

Trained for the muscle lane of **ceinms-newton** (a private PRECISE repository) (its `docs/SCOPE_muscle.md`, prerequisite U1).
That repo fetches the identical `.osim` sha-verified from the distribution above, and its
`MtuKinematics` layer refuses at load when this card's `source_sha256` does not match the
sha of the `.osim` it is about to run — the two records are cross-checked on every use, so
this bundle and that model cannot drift apart silently.

## Line of action per (muscle, body) pair (1.3.0)

The samples' line of action was refilled per (muscle, body) pair on 2026-10-12 by re-posing
the stored rows, lengths and moment arms untouched, with OpenSim `4.5.2` (the version they
were sampled with):

```bash
cornish-mtu-sample models/gait10dof18musc/gait10dof18musc_subject01.osim --line-of-action-only \
    --samples models/gait10dof18musc/samples.npz \
    --scaled-segments ""
cornish-mtu-add-model --osim models/gait10dof18musc/gait10dof18musc_subject01.osim --name gait10dof18musc \
    --samples models/gait10dof18musc/samples.npz --loa-only \
    --scaled-segments ""
```

38 pairs over 18 muscles, 36 of them unit vectors (path ends). Re-posed lengths agreed
with the stored ones to 3.5e-5 mm; diverged: none. The last-body pairs agreed with the old
per-muscle line of action to 1.9e-7.

## Line of action per (muscle, joint) (1.4.0)

The samples gained the line of action per (muscle, joint) crossing on 2026-10-13 -- for
each joint a muscle crosses, the net force its path applies below the joint per unit
tension, in the joint's child frame -- by rotating the stored pairs on the posed unscaled
model, no path re-solved, with OpenSim `4.5.2`; then only the crossings were trained,
beside a frozen copy of the 1.3.0 pair network, with the scaled segments it was sampled
with:

```bash
cornish-mtu-sample models/gait10dof18musc/gait10dof18musc_subject01.osim --joints-only \
    --samples models/gait10dof18musc/samples.npz --jobs 4 \
    --scaled-segments ""
cornish-mtu-add-model --osim models/gait10dof18musc/gait10dof18musc_subject01.osim --name gait10dof18musc \
    --samples models/gait10dof18musc/samples.npz --loa-joints-only \
    --scaled-segments ""
```

30 crossings over 8 joints (`hip_r` 4, `knee_r` 5, `ankle_r` 3, `subtalar_r` 3, `hip_l` 4,
`knee_l` 5, `ankle_l` 3, `subtalar_l` 3). 18 touch only the joint's child below it and are
that pair; 12 are learned, all unit vectors. Held to a full path solve on the scaled model
(2,400 learned-crossing values over 1 anthropometry): 5.8e-08 at worst. The pair outputs
are `torch.equal` to 1.3.0's on every sample, and the per-pair metrics, recomputed, equal
the card's bit for bit. Held out, the learned unit crossings' median is 0.023 deg (p95
0.181), against the unit pairs' 0.032 deg.
