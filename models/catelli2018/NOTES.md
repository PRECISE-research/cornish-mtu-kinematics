### The only two muscles that wrap an ellipsoid are the only two OpenSim cannot differentiate

9,468 of this model's moment-arm targets are non-finite — 0.0090% of the spanned entries.
Every one belongs to `glmax2_r` or `glmax2_l`, and their lengths are valid at every
affected pose. The failure is in the derivative only.

The model carries exactly two `WrapEllipsoid` surfaces, `Gmax2_at_pelvis_r` and
`Gmax2_at_pelvis_l`, and exactly two muscles use one:

| muscle | wrap object | type | non-finite moment arms |
|---|---|---|---|
| `glmax1_r/l` | `Gmax1_at_pelvis_r/l` | cylinder | 0 |
| `glmax2_r/l` | `Gmax2_at_pelvis_r/l` | **ellipsoid** | 3,702 / 5,766 |
| `glmax3_r/l` | `Gmax3_at_pelvis_r/l` | cylinder | 0 |

The set of muscles whose only wrap surface is an ellipsoid and the set of muscles with a
failing moment-arm solve are, in this model, the same set. Three compartments of one
muscle, attached to the same two bones over the same coordinates, differing only in the
surface their path is routed over: the two on cylinders are clean, the one on an ellipsoid
is not.

`arm26`'s `NOTES.md` records the same pattern and declines to draw the conclusion, because
its `TRIlong` wraps an ellipsoid *plus two cylinders* and is clean. This bundle is
consistent with the narrower reading that survives that objection: a path whose **only**
wrap surface is an ellipsoid is the one that fails. Two models is still not a proof, and
the mechanism is OpenSim's, not this package's — but it is the same finding twice, in
models that share no geometry.

**The rate rises with how far the anthropometry is scaled.** Widening the sampled range to
0.80–1.25 gave a direct measurement of that, because the same model is now sampled on both
sides of the old 0.85–1.15 boundary. For `glmax2_l`, over 240,000 poses on each side:

| anthropometry | poses | failure rate |
|---|---|---|
| within ±15% of the generic model (the 1.2.0 range) | 240,000 | 0.264% |
| beyond ±15% | 240,000 | **0.537%** |

Twice the failure rate outside the old range. Within a side the failures are still
scattered across the whole pose range rather than clustered at extreme joint angles, so
this reads as a solver whose convergence degrades as the surface it is solving against is
deformed further from the geometry it was authored for — not as a pose-dependent
degeneracy.

The samples are **kept, not repaired**, as `arm26`'s are: a wrap solve that fails is a
fact about the model. Training and every reported metric exclude non-finite targets and
report how many were excluded.

### The `torso` factor moves nothing, and is kept anyway

Scaling `torso` by 1.15 changes no muscle length in this model by more than 0.000 mm: no
lower-limb muscle attaches to the trunk, and the trunk sits distal to nothing that does.
The factor is nonetheless retained, so the 16 scale inputs are the package's
`DEFAULT_SCALED_SEGMENTS` taken unmodified and this bundle's anthropometry is
index-for-index comparable with `rajagopal2016`'s.

That is not special to this model: `rajagopal2016`'s `torso` factor is inert by the same
measurement, for the same reason. `gait2392` is where the factor earns its place — it
carries `ercspn`, `intobl` and `extobl` on the torso.

The surrogate learns to ignore the input. It is recorded here so that a reader who finds
`torso` in `scale_segment_names` and expects it to do something is not left to discover
this by experiment.

### Everything else is the package default

Unlike `laiuhlrich2022_acl`, this model needed no scale grouping. It has the standard
Rajagopal body set, every segment in `DEFAULT_SCALED_SEGMENTS` exists in it, and each
factor was checked against the muscles attached to it before sampling — `tibia_r` moves
`soleus_r` by +45.9 mm at a 1.15 draw, `femur_r` moves `recfem_r` by +64.0 mm, `pelvis`
moves `glmax1_r` by +19.9 mm. The `--scaled-segments` flag was not used.

The scale RANGE is not the default: this bundle samples **0.80–1.25** where every other
scaled bundle samples the package default of 0.85–1.15. See the section below.

MTP is locked in this model, so it is not sampled; `gait2392` and `laiuhlrich2022_acl`
both sample it. That is the only structural difference in the coordinate set against
`rajagopal2016`, which additionally does not sample subtalar.

### Retrained over 0.80–1.25, and what that cost

This bundle was first built (1.2.0) over the package default anthropometric range,
0.85–1.15. It is now sampled over **0.80–1.25**, to serve subjects further from the
generic model than that default reaches.

The 1.2.0 dataset was **kept rather than discarded**: its 240,000 rows are 600 draws that
all lie inside the wider range, so they remain valid samples of it. 240,000 further rows
were drawn over the full 0.80–1.25 and merged, giving **480,000 rows over 12,000 distinct
poses and 1,200 anthropometries** — denser in the middle, where subjects actually cluster,
and covering the extremes.

The obvious worry with widening a range is that accuracy in the common middle is traded
away for reach at the edges. Measured, it was not. %MFE normalises by each output's
peak-to-peak span, and a wider scale range widens that span, so the percentage improves
partly for free and the 1.2.0 and 1.2.1 figures are not directly comparable. The
comparison that *is* controlled uses the **5,285 rows held out by both models** — rows
neither network trained on, all within 1.2.0's own 0.85–1.15 domain:

| | length MFE | length p95 | moment arm MFE | moment arm p95 |
|---|---|---|---|---|
| 1.2.0, trained on 0.85–1.15 | 0.0487 mm | 1.2644 mm | 0.0602 mm | 0.8645 mm |
| 1.2.1, trained on 0.80–1.25 | 0.0362 mm | 1.2693 mm | 0.0430 mm | 0.7418 mm |
| change | **−25.7%** | +0.4% | **−28.6%** | −14.2% |

Median error fell by about a quarter in the range the older model was built for, and the
length tail is unchanged. The wider range cost nothing here; the doubled dataset paid for
it. That is a statement about this retrain, not a general law — it holds because the old
samples were kept, so the middle got denser at the same time the edges were reached.

### Three tiers

All three are inside the Cornish et al. reference. Measured on the full 72,000-sample
held-out split; latency is one pose on one pinned core:

| tier | length %MFE | moment arm %MFE | % of moment-arm budget | C++/Eigen |
|---|---|---|---|---|
| `accurate` | 0.0189 | 0.0714 | 29% | 0.309 ms |
| `fast` | 0.0251 | 0.1093 | 44% | 0.096 ms |
| `extreme` | 0.0494 | 0.2017 | 81% | 0.033 ms |

At 1.2.0 this bundle's `extreme` spent 98% of the moment-arm budget and was the thinnest
margin in the package. It is now 81%, behind `arms_wrist_hand` (96%) and
`laiuhlrich2022_acl` (97%).

The same caveat still applies, and is still worth stating. %MFE divides by a peak-to-peak
range that the anatomically impossible poses in a Latin hypercube stretch — a median
**1.292×** a robust 0.5–99.5 percentile range here, up from 1.225× at 1.2.0 because a
wider scale range produces more degenerate scaled models. Recomputed against the robust
range:

| tier | %MFE (peak-to-peak, as reported) | %MFE (robust range) |
|---|---|---|
| `accurate` | 0.0714 | 0.0993 |
| `fast` | 0.1093 | 0.1518 |
| `extreme` | 0.2017 | 0.2805 |

`extreme` reads 112% of budget on the robust denominator, against 127% at 1.2.0 — still
outside the reference on the stricter measure, but by less, and no longer the widest gap
in the package (`arms_wrist_hand` is 122%).

`fast` at 0.096 ms is inside a 0.1 ms real-time budget, which `laiuhlrich2022_acl`'s
0.109 ms is not: 12 sampled coordinates against 22 buys a narrower input layer.
