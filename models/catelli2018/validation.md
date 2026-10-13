# Validation: `catelli2018`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `Catelli-V3.0.osim_tda_qas_biospine.osim` (sha256 `261b1ebbbe48…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 80 · Coordinates: 12 · Scale segments: 16

### Training data

- Samples: **480,000** total, 408,000 for training, 72,000 held out (15%, seed 20260721)
- Poses: **400** per scaled model, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **1200 scaled models**, factors spanning **0.800-1.250** over 16 factors, 3 of them per-axis
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

Most segments take one isotropic factor, applied equally to x, y and z. `pelvis` takes one factor per axis, listed separately below, because its proportions vary independently between people. The surrogate takes the factors as inputs, so a subject is represented by choosing them rather than by refitting.

| segment | scale factor: min | median | max |
|---|---|---|---|
| `pelvis_x` | 0.800 | 1.010 | 1.250 |
| `pelvis_y` | 0.800 | 1.011 | 1.249 |
| `pelvis_z` | 0.802 | 1.011 | 1.249 |
| `femur_r` | 0.800 | 1.010 | 1.249 |
| `tibia_r` | 0.800 | 1.010 | 1.250 |
| `talus_r` | 0.801 | 1.010 | 1.250 |
| `calcn_r` | 0.801 | 1.009 | 1.250 |
| `toes_r` | 0.801 | 1.011 | 1.249 |
| `patella_r` | 0.801 | 1.010 | 1.250 |
| `femur_l` | 0.801 | 1.010 | 1.250 |
| `tibia_l` | 0.801 | 1.011 | 1.250 |
| `talus_l` | 0.800 | 1.011 | 1.250 |
| `calcn_l` | 0.800 | 1.009 | 1.249 |
| `toes_l` | 0.802 | 1.011 | 1.248 |
| `patella_l` | 0.801 | 1.010 | 1.250 |
| `torso` | 0.800 | 1.009 | 1.250 |

## Speed and accuracy tiers

`load_model(name, variant=...)` selects one of these. The accuracy figures below the table are for the default tier.

| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) | C++ plain (ms) | Python fused (ms) |
|---|---|---|---|---|---|---|
| `accurate` | 256×2 | 0.0189 | 0.0714 | 0.308 ± 0.005 | 0.874 ± 0.069 | 0.663 ± 0.037 |
| `fast` | 128×2 | 0.0251 | 0.1093 | 0.096 ± 0.003 | 0.226 ± 0.009 | 0.354 ± 0.019 |
| `extreme` | 64×2 | 0.0494 | 0.2017 | 0.033 ± 0.002 | 0.076 ± 0.005 | 0.258 ± 0.017 |

Latency is one pose on a single pinned core, mean ± standard deviation over 20000 frames. The distribution is right-skewed, so the p99 is the figure a real-time budget must accommodate: `accurate` 0.326 ms, `fast` 0.108 ms, `extreme` 0.045 ms.

- `accurate`: Default. Most accurate; use for analysis, calibration and training.
- `fast`: Real-time default.
- `extreme`: Lowest latency; the tightest margin, so check it against your tolerance.

Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.

## Aggregate accuracy (held-out)

Scored on 72,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.044 (0.012–0.164) mm | 0.019% (0.006–0.065) | 0.10% (0.05–0.18) |
| moment arm | 0.050 (0.013–0.153) mm | 0.071% (0.025–0.178) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.033°** (0.008–0.169°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 0.320 mm | 1.326 mm | 343.63 mm |
| moment arm | 0.257 mm | 0.808 mm | 137.89 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![surrogate vs OpenSim](validation/agreement.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 0.03°**, p95 0.79°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) This is each muscle's pull on the body its path ends on.

**Per (muscle, body) pair.** The network gives the force per unit tension each muscle applies to every body it loads, in that body's frame: 186 pairs over 80 muscles. 152 sit at one end of their muscle's path and are unit vectors; 34 are on a body the path passes through (a patella, a wrap surface's bone), where the path's entry and exit sum to a resultant whose magnitude is generally not 1.

| pairs | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| path ends (unit) | 152 | 0.050° (0.670°) | — |
| passed through (resultant) | 34 | 0.067° (0.824°) | 0.0014 (0.0147) |

Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is scored only where |v| > 0.1: it goes to zero as a wrap disengages, and the direction of a vanishing vector means nothing. 4 held-out targets OpenSim did not supply (a failed wrap solve) are excluded.

| body | pairs | of which unit | unit angle median | resultant error median |
|---|---|---|---|---|
| `calcn_l` | 11 | 7 | 0.006° | 0.0004 |
| `calcn_r` | 11 | 7 | 0.006° | 0.0004 |
| `femur_l` | 27 | 22 | 0.128° | 0.0043 |
| `femur_r` | 27 | 22 | 0.126° | 0.0045 |
| `patella_l` | 4 | 0 | — | 0.0013 |
| `patella_r` | 4 | 0 | — | 0.0014 |
| `pelvis` | 50 | 46 | 0.130° | 0.0050 |
| `tibia_l` | 22 | 20 | 0.010° | 0.0002 |
| `tibia_r` | 22 | 20 | 0.010° | 0.0003 |
| `toes_l` | 4 | 4 | 0.002° | — |
| `toes_r` | 4 | 4 | 0.002° | — |

**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force its path applies to everything below the joint, per unit tension, in the joint's child frame: the joint's contact force is minus the sum, over the crossings on it, of muscle force times this vector. 136 crossings over 12 joints. 88 are a pair -- the muscle touches only the joint's child below it -- and repeat that pair's figure; 48 are learned, on a sub-network of their own per muscle group. 124 cross the joint once and are unit vectors; 12 cross it more than once -- into and out of a body the path passes through, or back over a wrap -- and are resultants.

| crossings | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| one segment across (unit) | 124 | 0.016° (0.496°) | — |
| resultant | 12 | 0.097° (0.993°) | 0.0024 (0.0199) |

| kind | crossings | of which unit | unit angle median (p95) | resultant error median (p95) |
|---|---|---|---|---|
| served by a pair | 88 | 76 | 0.028° (0.708°) | 0.0024 (0.0199) |
| learned | 48 | 48 | 0.007° (0.173°) | — (—) |

2 held-out targets OpenSim did not supply are excluded.

| joint | crossings | learned | unit angle median | resultant error median |
|---|---|---|---|---|
| `hip_r` | 25 | 7 | 0.138° | 0.0075 |
| `walker_knee_r` | 13 | 2 | 0.018° | — |
| `ankle_r` | 11 | 11 | 0.004° | — |
| `subtalar_r` | 11 | 4 | 0.006° | — |
| `mtp_r` | 4 | 0 | 0.002° | — |
| `patellofemoral_r` | 4 | 0 | — | 0.0014 |
| `hip_l` | 25 | 7 | 0.133° | 0.0074 |
| `walker_knee_l` | 13 | 2 | 0.017° | — |
| `ankle_l` | 11 | 11 | 0.004° | — |
| `subtalar_l` | 11 | 4 | 0.006° | — |
| `mtp_l` | 4 | 0 | 0.002° | — |
| `patellofemoral_l` | 4 | 0 | — | 0.0013 |

![line of action](validation/loa_error_hist.png)
![per-muscle mLOA error](validation/per_muscle_loa_error.png)

## Per-muscle length & moment arm vs DOF (live OpenSim, scale=1)

Surrogate (dashed) vs live OpenSim (solid), one column per spanned coordinate: **musculotendon length on top, moment arm below**. Other coordinates held at their defaults.

<details><summary><b>group: hip_adduction_r, hip_flexion_r, hip_rotation_r</b> (18 muscles)</summary>

![addbrev_r](validation/muscles/addbrev_r.png)
![addlong_r](validation/muscles/addlong_r.png)
![addmagDist_r](validation/muscles/addmagDist_r.png)
![addmagIsch_r](validation/muscles/addmagIsch_r.png)
![addmagMid_r](validation/muscles/addmagMid_r.png)
![addmagProx_r](validation/muscles/addmagProx_r.png)
![glmax1_r](validation/muscles/glmax1_r.png)
![glmax2_r](validation/muscles/glmax2_r.png)
![glmax3_r](validation/muscles/glmax3_r.png)
![glmed1_r](validation/muscles/glmed1_r.png)
![glmed2_r](validation/muscles/glmed2_r.png)
![glmed3_r](validation/muscles/glmed3_r.png)
![glmin1_r](validation/muscles/glmin1_r.png)
![glmin2_r](validation/muscles/glmin2_r.png)
![glmin3_r](validation/muscles/glmin3_r.png)
![iliacus_r](validation/muscles/iliacus_r.png)
![piri_r](validation/muscles/piri_r.png)
![psoas_r](validation/muscles/psoas_r.png)

</details>

<details><summary><b>group: hip_adduction_l, hip_flexion_l, hip_rotation_l</b> (18 muscles)</summary>

![addbrev_l](validation/muscles/addbrev_l.png)
![addlong_l](validation/muscles/addlong_l.png)
![addmagDist_l](validation/muscles/addmagDist_l.png)
![addmagIsch_l](validation/muscles/addmagIsch_l.png)
![addmagMid_l](validation/muscles/addmagMid_l.png)
![addmagProx_l](validation/muscles/addmagProx_l.png)
![glmax1_l](validation/muscles/glmax1_l.png)
![glmax2_l](validation/muscles/glmax2_l.png)
![glmax3_l](validation/muscles/glmax3_l.png)
![glmed1_l](validation/muscles/glmed1_l.png)
![glmed2_l](validation/muscles/glmed2_l.png)
![glmed3_l](validation/muscles/glmed3_l.png)
![glmin1_l](validation/muscles/glmin1_l.png)
![glmin2_l](validation/muscles/glmin2_l.png)
![glmin3_l](validation/muscles/glmin3_l.png)
![iliacus_l](validation/muscles/iliacus_l.png)
![piri_l](validation/muscles/piri_l.png)
![psoas_l](validation/muscles/psoas_l.png)

</details>

<details><summary><b>group: ankle_angle_r, subtalar_angle_r</b> (9 muscles)</summary>

![edl_r](validation/muscles/edl_r.png)
![ehl_r](validation/muscles/ehl_r.png)
![fdl_r](validation/muscles/fdl_r.png)
![fhl_r](validation/muscles/fhl_r.png)
![perbrev_r](validation/muscles/perbrev_r.png)
![perlong_r](validation/muscles/perlong_r.png)
![soleus_r](validation/muscles/soleus_r.png)
![tibant_r](validation/muscles/tibant_r.png)
![tibpost_r](validation/muscles/tibpost_r.png)

</details>

<details><summary><b>group: ankle_angle_l, subtalar_angle_l</b> (9 muscles)</summary>

![edl_l](validation/muscles/edl_l.png)
![ehl_l](validation/muscles/ehl_l.png)
![fdl_l](validation/muscles/fdl_l.png)
![fhl_l](validation/muscles/fhl_l.png)
![perbrev_l](validation/muscles/perbrev_l.png)
![perlong_l](validation/muscles/perlong_l.png)
![soleus_l](validation/muscles/soleus_l.png)
![tibant_l](validation/muscles/tibant_l.png)
![tibpost_l](validation/muscles/tibpost_l.png)

</details>

<details><summary><b>group: hip_adduction_r, hip_flexion_r, hip_rotation_r, knee_angle_r</b> (7 muscles)</summary>

![bflh_r](validation/muscles/bflh_r.png)
![grac_r](validation/muscles/grac_r.png)
![recfem_r](validation/muscles/recfem_r.png)
![sart_r](validation/muscles/sart_r.png)
![semimem_r](validation/muscles/semimem_r.png)
![semiten_r](validation/muscles/semiten_r.png)
![tfl_r](validation/muscles/tfl_r.png)

</details>

<details><summary><b>group: hip_adduction_l, hip_flexion_l, hip_rotation_l, knee_angle_l</b> (7 muscles)</summary>

![bflh_l](validation/muscles/bflh_l.png)
![grac_l](validation/muscles/grac_l.png)
![recfem_l](validation/muscles/recfem_l.png)
![sart_l](validation/muscles/sart_l.png)
![semimem_l](validation/muscles/semimem_l.png)
![semiten_l](validation/muscles/semiten_l.png)
![tfl_l](validation/muscles/tfl_l.png)

</details>

<details><summary><b>group: knee_angle_r</b> (4 muscles)</summary>

![bfsh_r](validation/muscles/bfsh_r.png)
![vasint_r](validation/muscles/vasint_r.png)
![vaslat_r](validation/muscles/vaslat_r.png)
![vasmed_r](validation/muscles/vasmed_r.png)

</details>

<details><summary><b>group: knee_angle_l</b> (4 muscles)</summary>

![bfsh_l](validation/muscles/bfsh_l.png)
![vasint_l](validation/muscles/vasint_l.png)
![vaslat_l](validation/muscles/vaslat_l.png)
![vasmed_l](validation/muscles/vasmed_l.png)

</details>

<details><summary><b>group: ankle_angle_r, knee_angle_r, subtalar_angle_r</b> (2 muscles)</summary>

![gaslat_r](validation/muscles/gaslat_r.png)
![gasmed_r](validation/muscles/gasmed_r.png)

</details>

<details><summary><b>group: ankle_angle_l, knee_angle_l, subtalar_angle_l</b> (2 muscles)</summary>

![gaslat_l](validation/muscles/gaslat_l.png)
![gasmed_l](validation/muscles/gasmed_l.png)

</details>

## Notes on this model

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

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.


