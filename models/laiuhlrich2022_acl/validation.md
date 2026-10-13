# Validation: `laiuhlrich2022_acl`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `LaiUhlrich2022.osim` (sha256 `ef1fd0b62904…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 80 · Coordinates: 22 · Scale segments: 15

### Training data

- Samples: **240,000** total, 204,000 for training, 36,000 held out (15%, seed 20260721)
- Poses: **400** per scaled model, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **600 scaled models**, factors spanning **0.850-1.150** over 15 factors, 3 of them per-axis
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

Most segments take one isotropic factor, applied equally to x, y and z. `pelvis` takes one factor per axis, listed separately below, because its proportions vary independently between people. The surrogate takes the factors as inputs, so a subject is represented by choosing them rather than by refitting.

| segment | scale factor: min | median | max |
|---|---|---|---|
| `pelvis_x` | 0.850 | 1.000 | 1.148 |
| `pelvis_y` | 0.851 | 1.000 | 1.150 |
| `pelvis_z` | 0.850 | 1.000 | 1.148 |
| `femur_r` | 0.850 | 1.001 | 1.150 |
| `tibia_r` | 0.851 | 1.000 | 1.150 |
| `talus_r` | 0.850 | 0.999 | 1.150 |
| `calcn_r` | 0.851 | 1.000 | 1.150 |
| `toes_r` | 0.851 | 1.000 | 1.150 |
| `patella_r` | 0.851 | 1.000 | 1.149 |
| `femur_l` | 0.850 | 1.000 | 1.149 |
| `tibia_l` | 0.850 | 1.000 | 1.148 |
| `talus_l` | 0.851 | 1.000 | 1.149 |
| `calcn_l` | 0.851 | 1.000 | 1.149 |
| `toes_l` | 0.851 | 1.000 | 1.149 |
| `patella_l` | 0.851 | 1.000 | 1.150 |

## Speed and accuracy tiers

`load_model(name, variant=...)` selects one of these. The accuracy figures below the table are for the default tier.

| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) | C++ plain (ms) | Python fused (ms) |
|---|---|---|---|---|---|---|
| `accurate` | 256×2 | 0.0166 | 0.0781 | 0.360 ± 0.016 | 0.952 ± 0.019 | 0.762 ± 0.033 |
| `fast` | 128×2 | 0.0282 | 0.1344 | 0.109 ± 0.008 | 0.259 ± 0.014 | 0.391 ± 0.029 |
| `extreme` | 64×2 | 0.0540 | 0.2431 | 0.038 ± 0.004 | 0.085 ± 0.008 | 0.278 ± 0.015 |

Latency is one pose on a single pinned core, mean ± standard deviation over 20000 frames. The distribution is right-skewed, so the p99 is the figure a real-time budget must accommodate: `accurate` 0.405 ms, `fast` 0.149 ms, `extreme` 0.059 ms.

- `accurate`: Default. Most accurate; use for analysis, calibration and training.
- `fast`: Real-time default.
- `extreme`: Lowest latency; the tightest margin, so check it against your tolerance.

Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.

## Aggregate accuracy (held-out)

Scored on 36,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.032 (0.009–0.089) mm | 0.017% (0.006–0.044) | 0.10% (0.05–0.18) |
| moment arm | 0.039 (0.012–0.116) mm | 0.078% (0.031–0.177) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.057°** (0.015–0.129°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 0.210 mm | 1.061 mm | 307.75 mm |
| moment arm | 0.180 mm | 0.523 mm | 144.38 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![surrogate vs OpenSim](validation/agreement.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 0.06°**, p95 0.42°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) This is each muscle's pull on the body its path ends on.

**Per (muscle, body) pair.** The network gives the force per unit tension each muscle applies to every body it loads, in that body's frame: 194 pairs over 80 muscles. 150 sit at one end of their muscle's path and are unit vectors; 44 are on a body the path passes through (a patella, a wrap surface's bone), where the path's entry and exit sum to a resultant whose magnitude is generally not 1.

| pairs | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| path ends (unit) | 150 | 0.047° (0.315°) | — |
| passed through (resultant) | 44 | 0.131° (1.193°) | 0.0025 (0.0194) |

Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is scored only where |v| > 0.1: it goes to zero as a wrap disengages, and the direction of a vanishing vector means nothing. 0 held-out targets OpenSim did not supply (a failed wrap solve) are excluded.

| body | pairs | of which unit | unit angle median | resultant error median |
|---|---|---|---|---|
| `calcn_l` | 11 | 7 | 0.010° | 0.0007 |
| `calcn_r` | 11 | 7 | 0.010° | 0.0008 |
| `dummyTibia_l` | 20 | 18 | 0.021° | 0.0034 |
| `dummyTibia_r` | 20 | 18 | 0.021° | 0.0041 |
| `femur_l` | 27 | 23 | 0.096° | 0.0048 |
| `femur_r` | 27 | 22 | 0.085° | 0.0045 |
| `patella_l` | 4 | 0 | — | 0.0031 |
| `patella_r` | 4 | 0 | — | 0.0029 |
| `pelvis` | 50 | 47 | 0.061° | 0.0067 |
| `tibia_l` | 6 | 0 | — | 0.0017 |
| `tibia_r` | 6 | 0 | — | 0.0016 |
| `toes_l` | 4 | 4 | 0.004° | — |
| `toes_r` | 4 | 4 | 0.004° | — |

**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force its path applies to everything below the joint, per unit tension, in the joint's child frame: the joint's contact force is minus the sum, over the crossings on it, of muscle force times this vector. 214 crossings over 18 joints. 88 are a pair -- the muscle touches only the joint's child below it -- and repeat that pair's figure; 126 are learned, on a sub-network of their own per muscle group. 191 cross the joint once and are unit vectors; 23 cross it more than once -- into and out of a body the path passes through, or back over a wrap -- and are resultants.

| crossings | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| one segment across (unit) | 191 | 0.038° (0.240°) | — |
| resultant | 23 | 0.169° (1.193°) | 0.0039 (0.0248) |

| kind | crossings | of which unit | unit angle median (p95) | resultant error median (p95) |
|---|---|---|---|---|
| served by a pair | 88 | 73 | 0.050° (0.309°) | 0.0037 (0.0246) |
| learned | 126 | 118 | 0.033° (0.190°) | 0.0043 (0.0252) |

0 held-out targets OpenSim did not supply are excluded.

| joint | crossings | learned | unit angle median | resultant error median |
|---|---|---|---|---|
| `hip_r` | 25 | 7 | 0.077° | 0.0062 |
| `walker_knee_r` | 13 | 13 | 0.052° | — |
| `medialTibia_r` | 13 | 13 | 0.047° | 0.0042 |
| `lateralTibia_r` | 13 | 13 | 0.048° | 0.0042 |
| `dummyTibiofemoral_r` | 13 | 2 | 0.051° | 0.0041 |
| `ankle_r` | 11 | 11 | 0.009° | — |
| `subtalar_r` | 11 | 4 | 0.010° | — |
| `mtp_r` | 4 | 0 | 0.004° | — |
| `patellofemoral_r` | 4 | 0 | — | 0.0029 |
| `hip_l` | 25 | 7 | 0.087° | 0.0105 |
| `walker_knee_l` | 13 | 13 | 0.054° | — |
| `medialTibia_l` | 13 | 13 | 0.051° | 0.0044 |
| `lateralTibia_l` | 13 | 13 | 0.053° | 0.0045 |
| `dummyTibiofemoral_l` | 13 | 2 | 0.051° | 0.0034 |
| `ankle_l` | 11 | 11 | 0.009° | — |
| `subtalar_l` | 11 | 4 | 0.010° | — |
| `mtp_l` | 4 | 0 | 0.004° | — |
| `patellofemoral_l` | 4 | 0 | — | 0.0031 |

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

<details><summary><b>group: dummyTibiofemoral_add_r, dummyTibiofemoral_int_r, hip_adduction_r, hip_flexion_r, hip_rotation_r, knee_angle_r, lateralTibiaPivotPoint_add_r, medialTibiaPivotPoint_add_r</b> (7 muscles)</summary>

![bflh_r](validation/muscles/bflh_r.png)
![grac_r](validation/muscles/grac_r.png)
![recfem_r](validation/muscles/recfem_r.png)
![sart_r](validation/muscles/sart_r.png)
![semimem_r](validation/muscles/semimem_r.png)
![semiten_r](validation/muscles/semiten_r.png)
![tfl_r](validation/muscles/tfl_r.png)

</details>

<details><summary><b>group: dummyTibiofemoral_add_l, dummyTibiofemoral_int_l, hip_adduction_l, hip_flexion_l, hip_rotation_l, knee_angle_l, lateralTibiaPivotPoint_add_l, medialTibiaPivotPoint_add_l</b> (7 muscles)</summary>

![bflh_l](validation/muscles/bflh_l.png)
![grac_l](validation/muscles/grac_l.png)
![recfem_l](validation/muscles/recfem_l.png)
![sart_l](validation/muscles/sart_l.png)
![semimem_l](validation/muscles/semimem_l.png)
![semiten_l](validation/muscles/semiten_l.png)
![tfl_l](validation/muscles/tfl_l.png)

</details>

<details><summary><b>group: ankle_angle_r, subtalar_angle_r</b> (5 muscles)</summary>

![perbrev_r](validation/muscles/perbrev_r.png)
![perlong_r](validation/muscles/perlong_r.png)
![soleus_r](validation/muscles/soleus_r.png)
![tibant_r](validation/muscles/tibant_r.png)
![tibpost_r](validation/muscles/tibpost_r.png)

</details>

<details><summary><b>group: ankle_angle_l, subtalar_angle_l</b> (5 muscles)</summary>

![perbrev_l](validation/muscles/perbrev_l.png)
![perlong_l](validation/muscles/perlong_l.png)
![soleus_l](validation/muscles/soleus_l.png)
![tibant_l](validation/muscles/tibant_l.png)
![tibpost_l](validation/muscles/tibpost_l.png)

</details>

<details><summary><b>group: dummyTibiofemoral_add_r, dummyTibiofemoral_int_r, knee_angle_r, lateralTibiaPivotPoint_add_r, medialTibiaPivotPoint_add_r</b> (4 muscles)</summary>

![bfsh_r](validation/muscles/bfsh_r.png)
![vasint_r](validation/muscles/vasint_r.png)
![vaslat_r](validation/muscles/vaslat_r.png)
![vasmed_r](validation/muscles/vasmed_r.png)

</details>

<details><summary><b>group: ankle_angle_r, mtp_angle_r, subtalar_angle_r</b> (4 muscles)</summary>

![edl_r](validation/muscles/edl_r.png)
![ehl_r](validation/muscles/ehl_r.png)
![fdl_r](validation/muscles/fdl_r.png)
![fhl_r](validation/muscles/fhl_r.png)

</details>

<details><summary><b>group: dummyTibiofemoral_add_l, dummyTibiofemoral_int_l, knee_angle_l, lateralTibiaPivotPoint_add_l, medialTibiaPivotPoint_add_l</b> (4 muscles)</summary>

![bfsh_l](validation/muscles/bfsh_l.png)
![vasint_l](validation/muscles/vasint_l.png)
![vaslat_l](validation/muscles/vaslat_l.png)
![vasmed_l](validation/muscles/vasmed_l.png)

</details>

<details><summary><b>group: ankle_angle_l, mtp_angle_l, subtalar_angle_l</b> (4 muscles)</summary>

![edl_l](validation/muscles/edl_l.png)
![ehl_l](validation/muscles/ehl_l.png)
![fdl_l](validation/muscles/fdl_l.png)
![fhl_l](validation/muscles/fhl_l.png)

</details>

<details><summary><b>group: ankle_angle_r, dummyTibiofemoral_add_r, dummyTibiofemoral_int_r, knee_angle_r, lateralTibiaPivotPoint_add_r, medialTibiaPivotPoint_add_r, subtalar_angle_r</b> (2 muscles)</summary>

![gaslat_r](validation/muscles/gaslat_r.png)
![gasmed_r](validation/muscles/gasmed_r.png)

</details>

<details><summary><b>group: ankle_angle_l, dummyTibiofemoral_add_l, dummyTibiofemoral_int_l, knee_angle_l, lateralTibiaPivotPoint_add_l, medialTibiaPivotPoint_add_l, subtalar_angle_l</b> (2 muscles)</summary>

![gaslat_l](validation/muscles/gaslat_l.png)
![gasmed_l](validation/muscles/gasmed_l.png)

</details>

## Notes on this model

### The shank scales through `dummyTibia`, not `tibia`

Every muscle path point on the shank sits on the body `dummyTibia`, which this model
reaches through a four-body chain: `tibia -> medialTibia -> lateralTibia -> dummyTibia`.
The package's default scaling gives `tibia` its own factor and knows nothing about the
other three, so a `tibia` factor applied on its own scales a body no muscle touches.

Measured, scaling `tibia_r` alone to 1.15:

| muscle | `tibia_r` alone | `tibia_r` + `dummyTibia_r` |
|---|---|---|
| `soleus_r` | +0.00 mm | +45.90 mm |
| `tibant_r` | +0.00 mm | +37.57 mm |
| `tibpost_r` | +0.00 mm | +40.62 mm |
| `gasmed_r` | +7.17 mm | +66.41 mm |

The 7 mm `gasmed_r` moves because the knee's own offset frames scale; the muscle's
attachments do not move at all. A surrogate trained that way would have carried a shank
factor that did essentially nothing, and nothing in the pipeline or the test suite would
have objected — the dataset would have been perfectly self-consistent. This bundle is
therefore built with `--scaled-segments "...,tibia_r=tibia_r+dummyTibia_r,..."`, one factor
driving both bodies.

**`medialTibia` and `lateralTibia` are deliberately left out of that group**, to match how
the scaled subject models this surrogate serves were themselves built. The cost is
measurable and bounded: against a grouping that also scaled the two pivot bodies, the
shank muscles are identical (`soleus_r`, `tibant_r` and `tibpost_r` agree exactly) and the
difference is confined to the 13 knee-crossing muscles, at most **3.44 mm** on `gasmed_r`
at a 1.15 factor. That is a choice about which convention to match, not an oversight.

There is no `torso` body in this model — the trunk is `abdomen` and `thorax` — so the
default `torso` factor is dropped rather than retargeted. No muscle spans a trunk
coordinate, so nothing is lost.

### The eight secondary knee coordinates are sampled, and they are wide open

`medialTibiaPivotPoint_add`, `lateralTibiaPivotPoint_add`, `dummyTibiofemoral_add` and
`dummyTibiofemoral_int`, on each side, are free coordinates with a ±0.1 rad range. They
are secondary knee kinematics, and the planner measures them as spanned because they are:
over their range they move muscle lengths by up to **13 mm** (`grac_r`, driven by
`lateralTibiaPivotPoint_add_r`, at full knee extension). Excluding them would have made
the surrogate valid only where they are exactly zero.

Two consequences worth knowing:

- **Ordinary IK motion files do not contain these columns**, and unspecified coordinates
  default to 0. So `compute_from_motion` on a standard `.mot` gives exactly what a model
  with those degrees of freedom locked would give. Nothing is lost by the extra inputs;
  they are there for the ACL work this model variant exists for.
- **They are sampled independently and uniformly over ±0.1 rad**, which covers combinations
  of tibial abduction and internal rotation no physical knee adopts. That widens each
  output's peak-to-peak range, which is the denominator %MFE is normalised by. The report's
  generic caveat about anatomically implausible poses applies here with a specific cause.

### Sampling: 6,000 distinct poses, not 400

`sample()` draws one pose set and reuses it for every scaled model, so a single draw of
240,000 rows would have covered 400 distinct poses of a 22-dimensional coordinate space.
This dataset is 15 independent shards (400 poses × 40 scaled models each, seeds
`20260721 + 1000k`) merged into one file, the same construction `rajagopal2016` uses. The
merged file holds **6,000 distinct poses over 600 anthropometries**. The report's
"poses per scaled model" line reads 400, which is what each scaled model saw; the union
across anthropometries is fifteen times that.

### Three tiers, and what the `extreme` margin is really worth

All three are inside the Cornish et al. reference (0.10% length, 0.25% moment arm) and
all three ship. Measured on the full 36,000-sample held-out split, latency on one pinned
core:

| tier | length %MFE | moment arm %MFE | % of moment-arm budget | C++/Eigen |
|---|---|---|---|---|
| `accurate` | 0.0166 | 0.0781 | 31% | 0.360 ms |
| `fast` | 0.0282 | 0.1344 | 54% | 0.109 ms |
| `extreme` | 0.0540 | 0.2431 | **97%** | 0.038 ms |

`extreme` spends 97% of the moment-arm budget, the tightest margin in the package. Take
the README's advice literally here and check it against your own tolerance rather than
reading "inside the reference" as sufficient.

How thin that margin is, stated plainly: %MFE normalises by each output's **peak-to-peak**
range over the sampled poses, and a fraction of a percent of those poses are anatomically
impossible, which stretches that denominator. On this model the stretch is measurable —
the peak-to-peak range is a median **1.211×** a robust 0.5–99.5 percentile range, a little
more than `arms_wrist_hand`'s 1.159× because the eight secondary knee coordinates are
sampled independently over their full ±0.1 rad. Recomputed against the robust range:

| tier | %MFE (peak-to-peak, as reported) | %MFE (robust range) |
|---|---|---|
| `accurate` | 0.0781 | 0.0968 |
| `fast` | 0.1344 | 0.1661 |
| `extreme` | 0.2431 | 0.3002 |

So `extreme` is inside the reference as the package measures it and outside on the
stricter denominator. That is not a reason to withhold it: `arms_wrist_hand`'s shipped
`extreme` sits in the identical position (0.2398 → 0.3042, 96% → 122% of budget), so this
tier is exactly as trustworthy as one already in the package — and no less. It is a reason
to say so here.

`fast` at 0.109 ms is marginally outside a 0.1 ms real-time budget; `extreme` at 0.038 ms
is the tier with real headroom for closed-loop use. The 22 coordinates cost a wider input
layer than `rajagopal2016`'s 10, which is where the difference against its 0.094 ms `fast`
comes from.

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.


