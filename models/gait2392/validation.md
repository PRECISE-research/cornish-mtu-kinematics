# Validation: `gait2392`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `gait2392.osim` (sha256 `9c28e8043cde…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 92 · Coordinates: 17 · Scale segments: 14

### Training data

- Samples: **120,000** total, 102,000 for training, 18,000 held out (15%, seed 20260721)
- Poses: **400** per scaled model, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **300 scaled models**, factors spanning **0.850-1.150** over 14 factors, 3 of them per-axis
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

Most segments take one isotropic factor, applied equally to x, y and z. `pelvis` takes one factor per axis, listed separately below, because its proportions vary independently between people. The surrogate takes the factors as inputs, so a subject is represented by choosing them rather than by refitting.

| segment | scale factor: min | median | max |
|---|---|---|---|
| `pelvis_x` | 0.851 | 1.000 | 1.149 |
| `pelvis_y` | 0.850 | 1.000 | 1.149 |
| `pelvis_z` | 0.850 | 1.000 | 1.150 |
| `femur_r` | 0.850 | 1.000 | 1.150 |
| `tibia_r` | 0.850 | 1.000 | 1.149 |
| `talus_r` | 0.850 | 1.000 | 1.149 |
| `calcn_r` | 0.850 | 1.000 | 1.149 |
| `toes_r` | 0.850 | 1.000 | 1.150 |
| `femur_l` | 0.851 | 1.000 | 1.149 |
| `tibia_l` | 0.850 | 1.000 | 1.150 |
| `talus_l` | 0.851 | 1.000 | 1.149 |
| `calcn_l` | 0.850 | 1.000 | 1.150 |
| `toes_l` | 0.851 | 1.000 | 1.149 |
| `torso` | 0.850 | 1.000 | 1.149 |

## Speed and accuracy tiers

This model ships one network. `load_model(name)` returns it; there is no faster tier, because none met the reference (see the notes below).

| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) | C++ plain (ms) | Python fused (ms) |
|---|---|---|---|---|---|---|
| `accurate` | 256×2 | 0.0453 | 0.2084 | 0.369 ± 0.017 | 1.082 ± 0.023 | 0.424 ± 0.033 |

Latency is one pose on a single pinned core, mean ± standard deviation over 20000 frames. The distribution is right-skewed, so the p99 is the figure a real-time budget must accommodate: `accurate` 0.435 ms.

- `accurate`: Default. Most accurate; use for analysis, calibration and training.

Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.

## Aggregate accuracy (held-out)

Scored on 18,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.097 (0.028–0.273) mm | 0.045% (0.015–0.142) | 0.10% (0.05–0.18) |
| moment arm | 0.162 (0.053–0.481) mm | 0.208% (0.080–0.519) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.076°** (0.031–0.187°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 0.399 mm | 1.302 mm | 23.19 mm |
| moment arm | 0.484 mm | 1.911 mm | 72.45 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![surrogate vs OpenSim](validation/agreement.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 0.08°**, p95 0.54°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) This is each muscle's pull on the body its path ends on.

**Per (muscle, body) pair.** The network gives the force per unit tension each muscle applies to every body it loads, in that body's frame: 198 pairs over 92 muscles. 184 sit at one end of their muscle's path and are unit vectors; 14 are on a body the path passes through (a patella, a wrap surface's bone), where the path's entry and exit sum to a resultant whose magnitude is generally not 1.

| pairs | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| path ends (unit) | 184 | 0.079° (0.486°) | — |
| passed through (resultant) | 14 | 0.240° (1.256°) | 0.0045 (0.0181) |

Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is scored only where |v| > 0.1: it goes to zero as a wrap disengages, and the direction of a vanishing vector means nothing. 0 held-out targets OpenSim did not supply (a failed wrap solve) are excluded.

| body | pairs | of which unit | unit angle median | resultant error median |
|---|---|---|---|---|
| `calcn_l` | 12 | 8 | 0.038° | 0.0059 |
| `calcn_r` | 12 | 8 | 0.031° | 0.0059 |
| `femur_l` | 29 | 26 | 0.158° | 0.0032 |
| `femur_r` | 29 | 26 | 0.143° | 0.0031 |
| `pelvis` | 60 | 60 | 0.125° | — |
| `tibia_l` | 21 | 21 | 0.046° | — |
| `tibia_r` | 21 | 21 | 0.042° | — |
| `toes_l` | 4 | 4 | 0.012° | — |
| `toes_r` | 4 | 4 | 0.014° | — |
| `torso` | 6 | 6 | 0.050° | — |

**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force its path applies to everything below the joint, per unit tension, in the joint's child frame: the joint's contact force is minus the sum, over the crossings on it, of muscle force times this vector. 142 crossings over 11 joints. 92 are a pair -- the muscle touches only the joint's child below it -- and repeat that pair's figure; 50 are learned, on a sub-network of their own per muscle group. 142 cross the joint once and are unit vectors; 0 cross it more than once -- into and out of a body the path passes through, or back over a wrap -- and are resultants.

| crossings | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| one segment across (unit) | 142 | 0.052° (0.416°) | — |

| kind | crossings | of which unit | unit angle median (p95) | resultant error median (p95) |
|---|---|---|---|---|
| served by a pair | 92 | 92 | 0.076° (0.540°) | — (—) |
| learned | 50 | 50 | 0.035° (0.120°) | — (—) |

0 held-out targets OpenSim did not supply are excluded.

| joint | crossings | learned | unit angle median | resultant error median |
|---|---|---|---|---|
| `hip_r` | 27 | 7 | 0.132° | — |
| `knee_r` | 13 | 2 | 0.053° | — |
| `ankle_r` | 12 | 12 | 0.028° | — |
| `subtalar_r` | 12 | 4 | 0.031° | — |
| `mtp_r` | 4 | 0 | 0.014° | — |
| `hip_l` | 27 | 7 | 0.148° | — |
| `knee_l` | 13 | 2 | 0.055° | — |
| `ankle_l` | 12 | 12 | 0.030° | — |
| `subtalar_l` | 12 | 4 | 0.035° | — |
| `mtp_l` | 4 | 0 | 0.012° | — |
| `back` | 6 | 0 | 0.050° | — |

![line of action](validation/loa_error_hist.png)
![per-muscle mLOA error](validation/per_muscle_loa_error.png)

## Per-muscle length & moment arm vs DOF (live OpenSim, scale=1)

Surrogate (dashed) vs live OpenSim (solid), one column per spanned coordinate: **musculotendon length on top, moment arm below**. Other coordinates held at their defaults.

<details><summary><b>group: hip_adduction_r, hip_flexion_r, hip_rotation_r</b> (20 muscles)</summary>

![add_brev_r](validation/muscles/add_brev_r.png)
![add_long_r](validation/muscles/add_long_r.png)
![add_mag1_r](validation/muscles/add_mag1_r.png)
![add_mag2_r](validation/muscles/add_mag2_r.png)
![add_mag3_r](validation/muscles/add_mag3_r.png)
![gem_r](validation/muscles/gem_r.png)
![glut_max1_r](validation/muscles/glut_max1_r.png)
![glut_max2_r](validation/muscles/glut_max2_r.png)
![glut_max3_r](validation/muscles/glut_max3_r.png)
![glut_med1_r](validation/muscles/glut_med1_r.png)
![glut_med2_r](validation/muscles/glut_med2_r.png)
![glut_med3_r](validation/muscles/glut_med3_r.png)
![glut_min1_r](validation/muscles/glut_min1_r.png)
![glut_min2_r](validation/muscles/glut_min2_r.png)
![glut_min3_r](validation/muscles/glut_min3_r.png)
![iliacus_r](validation/muscles/iliacus_r.png)
![pect_r](validation/muscles/pect_r.png)
![peri_r](validation/muscles/peri_r.png)
![psoas_r](validation/muscles/psoas_r.png)
![quad_fem_r](validation/muscles/quad_fem_r.png)

</details>

<details><summary><b>group: hip_adduction_l, hip_flexion_l, hip_rotation_l</b> (20 muscles)</summary>

![add_brev_l](validation/muscles/add_brev_l.png)
![add_long_l](validation/muscles/add_long_l.png)
![add_mag1_l](validation/muscles/add_mag1_l.png)
![add_mag2_l](validation/muscles/add_mag2_l.png)
![add_mag3_l](validation/muscles/add_mag3_l.png)
![gem_l](validation/muscles/gem_l.png)
![glut_max1_l](validation/muscles/glut_max1_l.png)
![glut_max2_l](validation/muscles/glut_max2_l.png)
![glut_max3_l](validation/muscles/glut_max3_l.png)
![glut_med1_l](validation/muscles/glut_med1_l.png)
![glut_med2_l](validation/muscles/glut_med2_l.png)
![glut_med3_l](validation/muscles/glut_med3_l.png)
![glut_min1_l](validation/muscles/glut_min1_l.png)
![glut_min2_l](validation/muscles/glut_min2_l.png)
![glut_min3_l](validation/muscles/glut_min3_l.png)
![iliacus_l](validation/muscles/iliacus_l.png)
![pect_l](validation/muscles/pect_l.png)
![peri_l](validation/muscles/peri_l.png)
![psoas_l](validation/muscles/psoas_l.png)
![quad_fem_l](validation/muscles/quad_fem_l.png)

</details>

<details><summary><b>group: hip_adduction_r, hip_flexion_r, hip_rotation_r, knee_angle_r</b> (7 muscles)</summary>

![bifemlh_r](validation/muscles/bifemlh_r.png)
![grac_r](validation/muscles/grac_r.png)
![rect_fem_r](validation/muscles/rect_fem_r.png)
![sar_r](validation/muscles/sar_r.png)
![semimem_r](validation/muscles/semimem_r.png)
![semiten_r](validation/muscles/semiten_r.png)
![tfl_r](validation/muscles/tfl_r.png)

</details>

<details><summary><b>group: hip_adduction_l, hip_flexion_l, hip_rotation_l, knee_angle_l</b> (7 muscles)</summary>

![bifemlh_l](validation/muscles/bifemlh_l.png)
![grac_l](validation/muscles/grac_l.png)
![rect_fem_l](validation/muscles/rect_fem_l.png)
![sar_l](validation/muscles/sar_l.png)
![semimem_l](validation/muscles/semimem_l.png)
![semiten_l](validation/muscles/semiten_l.png)
![tfl_l](validation/muscles/tfl_l.png)

</details>

<details><summary><b>group: ankle_angle_r, subtalar_angle_r</b> (6 muscles)</summary>

![per_brev_r](validation/muscles/per_brev_r.png)
![per_long_r](validation/muscles/per_long_r.png)
![per_tert_r](validation/muscles/per_tert_r.png)
![soleus_r](validation/muscles/soleus_r.png)
![tib_ant_r](validation/muscles/tib_ant_r.png)
![tib_post_r](validation/muscles/tib_post_r.png)

</details>

<details><summary><b>group: ankle_angle_l, subtalar_angle_l</b> (6 muscles)</summary>

![per_brev_l](validation/muscles/per_brev_l.png)
![per_long_l](validation/muscles/per_long_l.png)
![per_tert_l](validation/muscles/per_tert_l.png)
![soleus_l](validation/muscles/soleus_l.png)
![tib_ant_l](validation/muscles/tib_ant_l.png)
![tib_post_l](validation/muscles/tib_post_l.png)

</details>

<details><summary><b>group: lumbar_bending, lumbar_extension, lumbar_rotation</b> (6 muscles)</summary>

![ercspn_l](validation/muscles/ercspn_l.png)
![ercspn_r](validation/muscles/ercspn_r.png)
![extobl_l](validation/muscles/extobl_l.png)
![extobl_r](validation/muscles/extobl_r.png)
![intobl_l](validation/muscles/intobl_l.png)
![intobl_r](validation/muscles/intobl_r.png)

</details>

<details><summary><b>group: knee_angle_r</b> (4 muscles)</summary>

![bifemsh_r](validation/muscles/bifemsh_r.png)
![vas_int_r](validation/muscles/vas_int_r.png)
![vas_lat_r](validation/muscles/vas_lat_r.png)
![vas_med_r](validation/muscles/vas_med_r.png)

</details>

<details><summary><b>group: ankle_angle_r, mtp_angle_r, subtalar_angle_r</b> (4 muscles)</summary>

![ext_dig_r](validation/muscles/ext_dig_r.png)
![ext_hal_r](validation/muscles/ext_hal_r.png)
![flex_dig_r](validation/muscles/flex_dig_r.png)
![flex_hal_r](validation/muscles/flex_hal_r.png)

</details>

<details><summary><b>group: knee_angle_l</b> (4 muscles)</summary>

![bifemsh_l](validation/muscles/bifemsh_l.png)
![vas_int_l](validation/muscles/vas_int_l.png)
![vas_lat_l](validation/muscles/vas_lat_l.png)
![vas_med_l](validation/muscles/vas_med_l.png)

</details>

<details><summary><b>group: ankle_angle_l, mtp_angle_l, subtalar_angle_l</b> (4 muscles)</summary>

![ext_dig_l](validation/muscles/ext_dig_l.png)
![ext_hal_l](validation/muscles/ext_hal_l.png)
![flex_dig_l](validation/muscles/flex_dig_l.png)
![flex_hal_l](validation/muscles/flex_hal_l.png)

</details>

<details><summary><b>group: ankle_angle_r, knee_angle_r, subtalar_angle_r</b> (2 muscles)</summary>

![lat_gas_r](validation/muscles/lat_gas_r.png)
![med_gas_r](validation/muscles/med_gas_r.png)

</details>

<details><summary><b>group: ankle_angle_l, knee_angle_l, subtalar_angle_l</b> (2 muscles)</summary>

![lat_gas_l](validation/muscles/lat_gas_l.png)
![med_gas_l](validation/muscles/med_gas_l.png)

</details>

## Notes on this model

### The only bundle with no wrap surfaces

Every other model here routes muscle paths over wrap cylinders, ellipsoids or tori.
gait2392 has **no wrap objects at all**. Its paths change topology through **26
`ConditionalPathPoint`s and 8 `MovingPathPoint`s** instead: a via-point that switches on
or off at a coordinate threshold, or slides as a function of one.

That makes this bundle the test of whether the surrogate's smoothing argument holds for
the other discontinuity mechanism. It does. Every one of the 26 conditional points was
checked against the sampled coordinate range and **all of them toggle inside it**, so the
network is fitting genuinely piecewise functions throughout, and muscles carrying a
switching via-point fit *better* than those without: median length %MFE **0.0478%**
against **0.0575%** (n = 22 vs 70). A switching via-point is not, on its own, a problem.

### Four muscles fit badly: `psoas` and `iliacus`, both sides

They are the four worst in the model by an order of magnitude:

| muscle | median absolute error | length range | %MFE |
|---|---|---|---|
| `psoas_r` | 4.108 mm | 166.2 mm | 2.471% |
| `iliacus_r` | 4.035 mm | 162.7 mm | 2.480% |
| model median | 0.137 mm | 180.2 mm | 0.057% |
| next worst (`gem_l`) | | | 0.249% |

**30x the model's median absolute error.** Two explanations were ruled out by measurement
before settling on what these four have in common:

* **Not range normalisation.** `psoas_r`'s length range is 166 mm, the 45th percentile of
  the model, entirely ordinary. The error is large in millimetres, not only as a
  percentage.
* **Not "the via-point never switches".** All 26 conditional points toggle within the
  sampled range, the knee-driven ones included.

What is left is the one thing that distinguishes them: `psoas` and `iliacus` are the only
muscles whose conditional via-point is driven by **`hip_flexion`** rather than
`knee_angle`: 4 of the 26 points, against 22 on the knee, and all 8 moving points are on
the knee too. Their toggle sits at `hip_flexion` = +0.785 rad (45°), in the middle of a
coordinate sampled across ±2.09 rad, so the discontinuity falls in the densest part of the
distribution rather than near an edge.

**This is reported, not fixed.** Densifying the sampling there would train the network to
reproduce the switch more sharply, which is the opposite of what the method wants: the
smoothing is deliberate and is what yields usable gradients. If your application depends on
`psoas` or `iliacus` specifically, use OpenSim for those two or expect ~4 mm.

The model as a whole still meets the reference: the card's median length %MFE is
**0.045%** against 0.10%, so the aggregate figures are not carried by these four.

(The per-muscle figures in this section are medians *per muscle*, then compared across
muscles; the card's headline is the median over all elements. They are different
statistics, and the per-muscle one runs slightly higher (0.057% for the model), so they
are quoted separately rather than mixed.)

### Six coordinates are dropped

`pelvis_tilt/list/rotation/tx/ty/tz` are the pelvis's free-body degrees of freedom. No
muscle spans them, so they are not surrogate inputs, leaving 17 of the model's 23
coordinates. The pelvis *body* is still scaled, on three axes, because it carries muscle
attachments.

### One tier, not three

Only `accurate` ships; its figures are in the tier table above. `fast` (128x2) and
`extreme` (64x2) were both trained to the same schedule as every other bundle's, and both
missed the reference, so this records what was rejected and why:

| rejected tier | length %MFE | moment arm %MFE | C++/Eigen | why not shipped |
|---|---|---|---|---|
| `fast` | 0.0694 | 0.3140 | 0.114 ms | moment arm over the 0.25% limit |
| `extreme` | 0.1180 | 0.4987 | 0.040 ms | both quantities over |

This is the hardest bundle to fit: 92 muscles and 31 network inputs (17 coordinates + 14
scale factors), against 80 muscles and 26 inputs for `rajagopal2016`. The default tier
already spends **83%** of the moment-arm budget, so there was little headroom for a
smaller network, and the measurement confirms there is none.

**There is therefore no real-time tier for this model.** At 0.369 ms a frame the default
is roughly 4x the 0.1 ms budget the other bundles' `fast` tiers meet. For real-time
lower-limb work use `rajagopal2016`, whose `fast` tier runs at 0.094 ms inside the
reference. For analysis, calibration and training, where a whole trial is evaluated
batched, this model is the more complete one and the tier question does not arise.

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.


