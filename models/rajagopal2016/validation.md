# Validation: `rajagopal2016`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `Rajagopal2016.osim` (sha256 `3f5c5f23e486…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 80 · Coordinates: 10 · Scale segments: 16

### Training data

- Samples: **240,000** total, 204,000 for training, 36,000 held out (15%, seed 20260721)
- Poses: **400** per scaled model, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **600 scaled models**, factors spanning **0.850-1.150** over 16 factors, 3 of them per-axis
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

Most segments take one isotropic factor, applied equally to x, y and z. `pelvis` takes one factor per axis, listed separately below, because its proportions vary independently between people. The surrogate takes the factors as inputs, so a subject is represented by choosing them rather than by refitting.

| segment | scale factor: min | median | max |
|---|---|---|---|
| `pelvis_x` | 0.851 | 1.000 | 1.149 |
| `pelvis_y` | 0.850 | 1.000 | 1.149 |
| `pelvis_z` | 0.850 | 1.000 | 1.150 |
| `femur_r` | 0.850 | 1.000 | 1.150 |
| `tibia_r` | 0.850 | 1.000 | 1.150 |
| `talus_r` | 0.850 | 1.000 | 1.150 |
| `calcn_r` | 0.850 | 1.000 | 1.149 |
| `toes_r` | 0.850 | 1.000 | 1.150 |
| `patella_r` | 0.850 | 1.000 | 1.149 |
| `femur_l` | 0.850 | 1.000 | 1.150 |
| `tibia_l` | 0.851 | 1.000 | 1.149 |
| `talus_l` | 0.850 | 1.000 | 1.150 |
| `calcn_l` | 0.851 | 1.000 | 1.149 |
| `toes_l` | 0.850 | 1.000 | 1.150 |
| `patella_l` | 0.851 | 1.000 | 1.149 |
| `torso` | 0.850 | 1.000 | 1.150 |

## Speed and accuracy tiers

`load_model(name, variant=...)` selects one of these. The accuracy figures below the table are for the default tier.

| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) | C++ plain (ms) | Python fused (ms) |
|---|---|---|---|---|---|---|
| `accurate` | 256×2 | 0.0093 | 0.0611 | 0.316 ± 0.009 | 0.882 ± 0.045 | 0.610 ± 0.037 |
| `fast` | 128×2 | 0.0157 | 0.1035 | 0.094 ± 0.006 | 0.231 ± 0.023 | 0.322 ± 0.029 |
| `extreme` | 64×2 | 0.0317 | 0.1901 | 0.033 ± 0.003 | 0.079 ± 0.004 | 0.228 ± 0.013 |

Latency is one pose on a single pinned core, mean ± standard deviation over 20000 frames. The distribution is right-skewed, so the p99 is the figure a real-time budget must accommodate: `accurate` 0.358 ms, `fast` 0.110 ms, `extreme` 0.049 ms.

- `accurate`: Default. Most accurate; use for analysis, calibration and training.
- `fast`: Real-time default.
- `extreme`: Lowest latency; the tightest margin, so check it against your tolerance.

Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.

## Aggregate accuracy (held-out)

Scored on 36,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.017 (0.005–0.059) mm | 0.009% (0.003–0.037) | 0.10% (0.05–0.18) |
| moment arm | 0.034 (0.010–0.096) mm | 0.061% (0.022–0.147) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.023°** (0.006–0.085°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 0.111 mm | 0.349 mm | 224.04 mm |
| moment arm | 0.125 mm | 0.353 mm | 78.94 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![surrogate vs OpenSim](validation/agreement.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 0.02°**, p95 0.33°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) This is each muscle's pull on the body its path ends on.

**Per (muscle, body) pair.** The network gives the force per unit tension each muscle applies to every body it loads, in that body's frame: 186 pairs over 80 muscles. 154 sit at one end of their muscle's path and are unit vectors; 32 are on a body the path passes through (a patella, a wrap surface's bone), where the path's entry and exit sum to a resultant whose magnitude is generally not 1.

| pairs | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| path ends (unit) | 154 | 0.022° (0.219°) | — |
| passed through (resultant) | 32 | 0.028° (0.608°) | 0.0005 (0.0114) |

Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is scored only where |v| > 0.1: it goes to zero as a wrap disengages, and the direction of a vanishing vector means nothing. 0 held-out targets OpenSim did not supply (a failed wrap solve) are excluded.

| body | pairs | of which unit | unit angle median | resultant error median |
|---|---|---|---|---|
| `calcn_l` | 11 | 7 | 0.005° | 0.0002 |
| `calcn_r` | 11 | 7 | 0.005° | 0.0002 |
| `femur_l` | 27 | 23 | 0.066° | 0.0008 |
| `femur_r` | 27 | 22 | 0.059° | 0.0011 |
| `patella_l` | 4 | 0 | — | 0.0008 |
| `patella_r` | 4 | 0 | — | 0.0008 |
| `pelvis` | 50 | 47 | 0.048° | 0.0058 |
| `tibia_l` | 22 | 20 | 0.008° | 0.0003 |
| `tibia_r` | 22 | 20 | 0.008° | 0.0002 |
| `toes_l` | 4 | 4 | 0.003° | — |
| `toes_r` | 4 | 4 | 0.003° | — |

**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force its path applies to everything below the joint, per unit tension, in the joint's child frame: the joint's contact force is minus the sum, over the crossings on it, of muscle force times this vector. 136 crossings over 12 joints. 88 are a pair -- the muscle touches only the joint's child below it -- and repeat that pair's figure; 48 are learned, on a sub-network of their own per muscle group. 125 cross the joint once and are unit vectors; 11 cross it more than once -- into and out of a body the path passes through, or back over a wrap -- and are resultants.

| crossings | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| one segment across (unit) | 125 | 0.009° (0.183°) | — |
| resultant | 11 | 0.049° (0.910°) | 0.0011 (0.0174) |

| kind | crossings | of which unit | unit angle median (p95) | resultant error median (p95) |
|---|---|---|---|---|
| served by a pair | 88 | 77 | 0.021° (0.246°) | 0.0011 (0.0174) |
| learned | 48 | 48 | 0.005° (0.024°) | — (—) |

0 held-out targets OpenSim did not supply are excluded.

| joint | crossings | learned | unit angle median | resultant error median |
|---|---|---|---|---|
| `hip_r` | 25 | 7 | 0.052° | 0.0064 |
| `walker_knee_r` | 13 | 2 | 0.015° | — |
| `ankle_r` | 11 | 11 | 0.004° | — |
| `subtalar_r` | 11 | 4 | 0.004° | — |
| `mtp_r` | 4 | 0 | 0.003° | — |
| `patellofemoral_r` | 4 | 0 | — | 0.0008 |
| `hip_l` | 25 | 7 | 0.059° | 0.0095 |
| `walker_knee_l` | 13 | 2 | 0.014° | — |
| `ankle_l` | 11 | 11 | 0.004° | — |
| `subtalar_l` | 11 | 4 | 0.004° | — |
| `mtp_l` | 4 | 0 | 0.003° | — |
| `patellofemoral_l` | 4 | 0 | — | 0.0008 |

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

<details><summary><b>group: ankle_angle_r</b> (9 muscles)</summary>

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

<details><summary><b>group: ankle_angle_l</b> (9 muscles)</summary>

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

<details><summary><b>group: ankle_angle_r, knee_angle_r</b> (2 muscles)</summary>

![gaslat_r](validation/muscles/gaslat_r.png)
![gasmed_r](validation/muscles/gasmed_r.png)

</details>

<details><summary><b>group: ankle_angle_l, knee_angle_l</b> (2 muscles)</summary>

![gaslat_l](validation/muscles/gaslat_l.png)
![gasmed_l](validation/muscles/gasmed_l.png)

</details>

## Notes on this model

### The pelvis takes three scale factors, and it has to

`pelvis_x`, `pelvis_y` and `pelvis_z` are separate inputs; every other segment takes one
isotropic factor. The reason is measured, not stylistic: a 20% pelvis stretch moves
`psoas_r` by **6.6, 24.9 and 1.9 mm** on the three axes, 50 of the 80 muscles separate
the axes by more than 1 mm, and `bflh_r` changes sign between them.

Collapsing that into one factor puts the model outside the tolerance this package
advertises. %MFE (length / moment arm) against the 0.10 / 0.25 reference:

| model | anisotropic subjects | isotropic subjects |
|---|---|---|
| single pelvis factor | 0.4389 / 0.6958 (**fails both**) | 0.0112 / 0.0813 |
| per-axis, trained on the new draw alone | 0.0139 / 0.1006 | 0.0503 / 0.1349 |
| **per-axis, 240k merged (shipped)** | **0.0101 / 0.0665** | **0.0090 / 0.0543** |

The shipped model is better than the old one in *both* regimes, so there is no case where
the single-factor version was preferable.

Two details worth keeping. Training on the new anisotropic draw alone cost 4.5x on
isotropic subjects, because none of its 120,000 rows have the three axes within 1% of each
other, leaving the diagonal at the edge of the training distribution; merging the previous
isotropic rows back in removes that trade, and needed no OpenSim, since an isotropic draw
`f` *is* `(f, f, f)` and its recorded lengths were computed from exactly that `Vec3`. And
this is not the anisotropic version of the hand model's independent-bone problem: the
pelvis carries ten wrap cylinders and OpenSim scales them coherently under non-uniform
factors, projecting onto each cylinder's own axes.

### Where the residual error is

The worst-fitting muscles are the ones with the most wrapping, `glmax1` in particular.
Two tests in the suite are marked `xfail` for this. They assert on the worst case of a
swept range rather than on the aggregate, and the worst case is set by sampled poses a
body cannot reach, where OpenSim's own muscle path degenerates and returns lengths far
outside the physiological range. The robust training objective deliberately does not chase
those samples, so the residual is intended behaviour rather than an unfitted model.

Densifying the sampling at wrap transitions was considered and rejected: OpenSim's path
length is only piecewise smooth there, those discontinuities are substantially artefacts
of the wrapping algorithm rather than physiology, and reproducing them more sharply is the
opposite of what this method is for. The aggregate figures in the card are the accuracy
claim, and p95 is reported next to max for exactly this reason.

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.

_Pelvis scaled per axis (pelvis_x/y/z); trained on 240000 samples, the off-diagonal draw plus the earlier isotropic one lifted onto the diagonal._
