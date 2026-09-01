# Validation: `gait10dof18musc`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `gait10dof18musc_subject01.osim` (sha256 `6b8c9773752f…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 18 · Coordinates: 6 · Scale segments: 0

### Training data

- Samples: **40,000** total, 34,000 for training, 6,000 held out (15%, seed 20260721)
- Poses: **40,000**, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **none** (scale-free model; trained at the source model's own dimensions)
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

## Aggregate accuracy (held-out)

Scored on 6,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.009 (0.001–0.228) mm | 0.006% (0.001–0.143) | 0.10% (0.05–0.18) |
| moment arm | 0.043 (0.012–0.122) mm | 0.072% (0.020–0.293) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.034°** (0.010–0.088°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 0.501 mm | 2.391 mm | 15.64 mm |
| moment arm | 0.159 mm | 0.857 mm | 8.70 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![surrogate vs OpenSim](validation/agreement.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 0.03°**, p95 0.54°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.)

![line of action](validation/loa_error_hist.png)
![per-muscle mLOA error](validation/per_muscle_loa_error.png)

## Per-muscle length & moment arm vs DOF (live OpenSim, scale=1)

Surrogate (dashed) vs live OpenSim (solid), one column per spanned coordinate: **musculotendon length on top, moment arm below**. Other coordinates held at their defaults.

<details><summary><b>group: hip_flexion_r, knee_angle_r</b> (2 muscles)</summary>

![hamstrings_r](validation/muscles/hamstrings_r.png)
![rect_fem_r](validation/muscles/rect_fem_r.png)

</details>

<details><summary><b>group: knee_angle_r</b> (2 muscles)</summary>

![bifemsh_r](validation/muscles/bifemsh_r.png)
![vasti_r](validation/muscles/vasti_r.png)

</details>

<details><summary><b>group: hip_flexion_r</b> (2 muscles)</summary>

![glut_max_r](validation/muscles/glut_max_r.png)
![iliopsoas_r](validation/muscles/iliopsoas_r.png)

</details>

<details><summary><b>group: ankle_angle_r</b> (2 muscles)</summary>

![soleus_r](validation/muscles/soleus_r.png)
![tib_ant_r](validation/muscles/tib_ant_r.png)

</details>

<details><summary><b>group: hip_flexion_l, knee_angle_l</b> (2 muscles)</summary>

![hamstrings_l](validation/muscles/hamstrings_l.png)
![rect_fem_l](validation/muscles/rect_fem_l.png)

</details>

<details><summary><b>group: knee_angle_l</b> (2 muscles)</summary>

![bifemsh_l](validation/muscles/bifemsh_l.png)
![vasti_l](validation/muscles/vasti_l.png)

</details>

<details><summary><b>group: hip_flexion_l</b> (2 muscles)</summary>

![glut_max_l](validation/muscles/glut_max_l.png)
![iliopsoas_l](validation/muscles/iliopsoas_l.png)

</details>

<details><summary><b>group: ankle_angle_l</b> (2 muscles)</summary>

![soleus_l](validation/muscles/soleus_l.png)
![tib_ant_l](validation/muscles/tib_ant_l.png)

</details>

<details><summary><b>group: ankle_angle_r, knee_angle_r</b> (1 muscles)</summary>

![gastroc_r](validation/muscles/gastroc_r.png)

</details>

<details><summary><b>group: ankle_angle_l, knee_angle_l</b> (1 muscles)</summary>

![gastroc_l](validation/muscles/gastroc_l.png)

</details>

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.


