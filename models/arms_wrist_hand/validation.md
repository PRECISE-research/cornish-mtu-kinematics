# Validation — `arms_wrist_hand`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `Hand_Wrist_Model_for_development.osim` (sha256 `9a88909ca27d…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 43 · Coordinates: 23 · Scale segments: 0

### Training data

- Samples: **15,000** total — 12,750 for training, 2,250 held out (15%, seed 20260721)
- Poses: **15,000**, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **none** (scale-free model; trained at the source model's own dimensions)
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

## Aggregate accuracy (held-out)

Scored on 2,250 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE** — the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.009 (0.001–0.044) mm | 0.026% (0.007–0.096) | 0.10% (0.05–0.18) |
| moment arm | 0.029 (0.007–0.096) mm | 0.433% (0.101–1.277) | 0.25% (0.11–0.47) |

Line of action — an orientation error, so **not** normalised, measured as `atan2(|a×b|, a·b)`: **1.122°** (0.631–1.882°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 0.642 mm | 0.528 mm | 460.38 mm |
| moment arm | 0.131 mm | 0.385 mm | 273.39 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by — measured at 1.1–1.2× a robust (0.5–99.5 percentile) range — so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![length](validation/length_scatter.png)
![moment arm](validation/moment_arm_scatter.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 1.12°**, p95 3.72°. (An untrained loa head reads ~90°, i.e. random — this is the check that catches it.)

![line of action](validation/loa_error_hist.png)
![per-muscle mLOA error](validation/per_muscle_loa_error.png)

## Per-muscle length & moment arm vs DOF (live OpenSim, scale=1)

Surrogate (dashed) vs live OpenSim (solid), one column per spanned coordinate: **musculotendon length on top, moment arm below**. Other coordinates held at their defaults.

<details><summary><b>group: deviation, flexion</b> (6 muscles)</summary>

![ECRB](validation/muscles/ECRB.png)
![ECRL](validation/muscles/ECRL.png)
![ECU](validation/muscles/ECU.png)
![FCR](validation/muscles/FCR.png)
![FCU](validation/muscles/FCU.png)
![PL](validation/muscles/PL.png)

</details>

<details><summary><b>group: cmc_abduction, cmc_flexion, mp_flexion</b> (4 muscles)</summary>

![ADPo](validation/muscles/ADPo.png)
![ADPt](validation/muscles/ADPt.png)
![APB](validation/muscles/APB.png)
![FPB](validation/muscles/FPB.png)

</details>

<details><summary><b>group: 4cmc_flexion, 5mcp_abduction, 5mcp_flexion, 5md_flexion, 5pm_flexion, deviation, flexion</b> (3 muscles)</summary>

![EDCL](validation/muscles/EDCL.png)
![EDM](validation/muscles/EDM.png)
![FDPL](validation/muscles/FDPL.png)

</details>

<details><summary><b>group: 2mcp_abduction, 2mcp_flexion, 2md_flexion, 2pm_flexion, deviation, flexion</b> (3 muscles)</summary>

![EDCI](validation/muscles/EDCI.png)
![EIP](validation/muscles/EIP.png)
![FDPI](validation/muscles/FDPI.png)

</details>

<details><summary><b>group: 5mcp_abduction, 5mcp_flexion</b> (3 muscles)</summary>

![3rdPI](validation/muscles/3rdPI.png)
![ADM](validation/muscles/ADM.png)
![FDM](validation/muscles/FDM.png)

</details>

<details><summary><b>group: 2mcp_abduction, 2mcp_flexion</b> (3 muscles)</summary>

![1stDI_MC2](validation/muscles/1stDI_MC2.png)
![1stPI](validation/muscles/1stPI.png)
![LUMI](validation/muscles/LUMI.png)

</details>

<details><summary><b>group: 3mcp_abduction, 3mcp_flexion</b> (3 muscles)</summary>

![2ndDI](validation/muscles/2ndDI.png)
![3rdDI](validation/muscles/3rdDI.png)
![LUMM](validation/muscles/LUMM.png)

</details>

<details><summary><b>group: 4cmc_flexion, 4mcp_abduction, 4mcp_flexion, 4md_flexion, 4pm_flexion, deviation, flexion</b> (2 muscles)</summary>

![EDCR](validation/muscles/EDCR.png)
![FDPR](validation/muscles/FDPR.png)

</details>

<details><summary><b>group: 3mcp_abduction, 3mcp_flexion, 3md_flexion, 3pm_flexion, deviation, flexion</b> (2 muscles)</summary>

![EDCM](validation/muscles/EDCM.png)
![FDPM](validation/muscles/FDPM.png)

</details>

<details><summary><b>group: cmc_abduction, cmc_flexion, deviation, flexion, ip_flexion, mp_flexion</b> (2 muscles)</summary>

![EPL](validation/muscles/EPL.png)
![FPL](validation/muscles/FPL.png)

</details>

<details><summary><b>group: 4cmc_flexion, 4mcp_abduction, 4mcp_flexion</b> (2 muscles)</summary>

![2ndPI](validation/muscles/2ndPI.png)
![LUMR](validation/muscles/LUMR.png)

</details>

<details><summary><b>group: 4cmc_flexion, 5mcp_abduction, 5mcp_flexion, 5pm_flexion, deviation, flexion</b> (1 muscles)</summary>

![FDSL](validation/muscles/FDSL.png)

</details>

<details><summary><b>group: 4cmc_flexion, 4mcp_abduction, 4mcp_flexion, 4pm_flexion, deviation, flexion</b> (1 muscles)</summary>

![FDSR](validation/muscles/FDSR.png)

</details>

<details><summary><b>group: 3mcp_abduction, 3mcp_flexion, 3pm_flexion, deviation, flexion</b> (1 muscles)</summary>

![FDSM](validation/muscles/FDSM.png)

</details>

<details><summary><b>group: 2mcp_abduction, 2mcp_flexion, 2pm_flexion, deviation, flexion</b> (1 muscles)</summary>

![FDSI](validation/muscles/FDSI.png)

</details>

<details><summary><b>group: cmc_abduction, cmc_flexion, deviation, flexion, mp_flexion</b> (1 muscles)</summary>

![EPB](validation/muscles/EPB.png)

</details>

<details><summary><b>group: cmc_abduction, cmc_flexion, deviation, flexion</b> (1 muscles)</summary>

![APL](validation/muscles/APL.png)

</details>

<details><summary><b>group: cmc_abduction, cmc_flexion</b> (1 muscles)</summary>

![OPP](validation/muscles/OPP.png)

</details>

<details><summary><b>group: 2mcp_abduction, 2mcp_flexion, cmc_abduction, cmc_flexion</b> (1 muscles)</summary>

![1stDI_MC1](validation/muscles/1stDI_MC1.png)

</details>

<details><summary><b>group: 4mcp_abduction, 4mcp_flexion</b> (1 muscles)</summary>

![4thDI](validation/muscles/4thDI.png)

</details>

<details><summary><b>group: 4cmc_flexion, 5mcp_abduction, 5mcp_flexion</b> (1 muscles)</summary>

![LUML](validation/muscles/LUML.png)

</details>

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **wrapping muscles** at range-of-motion extremes (where the surrogate smooths OpenSim's wrapping discontinuities rather than reproducing them), and **thinly-sampled corners** of a high-DOF coordinate space. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.

_Notes: Built by cornish-mtu-add-model._
