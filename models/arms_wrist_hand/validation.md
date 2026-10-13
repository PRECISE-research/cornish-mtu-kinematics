# Validation: `arms_wrist_hand`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `Hand_Wrist_Model_for_development.osim` (sha256 `9a88909ca27d…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 43 · Coordinates: 23 · Scale segments: 10

### Training data

- Samples: **100,000** total, 85,000 for training, 15,000 held out (15%, seed 20260721)
- Poses: **400** per scaled model, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **250 scaled models**, factors spanning **0.850-1.150** over 10 factors, one per segment
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

Every segment takes one isotropic factor, applied equally to x, y and z. The surrogate takes the factors as inputs, so a subject is represented by choosing them rather than by refitting.

| segment | scale factor: min | median | max |
|---|---|---|---|
| `clavicle` | 0.851 | 1.000 | 1.150 |
| `scapula` | 0.851 | 1.000 | 1.150 |
| `humerus` | 0.850 | 1.000 | 1.150 |
| `forearm` | 0.850 | 1.000 | 1.150 |
| `carpus` | 0.851 | 1.000 | 1.149 |
| `thumb` | 0.851 | 1.000 | 1.149 |
| `digit2` | 0.851 | 1.000 | 1.149 |
| `digit3` | 0.851 | 1.000 | 1.150 |
| `digit4` | 0.850 | 1.000 | 1.149 |
| `digit5` | 0.851 | 0.999 | 1.150 |

## Speed and accuracy tiers

`load_model(name, variant=...)` selects one of these. The accuracy figures below the table are for the default tier.

| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) | C++ plain (ms) | Python fused (ms) |
|---|---|---|---|---|---|---|
| `accurate` | 256×2 | 0.0113 | 0.1135 | 0.399 ± 0.037 | 1.161 ± 0.152 | 0.817 ± 0.046 |
| `fast` | 128×2 | 0.0160 | 0.1723 | 0.123 ± 0.013 | 0.285 ± 0.036 | 0.378 ± 0.024 |
| `extreme` | 64×2 | 0.0220 | 0.2398 | 0.045 ± 0.006 | 0.089 ± 0.008 | 0.258 ± 0.032 |

Latency is one pose on a single pinned core, mean ± standard deviation over 20000 frames. The distribution is right-skewed, so the p99 is the figure a real-time budget must accommodate: `accurate` 0.475 ms, `fast` 0.172 ms, `extreme` 0.076 ms.

- `accurate`: Default. Most accurate; use for analysis, calibration and training.
- `fast`: Real-time default. Moment arm at 69% of the reference budget.
- `extreme`: Lowest latency, and the tightest margin shipped: the moment arm is at 96% of the 0.25% budget. Verify against your own tolerance.

Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.

## Aggregate accuracy (held-out)

Scored on 15,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.008 (0.002–0.047) mm | 0.011% (0.004–0.037) | 0.10% (0.05–0.18) |
| moment arm | 0.011 (0.003–0.034) mm | 0.114% (0.037–0.318) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.012°** (0.006–0.028°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 1.022 mm | 1.249 mm | 461.56 mm |
| moment arm | 0.062 mm | 0.165 mm | 193.20 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![surrogate vs OpenSim](validation/agreement.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 0.01°**, p95 0.11°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) This is each muscle's pull on the body its path ends on.

**Per (muscle, body) pair.** The network gives the force per unit tension each muscle applies to every body it loads, in that body's frame: 200 pairs over 43 muscles. 86 sit at one end of their muscle's path and are unit vectors; 114 are on a body the path passes through (a patella, a wrap surface's bone), where the path's entry and exit sum to a resultant whose magnitude is generally not 1.

| pairs | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| path ends (unit) | 86 | 0.010° (0.091°) | — |
| passed through (resultant) | 114 | 0.122° (0.863°) | 0.0017 (0.0072) |

Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is scored only where |v| > 0.1: it goes to zero as a wrap disengages, and the direction of a vanishing vector means nothing. 8 held-out targets OpenSim did not supply (a failed wrap solve) are excluded.

| body | pairs | of which unit | unit angle median | resultant error median |
|---|---|---|---|---|
| `2distph` | 3 | 3 | 0.012° | — |
| `2midph` | 4 | 1 | 0.030° | 0.0015 |
| `2proxph` | 8 | 4 | 0.011° | 0.0023 |
| `3distph` | 2 | 2 | 0.010° | — |
| `3midph` | 3 | 1 | 0.009° | 0.0010 |
| `3proxph` | 6 | 3 | 0.007° | 0.0012 |
| `4distph` | 2 | 2 | 0.009° | — |
| `4midph` | 3 | 1 | 0.007° | 0.0013 |
| `4proxph` | 6 | 3 | 0.011° | 0.0019 |
| `5distph` | 3 | 3 | 0.005° | — |
| `5midph` | 4 | 1 | 0.012° | 0.0016 |
| `5proxph` | 8 | 4 | 0.034° | 0.0023 |
| `capitate` | 23 | 10 | 0.013° | 0.0019 |
| `distal_thumb` | 2 | 2 | 0.015° | — |
| `fifthmc` | 8 | 3 | 0.052° | 0.0022 |
| `firstmc` | 6 | 3 | 0.008° | 0.0028 |
| `firstmc1` | 2 | 0 | — | 0.0015 |
| `fourthmc` | 9 | 2 | 0.008° | 0.0012 |
| `humerus` | 13 | 13 | 0.007° | — |
| `proximal_row` | 20 | 0 | — | 0.0025 |
| `proximal_thumb` | 7 | 5 | 0.014° | 0.0023 |
| `radius` | 24 | 3 | 0.019° | 0.0016 |
| `secondmc` | 8 | 3 | 0.016° | 0.0019 |
| `thirdmc` | 11 | 6 | 0.009° | 0.0011 |
| `trapezium` | 5 | 0 | — | 0.0007 |
| `ulna` | 10 | 8 | 0.004° | 0.0010 |

**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force its path applies to everything below the joint, per unit tension, in the joint's child frame: the joint's contact force is minus the sum, over the crossings on it, of muscle force times this vector. 199 crossings over 25 joints. 51 are a pair -- the muscle touches only the joint's child below it -- and repeat that pair's figure; 148 are learned, on a sub-network of their own per muscle group. 188 cross the joint once and are unit vectors; 11 cross it more than once -- into and out of a body the path passes through, or back over a wrap -- and are resultants.

| crossings | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| one segment across (unit) | 188 | 0.022° (0.184°) | — |
| resultant | 11 | 0.103° (0.464°) | 0.0023 (0.0114) |

| kind | crossings | of which unit | unit angle median (p95) | resultant error median (p95) |
|---|---|---|---|---|
| served by a pair | 51 | 47 | 0.012° (0.107°) | 0.0008 (0.0026) |
| learned | 148 | 141 | 0.029° (0.202°) | 0.0035 (0.0158) |

7 held-out targets OpenSim did not supply are excluded.

| joint | crossings | learned | unit angle median | resultant error median |
|---|---|---|---|---|
| `elbow` | 13 | 13 | 0.015° | — |
| `radioulnar` | 21 | 21 | 0.008° | — |
| `radiocarpal` | 24 | 24 | 0.066° | 0.0033 |
| `wrist_hand` | 24 | 19 | 0.068° | 0.0040 |
| `CMC3` | 8 | 3 | 0.010° | 0.0007 |
| `CMC4` | 8 | 5 | 0.011° | 0.0009 |
| `CMC5` | 5 | 5 | 0.038° | — |
| `_5MCP` | 8 | 4 | 0.055° | — |
| `_5prox-midph_b` | 4 | 3 | 0.039° | — |
| `_4MCP` | 6 | 3 | 0.030° | — |
| `_4prox-midph_b` | 3 | 2 | 0.028° | — |
| `_3MCP` | 6 | 3 | 0.016° | — |
| `_3prox-midph_b` | 3 | 2 | 0.021° | — |
| `CMC2` | 5 | 5 | 0.024° | 0.0028 |
| `_2MCP` | 8 | 4 | 0.022° | 0.0036 |
| `_2prox-midph_b` | 4 | 3 | 0.053° | — |
| `_5mid-distph` | 3 | 0 | 0.005° | — |
| `_4mid-distph` | 2 | 0 | 0.009° | — |
| `_3mid-distph` | 2 | 0 | 0.010° | — |
| `_2mid-distph` | 3 | 0 | 0.012° | — |
| `cap_trpzm` | 10 | 10 | 0.008° | — |
| `CMC1a` | 10 | 10 | 0.017° | — |
| `CMC1b` | 10 | 7 | 0.013° | — |
| `MCP` | 7 | 2 | 0.020° | — |
| `IP` | 2 | 0 | 0.015° | — |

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

## Notes on this model

### Anthropometric scaling is grouped, and it had to be

The ten scale factors cover all 30 bodies: each finger (metacarpal plus its phalanges)
scales as a unit, as do the carpus and the forearm.

Scaling each of the 30 bones independently was built and measured first. Wrap surfaces
scale with the body they attach to, so independent factors leave a tendon's wrap geometry
inconsistent with the bones it passes between and OpenSim's path solver breaks down: that
build returned musculotendon lengths up to **715 m**, with 2.17% of rows above 1 m and
**78 of 200 scaled models (39%) degenerate**. With grouped factors it is **0 of 250**, and
the largest sampled length is a physiological 0.87 m.

Grouping also made the fit easier rather than harder. The input space fell from 53 to 33
dimensions and the length training loss went from ~0.40 to 0.026, below even the
scale-free build's ~0.052, so a model *with* anthropometric scaling now trains better than
the one without it.

### Read the median and p95, not the maximum

The maximum length error is large (≈0.46 m) against a p95 of 1.2 mm. That tail is
anatomically impossible **poses**, not a scaling problem: uniform Latin-hypercube sampling
over 23 finger and wrist coordinates generates hand postures a hand cannot adopt, and
OpenSim's tendon path degenerates there. The training objective is deliberately robust to
them and the surrogate does not follow them, which is the intended behaviour, not a
defect, but it does mean the maximum describes the sampling rather than the fit.

See [PROVENANCE.md](PROVENANCE.md) for the model's source, structure and checksums.

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.


