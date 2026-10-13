# Validation: `arm26`

Predicted vs OpenSim. **Aggregate** figures use the held-out split of the cached samples (engine-free); the **per-muscle length-vs-DOF** figures are live OpenSim sweeps at scale=1 with other coordinates held at their defaults. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `arm26.osim` (sha256 `e2224d0044eb…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 6 · Coordinates: 2 · Scale segments: 3

### Training data

- Samples: **100,000** total, 85,000 for training, 15,000 held out (15%, seed 20260721)
- Poses: **400** per scaled model, Latin-hypercube sampled across each coordinate's range of motion
- Anthropometric scaling: **250 scaled models**, factors spanning **0.850-1.150** over 3 factors, one per segment
- Network: 2×256 silu sub-networks per muscle group, 300 epochs

Every segment takes one isotropic factor, applied equally to x, y and z. The surrogate takes the factors as inputs, so a subject is represented by choosing them rather than by refitting.

| segment | scale factor: min | median | max |
|---|---|---|---|
| `base` | 0.851 | 1.000 | 1.150 |
| `r_humerus` | 0.851 | 1.000 | 1.150 |
| `r_ulna_radius_hand` | 0.850 | 1.000 | 1.150 |

## Speed and accuracy tiers

`load_model(name, variant=...)` selects one of these. The accuracy figures below the table are for the default tier.

| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) | C++ plain (ms) | Python fused (ms) |
|---|---|---|---|---|---|---|
| `accurate` | 256×2 | 0.0250 | 0.1494 | 0.048 ± 0.004 | 0.114 ± 0.006 | 0.226 ± 0.078 |
| `fast` | 128×2 | 0.0411 | 0.2234 | 0.013 ± 0.001 | 0.027 ± 0.001 | 0.202 ± 0.014 |

Latency is one pose on a single pinned core, mean ± standard deviation over 20000 frames. The distribution is right-skewed, so the p99 is the figure a real-time budget must accommodate: `accurate` 0.064 ms, `fast` 0.017 ms.

- `accurate`: Default. Most accurate; use for analysis, calibration and training.
- `fast`: Real-time default.

Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.

## Aggregate accuracy (held-out)

Scored on 15,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.032 (0.013–0.498) mm | 0.025% (0.010–0.211) | 0.10% (0.05–0.18) |
| moment arm | 0.050 (0.020–0.131) mm | 0.149% (0.062–0.346) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.062°** (0.028–0.141°). Reference: 0.03–0.09° per attachment body.

Tail behaviour, which the medians above deliberately do not show:

| quantity | mean | p95 | max |
|---|---|---|---|
| length | 0.567 mm | 3.091 mm | 114.80 mm |
| moment arm | 0.202 mm | 0.879 mm | 78.58 mm |

A fraction of a percent of sampled poses are anatomically impossible, and OpenSim's muscle path degenerates there; those samples set `max` and inflate the mean, which is why the median is the headline and the mean is shown beside it. They also widen the peak-to-peak range that %MFE divides by (measured at 1.1-1.2x a robust 0.5-99.5 percentile range), so %MFE here is flattered by roughly that factor relative to a model whose sampled grid contains no such poses.

![surrogate vs OpenSim](validation/agreement.png)
![per-muscle length RMSE](validation/per_muscle_rmse.png)
![error distributions](validation/error_hist.png)

## Line of action

Surrogate mLOA vs OpenSim on the held-out split: **median 0.06°**, p95 0.49°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) This is each muscle's pull on the body its path ends on.

**Per (muscle, body) pair.** The network gives the force per unit tension each muscle applies to every body it loads, in that body's frame: 15 pairs over 6 muscles. 11 sit at one end of their muscle's path and are unit vectors; 4 are on a body the path passes through (a patella, a wrap surface's bone), where the path's entry and exit sum to a resultant whose magnitude is generally not 1.

| pairs | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| path ends (unit) | 11 | 0.089° (0.849°) | — |
| passed through (resultant) | 4 | 0.407° (3.409°) | 0.0068 (0.0529) |

Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is scored only where |v| > 0.1: it goes to zero as a wrap disengages, and the direction of a vanishing vector means nothing. 2 held-out targets OpenSim did not supply (a failed wrap solve) are excluded.

| body | pairs | of which unit | unit angle median | resultant error median |
|---|---|---|---|---|
| `base` | 3 | 2 | 0.202° | 0.0078 |
| `r_humerus` | 6 | 3 | 0.107° | 0.0063 |
| `r_ulna_radius_hand` | 6 | 6 | 0.062° | — |

**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force its path applies to everything below the joint, per unit tension, in the joint's child frame: the joint's contact force is minus the sum, over the crossings on it, of muscle force times this vector. 9 crossings over 2 joints. 6 are a pair -- the muscle touches only the joint's child below it -- and repeat that pair's figure; 3 are learned, on a sub-network of their own per muscle group. 8 cross the joint once and are unit vectors; 1 cross it more than once -- into and out of a body the path passes through, or back over a wrap -- and are resultants.

| crossings | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| one segment across (unit) | 8 | 0.075° (1.221°) | — |
| resultant | 1 | 0.583° (2.971°) | 0.0116 (0.0539) |

| kind | crossings | of which unit | unit angle median (p95) | resultant error median (p95) |
|---|---|---|---|---|
| served by a pair | 6 | 6 | 0.062° (0.487°) | — (—) |
| learned | 3 | 2 | 0.171° (3.053°) | 0.0116 (0.0539) |

1 held-out targets OpenSim did not supply are excluded.

| joint | crossings | learned | unit angle median | resultant error median |
|---|---|---|---|---|
| `r_shoulder` | 3 | 3 | 0.171° | 0.0116 |
| `r_elbow` | 6 | 0 | 0.062° | — |

![line of action](validation/loa_error_hist.png)
![per-muscle mLOA error](validation/per_muscle_loa_error.png)

## Per-muscle length & moment arm vs DOF (live OpenSim, scale=1)

Surrogate (dashed) vs live OpenSim (solid), one column per spanned coordinate: **musculotendon length on top, moment arm below**. Other coordinates held at their defaults.

<details><summary><b>group: r_elbow_flex, r_shoulder_elev</b> (3 muscles)</summary>

![BIClong](validation/muscles/BIClong.png)
![BICshort](validation/muscles/BICshort.png)
![TRIlong](validation/muscles/TRIlong.png)

</details>

<details><summary><b>group: r_elbow_flex</b> (3 muscles)</summary>

![BRA](validation/muscles/BRA.png)
![TRIlat](validation/muscles/TRIlat.png)
![TRImed](validation/muscles/TRImed.png)

</details>

## Notes on this model

### OpenSim returns no moment arm for `BIClong` at 1% of poses

2,102 of `BIClong`'s 200,000 moment-arm targets (1.05%) are NaN. Its length is valid at
every one of them, and no other muscle in the model produces a single NaN.

`BIClong` is the only muscle here whose sole wrap object is an ellipsoid, but `TRIlong`
wraps that same class of surface, plus two cylinders, and is clean, so "ellipsoids fail"
is not the finding. What is established is that the failure is confined to one muscle's
path and affects the derivative only.

These samples are **kept, not repaired**: a wrap solve that does not converge is a fact
about the model, and substituting a value would be inventing data. Training and every
reported metric exclude non-finite targets and report how many were excluded, so the
exclusion is visible rather than silent. This is why the package handles NaN in four
separate places (the trainer, the sampler's report, `evaluate`, and `_metrics`); three of
them were added only after arm26 exposed the gap.

### Two tiers, not three

`accurate` and `fast` ship. `extreme` (64×2) was trained and is **not** shipped: it reaches
0.3104% moment-arm %MFE against the 0.25% reference.

The trade it offers is one this model does not need. Measured on one core:

| tier | length %MFE | moment arm %MFE | C++/Eigen |
|---|---|---|---|
| `accurate` | 0.0250 | 0.1494 | 0.048 ms |
| `fast` | 0.0411 | 0.2234 | 0.013 ms |
| `extreme` (not shipped) | 0.0559 | 0.3104 | 0.005 ms |

With 6 muscles and 2 coordinates the **default tier already runs at 0.048 ms**, inside the
0.1 ms real-time budget on its own. The smallest tier would buy latency the model does not
need at an accuracy outside the published reference, so it is dropped rather than shipped
with a caveat.

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.


