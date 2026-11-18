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

## Speed and accuracy tiers

`load_model(name, variant=...)` selects one of these. The accuracy figures below the table are for the default tier.

| variant | network | length %MFE | moment arm %MFE | C++ +Eigen (ms) | C++ plain (ms) | Python fused (ms) |
|---|---|---|---|---|---|---|
| `accurate` | 256×2 | 0.0060 | 0.0721 | 0.181 ± 0.007 | 0.514 ± 0.017 | 0.585 ± 0.032 |
| `fast` | 128×2 | 0.0122 | 0.1012 | 0.053 ± 0.002 | 0.120 ± 0.003 | 0.326 ± 0.022 |
| `extreme` | 64×2 | 0.0240 | 0.1513 | 0.019 ± 0.003 | 0.037 ± 0.004 | 0.234 ± 0.012 |

Latency is one pose on a single pinned core, mean ± standard deviation over 20000 frames. The distribution is right-skewed, so the p99 is the figure a real-time budget must accommodate: `accurate` 0.218 ms, `fast` 0.060 ms, `extreme` 0.035 ms.

- `accurate`: Default. Most accurate; use for analysis, calibration and training.
- `fast`: Real-time default.
- `extreme`: Lowest latency; the tightest margin, so check it against your tolerance.

Reference tolerances (Cornish et al. 2024): length 0.10%, moment arm 0.25%.

## Aggregate accuracy (held-out)

Scored on 6,000 held-out samples (the full held-out split).

Reported as Cornish et al. do: **MFE**, the median fitting error against OpenSim, with its interquartile range, in absolute units and as **%MFE**: the same error relative to the **range** the quantity spans over the sampled poses. Median rather than mean because these residuals are not normally distributed.

| quantity | MFE (IQR) | %MFE (IQR) | reference %MFE |
|---|---|---|---|
| length | 0.009 (0.001–0.228) mm | 0.006% (0.001–0.143) | 0.10% (0.05–0.18) |
| moment arm | 0.043 (0.012–0.122) mm | 0.072% (0.020–0.293) | 0.25% (0.11–0.47) |

Line of action is an orientation error, so **not** normalised. Measured as `atan2(|a×b|, a·b)`: **0.035°** (0.010–0.088°). Reference: 0.03–0.09° per attachment body.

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

Surrogate mLOA vs OpenSim on the held-out split: **median 0.03°**, p95 0.54°. (An untrained loa head reads ~90°, i.e. random; this is the check that catches it.) This is each muscle's pull on the body its path ends on.

**Per (muscle, body) pair.** The network gives the force per unit tension each muscle applies to every body it loads, in that body's frame: 38 pairs over 18 muscles. 36 sit at one end of their muscle's path and are unit vectors; 2 are on a body the path passes through (a patella, a wrap surface's bone), where the path's entry and exit sum to a resultant whose magnitude is generally not 1.

| pairs | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| path ends (unit) | 36 | 0.032° (0.498°) | — |
| passed through (resultant) | 2 | 0.087° (0.650°) | 0.0005 (0.0107) |

Vector error is |v̂ − v| in units of muscle tension. A resultant's angle is scored only where |v| > 0.1: it goes to zero as a wrap disengages, and the direction of a vanishing vector means nothing. 0 held-out targets OpenSim did not supply (a failed wrap solve) are excluded.

| body | pairs | of which unit | unit angle median | resultant error median |
|---|---|---|---|---|
| `calcn_l` | 3 | 3 | 0.007° | — |
| `calcn_r` | 3 | 3 | 0.010° | — |
| `femur_l` | 6 | 5 | 0.064° | 0.0004 |
| `femur_r` | 6 | 5 | 0.055° | 0.0006 |
| `pelvis` | 8 | 8 | 0.055° | — |
| `tibia_l` | 6 | 6 | 0.016° | — |
| `tibia_r` | 6 | 6 | 0.019° | — |

**Per (muscle, joint) crossing.** For each joint a muscle crosses, the net force its path applies to everything below the joint, per unit tension, in the joint's child frame: the joint's contact force is minus the sum, over the crossings on it, of muscle force times this vector. 30 crossings over 8 joints. 18 are a pair -- the muscle touches only the joint's child below it -- and repeat that pair's figure; 12 are learned, on a sub-network of their own per muscle group. 30 cross the joint once and are unit vectors; 0 cross it more than once -- into and out of a body the path passes through, or back over a wrap -- and are resultants.

| crossings | n | angle median (p95) | vector error median (p95) |
|---|---|---|---|
| one segment across (unit) | 30 | 0.029° (0.353°) | — |

| kind | crossings | of which unit | unit angle median (p95) | resultant error median (p95) |
|---|---|---|---|---|
| served by a pair | 18 | 18 | 0.035° (0.539°) | — (—) |
| learned | 12 | 12 | 0.023° (0.181°) | — (—) |

0 held-out targets OpenSim did not supply are excluded.

| joint | crossings | learned | unit angle median | resultant error median |
|---|---|---|---|---|
| `hip_r` | 4 | 2 | 0.053° | — |
| `knee_r` | 5 | 1 | 0.039° | — |
| `ankle_r` | 3 | 3 | 0.013° | — |
| `subtalar_r` | 3 | 0 | 0.010° | — |
| `hip_l` | 4 | 2 | 0.051° | — |
| `knee_l` | 5 | 1 | 0.040° | — |
| `ankle_l` | 3 | 3 | 0.013° | — |
| `subtalar_l` | 3 | 0 | 0.007° | — |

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

## Notes on this model

# gait10dof18musc — notes

### The first bundle trained FOR a consumer

Every other bundle here was trained from a model in the OpenSim distribution for its own
sake. This one exists because **ceinms-newton** (a private PRECISE repository) needed it (its `docs/SCOPE_muscle.md`
records the gap as prerequisite U1): the muscle-driven RL and collocation lanes there run
this exact scaled subject, and the layer that consumes this surrogate refuses to load when
the card's `source_sha256` differs from the `.osim` on the consumer's side — the sha in the
card is a load-time contract there, not documentation.

### The second wrap-free bundle

Like gait2392, this model routes **no muscle over a wrap surface**: every `WrapObjectSet`
is empty, and path topology changes through **8 `ConditionalPathPoint`s and
4 `MovingPathPoint`s** instead. gait2392's note found that switching via-points fit *better*
than smooth paths; this bundle is consistent with that — held-out length median %MFE
**0.006%** (IQR 0.001–0.143) and moment arm **0.072%**, an order of magnitude inside the
Cornish et al. (2024) reference ranges (0.10% and 0.25%). Planar geometry, few spanned
coordinates per muscle, and no wrap discontinuities: close to the easiest case the
surrogate architecture faces.

### Six of ten coordinates sampled

The surrogate's input space is only the 6 muscle-spanned coordinates (hip, knee, ankle per
side). The pelvis's three planar degrees of freedom and `lumbar_extension` carry no muscle;
downstream, the consumer's actuator covers `lumbar_extension` with an explicit reserve and
refuses reserves on spanned coordinates, so the split recorded in this card's
`coordinate_names` is load-bearing there.

### Downstream verification beyond the held-out split

The consumer ran its own structural gate against OpenSim on this bundle (its
`scripts/probe_muscle_conformance.py`): moment-arm signs agreed on 100% of 4,765 samples,
torque-capacity fractions per direction landed at 0.58–1.01 with left/right symmetry, and
columns for unspanned coordinates came back zero to 1e-15 from OpenSim itself. Those
numbers live in that repo's SCOPE status block; they are an independent, engine-level check
that the tensor layout (muscle-first arms, radians in) survived the trip.

### Three tiers, and a %MFE that is not flattered

`fast` and `extreme` were trained after the fact, on the dataset already committed here,
and both are comfortably inside the reference. Measured on the 6,000-sample held-out
split; latency is one pose on one pinned core:

| tier | length %MFE | moment arm %MFE | % of moment-arm budget | C++/Eigen |
|---|---|---|---|---|
| `accurate` | 0.0060 | 0.0721 | 29% | 0.181 ms |
| `fast` | 0.0122 | 0.1012 | 40% | 0.053 ms |
| `extreme` | 0.0240 | 0.1513 | 61% | 0.019 ms |

Both smaller tiers are inside the 0.1 ms real-time budget; `accurate` is not, at 0.181 ms.

The margin here is worth more than the same number would be on a scaled bundle. %MFE
divides by each output's peak-to-peak range over the sampled poses, and on bundles that
sample anthropometry that range is stretched by the degenerate scaled models a Latin
hypercube inevitably contains — a median 1.225× on `catelli2018` and 1.211× on
`laiuhlrich2022_acl`, measured against a robust 0.5–99.5 percentile range. **This bundle's
inflation is 1.013×**: with no anthropometric scaling there are no degenerate scaled
models, so the denominator is very nearly the honest one. Its `extreme` tier reads 61% of
the moment-arm budget on the reported denominator and 61% on the robust one.

That is the flip side of the note above about this being close to the easiest case the
architecture faces: the numbers are not only good, they are good without the help the
reported normalisation gives every other bundle here.

## Known limitation

Typical accuracy is excellent (see the median above), but the worst-case error is larger and concentrated in two places: **muscles whose path topology changes** at range-of-motion extremes, and **thinly-sampled corners** of a high-DOF coordinate space. A path changes topology when a wrap surface engages or disengages, or when a conditional or moving via-point switches; which mechanism applies depends on the model, and this bundle's provenance file records which it has. OpenSim is only piecewise smooth across such a transition and the surrogate smooths it, which is the intended behaviour rather than a defect. The per-muscle RMSE figure identifies which muscles dominate for this model; more training poses shrink the sampling tail.


