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
