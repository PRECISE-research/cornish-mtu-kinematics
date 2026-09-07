### The only two muscles that wrap an ellipsoid are the only two OpenSim cannot differentiate

3,507 of this model's moment-arm targets are non-finite — 0.0066% of the spanned
entries. Every one belongs to `glmax2_r` or `glmax2_l`, and their lengths are valid at
every affected pose. The failure is in the derivative only.

The model carries exactly two `WrapEllipsoid` surfaces, `Gmax2_at_pelvis_r` and
`Gmax2_at_pelvis_l`, and exactly two muscles use one:

| muscle | wrap object | type | non-finite moment arms |
|---|---|---|---|
| `glmax1_r/l` | `Gmax1_at_pelvis_r/l` | cylinder | 0 |
| `glmax2_r/l` | `Gmax2_at_pelvis_r/l` | **ellipsoid** | 1,608 / 1,899 |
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
the mechanism is OpenSim's, not this package's — but it is now the same finding twice, in
models that share no geometry.

The failures are **not** concentrated at extreme poses, which is what would be expected of
a genuinely degenerate configuration. They are scattered over essentially the whole
sampled range — for `glmax2_l`, hip flexion −0.517 to +2.406 rad against a sampled range
of −0.523 to +2.408, with a median of +0.95 — and they affect 0.26% of poses. This looks
like a solver that does not converge, not a geometry that has no answer.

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

MTP is locked in this model, so it is not sampled; `gait2392` and `laiuhlrich2022_acl`
both sample it. That is the only structural difference in the coordinate set against
`rajagopal2016`, which additionally does not sample subtalar.

### Three tiers, and the thinnest `extreme` margin in the package

All three are inside the Cornish et al. reference and all three ship. Measured on the full
36,000-sample held-out split; latency is one pose on one pinned core:

| tier | length %MFE | moment arm %MFE | % of moment-arm budget | C++/Eigen |
|---|---|---|---|---|
| `accurate` | 0.0250 | 0.0969 | 39% | 0.313 ms |
| `fast` | 0.0342 | 0.1465 | 59% | 0.098 ms |
| `extreme` | 0.0591 | 0.2442 | **98%** | 0.034 ms |

`extreme` spends 98% of the moment-arm budget — narrower than `laiuhlrich2022_acl`'s 97%
and `arms_wrist_hand`'s 96%, which makes it the thinnest margin in the package. Treat the
README's advice as binding here rather than advisory: check it against your own tolerance.

How thin, stated the same way `laiuhlrich2022_acl` states it: %MFE normalises by each
output's peak-to-peak range over the sampled poses, and the anatomically impossible poses
in a Latin hypercube stretch that denominator. On this model the stretch is a median
**1.225×** a robust 0.5–99.5 percentile range. Recomputed against the robust range:

| tier | %MFE (peak-to-peak, as reported) | %MFE (robust range) |
|---|---|---|
| `accurate` | 0.0969 | 0.1187 |
| `fast` | 0.1465 | 0.1795 |
| `extreme` | 0.2442 | 0.3184 |

So `extreme` is inside the reference as the package measures it and outside on the
stricter denominator, at 127% of budget. `arms_wrist_hand` (122%) and
`laiuhlrich2022_acl` (120%) already ship from the same position, so this tier is not less
trustworthy than tiers already in the package — but it is the least trustworthy of them,
and that is worth knowing before it is used.

`fast` at 0.098 ms is inside a 0.1 ms real-time budget, which `laiuhlrich2022_acl`'s
0.109 ms is not: 12 sampled coordinates against 22 buys a narrower input layer.
