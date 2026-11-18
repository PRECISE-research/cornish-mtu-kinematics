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
