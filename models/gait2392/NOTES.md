### The only bundle with no wrap surfaces

Every other model here routes muscle paths over wrap cylinders, ellipsoids or tori.
gait2392 has **no wrap objects at all**. Its paths change topology through **26
`ConditionalPathPoint`s and 8 `MovingPathPoint`s** instead — a via-point that switches on
or off at a coordinate threshold, or slides as a function of one.

That makes this bundle the test of whether the surrogate's smoothing argument holds for
the other discontinuity mechanism. It does. Every one of the 26 conditional points was
checked against the sampled coordinate range and **all of them toggle inside it**, so the
network is fitting genuinely piecewise functions throughout — and muscles carrying a
switching via-point fit *better* than those without: median length %MFE **0.0478%**
against **0.0575%** (n = 22 vs 70). A switching via-point is not, on its own, a problem.

### Four muscles fit badly: `psoas` and `iliacus`, both sides

They are the four worst in the model by an order of magnitude:

| muscle | median absolute error | length range | %MFE |
|---|---|---|---|
| `psoas_r` | 4.108 mm | 166.2 mm | 2.471% |
| `iliacus_r` | 4.035 mm | 162.7 mm | 2.480% |
| model median | 0.137 mm | 180.2 mm | 0.057% |
| next worst (`gem_l`) | — | — | 0.249% |

**30x the model's median absolute error.** Two explanations were ruled out by measurement
before settling on what these four have in common:

* **Not range normalisation.** `psoas_r`'s length range is 166 mm, the 45th percentile of
  the model — entirely ordinary. The error is large in millimetres, not only as a
  percentage.
* **Not "the via-point never switches".** All 26 conditional points toggle within the
  sampled range, the knee-driven ones included.

What is left is the one thing that distinguishes them: `psoas` and `iliacus` are the only
muscles whose conditional via-point is driven by **`hip_flexion`** rather than
`knee_angle` — 4 of the 26 points, against 22 on the knee, and all 8 moving points are on
the knee too. Their toggle sits at `hip_flexion` = +0.785 rad (45°), in the middle of a
coordinate sampled across ±2.09 rad, so the discontinuity falls in the densest part of the
distribution rather than near an edge.

**This is reported, not fixed.** Densifying the sampling there would train the network to
reproduce the switch more sharply, which is the opposite of what the method wants: the
smoothing is deliberate and is what yields usable gradients. If your application depends on
`psoas` or `iliacus` specifically, use OpenSim for those two or expect ~4 mm.

The model as a whole meets the reference — median length %MFE **0.057%** against 0.10% —
so the aggregate figures in the card are not carried by these four.

### Six coordinates are dropped

`pelvis_tilt/list/rotation/tx/ty/tz` are the pelvis's free-body degrees of freedom. No
muscle spans them, so they are not surrogate inputs, leaving 17 of the model's 23
coordinates. The pelvis *body* is still scaled, on three axes, because it carries muscle
attachments.
