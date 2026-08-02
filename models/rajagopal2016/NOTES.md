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
