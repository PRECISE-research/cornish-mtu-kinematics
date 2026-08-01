### OpenSim returns no moment arm for `BIClong` at 1% of poses

2,102 of `BIClong`'s 200,000 moment-arm targets (1.05%) are NaN. Its length is valid at
every one of them, and no other muscle in the model produces a single NaN.

`BIClong` is the only muscle here whose sole wrap object is an ellipsoid — but `TRIlong`
wraps that same class of surface, plus two cylinders, and is clean, so "ellipsoids fail"
is not the finding. What is established is that the failure is confined to one muscle's
path and affects the derivative only.

These samples are **kept, not repaired**: a wrap solve that does not converge is a fact
about the model, and substituting a value would be inventing data. Training and every
reported metric exclude non-finite targets and report how many were excluded, so the
exclusion is visible rather than silent. This is why the package handles NaN in four
separate places (the trainer, the sampler's report, `evaluate`, and `_metrics`) — three of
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
