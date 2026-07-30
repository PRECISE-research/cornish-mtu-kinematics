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
dimensions and the length training loss went from ~0.40 to 0.026 — below even the
scale-free build's ~0.052, so a model *with* anthropometric scaling now trains better than
the one without it.

### Read the median and p95, not the maximum

The maximum length error is large (≈0.46 m) against a p95 of 1.2 mm. That tail is
anatomically impossible **poses**, not a scaling problem: uniform Latin-hypercube sampling
over 23 finger and wrist coordinates generates hand postures a hand cannot adopt, and
OpenSim's tendon path degenerates there. The training objective is deliberately robust to
them and the surrogate does not follow them — which is the intended behaviour, not a
defect, but it does mean the maximum describes the sampling rather than the fit.

See [PROVENANCE.md](PROVENANCE.md) for the model's source, structure and checksums.
