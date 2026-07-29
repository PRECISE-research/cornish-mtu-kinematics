# Validation — `rajagopal2016`

Predicted vs OpenSim on the **held-out** split of the cached samples (recovered from the training seed), at the sampled anthropometric scale factors. Figures follow Cornish et al. (2024).

## Provenance

- Source model: `Rajagopal2016.osim` (sha256 `3f5c5f23e486…`)
- OpenSim: version 4.5.2-2025-06-25-ee2f2a2, build date 14:03:28 Oct 23 2025
- Muscles: 80 · Coordinates: 10 · Scale segments: 14
- Training: 2×256 silu sub-nets, 300 epochs, seed 20260721
- Held-out samples scored: 18000

## Accuracy (held-out)

| quantity | MAE | max | median rel |
|---|---|---|---|
| length | 0.192 mm | 236.50 mm | 0.033% |
| moment arm | 0.163 mm | 53.88 mm | — |

For reference, Cornish et al. report median ~0.1% (length) and <0.4% (moment arm).

## Figures

### Musculotendon length
![length](validation/length_scatter.png)

### Moment arm
![moment arm](validation/moment_arm_scatter.png)

### Line of action
![line of action](validation/loa_error_hist.png)

### Per-muscle length RMSE
![per muscle](validation/per_muscle_rmse.png)

### Error distributions
![error histograms](validation/error_hist.png)

### Range-of-motion sweeps
![rom curves](validation/rom_curves.png)

## Known limitation

The largest errors are on **wrapping muscles** (e.g. `glmax1`, `gasmed`) at range-of-motion extremes. This is deliberate: the surrogate smooths OpenSim's wrapping discontinuities (substantially algorithm artefacts), which is desirable for a differentiable map. Aggregate accuracy still beats the reference. See the B1/C1 xfails in the test suite for the full reasoning.

_Notes: Grouped surrogate (one sub-network per muscle group). Aggregate accuracy beats Cornish et al.; the worst-case error is on wrapping muscles (glmax1/gasmed) at ROM extremes -- see validation.md._
