# cornish-mtu

A reusable, engine-independent implementation of the **Cornish et al. (2024)
musculotendon-kinematics surrogate**: a feed-forward network that maps generalised
coordinates + anthropometric scale factors to musculotendon length `lmt`, moment
arm `r`, and line of action `mLOA` for every muscle in an OpenSim model.

> Cornish B. et al. (2024), *Real-Time Calibration-Free Musculotendon Kinematics
> for NMS Models*, IEEE TNSRE 32.

It replaces OpenSim's `GeometryPath` inside a simulation loop, so a physics engine
only needs a faithful skeleton. The **moment arm is derived, not fitted** —
`r = -∂lmt/∂q` by autograd of the length head — so it is energetically consistent
with the length the loop actually uses (rather than a separate head that drifts
out of agreement). `mLOA` stays a separate head; it is not the gradient of a scalar.

This repository was extracted from the `neuromech` platform to be developed and
validated on its own, and is intended to return there as a git submodule.

## Layout

```
src/cornish_mtu/
  surrogate.py        MtuSurrogate + GroupedMtuSurrogate, train / train_grouped, evaluate, save, load
  sampling.py         build_plan + sample: generate lmt/r/mLOA training data from OpenSim
  wrap_audit.py       classify a muscle path's wrapping transitions (C0 jump vs C1 kink)
  cli/train.py        grouped-surrogate training  (cornish-mtu-train) -- reproduces the checkpoint
  cli/audit.py        wrap-transition audit CLI    (cornish-mtu-audit)
  opensim/            engine reader, confined here: env (pyopensim), parse (.osim -> dataclasses), spec
tests/                pure structural checks + OpenSim accuracy (Groups B/C) + gradients (Group J)
data/                 (git-LFS) mtu_surrogate.pt, mtu_samples.npz, mtu_smoke.npz
models/rajagopal2016/ reference model (fetched, not committed) + PROVENANCE.md
```

## Install

```bash
pip install -e .[dev]        # surrogate core: torch + numpy only
git lfs pull                 # materialise data/ (checkpoint + samples); needs git-lfs
```

The surrogate **core** (training, evaluation, `load`/`save`, the network itself)
needs only torch + numpy and imports without OpenSim — `import cornish_mtu` never
dlopens the engine. OpenSim is needed **only** to generate training data and to
run the accuracy tests; on this toolchain it is `pyopensim` (a SWIG wheel plus
runtime shared libraries), put on `LD_LIBRARY_PATH` by `source scripts/env.sh`.

## The pipeline

```bash
# 1. reference model (not committed -- belongs to upstream; checksum-verified)
./scripts/fetch_model.sh

# 2. sample lmt / r / mLOA from OpenSim over poses x anthropometries
source scripts/env.sh
$CORNISH_MTU_PYTHON -m cornish_mtu.sampling \
    models/rajagopal2016/Rajagopal2016.osim --poses 500 --scales 20 \
    --out data/mtu_samples.npz

# 3. train the grouped surrogate -- reproduces data/mtu_surrogate.pt
$CORNISH_MTU_PYTHON -m cornish_mtu.cli.train data/mtu_samples.npz \
    --model models/rajagopal2016/Rajagopal2016.osim --out data/mtu_surrogate.pt

# 4. use it
python -c "from cornish_mtu import load; net = load('data/mtu_surrogate.pt')"
```

**Reproducibility.** The shipped checkpoint is a *grouped* surrogate (one
sub-network per muscle group, as Cornish et al. build it). It previously could not
be regenerated: `train_grouped` had no caller and `save` did not persist the
`grouped`/`groups` keys `load` needs. Both are fixed — `cornish-mtu-train` is the
command that reproduces it, and `tests/test_reproducibility.py` guards the
train→save→load round-trip. The training defaults are the exact hyper-parameters
the shipped checkpoint used (2×256 SiLU sub-nets, batch 512, 300 epochs, seed
20260721). Expected held-out accuracy: median relative length ≈ 3.3e-4, mean
length ≈ 0.19 mm, mean moment arm ≈ 0.16 mm.

## Testing

```bash
pytest tests/test_surrogate.py -q      # pure core: needs only torch (no OpenSim, no data)
source scripts/env.sh && pytest -q     # full battery: adds OpenSim accuracy + gradients
CORNISH_MTU_SLOW=1 pytest tests/test_reproducibility.py -q   # full 300-epoch retrain (minutes)
```

The full battery is **33 passed, 1 skipped, 2 xfailed**. The two xfails (B1
single-coordinate length sweep, C1 moment-arm magnitude) are the *worst-case*
wrapping-muscle error, deliberately not fixed: the surrogate beats its reference
on typical error, and the residual is at OpenSim wrapping discontinuities that are
algorithm artefacts the surrogate is *supposed* to smooth — densifying there would
train the network to reproduce an error. The full reasoning travels with each
xfail. The skip is the opt-in full retrain.

## Notes

- **git-LFS** must be installed before the `data/` binaries materialise
  (`git lfs install` once, then `git lfs pull`). Without it the pure tests still
  run; the data-dependent ones skip cleanly.
- **Model-generic:** the surrogate derives its inputs and muscle groups from any
  `.osim` via `build_plan`. Rajagopal 2016 is carried only as the reference/CI
  model; see `models/rajagopal2016/PROVENANCE.md`.
- **Engine isolation:** all pyopensim access is confined to `cornish_mtu.opensim`,
  so everything else runs from cached outputs with no engine present.
