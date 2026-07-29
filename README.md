# cornish-mtu

A reusable, engine-independent implementation of the **Cornish et al. (2024)
musculotendon-kinematics surrogate**: a feed-forward network that maps generalised
coordinates + anthropometric scale factors to musculotendon length `lmt`, moment
arm `r`, and line of action `mLOA` for every muscle in an OpenSim model.

> Cornish B. et al. (2024), *Real-Time Calibration-Free Musculotendon Kinematics
> for NMS Models*, IEEE TNSRE 32.

It replaces OpenSim's `GeometryPath`, so downstream tools (a physics engine, a
CEINMS pipeline) only need a faithful skeleton and this map. The **moment arm is
derived, not fitted** — `r = -∂lmt/∂q` by autograd of the length head — so it is
energetically consistent with the length actually used. `mLOA` stays a separate
head; it is not the gradient of a scalar.

## Install

```bash
pip install -e .[viz]        # surrogate + validation reports + DataFrame I/O
git lfs pull                 # materialise the model bundles (weights + samples); needs git-lfs
```

`import cornish_mtu` needs only **torch + numpy** and never loads OpenSim. OpenSim
(`pyopensim` on this toolchain) is needed only to *build* a new surrogate (sampling)
and to run the accuracy tests; `source scripts/env.sh` puts its runtime libraries on
`LD_LIBRARY_PATH`. matplotlib/pandas (the `[viz]` extra) are needed only for
validation reports and DataFrame batch I/O.

## Using a pre-trained surrogate

```python
import cornish_mtu

cornish_mtu.available_models()          # ['rajagopal2016', ...]
model = cornish_mtu.load_model("rajagopal2016")

# canonical order for the arrays below (property, or OpenSim-style getter)
model.coordinate_names        # ('hip_flexion_r', 'hip_adduction_r', ..., 'ankle_angle_l')
model.muscle_names            # ('addbrev_r', ..., 'vasmed_r')  -- 80
model.scale_segment_names     # ('pelvis', 'femur_r', ..., 'torso')  -- 14

# --- array tier: build your own vectors, get ndarrays back ---
import numpy as np
q = np.zeros(model.n_coordinates)                      # in coordinate_names order
q[model.coordinate_names.index("knee_angle_r")] = 0.5  # radians
lmt   = model.length(q)                # (n_muscles,)
arms  = model.moment_arms(q)           # (n_muscles, n_coordinates)  r = -dlmt/dq
loa   = model.line_of_action(q)        # (n_muscles, 3)
# batched: pass (N, n_coordinates) and get (N, ...) back.

# --- named tier: dicts in, named results out ---
r = model.compute({"knee_angle_r": 0.5, "hip_flexion_r": 0.3},
                  scale_factors={"femur_r": 1.05},        # subject anthropometry; default 1
                  velocities={"knee_angle_r": 1.2})       # optional -> lengthening speed
r.length["recfem_r"]                       # float, m
r.moment_arm["recfem_r"]["knee_angle_r"]   # float, m
r.lengthening_speed["recfem_r"]            # float, m/s
r.length_array                             # the same numbers as model.length(q)

model.surrogate    # the underlying differentiable torch net (escape hatch for autograd)
```

Unspecified coordinates default to 0, unspecified scale factors to 1.

## OpenSim interoperability (`.mot` in, MuscleAnalysis `.sto` out)

Slots into the OpenSim/CEINMS workflow: run inverse kinematics, then get lengths
and moment arms — or hand back the exact files OpenSim's MuscleAnalysis produces.
All engine-free (plain-text Storage parsing).

```python
out = model.compute_from_motion("subject_ik.mot")     # deg->rad handled automatically
out.length            # (N, n_muscles); pandas DataFrame if pandas is installed
model.write_muscle_analysis(out, "results/", prefix="subject")
#   results/subject_MuscleAnalysis_Length.sto
#   results/subject_MuscleAnalysis_MomentArm_<coord>.sto   (one per coordinate)

model.analyze("subject_ik.mot", "results/")           # read -> compute -> write, one call
```

```bash
# the same as a command line, mirroring OpenSim's MuscleAnalysis tool:
cornish-mtu-analyze --model rajagopal2016 --motion subject_ik.mot --out results/
```

## The model repository

Each surrogate is a self-contained bundle under `models/<name>/`:

```
models/rajagopal2016/
  surrogate.pt      weights (git-LFS)
  card.json         provenance, muscle/coordinate/scale names, motion types, metrics, training config
  samples.npz       cached OpenSim ground truth (git-LFS), for validation / retraining
  validation.md     Cornish-style report (see below) + validation/*.png
  PROVENANCE.md     source .osim provenance
```

`available_models()` / `load_model(name)` discover bundles in the repo's `models/`,
plus any directories on the `CORNISH_MTU_MODELS` environment variable, plus session
registrations via `register_model(name, dir)`. **Add a new model in one command**
(needs OpenSim):

```bash
cornish-mtu-add-model --osim path/to/Gait2392.osim --name gait2392
# build_plan -> sample -> train (grouped) -> evaluate -> write bundle -> validation.md
```

## Validation

Every bundle carries a `validation.md` with predicted-vs-OpenSim figures on the
**held-out** samples (Cornish et al. style: length & moment-arm scatter,
line-of-action angular error, per-muscle RMSE, error distributions, ROM sweeps).
Regenerate it any time — engine-free:

```bash
cornish-mtu-validate rajagopal2016      # rewrites models/rajagopal2016/validation.md + plots
```

See [models/rajagopal2016/validation.md](models/rajagopal2016/validation.md).

## Building / reproducing a surrogate

```bash
./scripts/fetch_model.sh                 # the reference .osim (upstream; checksum-verified)
source scripts/env.sh
# sample OpenSim, then train the grouped surrogate that reproduces the shipped checkpoint:
$CORNISH_MTU_PYTHON -m cornish_mtu.sampling models/rajagopal2016/Rajagopal2016.osim \
    --poses 500 --scales 20 --out models/rajagopal2016/samples.npz
$CORNISH_MTU_PYTHON -m cornish_mtu.cli.train models/rajagopal2016/samples.npz \
    --model models/rajagopal2016/Rajagopal2016.osim --out models/rajagopal2016/surrogate.pt
```

The shipped checkpoint is a *grouped* surrogate (one sub-network per muscle group).
`cornish-mtu-train` reproduces it (2×256 SiLU sub-nets, batch 512, 300 epochs, seed
20260721); held-out accuracy median relative length ≈ 3.3e-4, mean length ≈ 0.19 mm,
mean moment arm ≈ 0.16 mm.

## Testing

```bash
pytest tests/test_surrogate.py -q      # pure core: needs only torch (no OpenSim, no data)
source scripts/env.sh && pytest -q     # full battery: adds OpenSim accuracy + gradients
CORNISH_MTU_SLOW=1 pytest tests/test_reproducibility.py -q   # full 300-epoch retrain (minutes)
```

The full battery is **53 passed, 1 skipped, 2 xfailed**. The two xfails (B1
length sweep, C1 moment-arm magnitude) are the *worst-case* wrapping-muscle error,
deliberately not fixed: the surrogate beats its reference on typical error, and the
residual is at OpenSim wrapping discontinuities that are algorithm artefacts the
surrogate is *supposed* to smooth. The skip is the opt-in full retrain.

## Notes

- **git-LFS** must be installed before the bundle binaries materialise
  (`git lfs install` once, then `git lfs pull`). Without it the pure tests still run;
  data-dependent ones skip cleanly.
- **Model-generic:** the surrogate derives its inputs and muscle groups from any
  `.osim` via `build_plan`. Rajagopal 2016 is the shipped reference model.
- **Engine isolation:** all pyopensim access is confined to `cornish_mtu.opensim`,
  so the API, registry, validation and file I/O all run with no engine present.
