# cornish-mtu

Fast, differentiable surrogate models of **musculotendon kinematics** for OpenSim
musculoskeletal models.

Given generalized joint coordinates — and, optionally, anthropometric scale factors —
`cornish-mtu` returns the **musculotendon length**, **moment arm**, and **line of
action** of every muscle in a model. It replaces OpenSim's `GeometryPath` evaluation
with a compact neural network that is fully differentiable (PyTorch), requires no
OpenSim installation at inference time, and evaluates a whole trial at once — **~60×
faster than OpenSim** for length and moment arms over a 10 s trial on a single core.
For closed-loop use there is a **header-only C++ kernel** that evaluates one pose in
**0.09 ms** with no Python and no torch runtime (see [Real-time use](#real-time-use)
and [Performance](#performance)). Pre-trained models
ship with the package and are loaded by name; the package also reads OpenSim motion
(`.mot`) files and writes OpenSim MuscleAnalysis (`.sto`) files, so it drops into
existing OpenSim/CEINMS workflows.

The surrogate architecture is that of **Cornish et al. (2024)** (see
[Citation](#citation)); this is a PyTorch implementation from the authors' group.

## Features

- **Pre-trained models, loaded by name** — `load_model("rajagopal2016")`; weights are
  bundled, so no retraining is required.
- **Length, moment arm, and line of action** for every muscle, as functions of joint
  coordinates and per-segment scale factors.
- **Consistent moment arm** — `r = -∂lₘₜ/∂q` is taken as the autograd gradient of the
  length head rather than fitted separately, so it is energetically consistent with the
  length the model returns.
- **Two API tiers** — an array API for building your own coordinate vectors, and a named
  API (dicts in, named results out) mirroring OpenSim's coordinate/muscle access.
- **Differentiable** — the underlying network is exposed for use in gradient-based
  pipelines (optimization, calibration, learning).
- **OpenSim file interoperability** — `.mot` in, MuscleAnalysis `.sto` out, engine-free.
- **Real-time paths** — a fused single-pose evaluator in Python, and a header-only
  **C++ kernel** (`cpp/cornish_mtu.hpp`) for biofeedback, wearables and control loops.
- **Per-model validation reports** comparing the surrogate against OpenSim.

## Installation

From a clone (the package is not yet on PyPI):

```bash
pip install -e .            # core: torch + numpy
pip install -e .[viz]       # + matplotlib/pandas for validation reports and DataFrame I/O
git lfs pull                # download the bundled model weights (git-LFS)
```

`import cornish_mtu` depends only on **torch** and **numpy** and never loads OpenSim.
OpenSim is required only to *build* a new surrogate or to regenerate the live portion of
a validation report; see [Building a new model](#building-a-new-model).

## Quick start

```python
import cornish_mtu
import numpy as np

cornish_mtu.available_models()          # ['rajagopal2016', ...]
model = cornish_mtu.load_model("rajagopal2016")

# Canonical array order (also available as get_coordinate_names(), etc.)
model.coordinate_names                  # ('hip_flexion_r', ..., 'ankle_angle_l')
model.muscle_names                      # ('addbrev_r', ..., 'vasmed_r')
model.scale_segment_names               # ('pelvis', 'femur_r', ..., 'torso')

# --- Array API: ordered vectors in, ndarrays out ---
q = np.zeros(model.n_coordinates)                       # in coordinate_names order (radians/metres)
q[model.coordinate_names.index("knee_angle_r")] = 0.5
lmt  = model.length(q)                  # (n_muscles,)
arms = model.moment_arms(q)             # (n_muscles, n_coordinates)
loa  = model.line_of_action(q)          # (n_muscles, 3)

# Anthropometry is the second argument: a vector in scale_segment_names order.
# Omit it and every segment is 1.0 (the unscaled model).
s = np.ones(model.n_scales)                             # in scale_segment_names order
s[model.scale_segment_names.index("femur_r")] = 1.05    # 5% longer femur
lmt_scaled = model.length(q, s)                         # recfem_r: +22.0 mm

# Pass an (N, n_coordinates) matrix to evaluate a batch of poses at once; a single
# scale row broadcasts over the batch, or pass (N, n_scales) for one per pose.
lmt_batch = model.length(np.tile(q, (100, 1)), s)       # (100, n_muscles)

# --- Named API: dicts in, named results out ---
result = model.compute(
    {"knee_angle_r": 0.5, "hip_flexion_r": 0.3},
    scale_factors={"femur_r": 1.05},     # subject anthropometry (default 1.0)
    velocities={"knee_angle_r": 1.2},    # optional -> lengthening speed
)
result.length["recfem_r"]                        # float, metres
result.moment_arm["recfem_r"]["knee_angle_r"]    # float, metres
result.lengthening_speed["recfem_r"]             # float, m/s
result.length_array                              # identical to model.length(q)

model.surrogate    # the underlying differentiable torch module
```

Unspecified coordinates default to 0; unspecified scale factors default to 1.0. The two
tiers differ in how they are addressed and not in what they compute: the array API takes
ordered vectors (and rejects dicts), the named API takes dicts of names.

## OpenSim interoperability

Run inverse kinematics in OpenSim, then obtain muscle-tendon lengths and moment arms —
or produce the same files OpenSim's MuscleAnalysis tool would. Reading and writing
OpenSim Storage files is pure-text and needs no OpenSim installation (degree/radian
conversion is handled from each coordinate's motion type).

```python
result = model.compute_from_motion("subject_ik.mot")   # a trajectory of joint angles
result.length                                          # DataFrame (pandas) or ndarray

model.write_muscle_analysis(result, "results/", prefix="subject")
#   results/subject_MuscleAnalysis_Length.sto
#   results/subject_MuscleAnalysis_MomentArm_<coordinate>.sto

model.analyze("subject_ik.mot", "results/")            # read -> compute -> write, in one call
```

```bash
cornish-mtu-analyze --model rajagopal2016 --motion subject_ik.mot --out results/
```

## Available models

Models are self-contained bundles discovered by name from the package's `models/`
directory, any directories listed on the `CORNISH_MTU_MODELS` environment variable, and
runtime registrations via `register_model(name, path)`.

| Model | Muscles | Coordinates | Scaling | Source | Validation |
|---|---|---|---|---|---|
| `rajagopal2016` | 80 | 10 (lower limb) | per-segment | Rajagopal et al. (2016) full-body model | [report](models/rajagopal2016/validation.md) |
| `arms_wrist_hand` | 43 | 23 (wrist + hand) | 10 grouped segments | ARMS Wrist & Hand Model v4.3 | [report](models/arms_wrist_hand/validation.md) |

`arms_wrist_hand` is built from 100 000 samples over 250 scaled models. Its ten scale factors
are **grouped**: each finger (metacarpal plus phalanges) scales as a unit, as do the carpus and
the forearm. Scaling each of the 30 bones independently was tried and produced anatomically
inconsistent hands where OpenSim's wrapping breaks down — 39% of those scaled models returned
musculotendon lengths up to 715 m. Grouping removes that entirely (0 of 250) and, with fewer
input dimensions, fits better than the scale-free build did.

Its reported *max* error is still large: uniform sampling over 23 finger and wrist coordinates
generates unreachable hand postures where OpenSim's tendon path degenerates, and the surrogate
correctly declines to follow. Read the median/p95; see its
[provenance](models/arms_wrist_hand/PROVENANCE.md).

Repository layout:

```
src/cornish_mtu/     the Python package
cpp/                 header-only C++ kernel (cornish_mtu.hpp) + a worked example
models/<name>/       self-contained model bundles
benchmarks/          OpenSim-vs-surrogate timing (speed.py)
```

Each bundle contains:

```
models/<name>/
  surrogate.pt     trained weights (git-LFS)
  card.json        provenance, muscle/coordinate/scale-segment names and motion types, metrics
  samples.npz      cached OpenSim ground truth (git-LFS) used for validation and retraining
  validation.md    validation report and figures (validation/*.png)
```

## Validation

Every model ships a validation report (`models/<name>/validation.md`) comparing the
surrogate against OpenSim:

- **Aggregate accuracy** on held-out samples — predicted-vs-OpenSim scatter for length
  and moment arm, per-muscle error, error distributions, and a line-of-action
  angular-error check. Computed from cached data, no OpenSim required.
- **Per-muscle length vs. coordinate** — for each muscle, the surrogate overlaid on a
  live-OpenSim range-of-motion sweep at a single scale, one panel per coordinate the
  muscle spans.

```bash
cornish-mtu-validate <model>             # full report (live section requires OpenSim)
cornish-mtu-validate <model> --no-live   # aggregate report only, no OpenSim required
```

Reports are written to `models/<name>/validation.md`:

- [`rajagopal2016` validation report](models/rajagopal2016/validation.md)
- [`arms_wrist_hand` validation report](models/arms_wrist_hand/validation.md)

Accuracy is reported as MAE, **p95** and max. p95 is the figure to read: sampling a model's
full range of motion produces some anatomically impossible poses where OpenSim's muscle path
degenerates, and those few samples set the max. For the same reason the per-muscle charts use
a broken y axis where a muscle or two dwarfs the rest, so both the extremes and the bulk of
the distribution are legible.

Line of action is expressed in each muscle's **attachment-body frame**, as Cornish et al.
report it. That choice is not cosmetic: in ground the vector rotates with the whole proximal
chain — measured on `gasmed_r`, flexing the knee swings it 69° and the hip 51°, though
gastrocnemius crosses neither in a way that alters its path relative to the calcaneus. In the
body frame it depends only on the coordinates the muscle actually spans.

It is fitted by its own network (`loa.pt`), grouped by spanning coordinates exactly as the
length surrogate is, and agrees with OpenSim to a median of **0.030°** (`rajagopal2016`) and
**0.012°** (`arms_wrist_hand`) — both at or inside the reference's 0.03–0.09°. Two design
choices there were separated by measurement, because only one of them is reliable:

| line of action, median | `rajagopal2016` | `arms_wrist_hand` |
|---|---|---|
| one network over all coordinates | 0.133° | 0.032° |
| grouped, sharing the length trunk | 0.064° | 0.086° |
| **grouped, its own trunk** | **0.030°** | **0.012°** |

Grouping is what wins. *Sharing* the length trunk helped one model and hurt the other, and on
`rajagopal2016` it also cost 17% of the moment arm — so the line-of-action network is kept
separate, which leaves the length surrogate untouched and cannot regress it at all.

## Real-time use

The array and named APIs are built for analysis: they are at their best given a whole
trial at once. A control loop is the opposite case — one pose, now — and there the cost
is per-call overhead rather than arithmetic. Two paths exist for it.

### In Python: `RealtimeEvaluator`

```python
from cornish_mtu import load_model
from cornish_mtu.realtime import RealtimeEvaluator

model = load_model("rajagopal2016")
fast = RealtimeEvaluator(model, compile=True)     # compile: ~15-35 s once, then 4-6x

lmt, arms = fast(q)                    # q: (n_coordinates,); scales default to 1.0
lmt, arms = fast(q, scales)            # or supply anthropometry
```

It stacks every muscle group's weights into batched matmuls and uses the closed-form
Jacobian, so a frame is a handful of tensor operations instead of one set per group.
Same numbers as `model.kinematics(q)`, to float32 roundoff.

### In C++: `cpp/cornish_mtu.hpp`

For embedded targets, real-time threads, or any host that cannot carry Python and a
torch runtime. Export the trained weights, then include one header:

```bash
cornish-mtu-export-cpp rajagopal2016 --out rajagopal2016.cmtu
```

```cpp
#include "cornish_mtu.hpp"

cornish_mtu::Model model("rajagopal2016.cmtu");

std::vector<float> q(model.n_coordinates(), 0.0f);
std::vector<float> scales(model.n_scales(), 1.0f);

model.evaluate(q.data(), scales.data());          // or evaluate(q.data()) for scales = 1
const float* lmt  = model.length();               // n_muscles
const float* arms = model.moment_arms();          // n_muscles x n_coordinates, row-major
```

Build it with Eigen (header-only, ~1.4× faster and a tighter p99), or with no
dependencies at all:

```bash
g++ -O3 -march=native -I/path/to/eigen3 -I cpp/ main.cpp
g++ -O3 -march=native -DCORNISH_MTU_NO_EIGEN -I cpp/ main.cpp
```

Properties that matter in a loop: **`evaluate` allocates nothing** (all buffers are sized
when the file loads), muscle and coordinate ordering match the Python
`muscle_names`/`coordinate_names`, moment arms for pairs a muscle does not span are
exactly zero, and there is no warm-up — unlike the `compile=True` Python path.

`cpp/check.cpp` is a worked example: it runs poses from stdin, and `--bench` reports
per-frame p50/p90/p99.

**It is the same evaluator, not a reimplementation of the model.** The weights are the
trained ones, written out unchanged, and `tests/test_cpp_kernel.py` compiles the header
and checks every length and moment arm against `MtuModel` — in both build modes, on
every shipped model. That test is not ceremony: writing this kernel produced three
separate bugs that each gave smooth, plausible, wrong answers (scale-factor weights
landing on padding, hidden activations aliased in place, and a mis-ordered Jacobian
scatter), and none of them would have been visible without the comparison.

## Performance

10 s of continuously varying coordinates at 100 Hz (1000 frames, every frame a different
pose), `rajagopal2016` — 80 muscles, 210 muscle×coordinate pairs — **pinned to one core**,
both sides computing the same quantities. Reproduce with `python benchmarks/speed.py`.

| length + moment arm | total | per frame | vs real time | vs OpenSim |
|---|---|---|---|---|
| OpenSim | 17.14 s | 17.14 ms | 0.6× | 1× |
| surrogate, one frame at a time | 8.20 s | 8.20 ms | 1.2× | 2.1× |
| **surrogate, batched** | **0.26 s** | **0.26 ms** | **38×** | **65×** |

| length only | total | per frame | vs real time | vs OpenSim |
|---|---|---|---|---|
| OpenSim | 0.385 s | 0.385 ms | 26× | 1× |
| surrogate, one frame at a time | 1.89 s | 1.89 ms | 5.3× | **0.2× (slower)** |
| **surrogate, batched** | **0.036 s** | **0.036 ms** | **281×** | **10.8×** |

**Batch whenever you can.** `compute_from_motion` and the array API both accept an
`(N, n_coordinates)` matrix and evaluate it in one pass; that is where the speedup is.
Frame-by-frame the network is dominated by per-call overhead — a few dozen small tensor
operations whose dispatch cost exceeds their arithmetic — and for *length alone* that
makes it slower than OpenSim, which is stated here because it is the one case where
this package is not the faster option.

### One pose at a time

The table above evaluates a whole trial. For a control loop the relevant number is a
single frame, and the paths differ by two orders of magnitude. Length **and** moment arm
together, `rajagopal2016`, 80 muscles, one pinned core, p50 of 20 000 frames:

| single frame | width 256×2 (shipped) | width 128×2 |
|---|---|---|
| `model.length(q)` + `model.moment_arms(q)` | 8.53 ms | — |
| `model.kinematics(q)` — one forward, closed-form Jacobian | 2.22 ms | — |
| `RealtimeEvaluator` (Python, fused) | 0.59 ms | ~0.20 ms |
| C++ header, no Eigen | 0.83 ms | 0.226 ms |
| **C++ header, with Eigen** | **0.305 ms** | **0.092 ms** |

So a control loop can have length and moment arms for all 80 muscles in **under 0.1 ms**
on one core, with a p99 of 0.13 ms — the figure to design against, since a real-time
budget is set by the worst frame rather than the median.

Two things are worth knowing before optimising further. The remaining cost is
**arithmetic, not overhead**: the C++ kernel is within a few percent of a fused-matmul
floor at every width, so the lever is network size, not implementation. And the
**moment-arm Jacobian is ~85% of the work** — the forward pass is nearly free by
comparison, which is why halving the width helps so much more than it looks.

**Where the difference comes from:** OpenSim's `getLength` is already fast (0.385 ms for
80 muscles). Almost all of its 17 ms per frame is `computeMomentArm`, roughly 80 µs per
muscle×coordinate pair, because each is solved separately. The surrogate differentiates
its length head instead, so the moment arm costs one backward pass over the whole model
rather than 210 solves — which is also why it is the *derivative*, not the length, that
this approach really accelerates.

A repeat run on a different core with a different trajectory reproduced every row within
10% (batched 59.7× rather than 65×), so treat the batched figure as ~60×.

Accuracy over the same motion: length median 0.045 mm, moment arm median 0.056 mm. The
**maxima are far larger** — 6–11 mm and 28–41 mm across the two runs — because a sweep
that drives every coordinate to the edge of its range simultaneously visits poses where
OpenSim's own wrapping is near-discontinuous; these are the same worst cases the
per-model validation reports document, and they are why the reports lead with the median
and p95. Read the tail before assuming a per-frame bound.

## Building a new model

Any OpenSim model can be converted in one command (requires OpenSim):

```bash
cornish-mtu-add-model --osim path/to/Model.osim --name my_model \
    --scaled-segments "femur,tibia,foot=talus+calcn+toes"
```

This samples musculotendon length, moment arm, and line of action across the range of
motion and a range of anthropometric scale factors, trains the surrogate, writes the
bundle, and generates the validation report. Sampling is the slow step and reports
progress; the defaults (400 poses x 250 scaled models = 100 000 samples) are sized to
what produced the bundled models, so reduce `--poses`/`--scales` for a quick trial.

**Name the scale segments for your model.** `--scaled-segments` takes body names from
*that* model; the built-in default is a lower-limb set and will match nothing on, say, an
upper-extremity model — which yields a scale-free surrogate whose scale-factor inputs do
nothing. The command warns when segments do not match and lists the model's bodies.

An entry is either a bare body name (its own scale factor) or `group=bodyA+bodyB`, which
gives several bodies **one shared factor**. Grouping bodies that move as a unit is often
necessary rather than merely tidy: wrap surfaces scale with the body they attach to, so
scaling adjacent bones independently can leave a tendon's wrap geometry inconsistent and
OpenSim's path solver degenerate. On the hand model, 30 independent factors produced
musculotendon lengths up to 715 m and broke 39% of the scaled models; ten grouped factors
(one per finger, one for the carpus, one for the forearm) produced none, and fit better.

The network follows Cornish et al.: one small feed-forward sub-network per group of
muscles that span the same coordinates, with a musculotendon-length head (from which the
moment arm is differentiated). The line of action is a separate full-coordinate network
(see [Validation](#validation)). Training and sampling are scriptable directly via
`cornish_mtu.sampling` and `cornish_mtu.cli.train` if finer control is needed.

**Robust objective (default).** Sampling a model's full range of motion inevitably produces
some anatomically impossible poses, where OpenSim's muscle path can degenerate and return an
extreme length. Left unchecked those few samples dominate a least-squares objective — measured
here at 94% (hand) and 55% (lower limb) of the total squared error — and distort the per-muscle
normalisation. Training therefore normalises by a median/MAD scale and uses a Huber loss
(`SurrogateConfig.robust_scaling`, `huber_delta`), so no single sample can dominate. No data is
discarded.

## Command-line tools

| Command | Purpose |
|---|---|
| `cornish-mtu-analyze` | Compute lengths/moment arms from a `.mot` and write MuscleAnalysis `.sto` files |
| `cornish-mtu-validate` | (Re)generate a model's validation report |
| `cornish-mtu-add-model` | Build a new model bundle from an `.osim` |
| `cornish-mtu-sample` | Sample musculotendon kinematics from OpenSim |
| `cornish-mtu-train` | Train the grouped surrogate from sampled data |
| `cornish-mtu-export-cpp` | Write a model's weights for the C++ kernel (`.cmtu`) |

## Testing

```bash
pip install -e .[dev]
pytest tests/test_surrogate.py -q   # core checks (torch only; no OpenSim, no data)
pytest -q                           # full suite (accuracy/validation tests need OpenSim + git-lfs data)
```

Tests that require OpenSim or the LFS-backed data skip cleanly when those are absent.
The C++ conformance tests (`tests/test_cpp_kernel.py`) compile `cpp/cornish_mtu.hpp` and
check it against the Python model; they need a C++ compiler, skip without one, and cover
the Eigen build only when Eigen is found (set `EIGEN_ROOT` to point at it).
A small number of tests are marked `xfail`: the largest surrogate errors occur on
wrapping muscles at the extremes of their range of motion, where the network smooths
OpenSim's wrapping discontinuities by design; aggregate accuracy meets or exceeds the
reference.

## Citation

If you use this package, please cite the method it implements:

> B. M. Cornish, L. E. Diamond, D. J. Saxby, Z. Xia and C. Pizzolato, "Real-Time
> Calibration-Free Musculotendon Kinematics for Neuromusculoskeletal Models," *IEEE
> Transactions on Neural Systems and Rehabilitation Engineering*, vol. 32, pp. 3486–3495,
> 2024, doi: [10.1109/TNSRE.2024.3455262](https://doi.org/10.1109/TNSRE.2024.3455262).

```bibtex
@ARTICLE{10669099,
  author={Cornish, Bradley M. and Diamond, Laura E. and Saxby, David J. and Xia, Zhengliang and Pizzolato, Claudio},
  journal={IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  title={Real-Time Calibration-Free Musculotendon Kinematics for Neuromusculoskeletal Models},
  year={2024},
  volume={32},
  pages={3486-3495},
  doi={10.1109/TNSRE.2024.3455262}}
```

Original (TensorFlow) implementation:
<https://github.com/BradleyCornish/Real-time_musculotendon_kinematics>

`cornish-mtu` is a PyTorch implementation of this method, developed and maintained by the
authors' group.

## License

Apache License 2.0. See [LICENSE](LICENSE). Bundled OpenSim models are redistributed under
their own licenses; see each model's provenance file.
