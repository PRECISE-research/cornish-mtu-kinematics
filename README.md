# cornish-mtu

Differentiable surrogate models of musculotendon kinematics for OpenSim musculoskeletal
models.

Given generalized joint coordinates, and optionally anthropometric scale factors,
`cornish-mtu` returns the musculotendon length, moment arm and line of action of every
muscle in a model. It replaces OpenSim's `GeometryPath` evaluation with a compact neural
network: differentiable (PyTorch), no OpenSim at inference time, and ~60x faster than
OpenSim over a trial. A header-only C++ kernel evaluates one pose in 0.09 ms for
closed-loop use.

Pre-trained models ship with the package and load by name. OpenSim motion (`.mot`) files
are read and MuscleAnalysis (`.sto`) files written, so it fits existing OpenSim and
CEINMS workflows.

The architecture is that of Cornish et al. (2024), see [Citation](#citation). This is a
PyTorch implementation from the authors' group.

## Features

- Pre-trained models loaded by name; no retraining required.
- Length, moment arm and line of action as functions of coordinates and per-segment
  scale factors.
- Moment arm is the gradient of the length head, `r = -∂lₘₜ/∂q`, not a separately fitted
  output, so it is consistent with the length returned.
- Two API tiers: ordered arrays, or dicts keyed by OpenSim names.
- Differentiable: the underlying torch module is exposed for optimization and learning.
- `.mot` in, MuscleAnalysis `.sto` out, without OpenSim.
- Real-time paths: a fused single-pose evaluator in Python and a header-only C++ kernel.
- Per-model validation reports against OpenSim.

## Installation

From a clone (not yet on PyPI):

```bash
pip install -e .            # core: torch + numpy
pip install -e .[viz]       # + matplotlib/pandas for validation reports and DataFrame I/O
git lfs pull                # download the bundled model weights (git-LFS)
```

`import cornish_mtu` requires only torch and numpy and never loads OpenSim. OpenSim is
needed to build a new surrogate or regenerate the live part of a validation report.

## Quick start

```python
import cornish_mtu
import numpy as np

cornish_mtu.available_models()          # ['arms_wrist_hand', 'rajagopal2016']
model = cornish_mtu.load_model("rajagopal2016")

# Array order (also available as get_coordinate_names(), etc.)
model.coordinate_names                  # ('hip_flexion_r', ..., 'ankle_angle_l')
model.muscle_names                      # ('addbrev_r', ..., 'vasmed_r')
model.scale_segment_names               # ('pelvis', 'femur_r', ..., 'torso')

# --- Array API: ordered vectors in, ndarrays out ---
q = np.zeros(model.n_coordinates)                    # coordinate_names order, rad/m
q[model.coordinate_names.index("knee_angle_r")] = 0.5

lmt  = model.length(q)                  # (n_muscles,)
arms = model.moment_arms(q)             # (n_muscles, n_coordinates)
loa  = model.line_of_action(q)          # (n_muscles, 3)
lmt, arms = model.kinematics(q)         # both from one forward pass

# Anthropometry is the second argument, in scale_segment_names order.
# Omit it for the unscaled model.
s = np.ones(model.n_scales)
s[model.scale_segment_names.index("femur_r")] = 1.05     # 5% longer femur
lmt_scaled = model.length(q, s)                          # recfem_r: +22.0 mm

# An (N, n_coordinates) matrix evaluates a batch in one pass. One scale row broadcasts
# over the batch; pass (N, n_scales) for one per pose.
lmt_batch = model.length(np.tile(q, (100, 1)), s)        # (100, n_muscles)

# --- Named API: dicts in, named results out ---
result = model.compute(
    {"knee_angle_r": 0.5, "hip_flexion_r": 0.3},
    scale_factors={"femur_r": 1.05},
    velocities={"knee_angle_r": 1.2},    # optional, gives lengthening speed
)
result.length["recfem_r"]                        # metres
result.moment_arm["recfem_r"]["knee_angle_r"]    # metres
result.lengthening_speed["recfem_r"]             # m/s
result.length_array                              # same as model.length(q)

model.surrogate    # the differentiable torch module
```

Unspecified coordinates default to 0 and unspecified scale factors to 1.0. The two tiers
compute the same quantities and differ only in addressing: the array API takes ordered
vectors and rejects dicts, the named API takes dicts.

## OpenSim interoperability

Run inverse kinematics in OpenSim, then obtain lengths and moment arms, or produce the
files OpenSim's MuscleAnalysis tool would. Storage I/O is pure text and needs no OpenSim
install; degree/radian conversion follows each coordinate's motion type.

```python
result = model.compute_from_motion("subject_ik.mot")
result.length                                          # DataFrame or ndarray

model.write_muscle_analysis(result, "results/", prefix="subject")
#   results/subject_MuscleAnalysis_Length.sto
#   results/subject_MuscleAnalysis_MomentArm_<coordinate>.sto

model.analyze("subject_ik.mot", "results/")            # read, compute, write
```

```bash
cornish-mtu-analyze --model rajagopal2016 --motion subject_ik.mot --out results/
```

## Available models

Bundles are discovered by name from the package's `models/` directory, from directories
on `CORNISH_MTU_MODELS`, and from runtime `register_model(name, path)` calls.

| Model | Muscles | Coordinates | Scaling | Source | Validation |
|---|---|---|---|---|---|
| `rajagopal2016` | 80 | 10 (lower limb) | per-segment | Rajagopal et al. (2016) full-body model | [report](models/rajagopal2016/validation.md) |
| `arms_wrist_hand` | 43 | 23 (wrist + hand) | 10 grouped segments | ARMS Wrist & Hand Model v4.3 | [report](models/arms_wrist_hand/validation.md) |

How a model was sampled, why its scale factors are grouped as they are, and its known
limitations are documented in its own validation report and provenance file.

Repository layout:

```
src/cornish_mtu/     the Python package
cpp/                 header-only C++ kernel (cornish_mtu.hpp) and a worked example
models/<name>/       self-contained model bundles
benchmarks/          OpenSim-vs-surrogate timing (speed.py)
```

Each bundle contains:

```
models/<name>/
  surrogate.pt     trained weights (git-LFS)
  loa.pt           line-of-action network (git-LFS)
  card.json        provenance, names, motion types, metrics
  samples.npz      cached OpenSim ground truth (git-LFS), for validation and retraining
  validation.md    validation report and figures (validation/*.png)
```

## Validation

Every model ships a report at `models/<name>/validation.md`:

- Aggregate accuracy on held-out samples: predicted-vs-OpenSim scatter for length and
  moment arm, per-muscle error, error distributions, and line-of-action angular error.
  Computed from cached data, no OpenSim required.
- Per-muscle length vs. coordinate: the surrogate overlaid on a live OpenSim
  range-of-motion sweep, one panel per coordinate the muscle spans.

```bash
cornish-mtu-validate <model>             # full report, live section requires OpenSim
cornish-mtu-validate <model> --no-live   # aggregate only, no OpenSim
```

Each report states that model's accuracy using Cornish et al.'s metrics and explains how
to read them. Line of action is fitted by its own network (`loa.pt`) and reported per
attachment body.

## Real-time use

The array and named APIs are built for analysis and are at their best given a whole trial
at once. A control loop is the opposite case, and there per-call overhead dominates
rather than arithmetic.

### Choosing a speed tier

A model can ship several networks. `variant` selects one; the default is always the most
accurate.

```python
cornish_mtu.available_variants("rajagopal2016")     # ['accurate', 'fast', 'extreme']
model = cornish_mtu.load_model("rajagopal2016", variant="fast")
cornish_mtu.variant_info("rajagopal2016", "fast")   # network, accuracy, latency
```

C++ with Eigen on one core, %MFE on held-out data. Reference tolerances are 0.10% and
0.25% (Cornish et al. 2024); every tier below is inside both.

`rajagopal2016`, 80 muscles:

| variant | network | length %MFE | moment arm %MFE | ms/frame | p99 |
|---|---|---|---|---|---|
| `accurate` (default) | 256×2 | 0.0112 | 0.0813 | 0.305 | 0.33 |
| `fast` | 128×2 | 0.0203 | 0.1419 | 0.094 | 0.13 |
| `extreme` | 64×2 | 0.0339 | 0.2293 | 0.033 | 0.04 |

`arms_wrist_hand`, 43 muscles over 23 coordinates:

| variant | network | length %MFE | moment arm %MFE | ms/frame | p99 |
|---|---|---|---|---|---|
| `accurate` (default) | 256×2 | 0.0113 | 0.1135 | 0.379 | 0.49 |
| `fast` | 128×2 | 0.0160 | 0.1723 | 0.117 | 0.18 |
| `extreme` | 64×2 | 0.0220 | 0.2398 | 0.043 | 0.05 |

The moment arm is what limits the choice: length passes with 3-5x margin everywhere,
while `extreme` uses 92% of the moment-arm budget on `rajagopal2016` and 96% on
`arms_wrist_hand`. Verify it against your own tolerance rather than reading "inside the
reference" as sufficient.

A tier is a separate, smaller network rather than a quantisation of the default, so its
error is larger across the range and not only at the extremes. `MtuModel.variant` records
which one produced a result.

### Python: `RealtimeEvaluator`

```python
from cornish_mtu import load_model
from cornish_mtu.realtime import RealtimeEvaluator

model = load_model("rajagopal2016", variant="fast")
fast = RealtimeEvaluator(model, compile=True)     # compile: 15-35 s once, then 4-6x

lmt, arms = fast(q)                    # q: (n_coordinates,), scales default to 1.0
lmt, arms = fast(q, scales)
```

It stacks each muscle group's weights into batched matmuls and uses the closed-form
Jacobian, so a frame costs a handful of tensor operations instead of one set per group.
Results match `model.kinematics(q)` to float32 roundoff.

### C++: `cpp/cornish_mtu.hpp`

For embedded targets, real-time threads, and hosts that cannot carry Python and a torch
runtime. Export the weights, then include one header.

```bash
cornish-mtu-export-cpp rajagopal2016 --out rajagopal2016.cmtu
cornish-mtu-export-cpp rajagopal2016 --variant fast --out rajagopal2016_fast.cmtu
```

```cpp
#include "cornish_mtu.hpp"

cornish_mtu::Model model{"rajagopal2016.cmtu"};

std::vector<float> q(model.coordinate_count(), 0.0f);
std::vector<float> scales(model.scale_count(), 1.0f);

model.evaluate(q, scales);                            // or evaluate(q) for scales = 1
std::span<const float> lmt  = model.length();         // muscle_count()
std::span<const float> arms = model.moment_arms();    // muscles x coords, row-major
float r = model.moment_arm(muscle, coordinate);       // bounds-checked
```

Requires C++20 for `std::span`. Eigen is header-only and worth about 2.5x with a tighter
p99; the fallback needs no dependencies:

```bash
g++ -std=c++20 -O3 -march=native -I/path/to/eigen3 -Icpp/ main.cpp
g++ -std=c++20 -O3 -march=native -DCORNISH_MTU_NO_EIGEN -Icpp/ main.cpp
```

For a control loop: `evaluate` performs no allocation, buffers being sized when the file
loads; muscle and coordinate ordering match the Python `muscle_names` and
`coordinate_names`; moment arms for pairs a muscle does not span are exactly zero; and
there is no warm-up, unlike the `compile=True` Python path.

`cpp/check.cpp` is a worked example. It evaluates poses from stdin, and `--bench` reports
per-frame p50/p90/p99.

The kernel is the same evaluator, not a second model: the weights are the trained ones
written out unchanged. `tests/test_cpp_kernel.py` compiles the header and checks every
length and moment arm against `MtuModel`, in both build modes, on every shipped model.
That test earns its place. Writing the kernel produced three bugs that each gave smooth,
plausible, wrong answers: scale-factor weights landing on padding slots, hidden
activations aliased in place, and a mis-ordered Jacobian scatter. None were visible
without the comparison.

## Performance

10 s of continuously varying coordinates at 100 Hz (1000 frames, no two poses alike),
`rajagopal2016`, 80 muscles and 210 muscle-coordinate pairs, pinned to one core, both
sides computing the same quantities. Reproduce with `python benchmarks/speed.py`.

| length + moment arm | total | per frame | vs real time | vs OpenSim |
|---|---|---|---|---|
| OpenSim | 17.14 s | 17.14 ms | 0.6x | 1x |
| surrogate, one frame at a time | 8.20 s | 8.20 ms | 1.2x | 2.1x |
| **surrogate, batched** | **0.26 s** | **0.26 ms** | **38x** | **65x** |

| length only | total | per frame | vs real time | vs OpenSim |
|---|---|---|---|---|
| OpenSim | 0.385 s | 0.385 ms | 26x | 1x |
| surrogate, one frame at a time | 1.89 s | 1.89 ms | 5.3x | **0.2x (slower)** |
| **surrogate, batched** | **0.036 s** | **0.036 ms** | **281x** | **10.8x** |

Batch whenever possible. `compute_from_motion` and the array API both accept an
`(N, n_coordinates)` matrix and evaluate it in one pass. Frame by frame the network is
dominated by per-call overhead, and for length alone that makes it slower than OpenSim,
which is stated here because it is the one case where this package is not the faster
option.

A repeat run on a different core with a different trajectory reproduced every row within
10% (batched 59.7x rather than 65x), so read the batched figure as ~60x.

OpenSim's `getLength` is already fast: 0.385 ms for 80 muscles. Almost all of its 17 ms
per frame is `computeMomentArm`, about 80 µs per muscle-coordinate pair, because each is
solved separately. The surrogate differentiates its length head instead, so the moment
arm costs one backward pass rather than 210 solves. The derivative, not the length, is
what this approach accelerates.

### One pose at a time

For a control loop the relevant number is a single frame. Length and moment arm together,
`rajagopal2016`, one pinned core, p50 of 20000 frames:

| single frame | `accurate` 256×2 | `fast` 128×2 | `extreme` 64×2 |
|---|---|---|---|
| `model.length(q)` + `model.moment_arms(q)` | 8.53 ms | | |
| `model.kinematics(q)` | 2.22 ms | | |
| `RealtimeEvaluator` (Python, fused) | 0.59 ms | 0.20 ms | |
| C++ header, no Eigen | 0.83 ms | 0.226 ms | 0.076 ms |
| **C++ header, with Eigen** | **0.305 ms** | **0.094 ms** | **0.033 ms** |

A control loop can therefore have length and moment arms for all 80 muscles in 0.03 to
0.09 ms on one core, p99 0.04 to 0.13 ms. Design against the p99: a real-time budget is
set by the worst frame.

Two things bound further optimisation. The remaining cost is arithmetic rather than
overhead, the C++ kernel being within a few percent of a fused-matmul floor at every
width, so the lever is network size. And the moment-arm Jacobian is about 85% of the
work, which is why halving the width helps more than it appears to.

Accuracy over the same motion: length median 0.045 mm, moment arm median 0.056 mm. The
maxima are much larger, 6-11 mm and 28-41 mm across two runs, because a sweep that drives
every coordinate to the edge of its range at once visits poses where OpenSim's own
wrapping is near-discontinuous. These are the worst cases the validation reports document
and the reason those reports lead with the median and p95.

## Building a new model

Any OpenSim model can be converted in one command (requires OpenSim):

```bash
cornish-mtu-add-model --osim path/to/Model.osim --name my_model \
    --scaled-segments "femur,tibia,foot=talus+calcn+toes"
```

This samples length, moment arm and line of action across the range of motion and a range
of scale factors, trains the surrogate, writes the bundle and generates the validation
report. Sampling is the slow step and reports progress. The defaults, 400 poses x 250
scaled models = 100000 samples, are sized to what produced the bundled models; reduce
`--poses` and `--scales` for a trial run.

Name the scale segments for your model. `--scaled-segments` takes body names from that
model, and the built-in default is a lower-limb set that will match nothing on, say, an
upper-extremity model, producing a scale-free surrogate whose scale inputs do nothing.
The command warns when segments do not match and lists the model's bodies.

An entry is either a bare body name, which gets its own factor, or `group=bodyA+bodyB`,
which gives several bodies one shared factor. Grouping bodies that move as a unit is
often necessary rather than tidy: wrap surfaces scale with the body they attach to, so
scaling adjacent bones independently can leave a tendon's wrap geometry inconsistent and
OpenSim's path solver degenerate. On the hand model, 30 independent factors produced
lengths up to 715 m and broke 39% of the scaled models; ten grouped factors produced
none and fit better.

The network follows Cornish et al.: one small feed-forward sub-network per group of
muscles spanning the same coordinates, with a length head from which the moment arm is
differentiated. The line of action is a separate network. Sampling and training are
scriptable through `cornish_mtu.sampling` and `cornish_mtu.cli.train`.

Training uses a robust objective by default. Sampling a full range of motion produces
some anatomically impossible poses where OpenSim's muscle path degenerates and returns an
extreme length. Unchecked, those few samples dominate a least-squares objective, measured
here at 94% (hand) and 55% (lower limb) of total squared error, and distort the
per-muscle normalisation. Training normalises by a median/MAD scale and uses a Huber loss
(`SurrogateConfig.robust_scaling`, `huber_delta`). No data is discarded.

## Command-line tools

| Command | Purpose |
|---|---|
| `cornish-mtu-analyze` | Compute lengths and moment arms from a `.mot`, write MuscleAnalysis `.sto` |
| `cornish-mtu-validate` | Regenerate a model's validation report |
| `cornish-mtu-add-model` | Build a new bundle from an `.osim` |
| `cornish-mtu-sample` | Sample musculotendon kinematics from OpenSim |
| `cornish-mtu-train` | Train the grouped surrogate from sampled data |
| `cornish-mtu-export-cpp` | Write a model's weights for the C++ kernel (`.cmtu`) |

## Testing

```bash
pip install -e .[dev]
pytest tests/test_surrogate.py -q   # core checks: torch only, no OpenSim, no data
pytest -q                           # full suite
```

Tests needing OpenSim or the LFS-backed data skip when those are absent. The C++
conformance tests compile `cpp/cornish_mtu.hpp` and check it against the Python model;
they need a C++ compiler, skip without one, and cover the Eigen build only when Eigen is
found (set `EIGEN_ROOT` to point at it).

A few tests are marked `xfail`: the largest errors occur on wrapping muscles at the
extremes of their range, where the network smooths OpenSim's wrapping discontinuities by
design. Aggregate accuracy meets or exceeds the reference.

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

Original TensorFlow implementation:
<https://github.com/BradleyCornish/Real-time_musculotendon_kinematics>

## License

Apache License 2.0. See [LICENSE](LICENSE). Bundled OpenSim models are redistributed under
their own licenses; see each model's provenance file.
