# cornish-mtu

[![CI](https://github.com/PRECISE-research/cornish-mtu-kinematics/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PRECISE-research/cornish-mtu-kinematics/actions/workflows/ci.yml)

Differentiable surrogate models of musculotendon kinematics for OpenSim musculoskeletal
models.

Given generalized joint coordinates, and optionally anthropometric scale factors,
`cornish-mtu` returns the musculotendon length, moment arm and line of action of every
muscle in a model: the line of action on every body a muscle loads, and below every joint
it crosses. It replaces OpenSim's `GeometryPath` evaluation with a compact neural
network: differentiable (PyTorch), no OpenSim at inference time, and ~70x faster than
OpenSim over a trial. A header-only C++ kernel evaluates one pose in 0.09 ms on the
real-time tier, for closed-loop use.

Pre-trained models ship with the package and load by name. OpenSim motion (`.mot`) files
are read and MuscleAnalysis (`.sto`) files written, so it fits existing OpenSim and
CEINMS workflows.

The architecture is that of Cornish et al. (2024), see [Citation](#citation). This is the
authors' group's implementation, in PyTorch.

## Installation

From a clone (not yet on PyPI). The model weights are stored with
[Git LFS](https://git-lfs.com), which must be installed (`git lfs install`) before cloning:

```bash
git clone https://github.com/PRECISE-research/cornish-mtu-kinematics.git
cd cornish-mtu-kinematics
pip install -e .            # core: torch + numpy
pip install -e .[viz]       # + matplotlib/pandas for validation reports and DataFrame I/O
```

The clone fetches the model weights (~130 MB), everything needed to evaluate the shipped
models. If Git LFS was installed only after cloning, run `git lfs pull` to fetch them.

Each bundle's training samples (`samples.npz`, ~4 GB in all) are left out of a clone by
`.lfsconfig`. They are needed only to retrain or to recompute the aggregate validation
figures; fetch one with
`git -c lfs.fetchexclude= lfs pull --include="models/<name>/samples.npz"`.

`import cornish_mtu` requires only torch and numpy and never loads OpenSim. OpenSim is
needed to build a new surrogate or regenerate the live part of a validation report.

On Windows, a conda environment holding both OpenSim and a pip-installed PyTorch can stop
at import with `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll
already initialized`. Each package ships its own copy of Intel's OpenMP runtime and two of
them get loaded into one process. Installing PyTorch from the same conda channels as
OpenSim's MKL avoids it. As a stopgap, set `KMP_DUPLICATE_LIB_OK=TRUE` before starting
Python; Intel documents that setting as unsupported, so check results against a run
without it.

## Quick start

```python
import cornish_mtu
import numpy as np

cornish_mtu.available_models()          # ['arm26', 'arms_wrist_hand', 'catelli2018', 'gait10dof18musc', 'gait2392', 'laiuhlrich2022_acl', 'rajagopal2016']
model = cornish_mtu.load_model("rajagopal2016")

# Array order, also as get_coordinate_names() etc.
model.coordinate_names                  # ('hip_flexion_r', ..., 'ankle_angle_l')
model.muscle_names                      # ('addbrev_r', ..., 'vasmed_r')
model.scale_segment_names               # ('pelvis_x', 'pelvis_y', 'pelvis_z', ...)

# --- Array API: ordered vectors in, ndarrays out ---
q = np.zeros(model.n_coordinates)                    # coordinate_names order, rad/m
q[model.coordinate_names.index("knee_angle_r")] = 0.5

lmt  = model.length(q)                  # (n_muscles,)
arms = model.moment_arms(q)             # (n_muscles, n_coordinates)
loa  = model.line_of_action(q)          # (n_muscles, 3), on the body each path ends on
pull = model.line_of_action_by_pair(q)  # (n_pairs, 3), every (muscle, body) pair
across = model.line_of_action_by_joint(q)  # (n_crossings, 3), every (muscle, joint) crossing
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
result.line_of_action_by_body["gasmed_r"]["femur_r"]   # pull on the femur, femur frame
result.line_of_action_by_joint["gasmed_r"]["walker_knee_r"]  # below the knee, tibia frame
result.length_array                              # same as model.length(q)

model.surrogate    # the differentiable torch module
```

Unspecified coordinates default to 0 and unspecified scale factors to 1.0. The two tiers
compute the same quantities and differ only in addressing: the array API takes ordered
vectors and rejects dicts, the named API takes dicts.

Most segments take one isotropic factor, but a segment whose proportions vary
independently between people can take one per axis: `rajagopal2016` and `gait2392` both
give the pelvis three, `pelvis_x`, `pelvis_y` and `pelvis_z`. A factor can also drive
several bodies at once, where scaling them apart would be meaningless: `arms_wrist_hand`
scales each finger as a unit, and `laiuhlrich2022_acl`'s `tibia` factor drives the extra
shank body its muscle attachments actually sit on. A bundle built for one subject takes
no scale factors at all — `gait10dof18musc` reports an empty `scale_segment_names` and its
anthropometry is fixed. Read `scale_segment_names` rather than assuming a count or an
ordering. Each model's validation report says which scaling it has
and why.

## Line of action

A muscle pulls on every body its path touches, not only on the one it inserts on:
gastrocnemius loads the femur and, over its shank wrap, the tibia, as well as the
calcaneus. `line_of_action_by_pair` gives one vector per (muscle, body) pair. Each vector
is the force the path applies to that body per unit of muscle tension, expressed in that
body's own frame. It is what OpenSim's `getPointForceDirections` gives, summed per body,
so it follows wrap surfaces rather than the straight line between path points.

```python
model.line_of_action_pairs        # (('addbrev_r', 'pelvis'), ('addbrev_r', 'femur_r'), ...)
model.line_of_action_pair_unit    # (True, True, ...)
```

Two kinds of pair:

- **Path ends.** At the body where a path starts or ends, the vector is one segment end,
  so it is a **unit vector** (`line_of_action_pair_unit`).
- **Bodies the path passes through.** On a body such as the patella under the
  quadriceps, or the tibia under the gastrocnemius wrap, the path's entry and exit sum to
  a **resultant**. Its magnitude is generally not 1, and it goes to zero when nothing of
  the path is active on that body (a wrap that has let go).

The magnitude is kept because it is part of the physics. A muscle of force `F` loads
body `b` with `F` times its pair's vector, so summing over muscles gives the muscle-borne
force on `b`, e.g. for a joint contact force. Pairs are ordered by muscle, then along the
path. Look them up by name: another bundle orders them differently.

`line_of_action(q)` is each muscle's pair on the body its path ends on (named in
`card.line_of_action_frame`), as a unit direction.

### Per joint

A joint's contact force needs, for each muscle crossing the joint, the force its path
applies to everything below it: the joint's child body and all of that body's
descendants. `line_of_action_by_joint` gives one vector per (muscle, joint) crossing, per
unit of tension, in the frame of the joint's child body:

    w_(m,j) = sum over the bodies b below j of R(child <- b) u_(b,m)

so the muscle-borne part of joint j's contact force, on the child and in its frame, is
`J_j = -sum_m F_m w_(m,j)` over the crossings on j.

```python
model.joint_crossings         # (('addbrev_r', 'hip_r'), ..., ('gasmed_r', 'walker_knee_r'), ...)
model.joint_crossing_body     # ('femur_r', ..., 'tibia_r', ...): the frame of each
model.joint_crossing_unit     # (True, ...)
```

A muscle crosses a joint when its (muscle, body) pairs lie both below it and above it; a
muscle whose path stays on one side contributes nothing there, its tension being internal
to that side. Below the joint only the segments that cross into or out of the subtree
survive the sum, so a path crossing once gives a **unit vector** (that segment's
direction) and one crossing more than once -- into and out of the patella, or back over
a wrap -- a **resultant**. Where the only body a muscle touches below the joint is the
child itself the crossing *is* that pair, and is copied from it rather than learned
(`card.joint_crossings` gives the pair). The subtree follows the model's joints, not
anatomy: the patella is the femur's child beside the tibia, so it is below the hip but not
below the knee.

`model.topology` lists the source model's bodies, its joints with parent and child bodies,
coordinates and transforms (offset frames, and a CustomJoint's spatial transform with its
functions), and its coordinates and constraints, so a body can be placed relative to a
joint without the `.osim`. `cornish_mtu.topology.topology_specs` rebuilds them as
dataclasses; they are the generic model's, and `topology["conventions"]` says how to read
them.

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
| `rajagopal2016` | 80 | 10 (lower limb) | 16: per-segment, pelvis per-axis | Rajagopal et al. (2016) full-body model | [report](models/rajagopal2016/validation.md) |
| `arms_wrist_hand` | 43 | 23 (wrist + hand) | 10 grouped segments | ARMS Wrist & Hand Model v4.3 (**non-commercial use only**, see [NOTICE](NOTICE)) | [report](models/arms_wrist_hand/validation.md) |
| `arm26` | 6 | 2 (shoulder + elbow) | 3 per-segment | OpenSim example arm model | [report](models/arm26/validation.md) |
| `gait2392` | 92 | 17 (lower limb + torso) | 14: per-segment, pelvis per-axis | OpenSim standard gait model | [report](models/gait2392/validation.md) |
| `laiuhlrich2022_acl` | 80 | 22 (lower limb + secondary knee) | 15: per-segment, pelvis per-axis, shank grouped | Rajagopal/Lai/Uhlrich model with an ACL knee chain | [report](models/laiuhlrich2022_acl/validation.md) |
| `catelli2018` | 80 | 12 (lower limb) | 16: per-segment, pelvis per-axis, 0.80-1.25 | Catelli et al. (2018), customised for high hip flexion | [report](models/catelli2018/validation.md) |
| `gait10dof18musc` | 18 | 6 (lower limb) | none (single subject) | OpenSim reduced planar gait model, scaled to subject01 | [report](models/gait10dof18musc/validation.md) |

How a model was sampled, why its scale factors are grouped as they are, and its known
limitations are documented in its own validation report and provenance file.

Layout:

```
src/cornish_mtu/     the Python package
cpp/                 header-only C++ kernel (cornish_mtu.hpp) and a worked example
benchmarks/          OpenSim-vs-surrogate timing (speed.py)
models/<name>/       surrogate.pt, surrogate_<tier>.pt, loa.pt, card.json,
                     samples.npz, validation.md + validation/ figures,
                     PROVENANCE.md, NOTES.md      (.pt/.npz via git-LFS)
```

## Validation

Every model ships a report at `models/<name>/validation.md`:

- Aggregate accuracy on held-out samples: predicted-vs-OpenSim scatter for length and
  moment arm, per-muscle error, error distributions, and line-of-action error per
  muscle, per (muscle, body) pair and per (muscle, joint) crossing.
  Computed from cached data, no OpenSim required.
- Per-muscle length vs. coordinate: the surrogate overlaid on a live OpenSim
  range-of-motion sweep, one panel per coordinate the muscle spans.

```bash
cornish-mtu-validate <model>             # full report, live section requires OpenSim
cornish-mtu-validate <model> --no-live   # aggregate only, no OpenSim
```

Each report states that model's accuracy using Cornish et al.'s metrics and explains how
to read them. Line of action is fitted by its own network (`loa.pt`) and reported per
(muscle, body) pair, with a breakdown per body.

## Real-time use

The array and named APIs are built for analysis and are at their best given a whole trial
at once. A control loop is the opposite case: one pose at a time, where per-call overhead
dominates rather than arithmetic.

### Speed tiers

A model may ship several networks. `variant` selects one; the default is the most
accurate. **Call `available_variants` rather than assuming three.** A tier ships only if
it stays inside the reference, so the count is per model: `rajagopal2016` three,
`arms_wrist_hand` three, `laiuhlrich2022_acl` three, `catelli2018` three,
`gait10dof18musc` three, `arm26` two, `gait2392` one. `gait2392` therefore has no
real-time tier at all.

```python
cornish_mtu.available_variants("rajagopal2016")     # ['accurate', 'fast', 'extreme']
cornish_mtu.available_variants("gait2392")          # ['accurate']
model = cornish_mtu.load_model("rajagopal2016", variant="fast")
cornish_mtu.variant_info("rajagopal2016", "fast")   # network, accuracy, latency
```

Every shipped tier is inside Cornish et al.'s tolerances (0.10% length, 0.25% moment arm);
each model's validation report tabulates its own. The moment arm limits the choice, not
the length: `extreme` uses 61% of the moment-arm budget on `gait10dof18musc`, 76% on
`rajagopal2016`, 81% on `catelli2018`, 96% on `arms_wrist_hand` and 97% on
`laiuhlrich2022_acl`, so check it against your own tolerance rather than reading "inside
the reference" as sufficient. A tier is a separate, smaller
network rather than a quantisation, so its error is larger across the whole range;
`MtuModel.variant` records which one produced a result.

### Python: `RealtimeEvaluator`

```python
from cornish_mtu import load_model
from cornish_mtu.realtime import RealtimeEvaluator

model = load_model("rajagopal2016", variant="fast")
fast = RealtimeEvaluator(model, compile=True)     # compile: 15-35 s once, then 4-6x

lmt, arms = fast(q)                    # q: (n_coordinates,), scales default to 1.0
lmt, arms = fast(q, scales)
```

It stacks each group's weights into batched matmuls and uses the closed-form Jacobian, so
a frame costs a handful of tensor operations instead of one set per group. Results match
`model.kinematics(q)` to float32 roundoff.

### C++: `cpp/cornish_mtu.hpp`

For embedded targets, real-time threads, and hosts that cannot carry Python and a torch
runtime. Export the weights, then include one header.

```bash
cornish-mtu-export-cpp rajagopal2016 --out rajagopal2016.cmtu
cornish-mtu-export-cpp rajagopal2016 --variant fast --out rajagopal2016_fast.cmtu
```

A bundle that ships a line-of-action network (`loa.pt`) also gets a `.loa.cmtu` alongside
the `.cmtu` above, written by `write_loa_weights` in the same self-describing layout
(`cornish_mtu/cpp_export.py`). A network with (muscle, joint) crossings writes format 3,
which adds the crossing table; `--loa-format 2` leaves the crossings out, byte for byte
the pairs-only file. A per-pair network without crossings writes format 2, and a
per-muscle network format 1.

```cpp
#include "cornish_mtu.hpp"

cornish_mtu::Model model{"rajagopal2016.cmtu"};

std::vector<float> q(model.coordinate_count(), 0.0f);
std::vector<float> scales(model.scale_count(), 1.0f);

model.evaluate(q, scales);                            // or evaluate(q) for scales = 1
std::span<const float> lmt  = model.length();         // muscle_count()
std::span<const float> arms = model.moment_arms();    // muscles x coords, row-major

std::size_t muscle = 0, coordinate = 0;
float r = model.moment_arm(muscle, coordinate);       // bounds-checked
```

`LineOfActionModel` is the sibling class for the `.loa.cmtu` file, kept separate for the
same reason the Python package keeps `GroupedLineOfActionNet` separate from
`GroupedMtuSurrogate`: it is a different network with no length output at all.

```cpp
cornish_mtu::LineOfActionModel loa_model{"rajagopal2016.loa.cmtu"};

loa_model.evaluate(q, scales);
std::span<const float> pull = loa_model.line_of_action();  // pairs x 3, row-major

std::size_t pair = 0;
std::size_t muscle = loa_model.pair_muscle(pair);         // index into muscle_names
bool unit = loa_model.pair_is_unit(pair);                 // a path end

// format 3: one 3-vector per (muscle, joint) crossing, in the joint's child frame
std::span<const float> across = loa_model.line_of_action_by_joint();  // crossings x 3
std::size_t crossing = 0;
std::size_t joint = loa_model.joint_crossing_joint(crossing);  // index into topology.joints
std::int32_t source = loa_model.joint_crossing_pair(crossing); // the pair it is, or -1
```

Which body each pair is on is not a per-pose quantity, so it is not in this file. Read it
from the bundle's `card.json` `line_of_action_pairs`, positional with `pair_count()`. A
format-1 file has one unit pair per muscle, on the body named in `line_of_action_frame`.
Crossings are named likewise by `card.json` `joint_crossings`, positional with
`joint_crossing_count()`, and the joint index is positional in `topology.joints`.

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

`cpp/check.cpp` is a worked example: poses from stdin, and `--bench` for per-frame
p50/p90/p99. The kernel is the same evaluator rather than a second model, and
`tests/test_cpp_kernel.py` checks every length and moment arm against `MtuModel` in both
build modes on every shipped model.

## Performance

Over a trial, batched, the surrogate is **~70x faster than OpenSim** for length and moment
arms: 0.22 s against 15.0 s for 10 s of continuously varying coordinates at 100 Hz on one
core (`rajagopal2016`, 80 muscles, 198 muscle-coordinate pairs). Reproduce with
`python benchmarks/speed.py`; it is a live timing, so expect it to vary by a few percent
between runs and machines. Almost all of OpenSim's cost is `computeMomentArm`, about
74 µs per muscle-coordinate pair because each is solved separately; the surrogate
differentiates its length head instead, so the derivative rather than the length is what
this approach accelerates.

Batch whenever possible: `compute_from_motion` and the array API both accept an
`(N, n_coordinates)` matrix. Frame by frame the network is dominated by per-call overhead,
and for length alone that makes it slower than OpenSim, which is the one case where this
package is not the faster option.

One pose at a time, `rajagopal2016`, one pinned core:

| single frame, length + moment arm (ms) | `accurate` | `fast` | `extreme` |
|---|---|---|---|
| `model.length(q)` + `model.moment_arms(q)` | 8.53 ms | | |
| `model.kinematics(q)` | 2.22 ms | | |
| RealtimeEvaluator | 0.610 ± 0.037 | 0.322 ± 0.029 | 0.228 ± 0.013 |
| C++ header, no Eigen | 0.882 ± 0.045 | 0.231 ± 0.023 | 0.079 ± 0.004 |
| **C++ header, with Eigen** | **0.316 ± 0.009** | **0.094 ± 0.006** | **0.033 ± 0.003** |

Latency is mean ± standard deviation over 20000 frames. The distribution is right-skewed, so design against the p99 rather than the mean: 0.358, 0.110 and 0.049 ms for the three tiers.
Per-model figures are in each validation report.

## Building a new model

Any OpenSim model can be converted in one command (requires OpenSim):

```bash
cornish-mtu-add-model --osim path/to/Model.osim --name my_model \
    --scaled-segments "femur,tibia,foot=talus+calcn+toes"
```

This samples length, moment arm and line of action across the range of motion and a range
of scale factors, trains the surrogate, writes the bundle and generates the validation
report. Defaults are 400 poses x 250 scaled models = 100000 samples, sized to what
produced the bundled models; reduce `--poses` and `--scales` for a trial run.

`--scaled-segments` takes body names from *that* model. The built-in default is a
lower-limb set and matches nothing on, say, an upper-extremity model, which produces a
scale-free surrogate whose scale inputs do nothing; the command warns and lists the
model's bodies. An entry takes one of three forms:

| form | meaning |
|---|---|
| `femur_r` | one isotropic factor for that body |
| `foot=talus+calcn+toes` | one shared factor for several bodies |
| `pelvis:xyz` | three factors, `pelvis_x/y/z`, one per axis |

Grouping bodies that move as a unit is often necessary rather than tidy: wrap surfaces
scale with the body they attach to, so scaling adjacent bones independently can leave a
tendon's wrap geometry inconsistent and OpenSim's path solver degenerate. Per-axis factors
are worth their extra inputs where a segment's proportions vary independently between
people, as the pelvis's do; a subset such as `torso:xz` is allowed.

The network follows Cornish et al.: one feed-forward sub-network per group of muscles
spanning the same coordinates, with a length head from which the moment arm is
differentiated. The line of action is a separate network with the same grouping and one
output per (muscle, body) pair. Within each group, the muscles' last-body pairs, their
other path ends and the resultants each get their own sub-network: sharing one cost the
per-muscle direction accuracy it always had. The (muscle, joint) crossings a pair does not
serve get a fourth, which shares nothing with the pairs. Training uses a median/MAD scale
and a Huber loss (`SurrogateConfig.robust_scaling`, `huber_delta`), because sampling a
full range of motion produces anatomically impossible poses whose extreme lengths would
otherwise dominate a least-squares objective. Those samples are down-weighted, not
discarded. The one exclusion is targets OpenSim did not supply: a wrap solve that fails
returns no moment arm, and those are skipped in training and in every reported metric,
with the count reported rather than absorbed.

## Command-line tools

| Command | Purpose |
|---|---|
| `cornish-mtu-analyze` | Compute lengths and moment arms from a `.mot`, write MuscleAnalysis `.sto` |
| `cornish-mtu-validate` | Regenerate a model's validation report |
| `cornish-mtu-add-model` | Build a new bundle from an `.osim` |
| `cornish-mtu-sample` | Sample musculotendon kinematics from OpenSim, refill a dataset's line of action (`--line-of-action-only`), or add its (muscle, joint) crossings (`--joints-only`) |
| `cornish-mtu-train` | Train the grouped surrogate from sampled data |
| `cornish-mtu-export-cpp` | Write a model's weights for the C++ kernel (`.cmtu`, and `.loa.cmtu` for the line of action) |
| `cornish-mtu-fetch-model` | Fetch a reference `.osim` into its bundle (they are not committed) |
| `cornish-mtu-audit` | Classify a muscle path's wrapping transitions over a coordinate |
| `cornish-mtu-train-single` | Train one network over all muscles, instead of per group |

## Testing

```bash
pip install -e .[dev]
pytest tests/test_surrogate.py -q   # core checks: torch only, no OpenSim, no data
pytest -q                           # full suite
```

Tests needing OpenSim or the LFS-backed data skip when those are absent. With the
`pyopensim` wheel, OpenSim counts as present only when all of its native submodules load,
`analyses` and `tools` included, and those link against `libopenblas.so.0` and
`libgfortran.so.5`. Where the system has neither, every OpenSim-backed module skips
(`-rs` lists them as "OpenSim not available"); putting a directory that holds the two
libraries on `LD_LIBRARY_PATH` before Python starts -- an OpenBLAS install's `lib/`, or one
of symlinks to them -- makes those tests run. The C++
conformance tests compile `cpp/cornish_mtu.hpp` and check it against the Python model;
they need a C++ compiler and cover the Eigen build only when Eigen is found (set
`EIGEN_ROOT`). Two tests are marked `xfail`. They assert on the worst case of a swept
range, and sampling a full range of motion produces poses a body cannot reach, where
OpenSim's muscle path degenerates and returns lengths up to twice a muscle's median. The
robust objective deliberately does not chase those; the aggregate figures in the model
cards are the accuracy claim.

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

## License

Apache License 2.0. See [LICENSE](LICENSE).

Third-party material is not covered by that licence; see [NOTICE](NOTICE).

Most OpenSim model files are **not** redistributed here: `cornish-mtu-fetch-model`
retrieves them from their own sources. The exceptions are models that cannot be fetched,
committed beside their bundle so it can be re-sampled and re-audited:
`models/catelli2018/`, `models/laiuhlrich2022_acl/` and `models/gait10dof18musc/`. Their
licences and required attributions are in [NOTICE](NOTICE). What a bundle otherwise ships is
derived from a model: sampled musculotendon kinematics, the fitted weights, and the
validation figures, plus the upstream distribution's own README verbatim where it has one
(`models/rajagopal2016/README.upstream.txt`), kept for attribution. Each model's
`PROVENANCE.md` records the source, its checksum and its citation; those terms govern the
upstream model and any obligations that follow it into derived data.
