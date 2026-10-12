# Changelog

## 1.3.0

### Line of action per (muscle, body) pair

The line of action was one direction per muscle, on the body its path ends on. A muscle
loads every body its path touches, so a muscle crossing two joints was seen on only one
of them: gastrocnemius pulled on the calcaneus and on nothing else, which is exactly what
a knee contact force cannot use (biospine/ceinms-nn#67). Every bundle now gives **one
vector per (muscle, body) pair**: the force the path applies to that body per unit of
tension, in that body's frame — OpenSim's `getPointForceDirections` summed per body.

- At the body where a path **starts or ends**, that is one segment end: a unit vector,
  and on the last body exactly the old per-muscle line of action.
- On a body the path **passes through** — the patella under the quadriceps, the tibia
  under the gastrocnemius shank wrap, the calcaneus under the toe extensors — the entry
  and exit sum to a **resultant** whose magnitude is generally not 1, and goes to zero as
  a wrap lets go. It is kept unnormalised: `C_b = -Σ F_m u_(b,m)` needs it.

Checked against OpenSim rather than against itself: rotated to ground, every muscle's
pairs sum to zero (its tension is internal), to ~1e-15 — the check that catches a missing
body, a wrong frame or a flipped sign on a pass-through body.

| model | muscles | pairs | of which unit | per-muscle median, before → after | per-muscle p95, before → after | resultant error, median (p95) |
|---|---|---|---|---|---|---|
| `rajagopal2016` | 80 | 186 | 154 | 0.024° → 0.023° | 0.39° → 0.33° | 0.0005 (0.0114) |
| `arms_wrist_hand` | 43 | 200 | 86 | 0.012° → 0.012° | 0.11° → 0.11° | 0.0017 (0.0072) |
| `arm26` | 6 | 15 | 11 | 0.062° → 0.062° | 0.49° → 0.49° | 0.0068 (0.0529) |
| `gait2392` | 92 | 198 | 184 | 0.076° → 0.076° | 0.54° → 0.54° | 0.0045 (0.0181) |
| `laiuhlrich2022_acl` | 80 | 194 | 150 | 0.076° → 0.057° | 0.66° → 0.42° | 0.0025 (0.0194) |
| `catelli2018` | 80 | 186 | 152 | 0.034° → 0.033° | 0.86° → 0.79° | 0.0014 (0.0147) |
| `gait10dof18musc` | 18 | 38 | 36 | 0.034° → 0.035° | 0.54° → 0.54° | 0.0005 (0.0107) |

Per-muscle is each muscle's line of action on the body its path ends on, scored as
before; "before" is the shipped report. It holds on every bundle. Where it improves, the
target did: on the muscles whose path comes back to its last body (`glmax1`/`glmax2`,
and LaiUhlrich2022's `semiten` and `grac`) the old target was the final segment, which
jumps when the wrap engages, and the resultant on that body does not; and catelli2018's
failed solves are no longer zero vectors. Resultant error is |v̂ − v| in units of muscle
tension, on the pairs a path passes through.

Each bundle's samples were migrated rather than re-sampled: OpenSim re-posed at the
stored rows (`cornish-mtu-sample --line-of-action-only`), lengths and moment arms
untouched. The re-posed lengths were checked against the stored ones (agreeing to
≤ 8e-3 mm) and the last-body pairs against the old per-muscle line of action (≤ 3e-4;
wrap solves iterate, so a path re-solves only to microns).

### The line-of-action network: three trunks per group

Given one output per pair, a group's trunk gave up accuracy on the direction it always
had: gait2392's per-muscle median went from 0.076° to 0.099° with every pair on one
trunk, and on arm26 separating unit pairs from resultants was not enough — the muscle's
other end competes too. So each group now has one sub-network for its muscles'
last-body pairs, one for their other path ends and one for the resultants, all 2×256.
The first is the per-muscle network it replaces — same inputs, targets, shape and
initial weights, trained on its own mean — so it trains exactly as before (a test pins
this to 1e-6), and the per-muscle line of action stays where it was; see the table. A
wider trunk helped some bundles and hurt others, so the width is unchanged.

The cost is up to three sub-networks where there was one: rajagopal2016's `.loa.cmtu`
grows from 3.1 to 9.1 MB, and one pose through `LineOfActionModel` costs about 3× what
it did (0.43 → 1.27 ms without Eigen, measured on a loaded machine; the ratio is the
figure to read). The length and moment-arm networks, and their latencies, are untouched.

### Found along the way

- **An end body can be pulled twice.** Where a wrap on another body sits between two
  points on a path's end body, that body carries two segment ends. Rajagopal-family
  `glmax1`/`glmax2` run pelvis → femur, back over a wrap cylinder on the pelvis, then to
  the femur insertion; LaiUhlrich2022's `semiten` and `grac` cross a tibia wrap between
  two `dummyTibia` points (at up to 11% of poses). The old scan kept the final segment
  only. These pairs are learned as resultants, and `line_of_action(q)` returns the
  direction of the resultant there.
- **A failed wrap solve was scored as a perfect prediction.** The old scan skipped NaN
  entries and returned a zero vector — `catelli2018`'s ellipsoid-wrapped `glmax2` — which
  training fitted and validation scored at 0°. NaN now propagates and training masks it.
- **A re-posed wrap does not always land on the same solution.** On arm26 one pose of
  `TRIlong` (ellipsoid wrap) re-solved 14 mm away from its stored length; on the hand
  model three finger-flexor poses, by 0.01–0.1 mm. Their line of action is stored as NaN
  rather than paired with a length from a different path; widespread divergence is
  refused as the wrong anthropometry.
- **Card line-of-action metrics were hand-entered.** arm26 and gait2392 reported 0.0°
  for median and p95, and four cards had none. They are computed by
  `cornish-mtu-add-model` now, per muscle as before and per pair.

### Interfaces

- `MtuModel.line_of_action_by_pair(q, scales)` → `(n_pairs, 3)`, with
  `line_of_action_pairs`, `line_of_action_pair_unit` and
  `MtuResult.line_of_action_by_body[muscle][body]`. `line_of_action(q)` is unchanged in
  meaning.
- `MtuModel.topology` and `card.json` `topology`: the source model's bodies, and its
  joints with parent and child bodies and coordinates. `card.json` also lists
  `line_of_action_pairs`, positional with the network's pair axis.
- Samples carry `line_of_action_by_pair`, `line_of_action_pairs` and
  `line_of_action_pair_unit` in place of the per-muscle `line_of_action`, which
  `load_dataset` rebuilds.
- **`.loa.cmtu` format 2** adds the pair table: each pair's muscle and whether it is a
  unit vector. Per-muscle networks still write format 1, and the C++
  `LineOfActionModel` reads both: `line_of_action()` is `pair_count() × 3`, with
  `pair_muscle(i)` and `pair_is_unit(i)`; only unit pairs are normalised.
- `GroupedLineOfActionNet` and `train_loa_grouped` are exported from the package.

This release also carries the line-of-action export that followed 1.2.1: `.loa.cmtu`,
`LineOfActionModel`, and `card.json` `line_of_action_frame`.

**For ceinms-nn**, whose loader accepts only format 1: re-vendoring needs the pair list
written into `bundle.xml` from `card.json` `line_of_action_pairs`, a format-2 reader,
per-pair outputs normalising only unit pairs, and `Body` membership built from pairs. A
pass-through pair is **not** a unit vector, unlike the original lines-of-action file
spec in biospine/ceinms-nn#67.

## 1.2.1

### `catelli2018` retrained over a wider anthropometric range

Resampled and retrained over scale factors of **0.80–1.25**, where the package default —
and every other scaled bundle — uses 0.85–1.15. All three tiers retrained; nothing else in
the package changes.

| tier | length %MFE | moment arm %MFE | 1.2.0 | budget |
|---|---|---|---|---|
| `accurate` | 0.0189% | 0.0714% | 0.0250% / 0.0969% | 29% |
| `fast` | 0.0251% | 0.1093% | 0.0342% / 0.1465% | 44% |
| `extreme` | 0.0494% | 0.2017% | 0.0591% / 0.2442% | 81% |

`extreme` was the thinnest margin in the package at 98% of the moment-arm budget; it is
now 81%, behind `arms_wrist_hand` and `laiuhlrich2022_acl`.

The 1.2.0 dataset was kept rather than discarded. Its 240,000 rows are 600 draws that all
lie inside the wider range, so they remain valid samples of it; 240,000 further rows were
drawn over the full 0.80–1.25 and merged, giving **480,000 rows over 12,000 poses and
1,200 anthropometries** — denser in the middle, where subjects cluster, and reaching the
edges.

**The reported %MFE improvements are not directly comparable across the two versions**: a
wider scale range widens each output's peak-to-peak span, which is the denominator %MFE
divides by. The controlled comparison uses the 5,285 rows held out by *both* models, all
inside 1.2.0's own 0.85–1.15 domain and trained on by neither:

| | length MFE | length p95 | moment arm MFE | moment arm p95 |
|---|---|---|---|---|
| 1.2.0 | 0.0487 mm | 1.2644 mm | 0.0602 mm | 0.8645 mm |
| 1.2.1 | 0.0362 mm | 1.2693 mm | 0.0430 mm | 0.7418 mm |
| change | −25.7% | +0.4% | −28.6% | −14.2% |

Median error fell about a quarter in the range the older model was built for, with the
length tail unchanged. Widening the range cost nothing in the common middle because the
old samples were kept, so it got denser at the same time the edges were reached.

### Measured, because the wider range made it measurable

The `glmax2` wrap failures documented in 1.2.0 now have a dose-response. Sampling both
sides of the old boundary, `glmax2_l`'s moment-arm solve fails on 0.264% of poses within
±15% of the generic model and **0.537%** beyond it — twice the rate. Still confined to the
two muscles whose only wrap surface is an ellipsoid, still derivative-only with valid
lengths at every affected pose.

## 1.2.0

### Models

Two bundles, taking the package to seven. Both ship three tiers, all inside the Cornish
et al. reference.

| model | muscles | coordinates | scaling |
|---|---|---|---|
| `catelli2018` | 80 | 12 (lower limb) | 16 factors, pelvis per-axis |
| `gait10dof18musc` | 18 | 6 (lower limb) | none (single subject) |

**`catelli2018`** — `Catelli_high_hip_flexion`, a Rajagopal2016/LaiArnold2017 model with
reworked wrapping surfaces for movements reaching deep hip flexion. The densest wrapping
in the package: 51 wrap objects over 68 `PathWrap` uses. 240,000 samples, 6,000 poses,
600 anthropometries.

| tier | length %MFE | moment arm %MFE | one pose, one core (Eigen) |
|---|---|---|---|
| `accurate` | 0.0250% | 0.0969% | 0.313 ms |
| `fast` | 0.0342% | 0.1465% | 0.098 ms |
| `extreme` | 0.0591% | 0.2442% | 0.034 ms |

Its `extreme` spends 98% of the moment-arm budget, the thinnest margin in the package;
`NOTES.md` recomputes every tier against a robust range so that margin is not taken on
trust.

The bundle also produced a second instance of a failure `arm26` documented but could not
conclude. This model carries exactly two `WrapEllipsoid` surfaces; exactly two muscles use
one, `glmax2_r/l`; and those are exactly the two muscles whose moment arms OpenSim fails
to return — 0.0066% of spanned targets, lengths valid at every affected pose. Their
sibling compartments `glmax1` and `glmax3` span the same coordinates between the same
bones over cylinders, and are clean. See `models/catelli2018/NOTES.md`.

**`gait10dof18musc`** — the reduced planar gait model scaled to subject01, trained for
**ceinms-newton**, whose muscle lane hash-checks this card's `source_sha256` against the
`.osim` it runs. It had been sitting untracked; it is now a first-class bundle: `fast` and
`extreme` tiers added, the full metric set on its card, latency on all three evaluation
paths, and its `.osim` committed so that hash contract is verifiable from the repository.

| tier | length %MFE | moment arm %MFE | one pose, one core (Eigen) |
|---|---|---|---|
| `accurate` | 0.0060% | 0.0721% | 0.181 ms |
| `fast` | 0.0122% | 0.1012% | 0.053 ms |
| `extreme` | 0.0240% | 0.1513% | 0.019 ms |

It is the only bundle with no anthropometric scaling, which makes its reported %MFE the
only one that is not flattered: peak-to-peak against robust-range denominators differ by
1.013× here, against 1.211–1.225× on the scaled bundles.

### Notes

- `models/*/*.osim` stays gitignored for bundles whose model file upstream owns and
  `cornish-mtu-fetch-model` can retrieve. Bundles built from a local file that is not
  fetchable anywhere — `laiuhlrich2022_acl`, `catelli2018` and now `gait10dof18musc` —
  commit theirs, because a checksum alone leaves such a bundle impossible to re-sample.

## 1.1.0

### Models

Adds a fifth bundle, `laiuhlrich2022_acl`, built from `LaiUhlrich2022_Jin_ACL_force`: a
Rajagopal2016-lineage model with the Lai (2017) and Uhlrich (2022) muscle updates and a
six-degree-of-freedom knee chain added for ACL work.

| model | muscles | coordinates | scaling |
|---|---|---|---|
| `laiuhlrich2022_acl` | 80 | 22 (lower limb + secondary knee) | 15 factors, pelvis per-axis, shank grouped |

Three tiers, all inside the Cornish et al. reference:

| tier | length %MFE | moment arm %MFE | one pose, one core (Eigen) |
|---|---|---|---|
| `accurate` | 0.0166% | 0.0781% | 0.360 ms |
| `fast` | 0.0282% | 0.1344% | 0.109 ms |
| `extreme` | 0.0540% | 0.2431% | 0.038 ms |

`extreme` spends 97% of the moment-arm budget, the tightest margin in the package. Its
`NOTES.md` recomputes every tier against a robust range so the margin is not taken on
trust.

Two properties of this model are unlike the other bundles:

- Every shank muscle path point sits on `dummyTibia`, not `tibia`, so the default
  per-segment scaling would have shipped a `tibia` factor that moved `soleus_r` by
  0.00 mm. The factor is grouped over `tibia + dummyTibia`. `medialTibia` and
  `lateralTibia` are deliberately excluded to match the scaled subject models the
  surrogate serves, which costs at most 3.44 mm on the 13 knee-crossing muscles.
- Eight secondary knee coordinates have a ±0.1 rad range and move muscle lengths by up to
  13 mm, so they are sampled. Ordinary IK files omit those columns, which default to 0, so
  nothing changes for standard use.

Its source `.osim` is committed, unlike the other bundles': it is not fetchable, so the
checksum alone would leave the bundle impossible to re-sample.

### Fixes

- **The `core` and `models` CI jobs were failing.** Neither installs OpenSim, and four test
  modules import `cornish_mtu.opensim.env` at module scope; since pytest 8.2
  `importorskip` re-raises an `ImportError` the imported module raised itself rather than
  treating it as absent, so both jobs died at collection before running anything. Guarded
  by `tests/_paths.py::opensim_or_skip`. The measured coverage recorded in `ci.yml` was
  stale as a result and is refreshed: `core` 60 passed/102 skipped, `models` 146/16, full
  suite 188 passed/1 skipped/2 xfailed.
- **The inter-tier check probed outside the training domain.** It used
  `linspace(-0.3, 0.3, n_coordinates)`, which is in domain only for a model whose
  coordinates are all wide-ranging joint angles; on a model with narrow-range coordinates
  it read a 13 mm extrapolation gap as a tier defect. The probe now derives from each
  network's own input standardiser, so it is in domain for any model, and needs no
  `samples.npz`. The 5 mm bound is unchanged.

### Known gap

`sampling.py`, `parse.py` and `reference.py` import the OpenSim namespace at module scope,
so the engine-free helpers in `sampling.py` cannot be imported without OpenSim — contrary
to both their own docstrings and the README's claim that importing the package never loads
OpenSim. The affected tests are guarded rather than the modules restructured.

## 1.0.0

First stable release. The API, the `.cmtu` binary format and the model-bundle layout are
considered stable from here.

### Models

Four validated bundles, each with a generated validation report and a provenance file:

| model | muscles | coordinates | scaling |
|---|---|---|---|
| `rajagopal2016` | 80 | 10 (lower limb) | 16 factors, pelvis per-axis |
| `arms_wrist_hand` | 43 | 23 (wrist + hand) | 10 grouped segments |
| `gait2392` | 92 | 17 (lower limb + torso) | 14 factors, pelvis per-axis |
| `arm26` | 6 | 2 (shoulder + elbow) | 3 per-segment |

All shipped tiers meet the Cornish et al. (2024) reference: 0.10% length, 0.25% moment
arm, 0.03–0.09° line of action.

### Accuracy

- Moment arm is **derived** as `-∂lmt/∂q` by autograd, never fitted as an independent
  head, so it is consistent with the length by construction.
- Grouped architecture: one sub-network per set of muscles sharing spanning coordinates.
- Line of action learned in the **attachment-body frame**, which took its error from
  1.74° to 0.13°.
- Robust training (median/MAD scaling, Huber loss, degenerate-pair exclusion). On ARMS a
  fraction of a percent of samples carried 94% of the squared error under plain MSE.
- Anthropometric scaling is grouped where bodies must scale together. Independent
  per-bone factors leave wrap geometry inconsistent with the bones a tendon passes
  between: 39% of scaled models were degenerate, with lengths up to 715 m.
- Per-axis scale factors: `pelvis:xyz` becomes three inputs. On anisotropic subjects the
  isotropic model misses the reference (0.4389%/0.6958%); the per-axis model does not
  (0.0101%/0.0665%), and it is also better on isotropic subjects.

### Speed

Length and moment arm together, one pose, one pinned core:

| path | `rajagopal2016` `accurate` | `fast` | `extreme` |
|---|---|---|---|
| C++ header, Eigen | 0.316 ms | 0.094 ms | 0.033 ms |

From 8.53 ms at the start of the optimisation work, via a single forward pass for both
quantities, a closed-form MLP Jacobian, an allocation-free batched evaluator, and a
header-only C++ kernel.

Up to three speed tiers per model, selected with `load_model(name, variant=...)`. **A
tier is shipped only if it stays inside the reference**, so how many a model gets is a
measurement, not a promise:

| model | tiers | why |
|---|---|---|
| `rajagopal2016` | `accurate`, `fast`, `extreme` | all three inside |
| `arms_wrist_hand` | `accurate`, `fast`, `extreme` | all three inside |
| `arm26` | `accurate`, `fast` | its default already runs at 0.048 ms, so the smallest tier would trade accuracy outside the reference for latency the model does not need |
| `gait2392` | `accurate` | the hardest fit here: 92 muscles and 31 inputs, with the default already spending 83% of the moment-arm budget. `fast` reaches 0.314% and `extreme` 0.499% against a 0.25% limit |

`gait2392` therefore has **no real-time tier**; use `rajagopal2016` for real-time
lower-limb work. Each bundle's `NOTES.md` records what was trained and rejected.

### Interfaces

- Python: `load_model`, `MtuModel.kinematics(q, scales)`, array and DataFrame batch I/O.
- C++: header-only, C++20, `std::span`, Eigen optional. Loads a `.cmtu` file written by
  `cornish-mtu-export-cpp`.
- CLIs: `cornish-mtu-add-model`, `cornish-mtu-validate`, `cornish-mtu-analyze`,
  `cornish-mtu-export-cpp`.
- `import cornish_mtu` needs only torch and numpy. OpenSim is required to build a
  surrogate or regenerate the live half of a report, never to use one.

### Known limitations

- Maximum errors are much larger than medians on the high-DOF models. Uniform sampling
  over 23 finger and wrist coordinates generates postures a hand cannot adopt, and
  OpenSim's path degenerates there. The training objective is deliberately robust to
  them; the median is the headline figure and the maximum describes the sampling.
- `gait2392` has 26 conditional and 8 moving via-points and no wrap surfaces. The
  surrogate smooths the resulting path-topology switches by design.
- OpenSim returns no moment arm for `arm26`'s `BIClong` at 1.05% of poses. Those targets
  are kept, excluded from training and from every metric, and the count is reported.
