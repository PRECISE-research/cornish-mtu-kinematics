# Changelog

## 1.0.0

First stable release. The API, the `.cmtu` binary format and the model-bundle layout are
considered stable from here.

### Models

Five validated bundles, each with a generated validation report and a provenance file:

| model | muscles | coordinates | scaling |
|---|---|---|---|
| `rajagopal2016` | 80 | 10 (lower limb) | 16 factors, pelvis per-axis |
| `arms_wrist_hand` | 43 | 23 (wrist + hand) | 10 grouped segments |
| `gait2392` | 92 | 17 (lower limb + torso) | 14 factors, pelvis per-axis |
| `laiuhlrich2022_acl` | 80 | 22 (lower limb + secondary knee) | 15 factors, pelvis per-axis, shank grouped |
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
| `laiuhlrich2022_acl` | `accurate`, `fast`, `extreme` | all three inside, but `extreme` at 0.243% is the tightest margin in the package — 97% of the budget. Its `NOTES.md` recomputes every tier against a robust range so the margin is not taken on trust |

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
