# Contributing

Contributions that improve accuracy, documentation, tests, the C++ kernel, or
interoperability with OpenSim and CEINMS are welcome.

By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md). To report
a vulnerability privately, follow [SECURITY.md](SECURITY.md) rather than opening
an issue.

## Making a change

1. Create a branch from `main`. Changes reach `main` only through a pull request.
2. Install the development dependencies and the model weights:

   ```bash
   pip install -e ".[dev]"
   git lfs pull        # the weights; .lfsconfig leaves the training samples out
   ```

3. Add tests for behavioural changes.
4. Run `pytest -q`. Tests that need OpenSim, Eigen or the training samples skip
   when those are absent; `pytest -rs` lists what was skipped. See the
   [Testing](README.md#testing) section of the README.
5. Do not commit local absolute paths, unpublished models or data, or anything
   you do not have the right to redistribute.

## Changing a shipped model

A change that retrains or re-exports a bundle under `models/` changes what users
get from `load_model`. It needs:

- a version bump in `src/cornish_mtu/__init__.py` and an entry in
  [CHANGELOG.md](CHANGELOG.md) giving the accuracy before and after;
- the bundle's `card.json` written by the retraining (`cornish-mtu-add-model` does
  this) and its `validation.md` regenerated with `cornish-mtu-validate <model>`, so
  the documented figures match the weights. The documentation-number tests check this.

## Adding a model

Follow [Building a new model](README.md#building-a-new-model). A new bundle also needs:

- a `PROVENANCE.md` naming the source model, its SHA-256, its licence and the
  publication to cite;
- a source model whose licence allows redistribution of derived data. If the
  `.osim` itself is committed, add it to [NOTICE](NOTICE).

## Reporting a disagreement with OpenSim

Large errors are concentrated where OpenSim's muscle path jumps between wrapping
solutions; the network deliberately smooths through these. When reporting an
accuracy problem, give the model, the pose (coordinate values), the scale
factors, your OpenSim version, and whether OpenSim's own length or moment arm is
continuous around that pose.
