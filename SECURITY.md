# Security

## Reporting a vulnerability

Report vulnerabilities in the `cornish_mtu` package, its command-line tools, or
the C++ kernel through GitHub's private reporting workflow:
[Report a vulnerability](https://github.com/PRECISE-research/cornish-mtu-kinematics/security/advisories/new),
or the **Security** tab on this repository. Private reports are visible only to
the maintainers. You need to be signed in to GitHub to open the form. Please do
not open a public issue for a vulnerability.

Please allow 30 days for an initial assessment. This is academic research
software maintained alongside other work, so response times are best effort
rather than guaranteed.

## Only load model bundles you trust

A model bundle's `.pt` files are PyTorch pickles, and loading one can run
arbitrary code. The bundles shipped in this repository are safe to load. Do not
point `load_model`, `register_model` or `CORNISH_MTU_MODELS` at bundles from a
source you do not trust.

## Supported versions

Fixes are applied to `main` and released as a new version.
