"""Console-script entry points for the cornish-mtu pipeline.

- `cornish_mtu.cli.train`  (`cornish-mtu-train`)  -- grouped surrogate; reproduces the shipped checkpoint
- `cornish_mtu.cli.audit`  (`cornish-mtu-audit`)  -- classify a muscle path's wrapping transitions

Sampling and single-network training keep their entry points on the modules
themselves (`cornish_mtu.sampling:main`, `cornish_mtu.surrogate:main`).
"""
