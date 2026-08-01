"""Access to OpenSim's Python API, as a single flat namespace -- cross-platform.

Import `osim` from here rather than importing OpenSim directly:

    from cornish_mtu.opensim.env import osim
    model = osim.Model("model.osim")

Why this exists
---------------
OpenSim is only needed to BUILD a surrogate (sampling) or regenerate the live part of
a validation report -- never to use a trained model. This module is the one place that
knows how OpenSim is installed, so the rest of the package stays engine-agnostic
(imports of `cornish_mtu` never load OpenSim).

It supports two distributions:

* the official **`opensim`** package (e.g. ``conda install -c opensim-org opensim`` on
  Linux/macOS/Windows) -- already a single flat namespace (`opensim.Model`), used as-is;
* the **`pyopensim`** SWIG wheel, which keeps submodules separate
  (`pyopensim.simulation.Model`); those are flattened here to match.
"""

from __future__ import annotations

import types


def _build_namespace():
    """Return a flat OpenSim namespace from whichever distribution is installed."""
    # Preferred: the official cross-platform package -- already flat.
    try:
        import opensim
        if hasattr(opensim, "Model"):
            return opensim
    except ImportError:
        pass

    # Fallback: the pyopensim SWIG wheel -- flatten its submodules to match.
    try:
        import pyopensim
        from pyopensim import (  # noqa: F401
            actuators,
            analyses,
            common,
            simbody,
            simulation,
            tools,
        )
    except Exception as exc:  # noqa: BLE001 - re-raised with actionable guidance
        raise ImportError(_LOAD_HINT.format(error=exc)) from exc

    # `from pyopensim import simbody, ...` can SUCCEED while the submodules are unusable:
    # pyopensim catches its own shared-library load failures, prints a warning, and leaves
    # the names bound to something that is not a module. The `except` above therefore does
    # not fire, and the first symptom used to be `TypeError: vars() argument must have
    # __dict__` from the loop below -- on exactly the configuration this hint exists for
    # (OpenSim installed but its runtime libraries not on the loader path). Check here so
    # the actionable message is what a user actually sees.
    submodules = (simbody, common, simulation, actuators, analyses, tools)
    _require_real_modules(submodules)

    flat = types.SimpleNamespace()
    # Later submodules win on collision, matching how the official package is
    # assembled; the overlaps are re-exports of the same SWIG type.
    for module in submodules:
        for name, value in vars(module).items():
            if not name.startswith("_"):
                setattr(flat, name, value)
    flat.__version__ = pyopensim.__version__
    return flat



def _require_real_modules(submodules) -> None:
    """Raise the actionable hint if any pyopensim submodule did not really load.

    Separate from `_build_namespace` only so it can be tested without a broken OpenSim
    install: constructing that state is environment-specific, and a test that depends on
    it would be fragile on a machine where OpenSim works.
    """
    broken = [m for m in submodules if not isinstance(m, types.ModuleType)]
    if broken:
        raise ImportError(_LOAD_HINT.format(
            error="pyopensim imported but its native submodules did not load "
                  "(often a missing libopenblas, or LD_LIBRARY_PATH not set before "
                  f"Python started); {len(broken)} of {len(submodules)} are unusable"))


_LOAD_HINT = """
OpenSim's Python package is required for this step (sampling / building a model, or the
live section of a validation report) but could not be imported: {error}

Install OpenSim (any platform), e.g.:

    conda install -c opensim-org opensim

OpenSim is NOT needed to use a trained surrogate -- only to build one. See the README.
"""


osim = _build_namespace()


def opensim_version() -> str:
    """Full OpenSim version string, including the upstream commit.

    Reported by the compiled library, so it identifies the exact OpenSim source.
    Record it with any converted model -- conversions are not portable across versions.
    """
    return osim.GetVersion()


def opensim_version_and_date() -> str:
    """Version string plus build date, for the model card / report."""
    return osim.GetVersionAndDate()


def require_opensim():
    """Return the namespace, raising with guidance if OpenSim is unusable."""
    if not hasattr(osim, "Model"):
        raise ImportError(_LOAD_HINT.format(error="OpenSim imported but is empty"))
    return osim
