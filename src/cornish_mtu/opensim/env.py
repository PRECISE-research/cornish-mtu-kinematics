"""Access to OpenSim's Python API, normalised to match the official package.

Import `osim` from here rather than importing pyopensim directly:

    from cornish_mtu.opensim.env import osim
    model = osim.Model("Rajagopal2016.osim")

Why this exists
---------------
OpenSim is installed as `pyopensim` (see scripts/setup_opensim.sh -- conda is
not available on this machine and the wheel needs no root). It is built from
OpenSim's own SWIG bindings, but differs from the official `opensim` package in
one way that matters for porting code: it keeps the SWIG submodules separate
(pyopensim.simulation.Model) where the official package flattens everything into
one namespace (opensim.Model). Every OpenSim example, tutorial and script in
existence assumes the flat form, so this module flattens it back.

This is the only place allowed to know which distribution is installed. If the
project later moves to the official conda package, change the import here and
nothing downstream notices -- which is also why the OpenSim reader is confined to
`cornish_mtu.opensim` (engine isolation, as in the parent neuromech platform).
"""

from __future__ import annotations

import pathlib
import types

_SUBMODULES = ("simbody", "common", "simulation", "actuators", "analyses", "tools")

_LOAD_HINT = """
OpenSim failed to load: {error}

If this mentions libopenblas.so.0 or libgfortran.so.5, the shared libraries are
not on LD_LIBRARY_PATH. They are fetched into external/runtime-libs/ by
scripts/setup_opensim.sh and put on the path by scripts/env.sh, which must be
sourced BEFORE starting Python -- the dynamic linker reads it at process start,
so setting it from inside Python is too late.

    source scripts/env.sh

If OpenSim is not installed at all:

    ./scripts/setup_opensim.sh
"""


def _build_namespace() -> types.SimpleNamespace:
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

    flat = types.SimpleNamespace()
    # Later submodules win on collision, matching how the official package is
    # assembled; the overlaps are re-exports of the same SWIG type.
    for module in (simbody, common, simulation, actuators, analyses, tools):
        for name, value in vars(module).items():
            if not name.startswith("_"):
                setattr(flat, name, value)

    flat.__version__ = pyopensim.__version__
    return flat


osim = _build_namespace()


def opensim_version() -> str:
    """Full OpenSim version string, including the upstream commit.

    Reported by the compiled library rather than the wheel, so it identifies the
    exact OpenSim source built. Record it with any converted model -- conversions
    are not portable across versions silently (plan Section 2.4.11, D8).
    """
    return osim.GetVersion()


def opensim_version_and_date() -> str:
    """Version string plus build date, for the conversion report."""
    return osim.GetVersionAndDate()


def require_opensim() -> types.SimpleNamespace:
    """Return the namespace, raising with guidance if OpenSim is unusable.

    Use in scripts whose whole purpose is OpenSim work, so the failure is a clear
    message instead of an AttributeError several frames later.
    """
    if not hasattr(osim, "Model"):
        raise ImportError(_LOAD_HINT.format(error="pyopensim imported but is empty"))
    return osim


def opensim_library_path() -> str:
    """Where setup_opensim.sh unpacks the shared libraries.

    This file now lives at ``src/cornish_mtu/opensim/env.py``, so the repo root is
    four levels up (opensim -> cornish_mtu -> src -> repo), not two as it was when
    the module sat directly under ``osim_convert/``.
    """
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    return str(repo_root / "external" / "runtime-libs")
