#!/usr/bin/env bash
# Source this (do not execute) before running the OpenSim-backed pipeline or the
# accuracy tests:
#
#   source scripts/env.sh
#
# The PURE surrogate core (train/eval/load/save, `tests/test_surrogate.py`) needs
# none of this -- just `pip install -e .` and torch. This script is for the parts
# that touch OpenSim (sampling, Groups B/C, the wrap audit), which need the
# pyopensim runtime libraries on LD_LIBRARY_PATH *before* Python starts (the
# dynamic linker reads it at process launch, so it cannot be set from inside
# Python).

# --- Interpreter -----------------------------------------------------------
# Default to the environment that already carries torch (+ pyopensim on this
# machine). Override by exporting CORNISH_MTU_PYTHON before sourcing.
export CORNISH_MTU_PYTHON="${CORNISH_MTU_PYTHON:-$HOME/newton-env/bin/python}"

_CM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- src on PYTHONPATH -----------------------------------------------------
# So `$CORNISH_MTU_PYTHON -m cornish_mtu.cli.train ...` works without an editable
# install. (conftest.py does the same for pytest; this covers direct invocation.)
export PYTHONPATH="${_CM_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# --- OpenSim runtime libraries ---------------------------------------------
# pyopensim links libopenblas.so.0 / libgfortran.so.5, which the wheel does not
# ship. A standalone OpenSim setup would unpack them under this repo's
# external/runtime-libs/ (a setup_opensim.sh, not yet ported). Until then, honour
# an explicit override, then fall back to a co-located neuromech checkout's copy
# if one exists -- a convenience on this machine, not a hard dependency.
_CM_RUNTIME="${CORNISH_MTU_RUNTIME_LIBS:-${_CM_ROOT}/external/runtime-libs/root/usr/lib/x86_64-linux-gnu}"
if [ ! -d "${_CM_RUNTIME}" ] && \
   [ -d "$HOME/coding/versioning/neuro-suite/external/runtime-libs/root/usr/lib/x86_64-linux-gnu" ]; then
    _CM_RUNTIME="$HOME/coding/versioning/neuro-suite/external/runtime-libs/root/usr/lib/x86_64-linux-gnu"
fi
if [ -d "${_CM_RUNTIME}" ]; then
    export LD_LIBRARY_PATH="${_CM_RUNTIME}/openblas-pthread:${_CM_RUNTIME}:${LD_LIBRARY_PATH:-}"
else
    echo "note: OpenSim runtime libs not found; sampling/accuracy tests will skip." >&2
    echo "      set CORNISH_MTU_RUNTIME_LIBS, or install OpenSim, to enable them." >&2
fi
unset _CM_RUNTIME

# --- git-lfs (root-free install) -------------------------------------------
# The data/ binaries are LFS-tracked; a root-free git-lfs at ~/tools/git-lfs is
# put on PATH so `git lfs pull` resolves them.
if [ -x "$HOME/tools/git-lfs/git-lfs" ]; then
    export PATH="$HOME/tools/git-lfs:${PATH}"
fi

unset _CM_ROOT
