"""cornish-mtu: the Cornish et al. (2024) musculotendon-kinematics surrogate.

A feed-forward network mapping generalised coordinates + anthropometric scale
factors to musculotendon length `lmt`, moment arm `r` (derived as `-d lmt/dq`,
not fitted -- D5), and line of action `mLOA`. Extracted from the neuromech
platform so it can be developed and validated as a standalone, engine-independent
library and brought back as a submodule.

The surrogate core (`MtuSurrogate`, `GroupedMtuSurrogate`, `load`, `save`, `train`,
`train_grouped`, ...) is **pure PyTorch** and imports without OpenSim. The
OpenSim-backed data pipeline (`build_plan`, `sample`, the parser) is reached via
`cornish_mtu.sampling` / `cornish_mtu.opensim`; it is exposed lazily here so that
`import cornish_mtu` never dlopens the engine on machines that only consume a
trained checkpoint.
"""

from __future__ import annotations

from cornish_mtu.card import ModelCard
from cornish_mtu.model import MtuBatchResult, MtuModel, MtuResult
from cornish_mtu.registry import (
    available_models,
    available_variants,
    load_model,
    variant_info,
    model_roots,
    register_model,
)
from cornish_mtu.surrogate import (
    GroupedLineOfActionNet,
    GroupedMtuSurrogate,
    LineOfActionNet,
    MtuSurrogate,
    Standardiser,
    SurrogateConfig,
    derive_groups,
    evaluate,
    load,
    load_dataset,
    load_loa,
    restrict_to_coordinates,
    robust_scale,
    save,
    save_loa,
    train,
    train_grouped,
    train_loa,
    train_loa_grouped,
)

#: Single source of truth for the version. `pyproject.toml` reads it through setuptools'
#: dynamic-version hook, so the packaged version cannot drift from the importable one.
__version__ = "1.2.1"

__all__ = [
    "__version__",
    # high-level API -- the usual entry point
    "load_model",
    "available_models",
    "available_variants",
    "variant_info",
    "register_model",
    "model_roots",
    "MtuModel",
    "MtuResult",
    "MtuBatchResult",
    "ModelCard",
    # low-level surrogate
    "GroupedLineOfActionNet",
    "GroupedMtuSurrogate",
    "LineOfActionNet",
    "MtuSurrogate",
    "Standardiser",
    "SurrogateConfig",
    "derive_groups",
    "evaluate",
    "load",
    "load_dataset",
    "load_loa",
    "restrict_to_coordinates",
    "robust_scale",
    "save",
    "save_loa",
    "train",
    "train_grouped",
    "train_loa",
    "train_loa_grouped",
    # lazily provided (import OpenSim on first access) -- see __getattr__
    "build_plan",
    "sample",
    "parse_model",
]

_LAZY = {
    "build_plan": ("cornish_mtu.sampling", "build_plan"),
    "sample": ("cornish_mtu.sampling", "sample"),
    "parse_model": ("cornish_mtu.opensim.parse", "parse_model"),
}


def __getattr__(name: str):
    """Load the OpenSim-backed names only when first used (PEP 562).

    Keeps `import cornish_mtu` engine-free for checkpoint consumers while still
    letting `cornish_mtu.build_plan` / `cornish_mtu.sample` work for data
    generation. Importing OpenSim eagerly here would defeat the whole point of the
    surrogate: running downstream work without the engine.
    """
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    return getattr(module, target[1])
