"""Discover and load pre-trained surrogate bundles by name.

A bundle is a directory `models/<name>/` holding `card.json` + `surrogate.pt`
(+ `samples.npz` and a validation report). `load_model("rajagopal2016")` reads the
card and weights and hands back an `MtuModel`. Discovery scans:

1. the built-in `models/` directory shipped with the repo;
2. any directories on `CORNISH_MTU_MODELS` (os.pathsep-separated) -- how a user
   points at their own bundles without copying them in;
3. bundles registered this session with `register_model`.

Engine-free: loading a model needs torch (for the weights) but never OpenSim.
"""

from __future__ import annotations

import os
import pathlib

from cornish_mtu.card import ModelCard

# name -> bundle directory, registered at runtime (takes precedence over the roots).
_REGISTERED: dict[str, str] = {}


def _builtin_root() -> pathlib.Path:
    """The repo's own models/ dir (registry.py is at src/cornish_mtu/registry.py)."""
    return pathlib.Path(__file__).resolve().parents[2] / "models"


def default_models_root() -> pathlib.Path:
    """Where `cornish-mtu-add-model` writes new bundles by default (the repo's models/)."""
    return _builtin_root()


def model_roots() -> list[pathlib.Path]:
    """Every directory searched for bundles, in precedence order."""
    roots = [_builtin_root()]
    env = os.environ.get("CORNISH_MTU_MODELS", "")
    roots += [pathlib.Path(p) for p in env.split(os.pathsep) if p]
    return [r for r in roots if r.is_dir()]


def _is_bundle(path: pathlib.Path) -> bool:
    return (path / "card.json").is_file()


def available_models() -> list[str]:
    """Names of every discoverable bundle, sorted, de-duplicated."""
    names = set(_REGISTERED)
    for root in model_roots():
        for child in root.iterdir():
            if child.is_dir() and _is_bundle(child):
                names.add(child.name)
    return sorted(names)


def bundle_dir(name: str) -> pathlib.Path:
    """Resolve a model name to its bundle directory (registered first, then roots)."""
    if name in _REGISTERED:
        return pathlib.Path(_REGISTERED[name])
    for root in model_roots():
        candidate = root / name
        if _is_bundle(candidate):
            return candidate
    available = ", ".join(available_models()) or "(none found)"
    raise KeyError(f"unknown model {name!r}. Available: {available}. "
                   f"Add bundle dirs via the CORNISH_MTU_MODELS environment variable.")


def register_model(name: str, bundle: str) -> None:
    """Register an external bundle directory for this session."""
    path = pathlib.Path(bundle)
    if not _is_bundle(path):
        raise ValueError(f"{bundle} is not a bundle (no card.json)")
    _REGISTERED[name] = str(path)


def load_card(name: str) -> ModelCard:
    return ModelCard.from_json(str(bundle_dir(name) / "card.json"))


def load_model(name: str, device: str = "cpu"):
    """Load a bundle into an `MtuModel`.

    Needs `card.json` + `surrogate.pt` (length + moment arm). If the bundle also ships
    `loa.pt` (the dedicated line-of-action network) it is attached for `line_of_action`.
    """
    from cornish_mtu.model import MtuModel
    from cornish_mtu.surrogate import load as load_surrogate
    from cornish_mtu.surrogate import load_loa

    bundle = bundle_dir(name)
    card = ModelCard.from_json(str(bundle / "card.json"))
    surrogate = load_surrogate(str(bundle / "surrogate.pt"), device=device)
    loa_path = bundle / "loa.pt"
    loa_net = load_loa(str(loa_path), device=device) if loa_path.is_file() else None
    return MtuModel(surrogate, card, loa_net=loa_net)
