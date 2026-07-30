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


# Layouts `models/` can sit in, relative to this file, most specific first:
#   parents[2]/models  -- a clone (src/cornish_mtu/registry.py -> repo root)
#   parents[0]/models  -- packaged inside cornish_mtu/ (a future wheel)
_MODEL_ROOT_CANDIDATES = ((2, "models"), (0, "models"))


def _builtin_root() -> pathlib.Path:
    """Where the shipped bundles live.

    Checks each known layout rather than assuming the clone. A plain
    `pip install .` (no `-e`) puts this file under site-packages, where
    `parents[2]/models` does not exist -- and the old single-guess version then
    reported "unknown model" for every bundle rather than "I cannot find the
    models directory", which is a much harder failure to diagnose from a fresh
    install on a machine that has never worked.

    Falls back to the clone layout when nothing exists so error messages name a
    plausible path instead of an arbitrary one.
    """
    here = pathlib.Path(__file__).resolve()
    for up, leaf in _MODEL_ROOT_CANDIDATES:
        candidate = here.parents[up] / leaf
        if candidate.is_dir():
            return candidate
    return here.parents[2] / "models"


_LFS_MAGIC = b"version https://git-lfs"


def check_not_lfs_pointer(path: pathlib.Path) -> None:
    """Fail clearly when a weights/data file is an unfetched git-LFS pointer.

    Cloning without git-LFS installed leaves a ~130-byte text stub in place of every
    `.pt`/`.npz`. `torch.load` then fails deep inside unpickling with a message that
    says nothing about LFS, which is the most likely first-run stumble for a new user
    on any platform -- so it is worth one four-line check to name the actual problem.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(len(_LFS_MAGIC))
    except OSError:
        return
    if head == _LFS_MAGIC:
        raise RuntimeError(
            f"{path} is a git-LFS pointer, not the real file -- the bundled weights "
            f"were never downloaded. Install git-lfs and run `git lfs pull` in the "
            f"repository, then retry.")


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
    available = ", ".join(available_models())
    if not available:
        searched = ", ".join(str(r) for r in model_roots()) or "(no existing directory)"
        raise KeyError(
            f"unknown model {name!r}, and NO bundles were found at all. Searched: "
            f"{searched}. The pre-trained bundles live in the repository's models/ "
            f"directory, so this usually means the package was installed away from its "
            f"clone -- reinstall with `pip install -e .` from the clone, or point "
            f"CORNISH_MTU_MODELS at a directory of bundles.")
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


#: The default tier: the most accurate network, and what `surrogate.pt` holds.
DEFAULT_VARIANT = "accurate"


def available_variants(name: str) -> list[str]:
    """Speed/accuracy tiers this bundle ships, most accurate first.

    Always includes "accurate". Bundles built before variants existed have only that.
    """
    card = load_card(name)
    return [DEFAULT_VARIANT] + [v for v in (card.variants or {}) if v != DEFAULT_VARIANT]


def variant_info(name: str, variant: str) -> dict:
    """What a tier costs and what it is worth: file, shape, metrics, measured latency."""
    card = load_card(name)
    if variant == DEFAULT_VARIANT and variant not in (card.variants or {}):
        return {"file": "surrogate.pt", "metrics": card.metrics,
                "width": card.training.get("hidden_width"),
                "depth": card.training.get("hidden_layers")}
    try:
        return dict(card.variants[variant])
    except KeyError:
        raise KeyError(
            f"model {name!r} has no variant {variant!r}. "
            f"Available: {', '.join(available_variants(name))}") from None


def load_model(name: str, device: str = "cpu", variant: str = DEFAULT_VARIANT):
    """Load a bundle into an `MtuModel`.

    Needs `card.json` + the variant's weights. If the bundle also ships `loa.pt` (the
    dedicated line-of-action network) it is attached for `line_of_action`; the line of
    action is its own network and is shared by every variant.

    `variant` trades accuracy for latency. The tiers are per model -- see
    `available_variants(name)` and `variant_info(name, variant)` -- and the default is
    always the most accurate. A smaller tier is a genuinely different, smaller network,
    not a quantisation of the same one, so its errors are larger everywhere rather than
    only at the extremes; `variant_info` carries the measured numbers.
    """
    from cornish_mtu.model import MtuModel
    from cornish_mtu.surrogate import load as load_surrogate
    from cornish_mtu.surrogate import load_loa

    bundle = bundle_dir(name)
    card = ModelCard.from_json(str(bundle / "card.json"))
    filename = variant_info(name, variant).get("file", "surrogate.pt")

    weights = bundle / filename
    if not weights.is_file():
        raise FileNotFoundError(
            f"model {name!r} variant {variant!r} declares {filename} but the file is "
            f"missing from {bundle}")
    check_not_lfs_pointer(weights)
    surrogate = load_surrogate(str(weights), device=device)

    loa_path = bundle / "loa.pt"
    loa_net = load_loa(str(loa_path), device=device) if loa_path.is_file() else None
    return MtuModel(surrogate, card, loa_net=loa_net, variant=variant)
