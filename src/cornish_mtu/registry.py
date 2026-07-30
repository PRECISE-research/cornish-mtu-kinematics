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
    check_not_lfs_pointer(bundle / "surrogate.pt")
    surrogate = load_surrogate(str(bundle / "surrogate.pt"), device=device)
    loa_path = bundle / "loa.pt"
    loa_net = load_loa(str(loa_path), device=device) if loa_path.is_file() else None
    return MtuModel(surrogate, card, loa_net=loa_net)
