"""Fetch a reference OpenSim model into its bundle -- cross-platform, stdlib only.

    cornish-mtu-fetch-model [--name rajagopal2016] [--with-geometry]

Model `.osim` files are not committed (they belong to upstream); this fetcher plus each
bundle's `PROVENANCE.md` are the record. The download is checksum-verified against the
sha256 recorded here, so a fetched copy is provably the one the surrogate was built on.

Uses only the standard library (`urllib`), so it runs the same on Linux, macOS and Windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import urllib.request

_RAW = "https://raw.githubusercontent.com/opensim-org/opensim-models"
_API = "https://api.github.com/repos/opensim-org/opensim-models/contents"

# name -> where to fetch it and the expected checksum. Extend as models are added.
_SOURCES = {
    "rajagopal2016": {
        "ref": "master",
        "osim": "Models/Rajagopal/Rajagopal2016.osim",
        "readme": "Models/Rajagopal/README.txt",
        "geometry": "Models/Rajagopal/Geometry",
        "filename": "Rajagopal2016.osim",
        "sha256": "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4",
    },
}


def _download(url: str, dest: pathlib.Path) -> None:
    with urllib.request.urlopen(url, timeout=300) as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out)


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, with_geometry: bool = False) -> pathlib.Path:
    """Fetch model `name` into `models/<name>/`, verifying its checksum. Returns the .osim path."""
    if name not in _SOURCES:
        raise SystemExit(f"unknown model {name!r}; known: {', '.join(_SOURCES)}")
    spec = _SOURCES[name]

    from cornish_mtu.registry import default_models_root
    bundle = pathlib.Path(default_models_root()) / name
    bundle.mkdir(parents=True, exist_ok=True)

    osim_path = bundle / spec["filename"]
    if osim_path.exists():
        print(f"have {osim_path}")
    else:
        print(f"fetching {spec['filename']} ...")
        _download(f"{_RAW}/{spec['ref']}/{spec['osim']}", osim_path)

    actual = _sha256(osim_path)
    if actual != spec["sha256"]:
        raise SystemExit(
            f"checksum mismatch for {osim_path}:\n  expected {spec['sha256']}\n  actual   "
            f"{actual}\nUpstream may have changed; do not proceed on an unverified model.")
    print(f"checksum ok: {name}")

    readme = spec.get("readme")
    if readme and not (bundle / "README.upstream.txt").exists():
        try:
            _download(f"{_RAW}/{spec['ref']}/{readme}", bundle / "README.upstream.txt")
        except Exception:  # noqa: BLE001 - optional
            pass

    if with_geometry and spec.get("geometry"):
        geo_dir = bundle / "Geometry"
        geo_dir.mkdir(exist_ok=True)
        listing_url = f"{_API}/{spec['geometry']}?ref={spec['ref']}"
        with urllib.request.urlopen(listing_url, timeout=120) as response:
            entries = json.load(response)
        n = 0
        for entry in entries:
            if entry.get("type") == "file" and entry.get("download_url"):
                target = geo_dir / entry["name"]
                if not target.exists():
                    _download(entry["download_url"], target)
                    n += 1
        print(f"geometry: {n} files fetched")

    return osim_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="rajagopal2016", choices=sorted(_SOURCES),
                    help="reference model to fetch")
    ap.add_argument("--with-geometry", action="store_true",
                    help="also fetch display meshes (not needed for sampling/validation)")
    args = ap.parse_args()
    path = fetch(args.name, with_geometry=args.with_geometry)
    print(f"done: {path}")


if __name__ == "__main__":
    main()
