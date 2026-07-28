#!/usr/bin/env bash
# Fetch the reference OpenSim model used for sampling + the accuracy tests.
#
#   ./scripts/fetch_model.sh [--with-geometry]
#
# The surrogate is model-generic -- `build_plan` derives everything from any
# .osim -- so this repo carries just ONE reference model (Rajagopal 2016), the one
# the shipped checkpoint was trained on. The .osim is not committed (it belongs to
# upstream); models/rajagopal2016/PROVENANCE.md plus this script are the record,
# pinning source, revision and SHA-256. Geometry meshes are display-only: wrap
# objects and path points live in the .osim, so sampling and Groups B/C need only
# the model file. Pass --with-geometry for visualisation.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${REPO_ROOT}/models/rajagopal2016"

REPO_RAW="https://raw.githubusercontent.com/opensim-org/opensim-models"
PIN="${OPENSIM_MODELS_REF:-master}"

WITH_GEOMETRY=0
[ "${1:-}" = "--with-geometry" ] && WITH_GEOMETRY=1

mkdir -p "${MODEL_DIR}"
cd "${MODEL_DIR}"

fetch() {
    local remote="$1" local_name="$2"
    if [ -f "${local_name}" ]; then
        echo "  have ${local_name}"
        return
    fi
    echo "  fetching ${local_name}"
    curl -sSfL --max-time 300 "${REPO_RAW}/${PIN}/${remote}" -o "${local_name}"
}

echo "### Rajagopal et al. (2016) full-body model  [ref: ${PIN}]"
fetch "Models/Rajagopal/Rajagopal2016.osim" "Rajagopal2016.osim"
fetch "Models/Rajagopal/README.txt" "README.upstream.txt"

if [ "${WITH_GEOMETRY}" = "1" ]; then
    echo "### geometry meshes (display only)"
    mkdir -p Geometry
    curl -sSfL --max-time 120 \
        "https://api.github.com/repos/opensim-org/opensim-models/contents/Models/Rajagopal/Geometry?ref=${PIN}" |
        python3 -c "
import json, sys
for entry in json.load(sys.stdin):
    if entry['type'] == 'file':
        print(entry['name'], entry['download_url'])
" | while read -r name url; do
        [ -f "Geometry/${name}" ] || curl -sSfL --max-time 120 "${url}" -o "Geometry/${name}"
    done
    echo "  geometry files: $(ls Geometry | wc -l)"
fi

echo
echo "### verifying against the recorded provenance"
if [ -f "${MODEL_DIR}/PROVENANCE.md" ]; then
    expected="$(grep -oE '`[0-9a-f]{64}`' "${MODEL_DIR}/PROVENANCE.md" | head -1 | tr -d '`')"
    actual="$(sha256sum Rajagopal2016.osim | cut -d' ' -f1)"
    echo "  expected ${expected}"
    echo "  actual   ${actual}"
    if [ -n "${expected}" ] && [ "${expected}" != "${actual}" ]; then
        echo "  MISMATCH -- upstream changed. Do not proceed on a model the surrogate" >&2
        echo "  was not trained against; review, then update PROVENANCE.md deliberately." >&2
        exit 1
    fi
    echo "  matches PROVENANCE.md"
else
    echo "  (no PROVENANCE.md to check against)"
fi

echo
echo "Done: ${MODEL_DIR}"
