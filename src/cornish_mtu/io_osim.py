"""Read and write OpenSim Storage files (`.mot` / `.sto`) -- engine-free.

These are the files OpenSim's IK writes (joint angles over time) and the files its
MuscleAnalysis writes (musculotendon length, moment arm per coordinate). The format
is plain text, so this reader/writer needs no OpenSim -- keeping the whole
`.mot -> lmt/r -> .sto` round trip runnable with just numpy.

Format:

    <name>
    version=1
    nRows=<int>
    nColumns=<int>
    inDegrees=yes|no
    endheader
    time    col1    col2    ...
    0.000   ...
    ...

`inDegrees` is load-bearing: an IK `.mot` is normally `inDegrees=yes`, so its
ROTATIONAL columns are in degrees. This module reports the flag; the caller
(`MtuModel`) converts using each coordinate's motion type, because only it knows
which columns are rotational.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class StorageMeta:
    name: str | None
    in_degrees: bool
    labels: list[str]      # full column order, including the leading time column
    n_rows: int | None     # as declared in the header (may be None if absent)
    n_columns: int | None
    version: str | None


def read_storage(path: str):
    """Parse an OpenSim Storage file.

    Returns ``(time, columns, meta)`` where ``time`` is a 1-D array, ``columns`` is
    an ordered dict ``{label: array}`` of every non-time column, and ``meta`` is a
    ``StorageMeta`` (crucially carrying ``in_degrees``).
    """
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    name = None
    in_degrees = False
    declared_rows = declared_cols = version = None
    header_end = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower() == "endheader":
            header_end = idx
            break
        if "=" in stripped:
            key, _, value = stripped.partition("=")
            key, value = key.strip().lower(), value.strip()
            if key == "indegrees":
                in_degrees = value.lower() == "yes"
            elif key == "nrows":
                declared_rows = int(value)
            elif key in ("ncolumns", "numcolumns"):
                declared_cols = int(value)
            elif key == "version":
                version = value
        elif stripped and name is None:
            # A bare line before any key=value is the table/model name.
            name = stripped

    if header_end is None:
        raise ValueError(f"{path}: no 'endheader' line -- not an OpenSim Storage file")

    labels = lines[header_end + 1].split()
    data_lines = [ln for ln in lines[header_end + 2:] if ln.strip()]
    if not data_lines:
        raise ValueError(f"{path}: header present but no data rows")
    data = np.array([[float(x) for x in ln.split()] for ln in data_lines], dtype=float)

    if data.shape[1] != len(labels):
        raise ValueError(
            f"{path}: {len(labels)} column labels but {data.shape[1]} data columns")

    time = data[:, 0]
    columns = {labels[j]: data[:, j] for j in range(1, len(labels))}
    meta = StorageMeta(name=name, in_degrees=in_degrees, labels=labels,
                       n_rows=declared_rows, n_columns=declared_cols, version=version)
    return time, columns, meta


def write_storage(path: str, time, columns: dict, *, in_degrees: bool = False,
                  name: str | None = None) -> None:
    """Write an OpenSim Storage file with a valid header.

    `columns` is an ordered ``{label: array}`` of the data columns; a leading
    ``time`` column is written automatically. `in_degrees` should be False for
    lengths and moment arms (they are metres, not angles).
    """
    time = np.asarray(time, dtype=float).ravel()
    labels = list(columns.keys())
    cols = [np.asarray(columns[label], dtype=float).ravel() for label in labels]
    n_rows = time.shape[0]
    for label, col in zip(labels, cols):
        if col.shape[0] != n_rows:
            raise ValueError(f"column {label!r} has {col.shape[0]} rows, time has {n_rows}")

    name = name or os.path.splitext(os.path.basename(path))[0]
    header = [
        name,
        "version=1",
        f"nRows={n_rows}",
        f"nColumns={1 + len(labels)}",
        f"inDegrees={'yes' if in_degrees else 'no'}",
        "endheader",
        "\t".join(["time", *labels]),
    ]

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(header) + "\n")
        for r in range(n_rows):
            fh.write("\t".join(f"{time[r]:.8f}" for _ in range(1)))
            for col in cols:
                fh.write(f"\t{col[r]:.8f}")
            fh.write("\n")
