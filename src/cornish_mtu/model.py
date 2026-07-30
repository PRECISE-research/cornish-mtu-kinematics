"""`MtuModel` -- the user-facing surrogate, aligned with OpenSim / CEINMS usage.

Two tiers over one loaded `GroupedMtuSurrogate`:

* **array-first** -- `length(q)`, `moment_arms(q)`, `line_of_action(q)`,
  `lengthening_speed(q, qdot)`: pass ordered vectors/matrices (coordinates in
  `coordinate_names` order, scales in `scale_segment_names` order), get numpy back.
  Explicit getters expose those orders so the user can build and read arrays.
* **named convenience** -- `compute(...)` (single pose, dicts) and
  `compute_batch(...)` (a trajectory), returning results with both named lookups
  and the raw arrays; plus OpenSim `.mot` in / MuscleAnalysis `.sto` out.

The underlying differentiable torch net stays reachable as `model.surrogate`; the
tier-1 methods deliberately return detached numpy (the escape hatch is where you
go for gradients).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import torch

from cornish_mtu.card import ModelCard


def _pandas():
    """pandas if installed, else None. Optional: batch results fall back to arrays."""
    try:
        import pandas as pd  # noqa: PLC0415
        return pd
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class MtuResult:
    """One pose. Arrays are canonical; named dicts are views built on access."""

    length_array: np.ndarray               # (n_muscles,)
    moment_arm_array: np.ndarray           # (n_muscles, n_coordinates)
    line_of_action_array: np.ndarray       # (n_muscles, 3)
    lengthening_speed_array: np.ndarray | None
    muscle_names: tuple
    coordinate_names: tuple

    @property
    def length(self) -> dict:
        return {m: float(v) for m, v in zip(self.muscle_names, self.length_array)}

    @property
    def moment_arm(self) -> dict:
        return {
            m: {c: float(self.moment_arm_array[i, j])
                for j, c in enumerate(self.coordinate_names)}
            for i, m in enumerate(self.muscle_names)
        }

    @property
    def line_of_action(self) -> dict:
        return {m: self.line_of_action_array[i] for i, m in enumerate(self.muscle_names)}

    @property
    def lengthening_speed(self) -> dict | None:
        if self.lengthening_speed_array is None:
            return None
        return {m: float(v) for m, v in zip(self.muscle_names, self.lengthening_speed_array)}


@dataclass
class MtuBatchResult:
    """A trajectory. `.length` etc. are DataFrames when pandas is present, else arrays."""

    length_array: np.ndarray               # (N, n_muscles)
    moment_arm_array: np.ndarray           # (N, n_muscles, n_coordinates)
    line_of_action_array: np.ndarray       # (N, n_muscles, 3)
    lengthening_speed_array: np.ndarray | None
    muscle_names: tuple
    coordinate_names: tuple
    time: np.ndarray | None = None

    @property
    def length(self):
        pd = _pandas()
        if pd is None:
            return self.length_array
        return pd.DataFrame(self.length_array, columns=list(self.muscle_names),
                            index=self._index())

    @property
    def moment_arm(self):
        """dict[coordinate] -> (N, n_muscles) DataFrame if pandas, else the (N,M,C) array."""
        pd = _pandas()
        if pd is None:
            return self.moment_arm_array
        return {
            c: pd.DataFrame(self.moment_arm_array[:, :, j], columns=list(self.muscle_names),
                            index=self._index())
            for j, c in enumerate(self.coordinate_names)
        }

    @property
    def lengthening_speed(self):
        if self.lengthening_speed_array is None:
            return None
        pd = _pandas()
        if pd is None:
            return self.lengthening_speed_array
        return pd.DataFrame(self.lengthening_speed_array, columns=list(self.muscle_names),
                            index=self._index())

    def _index(self):
        pd = _pandas()
        if self.time is None:
            return None
        return pd.Index(self.time, name="time")


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class MtuModel:
    """A loaded surrogate presented with OpenSim-like named access."""

    def __init__(self, surrogate, card: ModelCard, loa_net=None, variant="accurate"):
        self.surrogate = surrogate
        self.card = card
        # Which speed/accuracy tier this is. Recorded so a result can be traced back to
        # the network that produced it -- a faster variant is a DIFFERENT, smaller model,
        # and "which one did this come from" must not be guesswork.
        self.variant = variant
        # Line of action is a separate full-coordinate network (see surrogate.LineOfActionNet):
        # the grouped length/moment-arm surrogate cannot represent a ground-frame direction that
        # turns with proximal coordinates it never sees. Optional so older/loa-free bundles load.
        self.loa_net = loa_net

        # The surrogate is the source of truth for muscle/coordinate order; the card
        # must agree, or the two were paired wrongly (silently wrong lmt/moment arms).
        if list(card.coordinate_names) != list(surrogate.coordinate_names):
            raise ValueError("card and surrogate disagree on coordinate order/names")
        if list(card.muscle_names) != list(surrogate.muscle_names):
            raise ValueError("card and surrogate disagree on muscle order/names")

        self._coordinate_names = tuple(surrogate.coordinate_names)
        self._muscle_names = tuple(surrogate.muscle_names)
        self._scale_segment_names = tuple(card.scale_segment_names)
        self._coord_index = {n: i for i, n in enumerate(self._coordinate_names)}
        self._scale_index = {n: i for i, n in enumerate(self._scale_segment_names)}
        self._motion_types = dict(card.coordinate_motion_types)

        self._dtype = next(surrogate.parameters()).dtype

    # -- introspection / getters --------------------------------------------

    @property
    def name(self) -> str:
        return self.card.name

    @property
    def info(self) -> ModelCard:
        return self.card

    @property
    def coordinate_names(self) -> tuple:
        return self._coordinate_names

    @property
    def muscle_names(self) -> tuple:
        return self._muscle_names

    @property
    def scale_segment_names(self) -> tuple:
        return self._scale_segment_names

    # OpenSim-style aliases, for users coming from that idiom.
    def get_coordinate_names(self) -> tuple:
        return self._coordinate_names

    def get_muscle_names(self) -> tuple:
        return self._muscle_names

    def get_scale_segment_names(self) -> tuple:
        return self._scale_segment_names

    @property
    def n_coordinates(self) -> int:
        return len(self._coordinate_names)

    @property
    def n_muscles(self) -> int:
        return len(self._muscle_names)

    @property
    def n_scales(self) -> int:
        return len(self._scale_segment_names)

    # -- tier 1: array-first -------------------------------------------------

    def _as_batch(self, x, width: int, what: str) -> tuple[torch.Tensor, bool]:
        """Coerce array-like/torch to (B, width) in the surrogate's dtype.

        Returns (tensor, was_1d) so callers can squeeze single-pose outputs back.
        """
        if isinstance(x, dict):
            # The named API takes dicts; the array API takes ordered vectors. Passing a
            # dict here otherwise died in `float()` with a message that named neither the
            # argument nor the alternative -- and the two APIs sit side by side in the
            # docs, so the confusion is the expected one rather than a careless one.
            order = ("coordinate_names" if what == "q" else
                     "scale_segment_names" if what == "scales" else "the array order")
            raise TypeError(
                f"{what} was a dict, but this is the array API: pass a length-{width} "
                f"sequence in `model.{order}` order. For names, use "
                f"`model.compute(...)`, which takes dicts.")
        t = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x, dtype=float))
        t = t.to(self._dtype)
        was_1d = t.dim() == 1
        if was_1d:
            t = t.unsqueeze(0)
        if t.dim() != 2 or t.shape[1] != width:
            raise ValueError(f"{what} must have {width} columns, got shape {tuple(t.shape)}")
        return t, was_1d

    def _scales_tensor(self, scales, batch: int) -> torch.Tensor:
        if scales is None:
            return torch.ones((batch, self.n_scales), dtype=self._dtype)
        t, _ = self._as_batch(scales, self.n_scales, "scales")
        if t.shape[0] == 1 and batch > 1:
            t = t.expand(batch, -1)
        if t.shape[0] != batch:
            raise ValueError(f"scales has {t.shape[0]} rows, coordinates have {batch}")
        return t

    def length(self, q, scales=None) -> np.ndarray:
        """Musculotendon length (m). q in coordinate_names order; -> (N, n_muscles) or (n_muscles,)."""
        qt, was_1d = self._as_batch(q, self.n_coordinates, "q")
        st = self._scales_tensor(scales, qt.shape[0])
        with torch.no_grad():
            out = self.surrogate.length(qt, st).cpu().numpy().astype(float)
        return out[0] if was_1d else out

    def moment_arms(self, q, scales=None) -> np.ndarray:
        """Moment arm r = -dlmt/dq (m); -> (N, n_muscles, n_coordinates) or (n_muscles, n_coordinates).

        Goes through the closed-form Jacobian rather than autograd -- same quantity, no
        graph. `surrogate.moment_arms` remains the autograd reference the two are pinned
        against.
        """
        qt, was_1d = self._as_batch(q, self.n_coordinates, "q")
        st = self._scales_tensor(scales, qt.shape[0])
        with torch.no_grad():
            _length, arms = self.surrogate.length_and_moment_arms(qt, st)
        out = arms.cpu().numpy().astype(float)
        return out[0] if was_1d else out

    def line_of_action(self, q, scales=None) -> np.ndarray:
        """Unit line of action per muscle; -> (N, n_muscles, 3) or (n_muscles, 3).

        Uses the dedicated full-coordinate `loa_net` when present (the accurate path).
        Falls back to the primary surrogate's loa head only for legacy bundles that ship
        no loa network -- that head is not trained and should not be relied on.
        """
        qt, was_1d = self._as_batch(q, self.n_coordinates, "q")
        st = self._scales_tensor(scales, qt.shape[0])
        with torch.no_grad():
            if self.loa_net is not None:
                loa = self.loa_net(qt, st)
            else:
                _length, loa = self.surrogate(qt, st)
        out = loa.detach().cpu().numpy().astype(float)
        return out[0] if was_1d else out

    def kinematics(self, q, scales=None):
        """Length AND moment arm from one forward pass; -> (length, moment_arms).

        The pair is what callers almost always want, and computing them separately pays
        for the forward twice -- `moment_arms` differentiates a length it then discards.
        Prefer this in a loop; `length()` and `moment_arms()` remain for when only one
        is needed. Shapes match those methods, including the 1-D single-pose squeeze.
        """
        qt, was_1d = self._as_batch(q, self.n_coordinates, "q")
        st = self._scales_tensor(scales, qt.shape[0])
        with torch.no_grad():
            length, arms = self.surrogate.length_and_moment_arms(qt, st)
        length = length.cpu().numpy().astype(float)
        arms = arms.cpu().numpy().astype(float)
        return (length[0], arms[0]) if was_1d else (length, arms)

    @property
    def has_line_of_action(self) -> bool:
        """True when a trained line-of-action network is attached."""
        return self.loa_net is not None

    def lengthening_speed(self, q, qdot, scales=None) -> np.ndarray:
        """L_dot = (dlmt/dq).qdot = -(r . qdot); -> (N, n_muscles) or (n_muscles,).

        Computed from the moment arm so it uses exactly the same Jacobian, which is
        why it holds for the grouped surrogate too (no dedicated method needed).
        """
        qt, was_1d = self._as_batch(q, self.n_coordinates, "q")
        vt, _ = self._as_batch(qdot, self.n_coordinates, "qdot")
        if vt.shape[0] == 1 and qt.shape[0] > 1:
            vt = vt.expand(qt.shape[0], -1)
        st = self._scales_tensor(scales, qt.shape[0])
        with torch.no_grad():
            _length, arms = self.surrogate.length_and_moment_arms(qt, st)
        speed = -(arms * vt.unsqueeze(1)).sum(-1).cpu().numpy().astype(float)
        return speed[0] if was_1d else speed

    # -- tier 2: named convenience ------------------------------------------

    def _vector_from(self, values, names, index, default: float, what: str) -> np.ndarray:
        """Build an ordered vector from a name->value dict (or pass an array through)."""
        if values is None:
            return np.full(len(names), default, dtype=float)
        if isinstance(values, dict):
            unknown = [k for k in values if k not in index]
            if unknown:
                warnings.warn(f"ignoring unknown {what}: {unknown}", stacklevel=3)
            return np.array([float(values.get(n, default)) for n in names], dtype=float)
        vec = np.asarray(values, dtype=float).ravel()
        if vec.shape[0] != len(names):
            raise ValueError(f"{what} array must have {len(names)} entries, got {vec.shape[0]}")
        return vec

    def compute(self, coordinates, scale_factors=None, velocities=None) -> MtuResult:
        """Single pose. `coordinates`/`velocities`: dict{name: value} or ordered array;
        unspecified coordinates default to 0, unspecified scale factors to 1."""
        q = self._vector_from(coordinates, self._coordinate_names, self._coord_index,
                              0.0, "coordinate")
        s = self._vector_from(scale_factors, self._scale_segment_names, self._scale_index,
                              1.0, "scale factor")
        # One forward for length + moment arm, and the lengthening speed is then a
        # matvec on the SAME Jacobian rather than a third evaluation: L_dot = -(r . qdot).
        # This used to be four separate forward passes for a single pose.
        length, arms = self.kinematics(q, s)
        loa = self.line_of_action(q, s)
        speed = None
        if velocities is not None:
            qdot = self._vector_from(velocities, self._coordinate_names, self._coord_index,
                                     0.0, "velocity")
            speed = -(arms * np.asarray(qdot, dtype=float)).sum(-1)
        return MtuResult(length, arms, loa, speed, self._muscle_names, self._coordinate_names)

    def _matrix_from(self, motion) -> np.ndarray:
        """Build an (N, n_coord) matrix from a DataFrame / dict-of-arrays / ndarray."""
        pd = _pandas()
        if pd is not None and isinstance(motion, pd.DataFrame):
            missing = [c for c in self._coordinate_names if c not in motion.columns]
            if missing:
                warnings.warn(f"motion missing coordinates (default 0): {missing}", stacklevel=3)
            n = len(motion)
            return np.column_stack([
                motion[c].to_numpy(dtype=float) if c in motion.columns else np.zeros(n)
                for c in self._coordinate_names])
        if isinstance(motion, dict):
            unknown = [k for k in motion if k not in self._coord_index]
            if unknown:
                warnings.warn(f"ignoring unknown coordinates: {unknown}", stacklevel=3)
            n = len(next(iter(motion.values())))
            return np.column_stack([
                np.asarray(motion[c], dtype=float) if c in motion else np.zeros(n)
                for c in self._coordinate_names])
        arr = np.asarray(motion, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.n_coordinates:
            raise ValueError(f"motion array must be (N, {self.n_coordinates})")
        return arr

    def compute_batch(self, motion, scale_factors=None, velocities=None,
                      time=None) -> MtuBatchResult:
        """A trajectory. `motion`: DataFrame (cols=coord names), dict-of-arrays, or (N, n_coord)."""
        q = self._matrix_from(motion)
        n = q.shape[0]
        s = self._batch_scales(scale_factors, n)
        length, arms = self.kinematics(q, s)          # one forward, not two
        loa = self.line_of_action(q, s)
        speed = None
        if velocities is not None:
            qdot = self._matrix_from(velocities)
            speed = -(arms * qdot[:, None, :]).sum(-1)      # same Jacobian, no re-evaluation
        return MtuBatchResult(length, arms, loa, speed, self._muscle_names,
                              self._coordinate_names, time=None if time is None
                              else np.asarray(time, dtype=float).ravel())

    def _batch_scales(self, scale_factors, n: int):
        if scale_factors is None or isinstance(scale_factors, dict):
            row = self._vector_from(scale_factors, self._scale_segment_names,
                                    self._scale_index, 1.0, "scale factor")
            return np.tile(row, (n, 1))
        arr = np.asarray(scale_factors, dtype=float)
        return arr if arr.ndim == 2 else np.tile(arr, (n, 1))

    # -- OpenSim file interoperability --------------------------------------

    def compute_from_motion(self, mot_path: str, scale_factors=None) -> MtuBatchResult:
        """Read an OpenSim IK `.mot`/`.sto` and return lengths + moment arms over time.

        Rotational columns are converted deg->rad when the file is `inDegrees=yes`
        (using each coordinate's motion type from the card); translational columns
        are left in metres. Columns are matched by label; a spanned coordinate
        absent from the file warns and defaults to 0.
        """
        from cornish_mtu.io_osim import read_storage

        time, columns, meta = read_storage(mot_path)
        n = time.shape[0]
        q = np.zeros((n, self.n_coordinates), dtype=float)
        missing = []
        for j, name in enumerate(self._coordinate_names):
            if name not in columns:
                missing.append(name)
                continue
            col = np.asarray(columns[name], dtype=float)
            if meta.in_degrees and self._motion_types.get(name, "rotational") == "rotational":
                col = np.deg2rad(col)
            q[:, j] = col
        if missing:
            warnings.warn(f"{os.path.basename(mot_path)} missing coordinates "
                          f"(default 0): {missing}", stacklevel=2)
        return self.compute_batch(q, scale_factors=scale_factors, time=time)

    def write_muscle_analysis(self, result: MtuBatchResult, out_dir: str,
                              prefix: str = "model") -> list[str]:
        """Write the files OpenSim's MuscleAnalysis produces: one Length.sto and one
        MomentArm_<coordinate>.sto per coordinate. Returns the paths written."""
        from cornish_mtu.io_osim import write_storage

        os.makedirs(out_dir, exist_ok=True)
        time = result.time
        if time is None:
            time = np.arange(result.length_array.shape[0], dtype=float)

        written = []
        length_path = os.path.join(out_dir, f"{prefix}_MuscleAnalysis_Length.sto")
        write_storage(length_path, time,
                      {m: result.length_array[:, i] for i, m in enumerate(self._muscle_names)},
                      in_degrees=False, name=f"{prefix}_MuscleAnalysis_Length")
        written.append(length_path)

        for j, coord in enumerate(self._coordinate_names):
            path = os.path.join(out_dir, f"{prefix}_MuscleAnalysis_MomentArm_{coord}.sto")
            write_storage(path, time,
                          {m: result.moment_arm_array[:, i, j]
                           for i, m in enumerate(self._muscle_names)},
                          in_degrees=False, name=f"{prefix}_MuscleAnalysis_MomentArm_{coord}")
            written.append(path)
        return written

    def analyze(self, mot_path: str, out_dir: str, prefix: str | None = None,
                scale_factors=None) -> list[str]:
        """One call: read an IK `.mot`, compute, and write OpenSim-format `.sto` files.

        Mirrors running OpenSim's MuscleAnalysis tool.
        """
        if prefix is None:
            prefix = os.path.splitext(os.path.basename(mot_path))[0]
        result = self.compute_from_motion(mot_path, scale_factors=scale_factors)
        return self.write_muscle_analysis(result, out_dir, prefix=prefix)

    def __repr__(self) -> str:
        config = self.surrogate.config
        return (f"MtuModel(name={self.card.name!r}, variant={self.variant!r}, "
                f"muscles={self.n_muscles}, coordinates={self.n_coordinates}, "
                f"scale_segments={self.n_scales}, "
                f"net={config.hidden_width}x{config.hidden_layers})")
