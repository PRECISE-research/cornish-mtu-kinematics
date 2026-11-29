"""Fit the Cornish et al. (2024) musculotendon-kinematics surrogate.

Inputs are generalised coordinates and anthropometric scale factors; outputs are
`lmt`, moment arm `r` and line of action `mLOA`. This is the map that replaces
OpenSim's GeometryPath inside the loop, so Newton only needs a faithful skeleton
(plan 2.2).

**Moment arm is derived, not fitted** (D5, settled by measurement). The network
has a length head and an `mLOA` head; `r` comes from `-d(lmt)/dq` by autograd.
The reason is in `tests/tolerances.py`: OpenSim's own `r` and `lmt` are mutually
inconsistent by up to ~5e-4 m for wrapping muscles, so fitting them as
independent heads would bake that inconsistency into the actuator and make it
non-conservative. A derived `r` is exactly consistent with the length the
downstream loop actually uses, which is what Group C2 asks for.

`mLOA` stays a separate head: it is not the gradient of a scalar.

This module is deliberately plain PyTorch.

The GROUPED surrogate below (one sub-network per muscle group, as Cornish et al.
build it) is the accurate one and what the shipped checkpoint uses; train it with
`cornish_mtu.cli.train`. The single-network `train`/`main` here is the simpler
reference.

CLI:
    # grouped (reproduces data/mtu_surrogate.pt):
    python -m cornish_mtu.cli.train data/mtu_samples.npz --model <model.osim>
    # single-network reference:
    python -m cornish_mtu.surrogate data/mtu_samples.npz --epochs 200
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import pathlib

import numpy as np
import torch
from torch import nn


@dataclass
class SurrogateConfig:
    """Architecture and training. Defaults follow Cornish et al. (2024)."""

    hidden_layers: int = 6
    hidden_width: int = 512
    activation: str = "gelu"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    batch_size: int = 4096
    epochs: int = 200
    # Weight on the moment-arm term. The length head is trained against both lmt
    # and, through its own gradient, against r -- so r supervision shapes the
    # same weights rather than a separate head.
    moment_arm_weight: float = 1.0
    # 0.0 by default: the line of action is fitted by its OWN network
    # (`GroupedLineOfActionNet`), not by the head on the length trunk. Training it here
    # was measured on both shipped models and is not reliable -- on Rajagopal it improved
    # the direction (0.133 -> 0.064 deg) but cost 17% of the moment arm (%MFE 0.0813 ->
    # 0.0955), while on the hand model it made the direction 2.7x WORSE (0.032 -> 0.086)
    # for no gain elsewhere. A separate network beat both on both models (0.030 and
    # 0.0124 deg) and cannot regress the moment arm at all, since it leaves the length
    # surrogate untouched. Set >0 only to reproduce that experiment.
    loa_weight: float = 0.0
    seed: int = 20260721
    validation_fraction: float = 0.15

    # -- outlier robustness ------------------------------------------------
    # OpenSim returns degenerate musculotendon lengths at anatomically impossible
    # sampled poses (e.g. a finger MCP hyperextended while the PIP is flexed, where
    # the tendon path over a wrap surface breaks down). Measured on the shipped
    # models, those samples are a fraction of a percent of the data but took 94%
    # (ARMS) and 55% (Rajagopal) of the squared error -- so a plain MSE fits the
    # garbage and under-fits the real range, and they also inflate the per-muscle
    # `std` used to normalise the loss by 4-6x. Both defences are on by default:
    #   robust_scaling -> normalise by a median/MAD scale instead of mean/std
    #   huber_delta    -> Huber instead of MSE on the normalised residual, so no
    #                     single sample can dominate the gradient
    robust_scaling: bool = True
    huber_delta: float = 1.0


#: Smallest scale worth normalising against, in the SI units of the quantity (m). Below
#: this a "spread" is numerical roundoff rather than variation -- see `train_grouped`.
_SCALE_FLOOR = 1e-6


def robust_scale(x: torch.Tensor, dim: int = 0, floor: float = _SCALE_FLOOR) -> torch.Tensor:
    """Outlier-resistant stand-in for `std`: 1.4826 x median absolute deviation.

    The constant makes this equal the standard deviation for Gaussian data, so it is a
    drop-in replacement, but a handful of extreme samples cannot inflate it. That matters
    here because the per-muscle scale is used BOTH to normalise the training loss and as
    the network's output normalisation: measured on the ARMS hand model, degenerate
    samples inflated it 4x (FDPI: 61.7 mm against 15.9 mm without them), which silently
    down-weighted exactly the muscles that were fitting worst.
    """
    median = x.median(dim=dim).values
    mad = (x - median.unsqueeze(dim)).abs().median(dim=dim).values
    return (1.4826 * mad).clamp_min(floor)


def _huber(residual: torch.Tensor, delta: float) -> torch.Tensor:
    """Mean Huber loss of an already-normalised residual.

    Quadratic within `delta` (so normal samples behave exactly as under MSE), linear
    beyond it -- which is the point: a degenerate target 20 scales away contributes ~20x
    a normal sample's gradient instead of ~400x.
    """
    return torch.nn.functional.huber_loss(residual, torch.zeros_like(residual), delta=delta)


class Standardiser(nn.Module):
    """Zero-mean, unit-variance transform held as buffers.

    A module rather than a preprocessing step so the statistics travel with the
    weights: a surrogate loaded without its normalisation silently produces
    plausible nonsense.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        # Guard constant columns, which would otherwise divide by zero. A locked
        # coordinate or a segment that was never scaled is legitimately constant.
        self.register_buffer("std", torch.where(std > 1e-8, std, torch.ones_like(std)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def invert(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean


class MtuSurrogate(nn.Module):
    """Coordinates and scale factors -> musculotendon length and line of action.

    Moment arm is obtained from the length head by differentiation, so there is
    no `r` head to drift out of agreement with it.
    """

    def __init__(self, n_coordinates: int, n_scales: int, n_muscles: int,
                 config: SurrogateConfig,
                 input_mean: torch.Tensor | None = None,
                 input_std: torch.Tensor | None = None,
                 length_mean: torch.Tensor | None = None,
                 length_std: torch.Tensor | None = None):
        super().__init__()
        self.n_coordinates = n_coordinates
        self.n_scales = n_scales
        self.n_muscles = n_muscles
        self.config = config

        n_inputs = n_coordinates + n_scales
        zeros_in = torch.zeros(n_inputs)
        ones_in = torch.ones(n_inputs)
        zeros_out = torch.zeros(n_muscles)
        ones_out = torch.ones(n_muscles)

        self.input_norm = Standardiser(
            input_mean if input_mean is not None else zeros_in,
            input_std if input_std is not None else ones_in,
        )
        self.length_norm = Standardiser(
            length_mean if length_mean is not None else zeros_out,
            length_std if length_std is not None else ones_out,
        )

        act = {"gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}[config.activation]
        layers: list[nn.Module] = [nn.Linear(n_inputs, config.hidden_width), act()]
        for _ in range(config.hidden_layers - 1):
            layers += [nn.Linear(config.hidden_width, config.hidden_width), act()]
        self.trunk = nn.Sequential(*layers)

        self.length_head = nn.Linear(config.hidden_width, n_muscles)
        # mLOA is a direction per muscle; normalised on output rather than
        # constrained during training.
        self.loa_head = nn.Linear(config.hidden_width, n_muscles * 3)

    def forward(self, coordinates: torch.Tensor, scales: torch.Tensor,
                want_loa: bool = True):
        features = self.input_norm(torch.cat([coordinates, scales], dim=-1))
        hidden = self.trunk(features)
        length = self.length_norm.invert(self.length_head(hidden))
        if not want_loa:
            return length, None
        loa = self.loa_head(hidden).reshape(*hidden.shape[:-1], self.n_muscles, 3)
        loa = loa / loa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return length, loa

    def length(self, coordinates: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        return self.forward(coordinates, scales, want_loa=False)[0]

    def length_and_moment_arms(self, coordinates: torch.Tensor, scales: torch.Tensor,
                               create_graph: bool = False, analytic: bool | None = None):
        """Both from one forward pass -- see `GroupedMtuSurrogate.length_and_moment_arms`.

        `analytic` defaults to "whenever no graph is wanted". Pass it explicitly to force
        one path or the other -- which is how the conformance test gets a genuine autograd
        reference to compare against, rather than comparing the fast path with itself.
        """
        if analytic is None:
            analytic = not create_graph
        if analytic:
            if create_graph:
                raise ValueError("analytic=True cannot honour create_graph=True")
            return self._analytic(coordinates, scales)
        coordinates = coordinates.requires_grad_(True)
        length = self.length(coordinates, scales)
        return length, self._arms_from(length, coordinates, create_graph)

    def _analytic(self, coordinates: torch.Tensor, scales: torch.Tensor):
        """Length and moment arm in closed form -- no autograd, no graph.

        For a feed-forward net the input Jacobian is a product of the weight matrices
        interleaved with the diagonal activation derivatives, so it can be accumulated
        backwards with plain matmuls:

            J = W_head . diag(s'(z_n)) . W_n . ... . diag(s'(z_1)) . W_1

        then rescaled by the `Standardiser` buffers (the length head's output scale and
        the input scale) and negated, since r = -dl/dq. Only the coordinate columns are
        kept; the scale-factor columns are not moment arms.

        This is the SAME quantity autograd returns -- it is the same chain rule, written
        out -- and a test pins the two together on every shipped model. It exists because
        autograd at batch=1 costs a backward pass plus graph construction per group,
        profiled at 2.0 ms/frame, which a real-time budget cannot afford. Autograd
        remains the path whenever a graph is wanted (`create_graph`, or any caller inside
        `enable_grad`), so differentiability is untouched.
        """
        n_coord = self.n_coordinates
        features = self.input_norm(torch.cat([coordinates, scales], dim=-1))

        pre = []
        hidden = features
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                hidden = layer(hidden)
                pre.append(hidden)
            else:
                hidden = layer(hidden)
        length = self.length_norm.invert(self.length_head(hidden))

        # Seed with the length head, already carrying the output de-normalisation.
        jac = self.length_head.weight * self.length_norm.std.unsqueeze(1)   # (muscle, width)
        jac = jac.expand(coordinates.shape[0], *jac.shape)
        linears = [l for l in self.trunk if isinstance(l, nn.Linear)]
        for layer, z in zip(reversed(linears), reversed(pre)):
            jac = (jac * self._activation_grad(z).unsqueeze(1)) @ layer.weight
        # Undo the input standardisation, and drop the scale-factor columns.
        return length, -(jac[..., :n_coord] / self.input_norm.std[:n_coord])

    def _activation_grad(self, z: torch.Tensor) -> torch.Tensor:
        kind = self.config.activation
        if kind == "silu":
            sig = torch.sigmoid(z)
            return sig * (1.0 + z * (1.0 - sig))
        if kind == "tanh":
            return 1.0 - torch.tanh(z) ** 2
        if kind == "gelu":                       # exact (erf) GELU, matching nn.GELU
            root2 = 2.0 ** 0.5
            cdf = 0.5 * (1.0 + torch.erf(z / root2))
            return cdf + z * torch.exp(-0.5 * z * z) / (2.0 * torch.pi) ** 0.5
        raise ValueError(f"no analytic derivative for activation {kind!r}")

    def moment_arms(self, coordinates: torch.Tensor, scales: torch.Tensor,
                    create_graph: bool = False) -> torch.Tensor:
        """r = -d(lmt)/dq, one Jacobian row per muscle.

        Returns (batch, muscle, coordinate). `create_graph=True` is required to
        train against r or to backpropagate through r in a rollout, and is what
        the plan means by double-backprop in D5 option (a).
        """
        coordinates = coordinates.requires_grad_(True)
        length = self.length(coordinates, scales)

        rows = []
        for m in range(self.n_muscles):
            (gradient,) = torch.autograd.grad(
                length[..., m].sum(), coordinates,
                create_graph=create_graph, retain_graph=True,
            )
            rows.append(-gradient)
        return torch.stack(rows, dim=-2)

    def moment_arms_batched(self, coordinates: torch.Tensor, scales: torch.Tensor,
                            create_graph: bool = False) -> torch.Tensor:
        """Same quantity, with the per-muscle seeds vectorised.

        Measured on a 4096-row batch with the default architecture: 210 ms
        against 265 ms for the loop, agreeing to 4e-09. The modest gain is
        expected -- the work is genuinely one backward pass per muscle either
        way -- but this is the version training uses, and `moment_arms` stays as
        the obvious reference the tests check it against.
        """
        coordinates = coordinates.requires_grad_(True)
        length = self.length(coordinates, scales)
        return self._arms_from(length, coordinates, create_graph)

    def _arms_from(self, length: torch.Tensor, coordinates: torch.Tensor,
                   create_graph: bool) -> torch.Tensor:
        """The vectorised-seed Jacobian, shared by every caller that already has `length`."""
        eye = torch.eye(self.n_muscles, device=length.device, dtype=length.dtype)
        seeds = eye.unsqueeze(1).expand(self.n_muscles, *length.shape)
        (gradient,) = torch.autograd.grad(
            length, coordinates, grad_outputs=seeds,
            create_graph=create_graph, retain_graph=True, is_grads_batched=True,
        )
        return -gradient.permute(1, 0, 2)

    def lengthening_speed(self, coordinates: torch.Tensor, scales: torch.Tensor,
                          velocity: torch.Tensor) -> torch.Tensor:
        """L_dot = (d lmt/dq) . q_dot, from the same Jacobian as the moment arm."""
        return -(self.moment_arms(coordinates, scales) * velocity.unsqueeze(-2)).sum(-1)


def restrict_to_coordinates(dataset: dict, keep: list) -> dict:
    """Drop input coordinates that no muscle spans, keeping the same rows.

    Sampling recorded 29 coordinates before it was established that only 10 change
    any musculotendon length -- the pelvis six-DOF joint, the lumbar coordinates
    and both arms move the whole skeleton or nothing at all. Their columns are
    inputs the network would have to learn to ignore, and they stretch the
    hypercube the poses have to cover.

    Re-sampling is unnecessary: a Latin hypercube stratifies each dimension
    independently, so the retained columns are still evenly covered, and the
    recorded lengths and moment arms never depended on the dropped ones.
    """
    names = [str(n) for n in dataset["coordinate_names"]]
    index = [names.index(n) for n in keep]

    out = dict(dataset)
    out["coordinates"] = dataset["coordinates"][:, index]
    # A caller that needs no moment arms (the line of action alone) may have dropped them.
    if "moment_arms" in dataset:
        out["moment_arms"] = dataset["moment_arms"][:, :, index]
    out["spanned_mask"] = dataset["spanned_mask"][:, index]
    out["coordinate_names"] = [names[i] for i in index]
    return out


def load_dataset(path: str):
    from cornish_mtu.registry import check_not_lfs_pointer

    check_not_lfs_pointer(pathlib.Path(path))
    raw = np.load(path, allow_pickle=False)
    muscle_names = [str(m) for m in raw["muscle_names"]]
    # The body each muscle's path ends on (absent in datasets built before it was
    # recorded in the attachment-body frame).
    frame = ([str(b) for b in raw["line_of_action_frame"]]
             if "line_of_action_frame" in raw.files else [])
    if "line_of_action_by_pair" in raw.files:
        by_pair = raw["line_of_action_by_pair"]
        pairs = [(str(m), str(b)) for m, b in raw["line_of_action_pairs"]]
        unit = np.asarray(raw["line_of_action_pair_unit"], dtype=bool)
        # The per-muscle line of action is the direction of each muscle's last-body pair,
        # so it is rebuilt rather than stored twice. Normalised: that pair is unit except
        # where a wrap sends the path back onto its last body (see `MtuModel.line_of_action`).
        index = {pair: k for k, pair in enumerate(pairs)}
        per_muscle = by_pair[:, [index[(m, b)] for m, b in zip(muscle_names, frame)]]
        with np.errstate(invalid="ignore", divide="ignore"):       # a failed solve: NaN
            per_muscle = per_muscle / np.linalg.norm(per_muscle, axis=-1, keepdims=True)
    else:
        # One direction per muscle: the same thing as one pair per muscle, every one an
        # end of its path and therefore a unit vector.
        per_muscle = raw["line_of_action"]
        by_pair = per_muscle
        pairs = [(m, frame[i] if frame else "") for i, m in enumerate(muscle_names)]
        unit = np.ones(len(pairs), dtype=bool)
    joints = _joints_from(raw, by_pair)
    return {
        "coordinates": raw["coordinates"],
        "scale_factors": raw["scale_factors"],
        "lmt": raw["lmt"],
        "moment_arms": raw["moment_arms"],
        "line_of_action": per_muscle,
        "line_of_action_frame": frame,
        # Per (muscle, body) pair: the force per unit tension each muscle's path applies to
        # each body it loads, in that body's frame (`opensim.reference.line_of_action_by_body`).
        "line_of_action_by_pair": by_pair,
        "line_of_action_pairs": pairs,
        "line_of_action_pair_unit": unit,
        # Per (muscle, joint) crossing: the net force each muscle's path applies below each
        # joint it crosses, in the joint's child frame (`opensim.reference.
        # line_of_action_by_joint`). Empty for a dataset that predates it.
        **joints,
        "spanned_mask": raw["spanned_mask"],
        "coordinate_names": list(raw["coordinate_names"]),
        "muscle_names": list(raw["muscle_names"]),
        "scaled_segments": list(raw["scaled_segments"]),
        "model_sha256": str(raw["model_sha256"]),
        "opensim_version": str(raw["opensim_version"]),
    }


def _joints_from(raw, by_pair: np.ndarray) -> dict:
    """The dataset's crossing axis, `line_of_action_by_joint` rebuilt in full.

    Only the LEARNED crossings are stored (`line_of_action_by_joint_learned`): a crossing
    whose one body below the joint is the joint's child is that body's pair, and is taken
    from `by_pair` here rather than stored twice.
    """
    n = by_pair.shape[0]
    if "joint_crossings" not in raw.files:
        return {"joint_crossings": [], "joint_crossing_unit": np.zeros(0, dtype=bool),
                "joint_crossing_pair": np.zeros(0, dtype=np.int32),
                "line_of_action_by_joint": np.zeros((n, 0, 3), dtype=np.float32),
                "topology": {}}
    crossings = [(str(m), str(j)) for m, j in raw["joint_crossings"]]
    source = np.asarray(raw["joint_crossing_pair"], dtype=np.int32)
    by_joint = np.empty((n, len(crossings), 3), dtype=np.float32)
    by_joint[:, source < 0] = raw["line_of_action_by_joint_learned"]
    served = np.flatnonzero(source >= 0)
    by_joint[:, served] = by_pair[:, source[served]]
    return {"joint_crossings": crossings,
            "joint_crossing_unit": np.asarray(raw["joint_crossing_unit"], dtype=bool),
            "joint_crossing_pair": source,
            "line_of_action_by_joint": by_joint,
            "topology": json.loads(str(raw["topology"]))}


def train(dataset: dict, config: SurrogateConfig, device: str = "cuda",
          progress: bool = True):
    """Fit the surrogate, supervising r through the length head's own gradient."""
    torch.manual_seed(config.seed)
    device = device if torch.cuda.is_available() else "cpu"

    coordinates = torch.tensor(dataset["coordinates"], dtype=torch.float32)
    scales = torch.tensor(dataset["scale_factors"], dtype=torch.float32)
    lengths = torch.tensor(dataset["lmt"], dtype=torch.float32)
    arms = torch.tensor(dataset["moment_arms"], dtype=torch.float32)
    loa = torch.tensor(dataset["line_of_action"], dtype=torch.float32)
    mask = torch.tensor(dataset["spanned_mask"], dtype=torch.bool)

    n = coordinates.shape[0]
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(n, generator=generator)
    n_val = int(n * config.validation_fraction)
    val_idx, train_idx = order[:n_val], order[n_val:]

    model = MtuSurrogate(
        n_coordinates=coordinates.shape[1],
        n_scales=scales.shape[1],
        n_muscles=lengths.shape[1],
        config=config,
        input_mean=torch.cat([coordinates[train_idx].mean(0), scales[train_idx].mean(0)]),
        input_std=torch.cat([coordinates[train_idx].std(0), scales[train_idx].std(0)]),
        length_mean=lengths[train_idx].mean(0),
        length_std=lengths[train_idx].std(0),
    ).to(device)

    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)

    mask_device = mask.to(device)

    # Same reasoning for the moment arm: normalise per muscle and coordinate so a
    # large hip moment arm does not drown out a small ankle one.
    arm_scale = arms[train_idx].reshape(-1, arms.shape[1], arms.shape[2]).std(0)
    arm_scale = torch.where(arm_scale > 1e-6, arm_scale, torch.ones_like(arm_scale))
    arm_scale = arm_scale.to(device)

    history = []

    def batches(indices, size):
        perm = indices[torch.randperm(len(indices), generator=generator)]
        for start in range(0, len(perm), size):
            yield perm[start:start + size]

    for epoch in range(config.epochs):
        model.train()
        totals = np.zeros(3)
        count = 0
        for batch in batches(train_idx, config.batch_size):
            q = coordinates[batch].to(device)
            s = scales[batch].to(device)
            target_length = lengths[batch].to(device)
            target_arm = arms[batch].to(device)
            target_loa = loa[batch].to(device)

            q = q.detach().requires_grad_(True)
            predicted_length, predicted_loa = model(q, s)

            # Loss in standardised space so every muscle contributes equally.
            # In metres the widest-range muscle (semiten_r, std 0.062 m) carries
            # about sixteen times the gradient of the narrowest (perbrev_l,
            # 0.014 m), so the small muscles are effectively unsupervised.
            loss_length = torch.nn.functional.mse_loss(
                model.length_norm(predicted_length), model.length_norm(target_length)
            )

            # Moment arm supervises the length head through its own derivative,
            # which is what keeps r and lmt consistent by construction.
            eye = torch.eye(model.n_muscles, device=device, dtype=predicted_length.dtype)
            seeds = eye.unsqueeze(1).expand(model.n_muscles, *predicted_length.shape)
            (jacobian,) = torch.autograd.grad(
                predicted_length, q, grad_outputs=seeds,
                create_graph=True, retain_graph=True, is_grads_batched=True,
            )
            predicted_arm = -jacobian.permute(1, 0, 2)
            arm_error = ((predicted_arm - target_arm) / arm_scale)[:, mask_device]
            loss_arm = (arm_error ** 2).mean()

            loss_loa = torch.nn.functional.mse_loss(predicted_loa, target_loa)

            loss = (loss_length
                    + config.moment_arm_weight * loss_arm
                    + config.loa_weight * loss_loa)

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

            totals += [loss_length.item(), loss_arm.item(), loss_loa.item()]
            count += 1

        schedule.step()
        record = {
            "epoch": epoch,
            "length_mse": totals[0] / max(count, 1),
            "moment_arm_mse": totals[1] / max(count, 1),
            "loa_mse": totals[2] / max(count, 1),
        }
        history.append(record)
        if progress and (epoch % 10 == 0 or epoch == config.epochs - 1):
            print(f"  epoch {epoch:4d}  lmt {record['length_mse']:.3e}  "
                  f"r {record['moment_arm_mse']:.3e}  loa {record['loa_mse']:.3e}")

    return model, history, {"train": train_idx, "validation": val_idx}


def evaluate(model: MtuSurrogate, dataset: dict, indices, device: str = "cuda",
             batch_size: int = 2048) -> dict:
    """Errors in the units the plan states its tolerances in.

    Batched deliberately. The moment arm is a full Jacobian -- one backward pass
    per muscle -- so evaluating a whole validation split at once allocates the
    graph for 80 backward passes over every row, which is a straightforward way
    to exhaust a 12 GB card at the last step of a long training run.
    """
    device = device if torch.cuda.is_available() else "cpu"
    model.eval()

    mask = torch.tensor(dataset["spanned_mask"], dtype=torch.bool, device=device)

    length_abs_sum = 0.0
    length_max = 0.0
    relative_all = []
    arm_abs_sum = 0.0
    arm_count = 0
    arm_max = 0.0
    length_count = 0
    length_excluded = 0
    arm_excluded = 0

    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        q = torch.tensor(dataset["coordinates"][batch], dtype=torch.float32, device=device)
        s = torch.tensor(dataset["scale_factors"][batch], dtype=torch.float32, device=device)
        target_length = torch.tensor(dataset["lmt"][batch], dtype=torch.float32, device=device)
        target_arm = torch.tensor(dataset["moment_arms"][batch], dtype=torch.float32, device=device)

        q = q.detach().requires_grad_(True)
        predicted_length = model.length(q, s)
        arms = model.moment_arms_batched(q, s)

        # Non-finite TARGETS are stepped over, not counted: OpenSim returns no moment arm
        # where a wrap solve fails (measured on arm26's `BIClong`, whose only wrap object
        # is an ellipsoid, at ~1% of poses). A running sum turns one such value into a NaN
        # MAE -- and, worse because it reads as a real number, Python's `max(0.0, nan)`
        # evaluates `nan > 0.0` as False and returns 0.0, so the card recorded a
        # moment-arm maximum of exactly zero. `n_arm_excluded` reports the count, because
        # a silent exclusion is indistinguishable from a good fit.
        length_error = (predicted_length - target_length).detach().abs()
        length_ok = torch.isfinite(length_error)
        length_abs_sum += float(length_error[length_ok].sum())
        length_count += int(length_ok.sum())
        length_excluded += int((~length_ok).sum())
        if length_ok.any():
            length_max = max(length_max, float(length_error[length_ok].max()))
        relative = length_error / target_length.detach().abs().clamp_min(1e-6)
        relative_all.append(relative[length_ok].flatten().cpu())

        arm_error = (arms - target_arm).detach()[:, mask].abs()
        arm_ok = torch.isfinite(arm_error)
        arm_abs_sum += float(arm_error[arm_ok].sum())
        arm_count += int(arm_ok.sum())
        arm_excluded += int((~arm_ok).sum())
        if arm_ok.any():
            arm_max = max(arm_max, float(arm_error[arm_ok].max()))

    return {
        "length_mae_m": length_abs_sum / max(length_count, 1),
        "length_max_m": length_max,
        "length_median_rel": float(torch.cat(relative_all).median()),
        "moment_arm_mae_m": arm_abs_sum / max(arm_count, 1),
        "moment_arm_max_m": arm_max,
        "n_length_excluded": length_excluded,
        "n_arm_excluded": arm_excluded,
    }


def save(model, path: str, dataset: dict, metrics: dict) -> None:
    """Persist either surrogate flavour so `load` reconstructs it exactly.

    A grouped surrogate MUST carry `grouped=True` and its `groups` (the muscle
    groupings, as coordinate/muscle NAME lists), because `load`'s grouped branch
    rebuilds the sub-network structure from them. This used not to be written:
    the shipped `mtu_surrogate.pt` is grouped, but `save` only ever wrote the
    single-network keys, so nothing could regenerate it and `train_grouped` had
    no caller (recorded in the parent platform's audit). Writing the grouped keys
    here, plus the `cornish_mtu.cli.train` entry point, closes that gap.
    """
    blob = {
        "state_dict": model.state_dict(),
        "config": asdict(model.config),
        "n_coordinates": model.n_coordinates,
        "n_scales": model.n_scales,
        "n_muscles": model.n_muscles,
        "coordinate_names": dataset["coordinate_names"],
        "muscle_names": dataset["muscle_names"],
        "scaled_segments": dataset["scaled_segments"],
        "model_sha256": dataset["model_sha256"],
        "opensim_version": dataset["opensim_version"],
        "metrics": metrics,
    }
    if isinstance(model, GroupedMtuSurrogate):
        blob["grouped"] = True
        blob["groups"] = model.groups
    torch.save(blob, path)


def load(path: str, device: str = "cpu"):
    """Load either surrogate flavour, dispatching on what was saved.

    A grouped checkpoint holds one sub-network per muscle group, so its keys are
    `nets.<i>.…` and it cannot populate a single-network module. Callers should
    not have to know which they are getting: both expose `forward`,
    `moment_arms` and `moment_arms_batched`.
    """
    blob = torch.load(path, map_location=device, weights_only=False)
    config = SurrogateConfig(**blob["config"])
    if blob.get("grouped"):
        model = GroupedMtuSurrogate(
            blob["groups"], blob["coordinate_names"], blob["muscle_names"],
            blob["n_scales"], config,
        )
    else:
        model = MtuSurrogate(
            blob["n_coordinates"], blob["n_scales"], blob["n_muscles"], config
        )
    model.load_state_dict(blob["state_dict"])
    # `map_location` only places the checkpoint's tensors; the module was constructed on
    # the default device and `load_state_dict` COPIES into those parameters, so without
    # this `load(path, device="cuda")` silently returned a CPU model. It then failed only
    # at the first call, as a device mismatch raised from deep inside the grouped forward.
    model.to(device)
    model.eval()
    return model


def main() -> None:
    """Train the SINGLE-network surrogate (`cornish-mtu-train-single`).

    The grouped surrogate -- the one the shipped checkpoint uses and the one that
    reaches the paper's accuracy -- is trained by `cornish_mtu.cli.train`. This
    single-network path is kept as the simpler reference and for ablations.
    """
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", default="data/mtu_surrogate_single.pt")
    ap.add_argument("--model", help="restrict inputs to the coordinates this "
                                    "model's muscles actually span")
    args = ap.parse_args()

    data = load_dataset(args.dataset)
    if args.model:
        from cornish_mtu.sampling import build_plan

        plan = build_plan(args.model)
        before = data["coordinates"].shape[1]
        data = restrict_to_coordinates(data, plan.coordinate_names)
        print(f"restricted inputs {before} -> {data['coordinates'].shape[1]} coordinates")

    print(f"dataset: {data['lmt'].shape[0]} samples, {data['lmt'].shape[1]} muscles, "
          f"{data['coordinates'].shape[1]} coordinates, "
          f"{data['scale_factors'].shape[1]} scale factors")

    cfg = SurrogateConfig(epochs=args.epochs, hidden_width=args.width,
                          hidden_layers=args.layers)
    net, history, split = train(data, cfg)
    metrics = evaluate(net, data, split["validation"].numpy())

    print("\nvalidation:")
    for key, value in metrics.items():
        print(f"  {key:24s} {value:.6e}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save(net, args.out, data, metrics)
    with open(args.out.replace(".pt", "_history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Grouped surrogate
# ---------------------------------------------------------------------------


def derive_groups(spanned: dict) -> list:
    """Group muscles by the exact set of coordinates they span.

    This is the structure Cornish et al. build by hand -- separate networks for
    Hip, Knee, Ankle, HipKnee and KneeAnkle, with a wrapper that slices the
    input vector and routes each part to its sub-model. Deriving it from the
    measured spans instead of hard-coding it reproduces their grouping on this
    model: 7 muscles across hip and knee, 4 across the knee alone, 2 across knee
    and ankle, 18 across the hip. It also means a different model groups itself.

    Why it matters so much: a single network mapping 24 inputs to 80 muscles has
    to represent every muscle's dependence on coordinates it does not cross. Per
    group the map is 1 to 4 coordinates onto a handful of muscles, which is a far
    smaller and smoother function -- and is why the reference implementation gets
    away with only two hidden layers.
    """
    import collections

    groups = collections.defaultdict(list)
    for muscle, coordinates in spanned.items():
        groups[frozenset(coordinates)].append(muscle)
    return [(sorted(coords), sorted(muscles))
            for coords, muscles in sorted(groups.items(), key=lambda kv: -len(kv[1]))]


class GroupedMtuSurrogate(nn.Module):
    """One sub-network per muscle group, presented as a single surrogate.

    Outputs are reassembled into the full muscle ordering, so callers see the
    same interface as the single-network version and the moment arm is still
    derived from the length head by autograd (D5a).
    """

    def __init__(self, groups, coordinate_names, muscle_names, n_scales, config,
                 stats: dict | None = None):
        super().__init__()
        # Keep the group definitions in NAME form so `save` can persist them and
        # `load` can rebuild the identical sub-network structure. Without this a
        # grouped checkpoint could not round-trip, which is the gap that left the
        # shipped surrogate unreproducible.
        self.groups = [(list(coords), list(muscles)) for coords, muscles in groups]
        self.coordinate_names = list(coordinate_names)
        self.muscle_names = list(muscle_names)
        self.n_coordinates = len(coordinate_names)
        self.n_muscles = len(muscle_names)
        self.n_scales = n_scales
        self.config = config

        coord_index = {n: i for i, n in enumerate(self.coordinate_names)}
        muscle_index = {n: i for i, n in enumerate(self.muscle_names)}

        self.group_coordinates = []
        self.group_muscles = []
        self.nets = nn.ModuleList()
        for coords, muscles in groups:
            self.group_coordinates.append([coord_index[c] for c in coords])
            self.group_muscles.append([muscle_index[m] for m in muscles])
            self._register_group_indices(len(self.nets), self.group_coordinates[-1],
                                         self.group_muscles[-1])
            kwargs = {}
            if stats is not None:
                ci = [coord_index[c] for c in coords]
                mi = [muscle_index[m] for m in muscles]
                kwargs = dict(
                    input_mean=torch.cat([stats["coord_mean"][ci], stats["scale_mean"]]),
                    input_std=torch.cat([stats["coord_std"][ci], stats["scale_std"]]),
                    length_mean=stats["length_mean"][mi],
                    length_std=stats["length_std"][mi],
                )
            self.nets.append(
                MtuSurrogate(len(coords), n_scales, len(muscles), config, **kwargs)
            )

    def _register_group_indices(self, k: int, coordinates: list, muscles: list) -> None:
        """Cache each group's index tensors as buffers, built once.

        These were rebuilt with `torch.tensor(...)` on every forward -- two per group per
        call, so 20 tensor constructions per evaluation of this model. Negligible on a
        training batch and 0.13 ms/frame when streaming one pose at a time, which is a
        real share of a real-time budget. Buffers also follow `.to(device)`, which the
        per-call version had to re-do by hand.
        """
        self.register_buffer(f"_muscle_index_{k}", torch.as_tensor(muscles,
                                                                   dtype=torch.long),
                             persistent=False)
        self.register_buffer(f"_coord_index_{k}", torch.as_tensor(coordinates,
                                                                  dtype=torch.long),
                             persistent=False)
        # Flat positions of this group's (muscle, coordinate) pairs in the assembled
        # (muscle, coordinate) matrix, so the Jacobian can be scattered in one operation
        # rather than one element at a time -- see `moment_arms`.
        pairs = (torch.as_tensor(muscles, dtype=torch.long).unsqueeze(1) * self.n_coordinates
                 + torch.as_tensor(coordinates, dtype=torch.long).unsqueeze(0))
        self.register_buffer(f"_pair_index_{k}", pairs.reshape(-1), persistent=False)

    def _indices(self, k: int):
        return (getattr(self, f"_coord_index_{k}"), getattr(self, f"_muscle_index_{k}"),
                getattr(self, f"_pair_index_{k}"))

    def forward(self, coordinates: torch.Tensor, scales: torch.Tensor,
                want_loa: bool = True):
        """Length and, when asked for, line of action.

        `want_loa=False` skips the loa head. That head is **untrained** in the shipped
        models -- the line of action is fitted by its own `GroupedLineOfActionNet` -- so
        evaluating it was computing and discarding a quarter of every forward pass,
        including inside `moment_arms` where its output was never even returned.
        """
        batch = coordinates.shape[0]
        length = coordinates.new_zeros((batch, self.n_muscles))
        loa = coordinates.new_zeros((batch, self.n_muscles, 3)) if want_loa else None
        for k, net in enumerate(self.nets):
            ci, mi, _ = self._indices(k)
            sub_length, sub_loa = net(coordinates[:, ci], scales, want_loa=want_loa)
            length = length.index_copy(1, mi, sub_length)
            if want_loa:
                loa = loa.index_copy(1, mi, sub_loa)
        return length, loa

    def length(self, coordinates: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        return self.forward(coordinates, scales, want_loa=False)[0]

    def moment_arms(self, coordinates: torch.Tensor, scales: torch.Tensor,
                    create_graph: bool = False,
                    analytic: bool | None = None) -> torch.Tensor:
        """Assembled from each group's own Jacobian.

        A muscle's moment arm about a coordinate it does not span is exactly
        zero, so only the group's own coordinates are differentiated -- which is
        both cheaper and structurally correct, rather than relying on the network
        to learn a zero.

        Each group's block is scattered into the assembled matrix in ONE indexed write.
        It used to be a `for muscle: for coordinate:` double loop, i.e. 210 separate
        single-element tensor assignments per call on `rajagopal2016` -- profiled at
        **1.97 ms per frame of pure Python**, the single largest cost in the streaming
        path, and paid on every training batch as well.
        """
        return self._moment_arms(coordinates, scales, create_graph=create_graph,
                                 analytic=analytic)[1]

    def length_and_moment_arms(self, coordinates: torch.Tensor, scales: torch.Tensor,
                               create_graph: bool = False, analytic: bool | None = None):
        """Both quantities from ONE forward pass.

        They are almost always wanted together, and `moment_arms` computes the length
        internally to differentiate it and then throws it away -- so asking for both
        separately paid for the forward twice.
        """
        return self._moment_arms(coordinates, scales, create_graph=create_graph,
                                 analytic=analytic)

    def _moment_arms(self, coordinates: torch.Tensor, scales: torch.Tensor,
                     create_graph: bool = False, analytic: bool | None = None):
        coordinates = coordinates.requires_grad_(True)
        batch = coordinates.shape[0]
        length = coordinates.new_zeros((batch, self.n_muscles))
        arms = coordinates.new_zeros((batch, self.n_muscles * self.n_coordinates))

        for k, net in enumerate(self.nets):
            ci, mi, pairs = self._indices(k)
            sub_length, sub_arms = net.length_and_moment_arms(
                coordinates[:, ci], scales, create_graph=create_graph, analytic=analytic)
            length = length.index_copy(1, mi, sub_length)
            arms = arms.index_copy(1, pairs, sub_arms.reshape(batch, -1))
        return length, arms.reshape(batch, self.n_muscles, self.n_coordinates)

    def moment_arms_batched(self, coordinates: torch.Tensor, scales: torch.Tensor,
                            create_graph: bool = False,
                            analytic: bool | None = None) -> torch.Tensor:
        """Alias so grouped and single-network surrogates share one interface.

        The per-group Jacobian is already batched inside each sub-network, so
        there is nothing further to vectorise here. Present because `evaluate`
        calls it, and its absence discarded a completed 300-epoch run: the
        weights were trained and then thrown away at the final metric.
        """
        return self.moment_arms(coordinates, scales, create_graph=create_graph,
                                analytic=analytic)


def train_grouped(dataset: dict, groups, config: SurrogateConfig,
                  device: str = "cuda", progress: bool = True):
    """Train the grouped surrogate.

    The loss is normalised per muscle and per moment arm, following the
    reference implementation, which weights each output by max(range)/range. In
    raw metres the widest-range muscle carries about sixteen times the gradient
    of the narrowest, so without this the narrow ones are barely supervised.
    """
    torch.manual_seed(config.seed)
    device = device if torch.cuda.is_available() else "cpu"

    coordinates = torch.tensor(dataset["coordinates"], dtype=torch.float32)
    scales = torch.tensor(dataset["scale_factors"], dtype=torch.float32)
    lengths = torch.tensor(dataset["lmt"], dtype=torch.float32)
    arms = torch.tensor(dataset["moment_arms"], dtype=torch.float32)
    mask = torch.tensor(dataset["spanned_mask"], dtype=torch.bool)

    # The line of action IS trained here, in each sub-network's own head. That is only
    # possible because it is sampled in the muscle's ATTACHMENT BODY frame: in ground the
    # vector rotates with the entire proximal chain, so the target moved with coordinates
    # each sub-network never sees (measured: flexing the knee swings `gasmed_r`'s ground
    # direction 68.6 deg) and it had to be fitted by a separate full-coordinate network.
    # In the body frame it depends only on the coordinates the muscle spans -- which are
    # exactly this group's inputs -- so the grouped design can represent it.
    #
    # The loss is 1 - cos, which is the natural measure for a direction and is bounded in
    # [0, 2]; unlike the length and moment-arm terms it needs no robust scaling, because no
    # sample can contribute more than twice a typical one however degenerate its pose.
    train_loa_head = "line_of_action" in dataset and config.loa_weight > 0
    loa = (torch.tensor(dataset["line_of_action"], dtype=torch.float32)
           if train_loa_head else None)
    # Off by default (`loa_weight` 0), and per muscle only: the line of action a bundle
    # ships is `GroupedLineOfActionNet`, on its own trunk and per (muscle, body) pair --
    # sharing this trunk measurably cost the moment arm (see that class's docstring).

    n = coordinates.shape[0]
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(n, generator=generator)
    n_val = int(n * config.validation_fraction)
    val_idx, train_idx = order[:n_val], order[n_val:]

    # Exclude non-finite targets. OpenSim's moment arm can come back NaN where a wrap
    # solve fails: measured on arm26, `BIClong` -- the one muscle whose only wrap is an
    # ELLIPSOID -- returns NaN for about 1% of poses while its length stays valid. A
    # single NaN target makes the whole loss NaN from the first step, which is what it
    # did, and no amount of training recovers from that.
    finite_length = torch.isfinite(lengths)
    finite_arms = torch.isfinite(arms)
    dropped_length = int((~finite_length).sum())
    dropped_arms = int((~finite_arms & mask).sum())
    if (dropped_length or dropped_arms) and progress:
        print(f"  excluding non-finite targets: {dropped_length} lengths, "
              f"{dropped_arms} moment arms (OpenSim returned no value there)")
    lengths = torch.nan_to_num(lengths)
    arms = torch.nan_to_num(arms)

    # Inputs come from the sampler's own hypercube (uniform by construction), so plain
    # mean/std is right for them. The OUTPUT statistics are the ones a few degenerate
    # OpenSim lengths distort, so those use a median/MAD scale when robust_scaling is on.
    if config.robust_scaling:
        length_centre = lengths[train_idx].median(dim=0).values
        length_spread = robust_scale(lengths[train_idx])
    else:
        length_centre = lengths[train_idx].mean(0)
        length_spread = lengths[train_idx].std(0)

    stats = {
        "coord_mean": coordinates[train_idx].mean(0),
        "coord_std": coordinates[train_idx].std(0),
        "scale_mean": scales[train_idx].mean(0),
        "scale_std": scales[train_idx].std(0),
        "length_mean": length_centre,
        "length_std": length_spread,
    }

    model = GroupedMtuSurrogate(
        groups, dataset["coordinate_names"], [str(m) for m in dataset["muscle_names"]],
        scales.shape[1], config, stats=stats,
    ).to(device)

    finite_length = finite_length.to(device)
    finite_arms = finite_arms.to(device)
    length_scale = stats["length_std"].clamp_min(1e-6).to(device)
    arm_scale = (robust_scale(arms[train_idx]) if config.robust_scaling
                 else arms[train_idx].std(0).clamp_min(1e-6)).to(device)

    # Drop moment-arm pairs that carry no learnable signal. A pair whose moment arm takes
    # the same value (in practice exactly zero) at more than half the sampled poses has a
    # median absolute deviation of zero, so its scale falls back to the clamp floor and
    # EVERY residual -- including pure OpenSim assembly noise -- is divided by ~0.
    # Measured on Rajagopal: 12 of 210 spanned pairs were like this, all of them a muscle
    # against a joint it does not cross (gastrocnemius about the hip, admitted to the mask
    # by the sampler's length-excursion test on LENGTH, which is a weaker condition), and
    # they carried 99.9% of the moment-arm loss -- starving the 198 real pairs.
    #
    # The separation is not a judgement call: those pairs' spread is ~1e-16 m (float32
    # roundoff) while the smallest genuine pair is 1.1e-3 m, thirteen orders of magnitude
    # apart, so the existing clamp floor sits cleanly between them. Excluding them removes
    # no information -- there is nothing to learn from a constant -- and the muscle's own
    # length head still constrains its arm to stay near zero there.
    spread = robust_scale(arms[train_idx], floor=0.0)
    learnable = mask & (spread > _SCALE_FLOOR)
    dropped = int((mask & ~learnable).sum())
    if dropped and progress:
        print(f"  moment arm: {dropped} of {int(mask.sum())} spanned pairs have no spread "
              f"over the sampled poses and are excluded from the loss")
    mask_device = learnable.to(device)

    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    # Cosine annealing, NOT ReduceLROnPlateau. The plateau scheduler watches the loss
    # VALUE, and with heavy-tailed targets that value is set by a handful of degenerate
    # samples rather than by progress: measured on Rajagopal the moment-arm term sat at
    # 0.94 (its MEDIAN normalised residual was 0.007), flat from epoch 100 onward, so the
    # scheduler read a plateau, cut the learning rate to its floor and stalled training --
    # the moment arm ended up worse than the previous build even though length improved.
    # A fixed schedule cannot be fooled by a metric the outliers own, and it matches what
    # `train` and `train_loa` already use.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)

    history = []
    for epoch in range(config.epochs):
        model.train()
        totals = np.zeros(3)
        count = 0
        perm = train_idx[torch.randperm(len(train_idx), generator=generator)]
        for start in range(0, len(perm), config.batch_size):
            batch = perm[start:start + config.batch_size]
            q = coordinates[batch].to(device).detach().requires_grad_(True)
            s_in = scales[batch].to(device)
            target_length = lengths[batch].to(device)
            target_arm = arms[batch].to(device)

            predicted_length, predicted_loa = model(q, s_in)
            length_error = ((predicted_length - target_length) / length_scale)[
                finite_length[batch]]

            predicted_arm = model.moment_arms(q, s_in, create_graph=True)
            arm_error = ((predicted_arm - target_arm) / arm_scale)[
                mask_device & finite_arms[batch]]
            if length_error.numel() == 0:
                length_error = length_error.new_zeros(1)
            if arm_error.numel() == 0:
                # Every spanned pair was excluded as having no spread, so the mean
                # reduction below would be 0/0. The gradient contribution is genuinely
                # zero (there is nothing to differentiate), but the reported loss would
                # read `nan` and make a healthy run look broken.
                arm_error = arm_error.new_zeros(1)

            if config.huber_delta and config.huber_delta > 0:
                loss_length = _huber(length_error, config.huber_delta)
                loss_arm = _huber(arm_error, config.huber_delta)
            else:
                loss_length = (length_error ** 2).mean()
                loss_arm = (arm_error ** 2).mean()

            loss = loss_length + config.moment_arm_weight * loss_arm
            loss_loa = torch.zeros((), device=device)
            if train_loa_head:
                target_loa = loa[batch].to(device)
                loss_loa = (1.0 - (predicted_loa * target_loa).sum(-1)).mean()
                loss = loss + config.loa_weight * loss_loa
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

            totals += [loss_length.item(), loss_arm.item(), loss_loa.item()]
            count += 1

        record = {"epoch": epoch, "length": totals[0] / max(count, 1),
                  "arm": totals[1] / max(count, 1)}
        if train_loa_head:
            record["loa"] = totals[2] / max(count, 1)
        schedule.step()
        history.append(record)
        if progress and (epoch % 10 == 0 or epoch == config.epochs - 1):
            extra = f"  loa {record['loa']:.4e}" if train_loa_head else ""
            print(f"  epoch {epoch:4d}  lmt {record['length']:.4e}  "
                  f"r {record['arm']:.4e}{extra}")

    return model, history, {"train": train_idx, "validation": val_idx}


# ---------------------------------------------------------------------------
# Line of action -- a separate, full-coordinate network
# ---------------------------------------------------------------------------


class LineOfActionNet(nn.Module):
    """Line of action, one 3-vector per output, from its coordinates + scales.

    `n_muscles` is the number of 3-vector OUTPUTS: one per muscle for the original
    per-muscle network, one per (muscle, body) pair inside `GroupedLineOfActionNet`.
    `unit` says which outputs are unit vectors (a pair at one end of its muscle's path)
    and are L2-normalised; the rest are resultants whose magnitude is part of the answer
    and are returned as the head produces them. Omitted, every output is unit -- the
    per-muscle network as it always was.

    Written when the line of action was sampled in the GROUND frame, where the direction
    turns with the whole proximal chain and a per-span network therefore cannot represent
    it. Since it is now sampled in the muscle's ATTACHMENT BODY frame it depends only on
    the coordinates the muscle spans, and `GroupedLineOfActionNet` below exploits exactly
    that. Kept because it loads existing bundles and remains the right structure for a
    ground-frame target.
    """

    def __init__(self, n_coordinates, n_scales, n_muscles, config,
                 input_mean=None, input_std=None, unit=None):
        super().__init__()
        self.n_coordinates = n_coordinates
        self.n_scales = n_scales
        self.n_muscles = n_muscles
        self.config = config
        # Not persistent: the mask is rebuilt from the checkpoint's own record of it, so
        # a per-muscle checkpoint saved before it existed still loads key for key.
        unit = torch.ones(n_muscles, dtype=torch.bool) if unit is None else \
            torch.as_tensor(unit, dtype=torch.bool)
        self.register_buffer("unit", unit, persistent=False)
        self.all_unit = bool(unit.all())

        n_in = n_coordinates + n_scales
        self.input_norm = Standardiser(
            input_mean if input_mean is not None else torch.zeros(n_in),
            input_std if input_std is not None else torch.ones(n_in),
        )
        act = {"gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}[config.activation]
        layers: list[nn.Module] = [nn.Linear(n_in, config.hidden_width), act()]
        for _ in range(config.hidden_layers - 1):
            layers += [nn.Linear(config.hidden_width, config.hidden_width), act()]
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(config.hidden_width, n_muscles * 3)

    def forward(self, coordinates: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        features = self.input_norm(torch.cat([coordinates, scales], dim=-1))
        loa = self.head(self.trunk(features)).reshape(*features.shape[:-1], self.n_muscles, 3)
        normalised = loa / loa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if self.all_unit:
            return normalised
        return torch.where(self.unit.unsqueeze(-1), normalised, loa)


def train_loa(dataset: dict, config: SurrogateConfig, device: str = "cuda",
              progress: bool = True):
    """Train the standalone line-of-action network on the FULL coordinate vector.

    Direction loss `1 - cos(angle)` between predicted and OpenSim unit vectors -- the
    natural, well-conditioned objective for unit outputs. Reuses `SurrogateConfig` for
    architecture/optimisation; independent of the length/moment-arm surrogate.
    """
    torch.manual_seed(config.seed)
    device = device if torch.cuda.is_available() else "cpu"

    coordinates = torch.tensor(dataset["coordinates"], dtype=torch.float32)
    scales = torch.tensor(dataset["scale_factors"], dtype=torch.float32)
    loa = torch.tensor(dataset["line_of_action"], dtype=torch.float32)

    n = coordinates.shape[0]
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(n, generator=generator)
    n_val = int(n * config.validation_fraction)
    val_idx, train_idx = order[:n_val], order[n_val:]

    full = torch.cat([coordinates[train_idx], scales[train_idx]], dim=-1)
    net = LineOfActionNet(
        coordinates.shape[1], scales.shape[1], loa.shape[1], config,
        input_mean=full.mean(0), input_std=full.std(0),
    ).to(device)

    optimiser = torch.optim.AdamW(net.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)

    history = []
    for epoch in range(config.epochs):
        net.train()
        total = 0.0
        count = 0
        perm = train_idx[torch.randperm(len(train_idx), generator=generator)]
        for start in range(0, len(perm), config.batch_size):
            batch = perm[start:start + config.batch_size]
            q = coordinates[batch].to(device)
            s = scales[batch].to(device)
            target = loa[batch].to(device)
            predicted = net(q, s)
            loss = (1.0 - (predicted * target).sum(-1)).mean()   # mean (1 - cos)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += loss.item()
            count += 1
        schedule.step()
        record = {"epoch": epoch, "loa": total / max(count, 1)}
        history.append(record)
        if progress and (epoch % 10 == 0 or epoch == config.epochs - 1):
            print(f"  epoch {epoch:4d}  loa(1-cos) {record['loa']:.4e}")

    return net, history, {"train": train_idx, "validation": val_idx}


class GroupedLineOfActionNet(nn.Module):
    """Line of action fitted per muscle group, in a network of its OWN.

    Two independent choices, and the measurements that separate them:

    **Grouped inputs.** Each sub-network sees only the coordinates its muscles span. That
    is legitimate only because the target is a body-frame direction (see
    `opensim.reference.line_of_action`). Restricting the inputs removes coordinates that
    cannot influence the answer, so the network stops having to learn that they do not.
    Measured, median angular error on held-out data:

    | line of action     | Rajagopal | hand model |
    |--------------------|-----------|------------|
    | full-coordinate    | 0.1327    | 0.0319     |
    | grouped, shared    | 0.0637    | 0.0863     |
    | grouped, own trunk | 0.0300    | 0.0124     |

    The middle row is why both effects had to be separated: sharing the trunk helped one
    model and hurt the other, so it is not an architecture that can be relied on for a
    model whose behaviour is not yet known. Grouping with its own trunk wins on both.

    **Its own trunk.** The grouped length/moment-arm surrogate has a loa head hanging off
    the same trunk. Training it there costs the moment arm -- Rajagopal %MFE 0.0813 ->
    0.0955 (-17%) -- and is unreliable in the other direction too: it improved Rajagopal's
    direction 2.1x and degraded the hand model's 2.7x. Separating the two recovers the
    moment arm exactly (the length surrogate is not retrained at all) AND fits the
    direction better than either alternative on both models. It costs one small extra
    network, which is why `SurrogateConfig.loa_weight` defaults to 0.

    **Per (muscle, body) pair.** Given `pairs`, each sub-network has one 3-vector output
    per pair of its group's muscles rather than one per muscle: the force per unit tension
    the muscle applies to each body it loads, in that body's frame. That is still a
    function of the group's coordinates alone -- every body a muscle loads sits within
    the chain it spans -- so the grouping carries over unchanged. Pairs flagged `unit`
    (a muscle's two path ends) are normalised; the others are resultants, whose
    magnitude is the point (see `opensim.reference.line_of_action_by_body`). Without
    `pairs` there is one unit pair per muscle, which is the per-muscle network exactly,
    output for output and parameter for parameter.

    **Each kind of pair on its own trunk** (`part`). Given more to predict, a group's trunk
    gave up accuracy on the direction it always had -- each muscle's pull on the body its
    path ends on. Measured on arm26, whose one shoulder-and-elbow group carries both ends
    of three muscles and four pass-through resultants, median per-muscle error in degrees:

    | line of action network                          | 2x256 | 2x384 |
    |-------------------------------------------------|-------|-------|
    | per muscle (as shipped before pairs)            | 0.062 | 0.052 |
    | every pair on one trunk                         |       | 0.096 |
    | unit pairs and resultants on separate trunks    |       | 0.087 |
    | last-body pairs, other ends, resultants apart   |       | 0.055 |

    (gait2392, every pair on one trunk at 2x256: 0.099 against the shipped 0.076.)
    Splitting directions from resultants was not enough: the OTHER end of each muscle
    competes too. So `part` labels every pair, and each group gets one sub-network per
    label: `train_loa_grouped` uses three -- each muscle's last-body pair, the other unit
    pairs, and the resultants. The first IS the per-muscle network it replaces: same
    inputs, targets and shape, built first so it draws the same initial weights, and
    trained on its own mean (`train_loa_grouped`), so it trains exactly as before. A wider
    trunk helped some bundles and not others (the hand model: 0.012 -> 0.016), so the
    width stays. The same lesson as the length trunk and the moment arm, one level
    down. The export needs nothing new: a sub-network is a group of the file, whose
    coordinates may repeat.

    **Per (muscle, joint) crossing** (`crossings`). A joint's contact force needs, for
    each muscle crossing it, the net force its path applies below the joint, in the
    joint's child frame (`opensim.reference.line_of_action_by_joint`). Where the muscle
    touches only the child below the joint that IS a pair, and is copied from the pair's
    output (`forward_all`); the rest are LEARNED, on a fourth sub-network per group
    (`PART_JOINT`) over the group's own coordinates -- a crossed joint's vector moves
    only with joints the muscle crosses, all of them inside its span
    (`sampling._check_crossing_coordinates`). Their outputs are numbered after the
    pairs, `n_pairs + c` for crossing c, which is the `.loa.cmtu` format-3 layout. Built
    after parts 0-2, a joint sub-network draws nothing from their random stream, and
    `forward()` -- the pairs -- never evaluates it, so adding crossings changes no pair
    output: `train_loa_grouped(joints=True, base=...)` trains it on a frozen copy of an
    existing network's pairs.
    """

    def __init__(self, groups, coordinate_names, muscle_names, n_scales, config,
                 stats: dict | None = None, pairs=None, unit=None, part=None,
                 crossings=None, joints=None):
        super().__init__()
        self.groups = [(list(coords), list(muscles)) for coords, muscles in groups]
        self.coordinate_names = list(coordinate_names)
        self.muscle_names = list(muscle_names)
        self.n_coordinates = len(coordinate_names)
        self.n_muscles = len(muscle_names)
        self.n_scales = n_scales
        self.config = config
        # `pairs` None is the per-muscle network a bundle shipped before pairs existed:
        # kept as None (not filled in) so a checkpoint records which kind it is.
        self.pairs = None if pairs is None else [(str(m), str(b)) for m, b in pairs]
        listed = self.pairs or [(m, "") for m in self.muscle_names]
        self.n_pairs = len(listed)
        self.unit = ([True] * self.n_pairs if unit is None
                     else [bool(u) for u in unit])
        if len(self.unit) != self.n_pairs:
            raise ValueError(f"{len(self.unit)} unit flags for {self.n_pairs} pairs")

        coord_index = {n: i for i, n in enumerate(self.coordinate_names)}
        muscle_index = {n: i for i, n in enumerate(self.muscle_names)}
        pairs_of: dict[str, list[int]] = {}
        for p, (muscle, _body) in enumerate(listed):
            pairs_of.setdefault(muscle, []).append(p)
        unknown = sorted(set(pairs_of) - set(muscle_index))
        if unknown:
            raise ValueError(f"pairs name muscles the network does not have: {unknown}")
        #: Global muscle index of each pair.
        self.pair_muscle = [muscle_index[m] for m, _b in listed]

        self.part = None if part is None else [int(x) for x in part]
        if self.part is not None and len(self.part) != self.n_pairs:
            raise ValueError(f"{len(self.part)} part labels for {self.n_pairs} pairs")
        self._configure_crossings(crossings, joints, listed, muscle_index)
        learned_of: dict[str, list[int]] = {}
        for c, crossing in enumerate(self.crossings):
            if crossing["pair"] < 0:
                learned_of.setdefault(crossing["muscle"], []).append(c)
        # One entry per SUB-NETWORK: a group, or with `part` one labelled share of a
        # group's pairs, or the group's learned joint crossings (`PART_JOINT`). `groups`
        # stays the muscle grouping it was built from.
        subnets = []                       # (joint?, label, group, coordinates, outputs)
        for g, (coords, muscles) in enumerate(groups):
            # A group's outputs are its muscles' pairs, muscle by muscle in the group's
            # own order -- for one pair per muscle exactly the layout the per-muscle
            # head always had.
            pi = [p for m in muscles for p in pairs_of.get(m, [])]
            labels = [0] if self.part is None else sorted({self.part[p] for p in pi})
            for label in labels:
                part = pi if self.part is None else [p for p in pi if self.part[p] == label]
                subnets.append((False, label, g, coords, part))
            learned = [self.n_pairs + c for m in muscles for c in learned_of.get(m, [])]
            if learned:
                subnets.append((True, PART_JOINT, g, coords, learned))
        # Built label by label, groups in order within each. Part 0 -- the muscles'
        # last-body pairs -- is then created first and draws from the random stream
        # exactly what the per-muscle network's groups drew: the same initial weights.
        # The joint sub-networks come last, so they draw nothing the pairs would have.
        subnets.sort(key=lambda sub: sub[:3])

        self.group_coordinates, self.group_muscles, self.group_pairs = [], [], []
        self.subnet_part = []
        #: Which sub-networks give pairs (all `forward()` evaluates) and which give
        #: learned joint crossings.
        self.pair_subnets, self.joint_subnets = [], []
        self.nets = nn.ModuleList()
        for is_joint, label, g, coords, part in subnets:
            k = len(self.nets)
            ci = [coord_index[c] for c in coords]
            (self.joint_subnets if is_joint else self.pair_subnets).append(k)
            self.subnet_part.append(label)
            self.group_coordinates.append(ci)
            self.group_muscles.append([muscle_index[m] for m in groups[g][1]])
            self.group_pairs.append(part)
            self.register_buffer(f"_coords_{k}", torch.tensor(ci, dtype=torch.long),
                                 persistent=False)
            self.register_buffer(f"_pairs_{k}", torch.tensor(part, dtype=torch.long),
                                 persistent=False)
            kwargs = {}
            if stats is not None:
                kwargs = dict(
                    input_mean=torch.cat([stats["coord_mean"][ci], stats["scale_mean"]]),
                    input_std=torch.cat([stats["coord_std"][ci], stats["scale_std"]]),
                )
            self.nets.append(LineOfActionNet(len(coords), n_scales, len(part), config,
                                             unit=[self._output_unit(o) for o in part],
                                             **kwargs))

    def _configure_crossings(self, crossings, joints, listed, muscle_index) -> None:
        """Validate and keep the (muscle, joint) crossings, and how each is served.

        Each crossing is ``{"muscle", "joint", "body", "unit", "pair"}``, `pair` the index
        of the pair that serves it or -1 (None) for a learned one, as
        `topology.joint_crossings` and the samples give them. `joints` names every joint
        of the model in its topology order, the index the export writes.
        """
        self.crossings = []
        for crossing in crossings or []:
            pair = crossing.get("pair")
            pair = -1 if pair is None or int(pair) < 0 else int(pair)
            self.crossings.append({"muscle": str(crossing["muscle"]),
                                   "joint": str(crossing["joint"]),
                                   "body": str(crossing.get("body", "")),
                                   "unit": bool(crossing["unit"]), "pair": pair})
        if self.crossings and self.pairs is None:
            raise ValueError("joint crossings need a per-pair network: a crossing a pair "
                             "serves is that pair's output")
        self.joint_names = ([str(j) for j in joints] if joints is not None else
                            list(dict.fromkeys(c["joint"] for c in self.crossings)))
        for crossing in self.crossings:
            if crossing["muscle"] not in muscle_index:
                raise ValueError(f"a crossing names a muscle the network does not have: "
                                 f"{crossing['muscle']}")
            if crossing["joint"] not in self.joint_names:
                raise ValueError(f"a crossing names a joint outside the joint list: "
                                 f"{crossing['joint']}")
            pair = crossing["pair"]
            if pair >= 0 and (pair >= self.n_pairs or listed[pair][0] != crossing["muscle"]):
                raise ValueError(f"{crossing['muscle']} across {crossing['joint']} is served "
                                 f"by pair {pair}, which is not one of that muscle's pairs")
        self.n_crossings = len(self.crossings)
        copied = [c for c, crossing in enumerate(self.crossings) if crossing["pair"] >= 0]
        self.register_buffer("_copy_to", torch.tensor([self.n_pairs + c for c in copied],
                                                      dtype=torch.long), persistent=False)
        self.register_buffer("_copy_from", torch.tensor(
            [self.crossings[c]["pair"] for c in copied], dtype=torch.long), persistent=False)

    def _output_unit(self, output: int) -> bool:
        """Whether output `output` (a pair, or `n_pairs + c` for crossing c) is unit."""
        if output < self.n_pairs:
            return self.unit[output]
        return self.crossings[output - self.n_pairs]["unit"]

    @property
    def line_of_action_pairs(self) -> list:
        """(muscle, body) per output; the body is "" for a per-muscle network."""
        return self.pairs or [(m, "") for m in self.muscle_names]

    @property
    def line_of_action_crossings(self) -> list:
        """(muscle, joint) per crossing, in the order of `forward_joints`' second axis."""
        return [(c["muscle"], c["joint"]) for c in self.crossings]

    def forward(self, coordinates: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """-> (B, n_pairs, 3); for a per-muscle network n_pairs is n_muscles."""
        loa = coordinates.new_zeros((coordinates.shape[0], self.n_pairs, 3))
        for k in self.pair_subnets:
            ci = getattr(self, f"_coords_{k}")
            pi = getattr(self, f"_pairs_{k}")
            loa = loa.index_copy(1, pi, self.nets[k](coordinates.index_select(1, ci), scales))
        return loa

    def _outputs(self, coordinates: torch.Tensor, scales: torch.Tensor, subnets) -> torch.Tensor:
        """The (B, n_pairs + n_crossings, 3) output axis with `subnets` evaluated into it."""
        out = coordinates.new_zeros((coordinates.shape[0], self.n_pairs + self.n_crossings, 3))
        for k in subnets:
            ci = getattr(self, f"_coords_{k}")
            pi = getattr(self, f"_pairs_{k}")
            out = out.index_copy(1, pi, self.nets[k](coordinates.index_select(1, ci), scales))
        return out

    def forward_all(self, coordinates: torch.Tensor, scales: torch.Tensor) -> tuple:
        """-> (pairs (B, n_pairs, 3), crossings (B, n_crossings, 3)), from one pass.

        The pairs are exactly `forward()`'s: the same sub-networks on the same inputs. A
        crossing a pair serves is a copy of that pair's output, so the two cannot differ.
        """
        out = self._outputs(coordinates, scales, self.pair_subnets + self.joint_subnets)
        if self._copy_to.numel():
            out = out.index_copy(1, self._copy_to, out.index_select(1, self._copy_from))
        return out[:, :self.n_pairs], out[:, self.n_pairs:]

    def forward_joints(self, coordinates: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """-> (B, n_crossings, 3): each crossing's vector, in its joint's child frame."""
        return self.forward_all(coordinates, scales)[1]


#: `GroupedLineOfActionNet` part labels used by `train_loa_grouped`; `PART_JOINT` labels
#: the sub-networks of learned joint crossings, which no pair carries.
PART_LAST_BODY, PART_OTHER_UNIT, PART_RESULTANT, PART_JOINT = 0, 1, 2, 3


def line_of_action_parts(pairs, unit, frame, muscle_names) -> list:
    """Label each pair: the muscle's last-body pair, another unit pair, or a resultant.

    `frame` names each muscle's last body; without it (empty), each muscle's final pair
    is taken, pairs being ordered along the path.
    """
    if len(frame):
        last = {(m, str(b)) for m, b in zip(muscle_names, frame)}
    else:
        last = {tuple(pair) for pair in {pair[0]: tuple(pair) for pair in pairs}.values()}
    return [PART_LAST_BODY if tuple(pair) in last else
            PART_OTHER_UNIT if u else PART_RESULTANT
            for pair, u in zip(pairs, unit)]


def dataset_crossings(dataset: dict) -> tuple:
    """``(crossings, joints)`` for `GroupedLineOfActionNet` from a loaded dataset.

    Each crossing as the network takes it, ``{"muscle", "joint", "body", "unit",
    "pair"}``, the body being the joint's child in the dataset's topology; `joints` every
    joint name in topology order. Empty for a dataset without crossings.
    """
    topology = dataset.get("topology") or {}
    child = {j["name"]: j["child"] for j in topology.get("joints", [])}
    crossings = [{"muscle": str(m), "joint": str(j), "body": child.get(str(j), ""),
                  "unit": bool(u), "pair": int(p)}
                 for (m, j), u, p in zip(dataset.get("joint_crossings", []),
                                         dataset.get("joint_crossing_unit", []),
                                         dataset.get("joint_crossing_pair", []))]
    return crossings, [j["name"] for j in topology.get("joints", [])]


def _frozen_copy_of(base, net) -> None:
    """Copy `base`'s pair sub-networks into `net`'s and freeze them.

    Refuses a base that is not the same pair network: other pairs, parts, groups or
    coordinates, a different trunk, or a different seed or validation fraction (the
    held-out rows would not be the ones its metrics were measured on).
    """
    mismatch = [name for name, a, b in (
        ("pairs", base.pairs, net.pairs), ("unit flags", base.unit, net.unit),
        ("parts", base.part, net.part), ("groups", base.groups, net.groups),
        ("coordinates", base.coordinate_names, net.coordinate_names),
        ("muscles", base.muscle_names, net.muscle_names),
        ("scale inputs", base.n_scales, net.n_scales),
        ("pair sub-networks", [(base.group_coordinates[k], base.group_pairs[k])
                               for k in base.pair_subnets],
         [(net.group_coordinates[k], net.group_pairs[k]) for k in net.pair_subnets]))
        if a != b]
    mismatch += [f"config {key}" for key in ("hidden_layers", "hidden_width", "activation",
                                             "seed", "validation_fraction")
                 if getattr(base.config, key) != getattr(net.config, key)]
    if mismatch:
        raise ValueError(f"the base network is not this one's pair network: its "
                         f"{', '.join(mismatch)} differ")
    for k in net.pair_subnets:
        net.nets[k].load_state_dict(base.nets[k].state_dict())
        net.nets[k].requires_grad_(False)


def train_loa_grouped(dataset: dict, groups, config: SurrogateConfig,
                      device: str = "cuda", progress: bool = True, pairs: bool = True,
                      split: bool = True, joints: bool = False, base=None):
    """Train `GroupedLineOfActionNet`, per (muscle, body) pair when the dataset has them.

    Two terms, each over the entries that have a target:

    * unit pairs (a muscle's path ends) keep the `1 - cos` objective of `train_loa`, the
      natural one for a direction;
    * resultant pairs (bodies the path passes through) are fitted as vectors,
      `0.5 |v_hat - v|^2`, since their magnitude is part of the answer and goes to zero as
      a wrap disengages, where a direction is undefined.

    For small errors both are about `theta^2 / 2` per unit of magnitude. Entries OpenSim did
    not supply (NaN: a failed wrap solve) are left out rather than poisoning the loss.

    `split` (the default) gives each group's last-body pairs, other unit pairs and
    resultants their own trunks (see `GroupedLineOfActionNet`), and takes each part's mean
    over its own entries. The parts share no parameters, the last-body sub-networks start
    from the per-muscle network's initial weights and see its batches, so they train
    exactly as the per-muscle network did: the per-muscle line of action cannot get worse
    for the pairs added beside it. `pairs=False` trains the per-muscle network on
    `line_of_action` regardless of what the dataset carries.

    The split is derived from the same seed and validation fraction as the length
    surrogate, so held-out comparisons between them are on identical rows.

    `joints` adds the dataset's (muscle, joint) crossings: each group with learned
    crossings gets a fourth sub-network (`PART_JOINT`), trained on its own mean with the
    same two objectives, `1 - cos` for a unit crossing and `0.5 |v_hat - v|^2` for a
    resultant. It shares nothing with the pairs, so the pairs train exactly as without
    it. `base` (a `GroupedLineOfActionNet`, or the path of its `loa.pt`) is an existing
    pair network: its pair sub-networks are copied and FROZEN and only the joint
    sub-networks train, so every pair output stays bit for bit what it was.
    """
    torch.manual_seed(config.seed)
    device = device if torch.cuda.is_available() else "cpu"
    if base is not None and not joints:
        raise ValueError("a base network is only for training joint crossings beside it")
    if isinstance(base, (str, os.PathLike)):
        base = load_loa(str(base))

    coordinates = torch.tensor(dataset["coordinates"], dtype=torch.float32)
    scales = torch.tensor(dataset["scale_factors"], dtype=torch.float32)
    muscle_names = [str(m) for m in dataset["muscle_names"]]
    if pairs and "line_of_action_pairs" in dataset:
        pair_list = [(str(m), str(b)) for m, b in dataset["line_of_action_pairs"]]
        unit_list = [bool(u) for u in dataset["line_of_action_pair_unit"]]
        target = torch.tensor(np.asarray(dataset["line_of_action_by_pair"]),
                              dtype=torch.float32)
        part_list = (line_of_action_parts(pair_list, unit_list,
                                          dataset.get("line_of_action_frame", []),
                                          muscle_names)
                     if split else None)
    else:
        pair_list, unit_list, part_list = None, None, None
        target = torch.tensor(np.asarray(dataset["line_of_action"]), dtype=torch.float32)
    finite = torch.isfinite(target).all(-1)                          # (N, P)
    target = torch.nan_to_num(target, nan=0.0)

    crossing_list, joint_names = None, None
    if joints:
        if pair_list is None:
            raise ValueError("joint crossings are trained beside a per-pair network, and "
                             "the dataset or `pairs=False` gives a per-muscle one")
        crossing_list, joint_names = dataset_crossings(dataset)
        if not crossing_list:
            raise ValueError("the dataset has no joint crossings; add them with "
                             "`cornish-mtu-sample --joints-only`")
        learned = [c for c, crossing in enumerate(crossing_list) if crossing["pair"] < 0]
        joint_target = torch.tensor(
            np.asarray(dataset["line_of_action_by_joint"])[:, learned], dtype=torch.float32)
        joint_finite = torch.isfinite(joint_target).all(-1)            # (N, X_learned)
        joint_target = torch.nan_to_num(joint_target, nan=0.0)
    if base is not None:
        # Nothing of the pairs trains: their targets need not sit in memory.
        target = finite = None

    n = coordinates.shape[0]
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(n, generator=generator)
    n_val = int(n * config.validation_fraction)
    val_idx, train_idx = order[:n_val], order[n_val:]

    stats = {"coord_mean": coordinates[train_idx].mean(0),
             "coord_std": coordinates[train_idx].std(0),
             "scale_mean": scales[train_idx].mean(0),
             "scale_std": scales[train_idx].std(0)}
    net = GroupedLineOfActionNet(groups, dataset["coordinate_names"], muscle_names,
                                 scales.shape[1], config, stats=stats,
                                 pairs=pair_list, unit=unit_list,
                                 part=part_list, crossings=crossing_list,
                                 joints=joint_names).to(device)
    if base is not None:
        _frozen_copy_of(base, net)
    unit = torch.tensor(net.unit, dtype=torch.bool, device=device)
    # One mean per part, over that part's own entries: the parts share no parameters, so
    # each sub-network then sees exactly the objective it would alone -- for the
    # last-body part, the per-muscle network's objective.
    labels = net.part or [0] * net.n_pairs
    part_masks = [torch.tensor([lab == label for lab in labels], device=device)
                  for label in sorted(set(labels))]
    if joints:
        joint_outputs = torch.tensor([net.n_pairs + c for c in learned], device=device)
        joint_unit = torch.tensor([crossing_list[c]["unit"] for c in learned],
                                  dtype=torch.bool, device=device)

    optimiser = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)

    history = []
    for epoch in range(config.epochs):
        net.train()
        total, count = 0.0, 0
        perm = train_idx[torch.randperm(len(train_idx), generator=generator)]
        for start in range(0, len(perm), config.batch_size):
            batch = perm[start:start + config.batch_size]
            q, s = coordinates[batch].to(device), scales[batch].to(device)
            loss = torch.zeros((), device=device)
            if base is None:
                predicted = net(q, s)
                truth = target[batch].to(device)
                valid = finite[batch].to(device)
                per_entry = torch.where(unit, 1.0 - (predicted * truth).sum(-1),
                                        0.5 * ((predicted - truth) ** 2).sum(-1))
                loss = sum((per_entry * (valid & mask)).sum()
                           / (valid & mask).sum().clamp_min(1) for mask in part_masks)
            if joints:
                # Only the joint sub-networks: the pairs' outputs are not inputs to this.
                predicted = net._outputs(q, s, net.joint_subnets).index_select(
                    1, joint_outputs)
                truth = joint_target[batch].to(device)
                valid = joint_finite[batch].to(device)
                per_entry = torch.where(joint_unit, 1.0 - (predicted * truth).sum(-1),
                                        0.5 * ((predicted - truth) ** 2).sum(-1))
                loss = loss + (per_entry * valid).sum() / valid.sum().clamp_min(1)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += loss.item()
            count += 1
        schedule.step()
        history.append({"epoch": epoch, "loa": total / max(count, 1)})
        if progress and (epoch % 10 == 0 or epoch == config.epochs - 1):
            print(f"  epoch {epoch:4d}  loa {history[-1]['loa']:.4e}")

    return net, history, {"train": train_idx, "validation": val_idx}


def save_loa(net, path: str, dataset: dict) -> None:
    grouped = isinstance(net, GroupedLineOfActionNet)
    torch.save({
        "state_dict": net.state_dict(),
        "config": asdict(net.config),
        "n_coordinates": net.n_coordinates,
        "n_scales": net.n_scales,
        "n_muscles": net.n_muscles,
        "coordinate_names": dataset["coordinate_names"],
        "muscle_names": dataset["muscle_names"],
        # Persist the group structure, without which a grouped checkpoint cannot be
        # rebuilt -- the gap that once left the shipped surrogate unreproducible.
        "grouped": grouped,
        "groups": [[list(c), list(m)] for c, m in net.groups] if grouped else None,
        # The pair axis likewise: which (muscle, body) each output is, and which outputs
        # are unit vectors. Absent (None) for a per-muscle network.
        "pairs": ([list(p) for p in net.pairs]
                  if grouped and net.pairs is not None else None),
        "unit": list(net.unit) if grouped and net.pairs is not None else None,
        "part": getattr(net, "part", None) if grouped else None,
        # The (muscle, joint) crossings, how each is served (a pair index, or -1 when
        # learned), and the model's joints in topology order. Absent (None) when the
        # network has none, as every checkpoint before them.
        "crossings": ([dict(c) for c in net.crossings]
                      if grouped and getattr(net, "crossings", None) else None),
        "joints": (list(net.joint_names)
                   if grouped and getattr(net, "crossings", None) else None),
    }, path)


def load_loa(path: str, device: str = "cpu"):
    """Load either line-of-action network; the checkpoint says which it is."""
    blob = torch.load(path, map_location=device, weights_only=False)
    config = SurrogateConfig(**blob["config"])
    if blob.get("grouped"):
        net = GroupedLineOfActionNet(
            [(list(c), list(m)) for c, m in blob["groups"]],
            [str(c) for c in blob["coordinate_names"]],
            [str(m) for m in blob["muscle_names"]],
            blob["n_scales"], config,
            pairs=blob.get("pairs"), unit=blob.get("unit"),
            part=blob.get("part"), crossings=blob.get("crossings"),
            joints=blob.get("joints"))
    else:
        net = LineOfActionNet(blob["n_coordinates"], blob["n_scales"],
                              blob["n_muscles"], config)
    net.load_state_dict(blob["state_dict"])
    net.to(device)
    net.eval()
    return net
