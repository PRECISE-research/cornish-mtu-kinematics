"""A fused, allocation-light evaluator for real-time use (biofeedback, wearables).

`MtuModel` evaluates each muscle group as its own small network. That is the right
structure for training and for batched analysis, but at batch=1 it costs one set of
framework calls **per group** -- ten on `rajagopal2016` -- and those fixed costs, not the
arithmetic, dominate a real-time budget. Measured on one core: the grouped path reached
0.241 ms/frame at its fastest while the arithmetic in it is worth ~0.02 ms.

This module trades memory for calls. Every group's weights are **padded to a common
shape once** and stacked, so one frame is a handful of batched matmuls regardless of how
many groups the model has. Padding is pure waste in FLOPs (the hand model's groups span
2-18 muscles, so the stack is sized for 18) and a clear win anyway, because the FLOPs
were never the constraint.

It computes **length and moment arm together**, since a real-time consumer wants both,
and uses the closed-form Jacobian from `MtuSurrogate._analytic` -- no autograd, no graph.

    from cornish_mtu import load_model
    from cornish_mtu.realtime import RealtimeEvaluator

    model = load_model("rajagopal2016")
    fast = RealtimeEvaluator(model, compile=True)     # compile costs ~15-35 s once
    lmt, arms = fast(q)                               # q: (n_coordinates,) ndarray

**This is a derived evaluator, not a second model.** Everything is built from the trained
`GroupedMtuSurrogate`'s own tensors at construction time, so it cannot drift in structure;
`tests/test_realtime.py` pins its output against `MtuModel` on every shipped model.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class RealtimeEvaluator(nn.Module):
    """Fused length + moment arm for one pose at a time.

    Args:
        model: a loaded `MtuModel` (or a `GroupedMtuSurrogate`).
        compile: run the fused kernel through `torch.compile`. Worth 4-6x, but costs
            12-35 s of warmup on first call -- pay it at start-up, not mid-session.
        dtype: float32 by default; the weights are float32 and the extra precision of
            float64 buys nothing here while costing roughly a factor of two.
    """

    def __init__(self, model, compile: bool = False, dtype=torch.float32):
        super().__init__()
        surrogate = getattr(model, "surrogate", model)
        self.coordinate_names = tuple(surrogate.coordinate_names)
        self.muscle_names = tuple(surrogate.muscle_names)
        self.n_coordinates = surrogate.n_coordinates
        self.n_muscles = surrogate.n_muscles
        self.n_scales = surrogate.n_scales
        self.activation = surrogate.config.activation
        self._dtype = dtype

        nets = list(surrogate.nets)
        self.n_groups = len(nets)
        depths = {sum(isinstance(l, nn.Linear) for l in net.trunk) for net in nets}
        widths = {net.config.hidden_width for net in nets}
        if len(depths) != 1 or len(widths) != 1:
            raise ValueError("fusing needs one trunk shape across groups; "
                             f"got depths {depths}, widths {widths}")
        self.depth = depths.pop()
        self.width = widths.pop()

        self._build(surrogate, nets)
        self._kernel = torch.compile(self._forward, dynamic=False) if compile \
            else self._forward

    # -- construction --------------------------------------------------------

    def _build(self, surrogate, nets) -> None:
        G = self.n_groups
        coords = [list(c) for c in surrogate.group_coordinates]
        muscles = [list(m) for m in surrogate.group_muscles]
        max_coord = max(len(c) for c in coords)
        max_muscle = max(len(m) for m in muscles)
        self.max_coord, self.max_muscle = max_coord, max_muscle
        n_in = max_coord + self.n_scales

        # Gather map into the concatenated [q, scales] vector, padded with index 0 and
        # masked to zero -- padded inputs must contribute nothing, and a zero WEIGHT is
        # not enough on its own because the input standardiser subtracts a mean first.
        gather = torch.zeros(G, n_in, dtype=torch.long)
        mask = torch.zeros(G, n_in, dtype=torch.bool)
        in_mean = torch.zeros(G, n_in)
        in_std = torch.ones(G, n_in)
        for g, ci in enumerate(coords):
            k = len(ci)
            gather[g, :k] = torch.as_tensor(ci, dtype=torch.long)
            gather[g, max_coord:] = torch.arange(self.n_coordinates,
                                                 self.n_coordinates + self.n_scales)
            mask[g, :k] = True
            mask[g, max_coord:] = True
            norm = nets[g].input_norm
            in_mean[g, :k] = norm.mean[:k]
            in_std[g, :k] = norm.std[:k]
            in_mean[g, max_coord:] = norm.mean[k:]
            in_std[g, max_coord:] = norm.std[k:]

        weights = [torch.zeros(G, n_in if i == 0 else self.width, self.width)
                   for i in range(self.depth)]
        biases = [torch.zeros(G, 1, self.width) for _ in range(self.depth)]
        head_w = torch.zeros(G, self.width, max_muscle)
        head_b = torch.zeros(G, 1, max_muscle)
        out_mean = torch.zeros(G, max_muscle)
        out_std = torch.zeros(G, max_muscle)          # zero, so padded rows stay zero

        for g, net in enumerate(nets):
            linears = [l for l in net.trunk if isinstance(l, nn.Linear)]
            for i, layer in enumerate(linears):
                w = layer.weight.t()                       # (in, out)
                if i == 0:
                    # The padded input is [coords | pad | scales], so the first layer's
                    # rows must be split the same way. Writing them contiguously puts
                    # every scale weight against a padding slot instead -- which stays
                    # smooth and plausible and was wrong by 74 mm.
                    k = len(coords[g])
                    weights[i][g, :k] = w[:k]
                    weights[i][g, max_coord:] = w[k:]
                else:
                    weights[i][g] = w                      # width -> width, no padding
                biases[i][g, 0] = layer.bias
            m = len(muscles[g])
            head_w[g, :, :m] = net.length_head.weight.t()
            head_b[g, 0, :m] = net.length_head.bias
            out_mean[g, :m] = net.length_norm.mean
            out_std[g, :m] = net.length_norm.std

        self.register_buffer("gather", gather)
        self.register_buffer("in_mask", mask.to(self._dtype))
        self.register_buffer("in_mean", (in_mean * mask).to(self._dtype))
        self.register_buffer("in_std", torch.where(mask, in_std,
                                                   torch.ones_like(in_std)).to(self._dtype))
        for i, (w, b) in enumerate(zip(weights, biases)):
            self.register_buffer(f"w{i}", w.to(self._dtype))
            self.register_buffer(f"b{i}", b.to(self._dtype))
        self.register_buffer("head_w", head_w.to(self._dtype))
        self.register_buffer("head_b", head_b.to(self._dtype))
        self.register_buffer("out_mean", out_mean.to(self._dtype))
        self.register_buffer("out_std", out_std.to(self._dtype))

        # Flat scatter maps: padded stack -> the (muscle,) and (muscle, coordinate)
        # outputs. Precomputed so assembly is one indexed write, not a Python loop.
        l_src, l_dst, a_src, a_dst = [], [], [], []
        for g, (ci, mi) in enumerate(zip(coords, muscles)):
            for local_m, muscle in enumerate(mi):
                l_src.append(g * max_muscle + local_m)
                l_dst.append(muscle)
                for local_c, coordinate in enumerate(ci):
                    a_src.append((g * max_muscle + local_m) * n_in + local_c)
                    a_dst.append(muscle * self.n_coordinates + coordinate)
        self.register_buffer("l_src", torch.as_tensor(l_src, dtype=torch.long))
        self.register_buffer("l_dst", torch.as_tensor(l_dst, dtype=torch.long))
        self.register_buffer("a_src", torch.as_tensor(a_src, dtype=torch.long))
        self.register_buffer("a_dst", torch.as_tensor(a_dst, dtype=torch.long))

    # -- evaluation ----------------------------------------------------------

    def _act(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "silu":
            return torch.nn.functional.silu(z)
        if self.activation == "tanh":
            return torch.tanh(z)
        return torch.nn.functional.gelu(z)

    def _act_grad(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "silu":
            sig = torch.sigmoid(z)
            return sig * (1.0 + z * (1.0 - sig))
        if self.activation == "tanh":
            return 1.0 - torch.tanh(z) ** 2
        root2 = 2.0 ** 0.5
        return (0.5 * (1.0 + torch.erf(z / root2))
                + z * torch.exp(-0.5 * z * z) / (2.0 * torch.pi) ** 0.5)

    def _forward(self, packed: torch.Tensor):
        """packed: (n_coordinates + n_scales,) -> (length, moment arms)."""
        x = packed[self.gather] * self.in_mask                  # (G, n_in)
        x = (x - self.in_mean) / self.in_std
        h = x.unsqueeze(1)                                      # (G, 1, n_in)

        pre = []
        for i in range(self.depth):
            h = torch.baddbmm(getattr(self, f"b{i}"), h, getattr(self, f"w{i}"))
            pre.append(h)
            h = self._act(h)
        lengths = torch.baddbmm(self.head_b, h, self.head_w).squeeze(1)
        lengths = lengths * self.out_std + self.out_mean        # (G, max_muscle)

        # Closed-form Jacobian, accumulated backwards through the same stack.
        jac = self.head_w.transpose(1, 2) * self.out_std.unsqueeze(2)
        for i in range(self.depth - 1, -1, -1):
            jac = torch.bmm(jac * self._act_grad(pre[i]),
                            getattr(self, f"w{i}").transpose(1, 2))
        jac = -jac / self.in_std.unsqueeze(1)                   # (G, max_muscle, n_in)

        out_l = lengths.reshape(-1)[self.l_src]
        out_a = jac.reshape(-1)[self.a_src]
        length = torch.zeros(self.n_muscles, dtype=packed.dtype, device=packed.device)
        arms = torch.zeros(self.n_muscles * self.n_coordinates,
                           dtype=packed.dtype, device=packed.device)
        length = length.index_copy(0, self.l_dst, out_l)
        arms = arms.index_copy(0, self.a_dst, out_a)
        return length, arms.reshape(self.n_muscles, self.n_coordinates)

    @torch.no_grad()
    def __call__(self, q, scales=None):
        """One pose in, `(length, moment_arms)` out as numpy. `q` in coordinate order."""
        packed = torch.empty(self.n_coordinates + self.n_scales, dtype=self._dtype)
        packed[:self.n_coordinates] = torch.as_tensor(q, dtype=self._dtype)
        if scales is None:
            packed[self.n_coordinates:] = 1.0
        else:
            packed[self.n_coordinates:] = torch.as_tensor(scales, dtype=self._dtype)
        length, arms = self._kernel(packed)
        return length.numpy(), arms.numpy()

    @torch.no_grad()
    def tensors(self, packed: torch.Tensor):
        """The torch-native entry point: no numpy marshalling, for the tightest loops."""
        return self._kernel(packed)
