"""The metadata card that travels with each surrogate bundle.

A `card.json` sits next to `surrogate.pt` in every `models/<name>/` bundle and is
what `load_model` reads to build an `MtuModel`. It carries everything the API and
the validation report need that is *not* weights:

- provenance: the source `.osim` filename + sha256, the OpenSim version;
- naming/order: muscle names, coordinate names, and each coordinate's motion type
  (rotational vs translational) -- the last is required to convert OpenSim `.mot`
  files, whose rotational columns are in degrees, to the radians the surrogate
  expects;
- anthropometry: the scale-segment names (the shipped Rajagopal checkpoint does
  not store these, so the card is where they live -- backfilled from the samples);
- line of action: the body each muscle's path ends on (`line_of_action_frame`), the
  network's (muscle, body) pairs (`line_of_action_pairs`) and (muscle, joint) crossings
  (`joint_crossings`), plus the model's `topology` -- names the weights never carry;
- reproducibility: the training config and the samples reference (filename, sha,
  seed, validation fraction) so the held-out split can be recovered exactly for
  validation;
- the held-out accuracy metrics.

Stdlib only -- reading a card must never require torch or OpenSim.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class ModelCard:
    """Human-readable, machine-checked metadata for one surrogate bundle."""

    name: str
    source_osim: str
    source_sha256: str
    opensim_version: str

    muscle_names: list[str]
    coordinate_names: list[str]
    # coordinate name -> "rotational" | "translational"; drives deg<->rad on .mot I/O.
    coordinate_motion_types: dict[str, str]
    scale_segment_names: list[str]

    # Muscle -> body name, the frame each muscle's line_of_action direction is expressed
    # in: the body its path ends on. Positional with muscle_names. Empty for bundles
    # built before the attachment body was recorded or with no line-of-action network.
    line_of_action_frame: list[str] = field(default_factory=list)

    # The line-of-action network's outputs, one per (muscle, body) pair:
    # [{"muscle", "body", "unit"}, ...], positional with its pair axis -- the same index
    # the `.loa.cmtu` export uses. `unit` marks a pair at one end of its muscle's path, a
    # unit vector; the rest are resultants on bodies the path passes through. Empty for a
    # per-muscle network (one unit pair per muscle, on `line_of_action_frame`).
    line_of_action_pairs: list[dict] = field(default_factory=list)

    # The line-of-action network's (muscle, joint) crossings: [{"muscle", "joint", "body",
    # "unit", "pair"}, ...], in the order of `MtuModel.line_of_action_by_joint` and of the
    # `.loa.cmtu` format-3 crossing table. Each is the net force the muscle's path applies
    # below the joint, per unit tension, in the frame of `body`, the joint's child. `pair`
    # is the index of the pair that IS the crossing (the muscle touches only the child
    # below the joint), or -1 when it is learned. Empty for a network without crossings.
    joint_crossings: list[dict] = field(default_factory=list)

    # The source model's bodies and joints, so a consumer can place a body relative to a
    # joint without the .osim: {"bodies": [name, ...], "joints": [{"name", "type",
    # "parent", "child", "coordinates"}, ...]}, parent and child resolved to bodies
    # ("ground" included). Empty for bundles built before it was recorded.
    topology: dict = field(default_factory=dict)

    training: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    # {filename, sha256, seed, validation_fraction} -- enough to recover the held-out split.
    samples: dict = field(default_factory=dict)
    # Line of action is a separate network (loa.pt); this records its presence + config.
    loa: dict = field(default_factory=dict)
    # Speed/accuracy tiers sharing this bundle: name -> {file, width, depth, metrics,
    # latency_ms, meets_reference}. The default tier is the most accurate one and is
    # `surrogate.pt`; the others are smaller networks for real-time use. Empty for
    # bundles built before variants existed, which then expose only "accurate".
    variants: dict = field(default_factory=dict)

    created: str = ""
    notes: str = ""
    card_version: int = 1

    @property
    def n_muscles(self) -> int:
        return len(self.muscle_names)

    @property
    def n_coordinates(self) -> int:
        return len(self.coordinate_names)

    @property
    def n_scales(self) -> int:
        return len(self.scale_segment_names)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)
            fh.write("\n")

    @classmethod
    def from_json(cls, path: str) -> "ModelCard":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        # Ignore unknown keys rather than crash, so a newer card stays loadable by
        # older code for the fields it does understand.
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})
