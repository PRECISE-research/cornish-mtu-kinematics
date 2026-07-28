"""Agreed tolerances for the surrogate battery, in one place.

Vendored from the parent neuromech platform's `validation/tolerances.py`, keeping
only the Group B/C/J constants the surrogate tests need, with their measured
provenance intact. A tolerance is a claim about how good the map has to be; it
belongs somewhere reviewable, never hardcoded at a call site.

The parent's ownership-enforcement machinery (which module must read each symbol)
is dropped here -- it guarded a large multi-subsystem suite -- but the `Tolerance`
shape and the `float()` protocol are preserved so the tests read unchanged.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerance:
    """An agreed numerical claim, with the reasoning attached."""

    value: float
    unit: str
    why: str

    def __float__(self) -> float:
        return self.value


# -- Group B: musculotendon length ------------------------------------------

B_LENGTH_ABS = Tolerance(
    5e-4, "m",
    "Plan B1. 0.5 mm, the surrogate's reported accuracy against OpenSim.",
)

B_LENGTH_REL = Tolerance(
    1e-3, "fraction of length",
    "Plan B1. 0.1% RMS, matching Cornish et al. (2024) median performance.",
)

# -- Group C: moment arm (a derivative, so scrutinised harder) --------------

C_MOMENT_ARM_ABS = Tolerance(
    1e-3, "m",
    "Plan C1. 1 mm or 2% RMS, whichever is larger.",
)

C_MOMENT_ARM_REL = Tolerance(
    2e-2, "fraction",
    "Plan C1. Sign disagreement is a failure regardless of magnitude.",
)

C_CONSISTENCY_REL = Tolerance(
    1e-3, "fraction",
    "Plan C2. r must equal -dL/dq computed from the surrogate's own length, "
    "which is what makes the actuator energetically consistent.",
)

C_CONSISTENCY_ACHIEVED = Tolerance(
    1e-4, "fraction",
    "What C2 actually measures, an order of magnitude inside the plan's "
    "C_CONSISTENCY_REL gate -- because D5(a) derives r as the length head's "
    "autodiff gradient, so consistency holds by CONSTRUCTION rather than by "
    "fitting. Asserted as a regression ratchet alongside the agreed gate: a drop "
    "from 1e-4 to 9e-4 would still satisfy the plan while meaning the autodiff "
    "path had been quietly replaced by a fitted second head.",
)

C_MOMENT_ARM_FD_STEP = Tolerance(
    1e-3, "rad or m, as the coordinate requires",
    "Finite-difference step for checking r against -dL/dq in OpenSim. NOT a free "
    "choice: OpenSim's path length carries enough roundoff that small steps are "
    "noise-dominated. Measured on bflh_r/hip_flexion_r, the apparent disagreement "
    "falls monotonically with step -- 1.2e+00 at 1e-6, 7.5e-03 at 1e-4, 6.5e-04 "
    "at 1e-3, 4.0e-05 at 1e-2 -- so 1e-4 measures the difference method rather "
    "than the model. 1e-3 sits below the curvature scale while staying clear of "
    "the noise floor.",
)

C_MOMENT_ARM_FD_NO_WRAP = Tolerance(
    1.5e-4, "m",
    "Agreement between OpenSim's analytic computeMomentArm and a finite "
    "difference of its own length, for muscles with NO wrap object. Measured max "
    "on Rajagopal is 6.70e-05 m over 156 cases, worst at bflh_r/hip_flexion_r. "
    "Bound set at roughly twice the measured worst case.",
)

C_MOMENT_ARM_FD_WRAP = Tolerance(
    1e-3, "m",
    "Same comparison for muscles WITH wrapping, where the two are not obliged to "
    "agree: wrapping makes length only piecewise smooth. Measured max 4.94e-04 m "
    "over 220 cases, worst at addmagProx_l/hip_adduction_l -- about 7x the "
    "non-wrapping maximum, which is the signal that wrapping is the cause. Bounded "
    "by plan C1's 1 mm floor rather than asserted equal -- and the reason D5 "
    "derives r by autodiff instead of fitting it as a second head.",
)

# -- Group J: differentiability ---------------------------------------------

J_GRADIENT_REL = Tolerance(
    1e-4, "fraction",
    "Plan J0/J2. Autograd vs central finite differences in float64. Achieved "
    "~1e-9 on the surrogate, so this is loose by design -- it flags a broken "
    "graph, not numerical noise.",
)
