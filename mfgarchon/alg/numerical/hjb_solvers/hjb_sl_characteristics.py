"""
The step of the semi-Lagrangian solvers and its parts that a caller can replace.

`SemiLagrangianStep` is what `HJBSemiLagrangianSolver` and `FPSLSolver` take as ``step=``. Its ``foot`` is a callable

    foot(at) -> velocity, cost

that reads the field the step carries from a `CarriedField` and says with which velocity each node moves and what that
costs. `NodeGradientFoot` is the library's, and is called like a caller's own. The library keeps the rest: it folds the
feet into the domain (`fold_into_domain`), interpolates there (`carried_value`), and diffuses.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

from mfgarchon.alg.numerical.hjb_solvers.h_eval import eval_dH_dp_batch, eval_H_batch
from mfgarchon.geometry.boundary.corner import fold_axis
from mfgarchon.geometry.boundary.periodic import wrap_axis
from mfgarchon.operators.differential.gradient import reflected_value_gradient
from mfgarchon.types.callable_protocols import CallableRefusedError
from mfgarchon.types.held import as_handed
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.linear_solve import name_of, real_array

from .hjb_sl_adi import DIFFUSIONS, ImplicitDiffusion

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.hamiltonian import HamiltonianBase


@dataclass(frozen=True)
class CarriedField:
    """What a foot reads: the value function at the later end of the step, and the step. Its arrays are read-only.

    Attributes:
        points: The nodes, (N, d), in C order
        density: The density that the step reads, at the nodes, (N,)
        time: The time of the step's earlier end, at which H is evaluated
        dt: The length of the step
        hamiltonian: The problem's Hamiltonian H(t, x, p, m)
        value: The function that gives u at any points, (K, d) -> (K,). A point past a wall is mirrored into the domain.
            Between the nodes each solver reads by its own ``interpolation_method``, so a foot that asks there gives the two
            halves one velocity only under one method
        gradient: The function without arguments that gives ∇u at the nodes, (N, d). At a wall it is 0 where staying is
            better than the control that the slope gives
    """

    points: np.ndarray
    density: np.ndarray
    time: float
    dt: float
    hamiltonian: HamiltonianBase
    value: Callable[[np.ndarray], np.ndarray]
    gradient: Callable[[], np.ndarray]


@dataclass(frozen=True)
class NodeGradientFoot:
    """The library's foot: the control that is optimal for the gradient of u at the node, -∂_pH(x, ∇u, m).

    It is explicit in the control, so a foot that crosses many cells overshoots. A step whose CFL number, max|∂_pH| dt/dx,
    is above max(1, cfl_target) is cut into sub-steps, each with the gradient that the one before it left. The two halves
    of a pair count theirs alone, each on its own velocity. Of a pair one half only must not cut: the sweeps can then
    amplify an asymmetry from one to the next.

    Attributes:
        cfl_target: The CFL number of a sub-step, as planned at the step's start. None: no step is cut. Above 1 it is
            taken with a UserWarning, since the coupled sweeps can become unstable there.
        max_substeps: The most sub-steps of a step. A step that needs more is refused with a ValueError, because a step cut
            in fewer can run away.
    """

    cfl_target: float | None = 0.9
    max_substeps: int = 100

    def __post_init__(self) -> None:
        if self.cfl_target is not None and not 0 < self.cfl_target < np.inf:  # refuses NaN too
            raise ValueError(
                f"NodeGradientFoot: cfl_target must be positive and finite, or None; got {self.cfl_target}"
            )
        if not self.max_substeps >= 1:  # refuses NaN too, which would switch the cap off
            raise ValueError(f"NodeGradientFoot: max_substeps must be at least 1, got {self.max_substeps}")
        if self.cfl_target is not None and self.cfl_target > 1:
            warnings.warn(
                f"cfl_target={self.cfl_target} is above 1: a sub-step's foot may be planned to cross up to "
                f"{self.cfl_target} cells, and a step whose CFL number is at most {self.cfl_target} is not cut at all. It is "
                f"taken, but the sweeps of a coupled solve can then amplify an asymmetry from one to the next (#2448).",
                UserWarning,
                stacklevel=3,
            )

    def __call__(self, at: CarriedField) -> tuple[np.ndarray, np.ndarray]:
        p = at.gradient()
        slope = self.slope(at, p)
        size, rest = (np.ravel(eval_H_batch(at.hamiltonian, at.points, at.density, q, at.time)) for q in (p, 0.0 * p))
        with np.errstate(invalid="ignore"):  # H can be infinite, and the solver names what was not finite
            return -slope, np.sum(p * slope, axis=1) - (size - rest)

    @staticmethod
    def slope(at: CarriedField, p: np.ndarray) -> np.ndarray:
        """∂_pH at the nodes, from the Hamiltonian's own ``dp``, (N, d).

        The value is evaluated with H itself, so a foot moved by another formula, such as ``p/lambda``, would step neither
        equation: where the Hamiltonian's ``dp`` differs, the solve would converge to a wrong limit without an error."""
        from mfgarchon.core.hamiltonian import checked_control

        return checked_control(
            eval_dH_dp_batch(at.hamiltonian, at.points, at.density, p, at.time),
            np.asarray(p, dtype=float),
            reader="NodeGradientFoot",
            source=at.hamiltonian,
            m=at.density,
            method="evaluate_dp",
        )

    def substeps(self, cfl: float) -> int:
        """In how many sub-steps a step of CFL number ``cfl`` is cut: 1 up to CFL 1, and past it ``cfl / cfl_target``,
        rounded up."""
        if self.cfl_target is None:
            return 1
        refuse_a_non_finite_read(
            "NodeGradientFoot", "its sub-step count", {"the CFL number of the foot's velocity": cfl}
        )
        if cfl <= 1.0:
            return 1
        needed = int(np.ceil(cfl / self.cfl_target))
        if needed > self.max_substeps:
            raise ValueError(
                f"A semi-Lagrangian step of CFL number {cfl:.2f} needs {needed} sub-steps at "
                f"cfl_target={self.cfl_target}, more than max_substeps={self.max_substeps}. It is not cut in fewer, which "
                f"can run away (#2438). Take a larger Nt, with the solvers built again for it, or give both halves "
                f"step=SemiLagrangianStep(foot=NodeGradientFoot(max_substeps=n)) with n at least {needed}; a later sweep "
                f"can need more."
            )
        return needed


@dataclass(frozen=True)
class SemiLagrangianStep:
    """One step of the semi-Lagrangian solvers, by its parts. ``HJBSemiLagrangianSolver(problem, step=...)`` and
    ``FPSLSolver(problem, step=...)`` take the same one, and the pair factory hands the first's to the second.

    Attributes:
        foot: ``foot(at) -> velocity, cost``, called once for a step and for all N nodes, where ``at`` is a
            `CarriedField`.
            - velocity, (N, d): the mean velocity of each node over the step. Its foot is ``x + dt velocity``, folded into
              the domain.
            - cost, (N,): the running cost of that control, as a rate, without the rest of the running cost: the Lagrangian
              of H(t, x, p, m) - H(t, x, 0, m). For ``QuadraticControlCost(control_cost=lam)`` it is ``lam |velocity|²/2``.
              The library adds ``-H(t, x, 0, m)``, which holds the potential and the coupling.

            A step with a foot of your own is not cut into sub-steps. ``HJBSemiLagrangianSolver`` takes that foot where the
            Hamiltonian has a kink too, in place of its search. ``FPSLSolver`` then moves the density with the velocities
            that it is handed as ``drift_field=``, and a coupled solve asks the foot for them.
        diffusion: The scheme of the diffusion step: 'backward_euler', the default, 'crank_nicolson', 'sdirk2', or an
            `ImplicitDiffusion`.
            - 'backward_euler' keeps a density non-negative at every step, and is first order in time.
            - 'crank_nicolson' is second order, and keeps a density non-negative up to D dt / h² = 3/2. It does not damp the
              short waves of a longer step, which the sweeps of a coupled solve can feed back.
            - 'sdirk2' is second order and damps them. It can make a density slightly negative.
        order: 'lie': transport and running cost, and then the diffusion.
    """

    foot: Callable[[CarriedField], tuple[np.ndarray, np.ndarray]] = field(default_factory=NodeGradientFoot)
    diffusion: str | ImplicitDiffusion = "backward_euler"
    order: str = "lie"

    def __post_init__(self) -> None:
        if not callable(self.foot):
            raise TypeError(
                f"SemiLagrangianStep: foot is {self.foot!r}; it takes a callable foot(at) -> velocity, cost."
            )
        if not isinstance(self.diffusion, ImplicitDiffusion):
            if self.diffusion not in DIFFUSIONS:
                raise ValueError(
                    f"SemiLagrangianStep: diffusion is one of {sorted(DIFFUSIONS)} or an ImplicitDiffusion, got "
                    f"{self.diffusion!r}"
                )
            object.__setattr__(self, "diffusion", DIFFUSIONS[self.diffusion])
        if self.order != "lie":
            raise ValueError(f"SemiLagrangianStep: order is 'lie', got {self.order!r}")

    @property
    def takes_the_nodes_gradient(self) -> bool:
        """Whether the foot is the library's. A subclass of it is a foot of the caller's own."""
        return type(self.foot) is NodeGradientFoot

    @property
    def cuts(self) -> bool:
        """Whether a step that is long for its velocity is cut into sub-steps."""
        return type(self.foot) is NodeGradientFoot and self.foot.cfl_target is not None

    def moved(self, at: CarriedField) -> tuple[np.ndarray, np.ndarray]:
        """What the foot answers at ``at``, checked: the velocities, (N, d), and the costs, (N,)."""
        if not self.takes_the_nodes_gradient:
            gradient = at.gradient
            at = replace(
                at,
                points=as_handed(at.points),
                density=as_handed(at.density),
                gradient=lambda: as_handed(gradient()),
            )
        name = name_of(self.foot)
        answer, said = self.foot(at), f"SemiLagrangianStep: {name}(at) returned"
        if not isinstance(answer, tuple) or len(answer) != 2:
            raise CallableRefusedError(f"{said} {type(answer).__name__}, and the tuple (velocity, cost) is read there.")
        velocity = real_array(answer[0], at.points.shape, f"{said} as the velocity")
        cost = real_array(answer[1], at.density.shape, f"{said} as the cost")
        if not self.takes_the_nodes_gradient:  # of the library's own the solver names what was not finite behind it
            refuse_a_non_finite_read(
                "SemiLagrangianStep", f"t={at.time:g}", {f"{name}'s velocity": velocity, f"{name}'s cost": cost}
            )
        return velocity, cost


def step_named(step: Any) -> SemiLagrangianStep:
    """What a solver was given as ``step=``, as a `SemiLagrangianStep`."""
    if isinstance(step, SemiLagrangianStep):
        return step
    if step == "lie":
        return SemiLagrangianStep()
    raise ValueError(f"step is 'lie' or a SemiLagrangianStep, got {step!r}")


def node_gradient(
    geometry: Any, hamiltonian: HamiltonianBase, nodes: np.ndarray, u: np.ndarray, density: np.ndarray, time: float
) -> np.ndarray:
    """∇u at the nodes, one row each, for ``u`` of the grid's shape: `reflected_value_gradient`, with the Hamiltonian deciding
    at a wall between the slope and 0."""

    def at_a_wall(p: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return np.ravel(eval_H_batch(hamiltonian, nodes[rows], density[rows], p, time))

    return np.stack([np.ravel(c) for c in reflected_value_gradient(geometry, u, time, at_a_wall)], axis=1)


def carried_value(
    axes: tuple[np.ndarray, ...], u: np.ndarray, method: str, operations: tuple[str, ...]
) -> Callable[[np.ndarray], np.ndarray]:
    """The function that reads ``u``, of the grid's shape, at any points (K, d), each folded into the domain first. Points of
    another shape are refused.

    ``method`` is what `hjb_sl_interpolation.sl_backend` names."""
    low, high = np.array([axis[0] for axis in axes]), np.array([axis[-1] for axis in axes])
    if method == "pchip" and len(axes) == 1:  # RegularGridInterpolator's own needs four nodes, where three are enough
        along = PchipInterpolator(axes[0], u)

        def interpolant(y: np.ndarray) -> np.ndarray:
            return along(y[:, 0])

    else:
        interpolant = RegularGridInterpolator(axes, u, method=method, bounds_error=False, fill_value=None)

    def value(y: np.ndarray) -> np.ndarray:
        if np.ndim(y) != 2 or np.shape(y)[1] != len(axes):
            raise ValueError(
                f"u is read at points of shape (K, {len(axes)}), and was asked at an array of {np.shape(y)}"
            )
        return interpolant(fold_into_domain(y, low, high, operations))

    return value


#: The geometric operations :func:`bc_type_to_geometric_operation` can return. Named here so
#: :func:`fold_into_domain` can refuse anything else instead of folding it silently.
_FOLD_OPERATIONS = frozenset({"reflect", "periodic", "clamp"})


def fold_into_domain(
    x: np.ndarray, xmin: float | np.ndarray, xmax: float | np.ndarray, bc_op: str | tuple[str, ...]
) -> np.ndarray:
    """Fold feet into the domain, at any distance from it.

    Args:
        x: The feet: of any shape for one operation, and with one column per axis for a tuple of them
        xmin, xmax: The domain's bounds: numbers for one operation, and one entry per axis for a tuple
        bc_op: ``"reflect"``, ``"periodic"`` or ``"clamp"``, or one of them per axis, as
            :func:`~mfgarchon.geometry.boundary.bc_utils.per_axis_operations` returns them

    Returns:
        The folded feet, in ``[xmin, xmax]``. A periodic axis keeps ``[xmin, xmax)``: its last node is its first.

    Raises:
        ValueError: for any other operation, so that an unrecognised spelling does not pick a boundary condition.
    """
    if not isinstance(bc_op, str):
        return np.stack([fold_into_domain(x[..., d], xmin[d], xmax[d], op) for d, op in enumerate(bc_op)], axis=-1)
    if bc_op == "reflect":
        return fold_axis(x, xmin, xmax)
    if bc_op == "periodic":
        return wrap_axis(x, xmin, xmax)
    if bc_op == "clamp":
        return np.clip(x, xmin, xmax)
    raise ValueError(
        f"unknown geometric boundary operation {bc_op!r}; expected one of "
        f"{sorted(_FOLD_OPERATIONS)}. This fold dispatches on the vocabulary of "
        "bc_type_to_geometric_operation (Issue #1739)."
    )
