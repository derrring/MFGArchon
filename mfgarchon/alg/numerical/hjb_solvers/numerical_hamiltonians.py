"""
The numerical Hamiltonian of HJB-FDM: the form of one, the two that the library ships by name, and the check of a caller's.

A step of HJB-FDM reads ``H(grad u)`` as ``g(H, a, b)``, from the backward differences a and the forward differences b of u.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, get_args

import numpy as np

from mfgarchon.core.hamiltonian import checked_control
from mfgarchon.operators.stencils.finite_difference import (
    NumericalHamiltonian,
    upwind_momentum,
    upwind_momentum_derivatives,
    upwind_speed,
)
from mfgarchon.types.callable_protocols import CallableRefusedError
from mfgarchon.types.held import as_handed
from mfgarchon.utils.numerical.linear_solve import name_of, real_array

from .h_eval import eval_dH_dp_batch, eval_H_batch

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.core.mfg_problem import MFGProblem


class HamiltonianAtNodes:
    """The problem's Hamiltonian at every node of one time step, as a function of the momentum alone: ``H(p)`` has shape
    (N,) and ``H.dp(p)`` shape (N, d), for a p of shape (N, d). The time, x and the densities are the step's."""

    def __init__(
        self, hamiltonian: Any, points: NDArray, m: NDArray, time: float, cross_density: NDArray | None = None
    ) -> None:
        self._hamiltonian, self._points, self._m = hamiltonian, points, m
        self._time, self._cross_density = time, cross_density
        self._value_at: tuple[NDArray, NDArray] | None = None
        self._dp_at: tuple[NDArray, NDArray] | None = None

    def __call__(self, p: NDArray) -> NDArray:
        values = eval_H_batch(self._hamiltonian, self._points, self._m, p, self._time, self._cross_density)
        self._value_at = _the_one_to_name(self._value_at, (p, values))
        return values

    def dp(self, p: NDArray) -> NDArray:
        slope = checked_control(
            eval_dH_dp_batch(self._hamiltonian, self._points, self._m, p, self._time, self._cross_density),
            p,
            reader="HJBFDMSolver",
            source=self._hamiltonian,
            m=self._m,
            method="evaluate_dp",
        )
        self._dp_at = _the_one_to_name(self._dp_at, (p, slope))
        return slope

    def _forget(self) -> None:
        """Start again what a refusal names: (p, H(p)) and (p, dp(p)) as they were read last, or as they were read first with
        a value that is not finite."""
        self._value_at = self._dp_at = None


def _the_one_to_name(before: tuple[NDArray, NDArray] | None, now: tuple[NDArray, NDArray]) -> tuple[NDArray, NDArray]:
    return now if before is None or np.all(np.isfinite(before[1])) else before


class NumericalHamiltonianForm(Protocol):
    """
    What ``HJBFDMSolver(numerical_hamiltonian=...)`` takes in place of a name: ``g(H, a, b)``, the value that a step reads for
    ``H(grad u)``, and its derivatives.

    a and b are the backward and the forward differences of u, (N, d): one row for each node of the grid, in C order, and
    one column for each axis. H is a `HamiltonianAtNodes`. What depends on x, such as a viscosity for each node, is an array of
    N rows that g holds.

    **g is consistent,** ``g(H, p, p) = H(p)``, or the scheme solves another equation. The solver evaluates it at momenta of
    its own when it is built, and refuses one that is not, or whose derivatives are not its own.

    **Whether g is monotone is the caller's to answer for,** and nothing checks it: g does not fall in a and does not rise in
    b. With the diffusion D on an axis of spacing h that is ``dg/da + D/h >= 0`` and ``-dg/db + D/h >= 0``. Where it fails, a
    step can have several solutions or none, and the value function can oscillate at a kink, as under 'gradient_centered'.

    **An optional third method,** ``running_cost(L, left, right) -> (N,)``, gives a step its controls (`HJBStep.control`,
    `HJBStep.equation`), and policy iteration with them. It is the running cost of moving to the left and to the right
    neighbour at the rates left and right, (N, d) each and at least 0. ``L(speed)`` is the control cost's `lagrangian`, (N,)
    for a speed of shape (N, d). It is the conjugate of g: the largest ``sum over the axes of left a - right b``, less the
    part of g that reads p, over a and b.
    """

    def __call__(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> NDArray:
        """The value at every node, (N,). It reads that node's a and b alone."""

    def derivatives(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> tuple[NDArray, NDArray]:
        """``(dg/da, dg/db)``, (N, d) each."""


class _AtAnUpwindMomentum:
    """H at `upwind_momentum`, which is monotone where H is even in each component of p and does not fall in its size."""

    def __init__(self, name: NumericalHamiltonian) -> None:
        self.__name__ = self.name = name

    def __call__(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> NDArray:
        return H(upwind_momentum(a, b, self.name))

    def derivatives(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> tuple[NDArray, NDArray]:
        slope = H.dp(upwind_momentum(a, b, self.name))
        of_a, of_b = upwind_momentum_derivatives(a, b, self.name)
        return slope * of_a, slope * of_b

    def running_cost(self, L: Callable[[NDArray], NDArray], left: NDArray, right: NDArray) -> NDArray:
        return L(upwind_speed(left, right, self.name))


_BY_NAME = {name: _AtAnUpwindMomentum(name) for name in get_args(NumericalHamiltonian)}


class _AtTheMean:
    """H at the central difference, 'gradient_centered'."""

    __name__ = "gradient_centered"

    def __call__(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> NDArray:
        return H((a + b) / 2)

    def derivatives(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> tuple[NDArray, NDArray]:
        half = H.dp((a + b) / 2) / 2
        return half, half


class CheckedNumericalHamiltonian:
    """What HJB-FDM reads: ``g`` with its returns checked to be real arrays of their shapes. ``upwind`` says that it is one of
    the two that are named, which are convex in (a, b) where H is convex in p."""

    def __init__(self, g: NumericalHamiltonianForm, *, upwind: bool = False) -> None:
        self.name, self.upwind = name_of(g), upwind
        self._g, self._cost = g, getattr(g, "running_cost", None)
        self._said = f"HJBFDMSolver: numerical_hamiltonian {self.name!r}"

    @property
    def has_a_running_cost(self) -> bool:
        return self._cost is not None

    def value(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> NDArray:
        return real_array(self._g(H, as_handed(a), as_handed(b)), a.shape[:1], f"{self._said} returned")

    def rates(self, H: HamiltonianAtNodes, a: NDArray, b: NDArray) -> NDArray:
        """``(dg/da, -dg/db)``, (N, d, 2): on each axis the rates to the left and to the right neighbour."""
        said = f"{self._said}.derivatives() returned"
        pair = self._g.derivatives(H, as_handed(a), as_handed(b))
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise CallableRefusedError(f"{said} a {type(pair).__name__}, and the pair (dg/da, dg/db) is read there.")
        of_a, of_b = (real_array(part, a.shape, said) for part in pair)
        return np.stack([of_a, -of_b], axis=2)

    def running_cost(self, control_cost: Any, rates: NDArray) -> NDArray:
        """The running cost of the control that ``rates`` gives, (N,)."""
        assert self._cost is not None  # a step without one refuses its controls
        rows = rates.shape[:1]

        def lagrangian(speed: NDArray) -> NDArray:
            said = f"HJBFDMSolver: {type(control_cost).__name__}.lagrangian returned"
            return real_array(control_cost.lagrangian(as_handed(speed)), rows, said)

        cost = self._cost(lagrangian, as_handed(rates[..., 0]), as_handed(rates[..., 1]))
        return real_array(cost, rows, f"{self._said}.running_cost() returned")


#: The densities a Hamiltonian is probed at. Positive, because a coupling such as ``-1/m`` is singular at vacuum.
PROBE_DENSITIES = (0.5, 1.0)
#: Every component of a momentum at which a caller's numerical Hamiltonian is probed is drawn from between - and + this
_PROBE_MOMENTUM = 4.0


def checked_numerical_hamiltonian(given: Any, problem: MFGProblem) -> CheckedNumericalHamiltonian:
    """What ``numerical_hamiltonian=`` names or is on the upwind scheme; anything else is refused by name."""
    if isinstance(given, str) and given in _BY_NAME:
        return CheckedNumericalHamiltonian(_BY_NAME[given], upwind=True)
    if isinstance(given, (str, type)) or not (callable(given) and callable(getattr(given, "derivatives", None))):
        refusal = ValueError if isinstance(given, str) else TypeError
        raise refusal(
            f"HJBFDMSolver: numerical_hamiltonian is {given!r}; it takes one of {sorted(_BY_NAME)}, or an object g with "
            "g(H, a, b) -> (N,) and g.derivatives(H, a, b) -> (dg/da, dg/db), as `NumericalHamiltonianForm` in "
            "mfgarchon.alg.numerical.hjb_solvers.numerical_hamiltonians states it."
        )
    g = CheckedNumericalHamiltonian(given)
    _refuse_one_for_another_equation(g, problem)
    return g


def the_centered_one() -> CheckedNumericalHamiltonian:
    return CheckedNumericalHamiltonian(_AtTheMean())


def _refuse_one_for_another_equation(g: CheckedNumericalHamiltonian, problem: MFGProblem) -> None:
    """Refuse a g that is not H where a = b, or whose derivatives are not the slopes of its values.

    A probe, not a proof: every node is read at t = 0, at four momenta, and at the densities in `PROBE_DENSITIES`. A node
    where H is not finite says nothing. A slope across a kink of g is neither side's, so the derivatives are refused only
    where more than a tenth of what was compared disagrees."""
    points = np.asarray(problem.geometry.get_spatial_grid(), dtype=float)
    draw = np.random.default_rng(0)
    step, compared, apart, first = 1e-5, 0, 0, ""
    for density in PROBE_DENSITIES * 2:
        m = np.full(len(points), density)
        H = HamiltonianAtNodes(problem.hamiltonian_class, points, m, 0.0)
        a, b = draw.uniform(-_PROBE_MOMENTUM, _PROBE_MOMENTUM, (2, *points.shape))

        there, wanted, at_rest = g.value(H, a, a), H(a), H(np.zeros_like(a))
        finite = np.isfinite(wanted) & np.isfinite(at_rest)
        rounding = 64 * np.finfo(float).eps * np.max(np.abs(wanted[finite]), initial=0.0)
        allowed = 1e-6 * np.max(np.abs(wanted[finite] - at_rest[finite]), initial=0.0) + rounding
        wrong = finite & ~(np.abs(there - wanted) <= allowed)
        if wrong.any():
            k = np.argmax(wrong)
            raise ValueError(
                f"HJBFDMSolver: numerical_hamiltonian {g.name!r} is not consistent: at p={a[k].tolist()}, "
                f"x={points[k].tolist()}, m={density}, g(H, p, p) is {there[k]:.6g} and H(p) is {wanted[k]:.6g}. Its scheme "
                "solves another equation."
            )

        to_a, to_b = draw.choice([-1.0, 1.0], (2, *points.shape))
        ahead, behind = (g.value(H, a + s * to_a, b + s * to_b) for s in (step, -step))
        slope, rates = (ahead - behind) / (2 * step), g.rates(H, a, b)
        said = np.sum(rates[..., 0] * to_a - rates[..., 1] * to_b, axis=1)
        finite = np.isfinite(slope)
        off = finite & ~(np.abs(said - slope) <= 1e-3 * np.sum(np.abs(rates), axis=(1, 2)) + rounding / step)
        compared, apart = compared + int(finite.sum()), apart + int(off.sum())
        if off.any() and not first:
            k = np.argmax(off)
            first = (
                f"at a={a[k].tolist()}, b={b[k].tolist()}, x={points[k].tolist()}, along {to_a[k].tolist()} in a and "
                f"{to_b[k].tolist()} in b, they give {said[k]:.6g} and the values {slope[k]:.6g}"
            )
    if apart > compared / 10:
        raise ValueError(
            f"HJBFDMSolver: derivatives() of numerical_hamiltonian {g.name!r} are not the slopes of its values at {apart} "
            f"of {compared} probes: {first}."
        )
