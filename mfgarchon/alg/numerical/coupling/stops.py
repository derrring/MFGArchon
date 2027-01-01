"""When a coupled solve stops.

`FixedPointIterator.solve` and `FictitiousPlayIterator.solve` read the relative change of a sweep
(`check_convergence_criteria`), or a function of the caller's, ``stop=``, which is handed each sweep as a
`CoupledSweep`. `Exploitability` is one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.config.core import validate_tolerance

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from mfgarchon.core.mfg_problem import MFGProblem

    from .base_mfg import BaseCouplingIterator


@dataclass(frozen=True, eq=False)
class CoupledSweep:
    """One sweep of a coupled solve, as a ``stop`` reads it. The library builds it.

    A sweep solves the HJB equation at the density ``M``, and then the Fokker-Planck equation under the control that
    follows. A ``stop`` that returns True ends the solve at the pair ``(U, M)`` that the sweep started from. After one
    that returns False, the damping makes the next pair from that one and the sweep's.

    Attributes:
        solver: The coupling solver; it has ``problem``, ``hjb_solver`` and ``fp_solver``
        index: The sweep's index, 0 for the first of a solve
        U, M: The pair that the sweep started from, each of shape (Nt + 1, *grid), read-only
        U_map, M_map: The value function at ``M`` and the density of its optimal control, read-only
        change: The change that the sweep makes, by name: ``l2distu_rel``, ``l2distm_rel`` and the absolute
            ``l2distu_abs``, ``l2distm_abs``
        weight: The weight that the last sweep's ``M_map`` has in ``M``; None at the first sweep
    """

    solver: BaseCouplingIterator
    index: int
    U: NDArray
    M: NDArray
    U_map: NDArray
    M_map: NDArray
    change: Mapping[str, float]
    weight: float | None


def checked_stop(stop: Any, reader: str, **tolerances: Any) -> Callable[[CoupledSweep], bool] | None:
    """``stop``, or a refusal: of what cannot be called with a sweep, and of a tolerance beside it, which bounds the
    change that ``stop`` replaces. ``tolerances`` are the caller's, None where not given."""
    if stop is None:
        return None
    if isinstance(stop, type) or not callable(stop):
        raise TypeError(
            f"{reader}: stop= takes a function of a CoupledSweep, such as Exploitability(1e-3), got {stop!r}"
        )
    given = [name for name, value in tolerances.items() if value is not None]
    if given:
        raise ValueError(
            f"{reader}: {' and '.join(given)} beside stop=: a tolerance bounds the change of a sweep, which stop= "
            "replaces. Give one of them; a stop can read the change as sweep.change"
        )
    return stop


def says_stop(stop: Callable[[CoupledSweep], bool], sweep: CoupledSweep) -> tuple[bool, str]:
    """``(met, reason)``: what ``stop`` returns for ``sweep``, refused unless it is True or False."""
    name = getattr(stop, "__name__", type(stop).__name__)
    met = stop(sweep)
    if not isinstance(met, (bool, np.bool_)):
        raise TypeError(f"stop= {name} returned {met!r} at sweep {sweep.index}; return True to stop and False to go on")
    return bool(met), f"Converged: {name}" if met else ""


class Exploitability:
    r"""Stop when nobody gains more than ``tolerance`` by leaving the density's control for the best response to it.

    The relative change of a sweep need not fall where the Hamiltonian has a kink, as with `L1ControlCost`: the best
    response jumps between controls that cost the same. What an agent can still gain is 0 at an equilibrium, and can fall
    while that change does not.

    The density $\bar m$ of sweep k is the average of the densities $\hat m_j$ of the earlier best responses, with the
    weights $w_j$ of the damping. With $u_j$ the value function of sweep j, $c_j$ the running cost at its density that is
    not the control's, and $g_j$ the terminal cost there,

    $$E_k = \sum_{j<k} w_j \Bigl( \int (u_j - u_k)(0)\,m_0 + \int_0^T\!\!\int (c_k - c_j)\,\hat m_j
    + \int (g_k - g_j)\,\hat m_j(T) \Bigr)$$

    is what the earlier best responses cost against $\bar m$, less the least cost against it. Where the control cost is
    convex, it is at least what an agent can gain. It needs no further solve.

    The average is of best responses only if the first is taken whole, as by `FictitiousPlayIterator`, or under a damping
    with ``first_sweep="whole"`` or ``DampingPolicy.aitken(1.0)``. Another first weight is refused. Where the Hamiltonian
    has a kink, E need not fall under a constant weight; `FictitiousPlayIterator`'s weights fall as 1/k.

    It judges M alone. The U of the result is what the damping made of the earlier value functions, and
    ``sweep.change["l2distu_rel"]`` is how far it is from the value function at M. To bound both::

        gain = Exploitability(1e-3)
        iterator.solve(stop=lambda sweep: gain(sweep) and sweep.change["l2distu_rel"] < 1e-2)

    Args:
        tolerance: The bound, in the units of the value function, per unit of mass; it is not relative. The solve stops at
            the first sweep with ``abs(E) <= tolerance``: E can be below 0 by the errors that are named below.

    Attributes:
        values: E at each sweep of the last solve, from its second sweep on. An object serves one solve at a time.

    **The pair it reads** is `HJBFDMSolver` and `FPFDMSolver`, which is the default on a grid, each with the scheme that it has
    by default and between the walls of the problem's own conditions. With a quadratic control cost E is then the cost in the
    discrete game, up to the error of the inner solves. With `L1ControlCost` or `BoundedControlCost` the two solvers
    discretize the control differently, and E is off by the error of discretization. Any other pair is refused, and so is a
    subclass, a ``constraint=``, another ``numerical_hamiltonian=`` or ``advection_scheme=``, or ``boundary_conditions=`` of
    the Fokker-Planck solver's own. With another pair write a stop of your own.

    **The problem it reads** has a `SeparableHamiltonian` or `QuadraticMFGHamiltonian` with a control cost of the library's, and
    no cost or motion that the sum leaves out. Refused are a source of the Fokker-Planck equation, a source or an operator of
    the HJB equation that names u, a volatility that names m, and a drift given to the coupling solver.

    Example:
        >>> from mfgarchon.alg.numerical.coupling import Exploitability, FictitiousPlayIterator
        >>> result = FictitiousPlayIterator(problem, hjb_solver, fp_solver).solve(stop=Exploitability(1e-3))
    """

    def __init__(self, tolerance: float) -> None:
        self.tolerance = validate_tolerance(tolerance, "Exploitability")
        self.values: list[float] = []
        self._average = 0.0
        self._last = 0.0

    def __call__(self, sweep: CoupledSweep) -> bool:
        problem = sweep.solver.problem
        if sweep.index == 0:
            reasons = _why_an_agents_cost_is_not_read(sweep.solver)
            if reasons:
                raise ValueError(f"Exploitability does not read this solve: {'; '.join(reasons)}")
            self.values, self._average = [], 0.0
        else:
            weight = sweep.weight
            if sweep.index == 1 and weight != 1.0:
                raise ValueError(
                    f"Exploitability reads the density as an average of best responses, and the first sweep was taken "
                    f"with weight {weight:g}, so the start is part of it. Use FictitiousPlayIterator, which takes the first "
                    "whole and gives later ones weights that fall, or a damping with first_sweep='whole'"
                )
            if weight is None or not 0.0 <= weight <= 1.0:
                raise ValueError(
                    f"Exploitability reads the density as an average, and sweep {sweep.index} has weight {weight}"
                )
            self._average = (1.0 - weight) * self._average + weight * self._last

        measure = problem.spatial_measure()
        running = _running_cost(sweep)

        def other_costs(M: NDArray) -> float:
            """The running and the terminal cost of a crowd of density ``M`` that are not the control's. Where nobody is,
            nobody pays: a cost may be infinite there, as log m is on an exit."""
            paid = np.multiply(running, M[1:], out=np.zeros_like(running), where=M[1:] != 0)
            return problem.dt * float(np.sum(measure.integrate(paid))) + float(
                measure.integrate(sweep.U_map[-1] * M[-1])
            )

        m0 = np.reshape(problem.get_m_initial(), sweep.M.shape[1:])
        least = float(measure.integrate(sweep.U_map[0] * m0))
        # The HJB equation gives the cost of the best response, so that of its control is what the others leave
        self._last = least - other_costs(sweep.M_map)
        gain = self._average + other_costs(sweep.M) - least if sweep.index else 0.0
        if not (np.isfinite(self._last) and np.isfinite(gain)):
            raise ValueError(
                f"Exploitability finds an infinite cost at sweep {sweep.index}: at the density that the sweep started from, "
                "the running or the terminal cost is not finite at some node that this density or its best response reaches"
            )
        if sweep.index == 0:
            return False
        self.values.append(gain / float(measure.integrate(m0)))
        return abs(self.values[-1]) <= self.tolerance


def _why_an_agents_cost_is_not_read(solver: BaseCouplingIterator) -> list[str]:
    """What makes the cost of an agent another than `Exploitability` adds up, in the problem or in the pair of solvers.

    The sum rests on three facts. An agent pays for its control, and beside it only what does not depend on it. The HJB
    solve gives the least of these costs at the density it was handed. And the crowd of the Fokker-Planck solve moves by
    the control that attains it, between the walls that the agent has. The first is the problem's. The other two are held
    by the one pair that is admitted here, by what it is and not by what it is not.
    """
    from mfgarchon.core.hamiltonian import why_the_cost_is_not_the_hamiltonians
    from mfgarchon.types.callable_protocols import SOURCE_TERM_SLOTS, VOLATILITY_SLOTS, bind_user_callable

    problem, source = solver.problem, solver.problem.source_term_hjb
    volatility = problem.volatility if solver.volatility is None else solver.volatility
    why_not = why_the_cost_is_not_the_hamiltonians(problem.hamiltonian_class)
    found = {
        f"its Hamiltonian is not a SeparableHamiltonian as the library ships it: {why_not}": why_not is not None,
        "it has a source_term_fp": problem.source_term_fp is not None,
        "it has a nonlocal_operator": problem.nonlocal_operator is not None,
        "its source_term_hjb names v, the value function": source is not None
        and "v" in bind_user_callable(source, SOURCE_TERM_SLOTS, role="source_term_hjb").passes,
        "its volatility names m": callable(volatility)
        and "m" in bind_user_callable(volatility, VOLATILITY_SLOTS, role="volatility").passes,
        "the coupling solver was given a drift_field": solver.drift_field is not None,
    }
    reasons = [reason for reason, holds in found.items() if holds]
    for half, as_it_is_read in ((solver.hjb_solver, _of_the_hjb_solver), (solver.fp_solver, _of_the_fp_solver)):
        why = as_it_is_read(half)
        if half.problem is not problem:
            why = [*why, "it was built from another problem"]
        reasons += [f"{type(half).__name__}: {reason}" for reason in why]
    return reasons


def _of_the_hjb_solver(half: Any) -> list[str]:
    """Why ``half`` is not an `HJBFDMSolver` with the equation that it solves by default. Empty where it is."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import DEFAULT_NUMERICAL_HAMILTONIAN, HJBFDMSolver

    if type(half) is not HJBFDMSolver:
        return ["the HJB solver that is read is HJBFDMSolver"]
    given = {
        "constraint": half.constraint is not None,
        "advection_scheme": not half.use_upwind,
        "numerical_hamiltonian": half.use_upwind and half.numerical_hamiltonian != DEFAULT_NUMERICAL_HAMILTONIAN,
    }
    return [f"it was given {name}=" for name, holds in given.items() if holds]


def _of_the_fp_solver(half: Any) -> list[str]:
    """Why ``half`` is not an `FPFDMSolver` with the equation that it solves by default. Empty where it is."""
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver

    if type(half) is not FPFDMSolver:
        return ["the Fokker-Planck solver that is read is FPFDMSolver"]
    given = {
        "boundary_conditions": half._own_bc,
        "advection_scheme": half.advection_scheme != "divergence_upwind",
    }
    return [f"it was given {name}=" for name, holds in given.items() if holds]


def _running_cost(sweep: CoupledSweep) -> NDArray:
    """The running cost that is not the control's, at the density ``sweep.M``, of shape (Nt, *grid): row n is the one
    that the HJB step to level n reads, and the density of level n + 1 pays it."""
    from mfgarchon.alg.numerical.hjb_solvers.h_eval import eval_H_batch

    from .source_composition import compose_hjb_source

    solver = sweep.solver
    problem: MFGProblem = solver.problem
    points = np.asarray(problem.geometry.get_spatial_grid(), dtype=float).reshape(-1, problem.dimension)
    shape = sweep.M.shape[1:]
    source = compose_hjb_source(
        problem, sweep.M, sweep.U, binding=solver._hjb_coupling_binding, reader="Exploitability"
    )
    no_momentum = np.zeros_like(points)
    rows = []
    for n in range(problem.Nt):
        t = n * problem.dt
        row = -np.asarray(eval_H_batch(problem.hamiltonian_class, points, sweep.M[n + 1].ravel(), no_momentum, t))
        if source is not None:
            row = row + np.reshape(source(t, points, hjb_step=n), -1)
        rows.append(np.reshape(row, shape))
    return np.array(rows)
