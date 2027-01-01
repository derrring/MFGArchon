"""The sources that a problem declares, composed for its solvers.

`compose_hjb_source` and `compose_fp_source` read the problem's source fields and return a closure of (t, x), the HJB
one with the keywords ``hjb_step`` and ``from_nodes``, for ``solve_hjb_system(source_term=...)`` and
``solve_fp_system(source_term=...)``, or None when the problem declares none. Every coupled solver composes here.

- **HJB source.** The sum of ``source_term_hjb(t, x, v, m)``, the first variation of ``coupling_cost`` and
  ``nonlocal_operator @ v``. ``m`` is the density that the HJB step reads (`density_the_hjb_step_reads`), and ``v``
  the value function at the level whose time is nearest to t.
- **FP source.** ``source_term_fp(t, x, v, m)``, with both at the level whose time is nearest to t.

An obstacle is not among them. A soft wall is a potential, ``problem.state_penalty``, which the Hamiltonian
carries. A constraint on u is the HJB solver's: ``HJBFDMSolver(constraint=...)`` projects the solution of each time
step, which does not solve the variational inequality, and no other solver takes one (#2046).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers.base_hjb import density_the_hjb_step_reads
from mfgarchon.core.mfg_problem import (
    CouplingBinding,
    _call_problem_source,
    _coupling_part,
    problem_coupling_binding,
)

from .graph_coupling import _get_time_slice, read_where_the_iterates_lie

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.gfdm_components.grid_collocation_mapper import GridCollocationMapper
    from mfgarchon.core.mfg_problem import MFGProblem


def hjb_source_fields(problem: MFGProblem) -> list[str]:
    """The fields that declare an HJB source, of those this problem sets, by name: ``"source_term_hjb"``,
    ``"nonlocal_operator"`` and ``"coupling_cost"``.

    ``"coupling_cost"`` is listed wherever the model declares one, bound by the problem on its grid
    (``problem.coupling_energy``) or left to the HJB solver off a grid. Every consumer asks this function rather
    than the fields, so that a new kind of source is composed, or refused where it cannot be, everywhere at once.
    """
    fields = []
    if problem.source_term_hjb is not None:
        fields.append("source_term_hjb")
    if problem.nonlocal_operator is not None:
        fields.append("nonlocal_operator")
    if problem.declared_coupling_cost is not None:
        fields.append("coupling_cost")
    return fields


def hjb_source_is_active(problem: MFGProblem) -> bool:
    """Whether this problem declares any HJB source, without composing one (`hjb_source_fields`)."""
    return bool(hjb_source_fields(problem))


def coupling_binding_for(
    problem: MFGProblem, binding: CouplingBinding | None = None, reader: str | None = None
) -> CouplingBinding:
    """The binding through which a declared ``Model.coupling_cost`` is read.

    On a grid it is the problem's own (`problem_coupling_binding`), whatever HJB solver evaluates it. Off a grid
    the problem binds none, and it is ``binding``, the HJB solver's (``BaseHJBSolver.coupling_binding``). A binding
    handed in is checked first, on a grid as off it: a solver binds the cost of the problem it was built from, and
    a coupler may pair it with another problem, whose binding is refused by name, naming ``reader``
    (`MFGProblem._refuse_a_binding_not_this_problems`).
    """
    who = reader or "compose_hjb_source"
    if binding is not None:
        problem._refuse_a_binding_not_this_problems("coupling_cost", binding, who)
    own = problem_coupling_binding(problem)
    if own is not None:
        return own
    if binding is not None:
        return binding
    raise NotImplementedError(
        f"{who} has no binding of Model(coupling_cost=...) on this {type(problem.geometry).__name__}: off a grid the "
        "problem binds none, since a coupling cost is bound where it is put to use, by the HJB solver that evaluates "
        "it, on its own points and weights, and a solver binds the cost of the problem it was built from (#1642). "
        "HJB-FEM P1 on a mesh binds it, built from this problem, through a coupler that passes its binding: "
        "problem.solve(), FixedPointIterator, or MultiPopulationIterator with one population. On a "
        "point cloud or an implicit domain, HJB-GFDM's binding at its collocation points is #2761."
    )


def compose_hjb_source(
    problem: MFGProblem,
    m_current: NDArray,
    u_current: NDArray,
    binding: CouplingBinding | None = None,
    reader: str | None = None,
) -> ComposedHJBSource | None:
    """A problem's HJB source, composed for its solver.

    Args:
        problem: The problem
        m_current: The density iterate, shape (Nt+1, *shape), read at the level that the HJB step reads
            (`density_the_hjb_step_reads`)
        u_current: The value function's iterate, of the same shape, read at the level whose time is nearest to t
        binding: The coupling cost's binding from the HJB solver the source is for. On a grid the problem's own is
            read instead. Off a grid, a declared cost with no binding of this problem's is refused here, before any
            evaluation (`coupling_binding_for`)
        reader: Who reads the source, for that refusal's message

    Returns:
        A `ComposedHJBSource`, or None if the problem declares no HJB source
    """

    if not hjb_source_is_active(problem):
        return None
    if "coupling_cost" in hjb_source_fields(problem):
        binding = coupling_binding_for(problem, binding, reader)
    return ComposedHJBSource(problem, m_current, u_current, binding, reader)


def _applied(operator: Any, u: NDArray) -> Any:
    """``operator @ u`` with u as a vector, one entry for each point at which the HJB solver is handed it. That number is
    the solve's and not always the geometry's, so an operator of another size is refused here and not where the problem is
    built. One whose ``shape`` is not a tuple states none."""
    size = np.size(u)
    shape = getattr(operator, "shape", None)
    if isinstance(shape, tuple) and shape != (size, size):
        raise ValueError(
            f"nonlocal_operator has shape {shape}, and the HJB solver is handed u at {size} points, so its shape is "
            f"({size}, {size})."
        )
    return operator @ np.ravel(u)


class ComposedHJBSource:
    """The HJB source a problem declares, composed for a solver (`compose_hjb_source`).

    Called at ``(t, x)`` in HJB step ``hjb_step`` it is the sum of its `parts`. The step is required: a time does not say
    which step reads the source, and the density is the step's (`density_the_hjb_step_reads`). A reader which meets a
    non-finite sum names the part that made it by asking for the `parts`.
    """

    def __init__(
        self,
        problem: MFGProblem,
        m_current: NDArray,
        u_current: NDArray,
        binding: CouplingBinding | None,
        reader: str | None,
    ) -> None:
        self._problem, self._m, self._u, self._binding, self._reader = problem, m_current, u_current, binding, reader

    def parts(
        self, t: float, x: Any, *, hjb_step: int, from_nodes: GridCollocationMapper | None = None
    ) -> dict[str, NDArray]:
        """The parts at ``(t, x)`` in step ``hjb_step``, those the problem declares, by its field's name:

        - ``source_term_hjb``: its value at ``(t, x, v_t, m)``
        - ``coupling_cost``: the bound cost's delta F / delta m at ``m`` (`_coupling_part`)
        - ``nonlocal_operator``: the operator ``@ v_t`` (`_applied`)

        They are in this order, and summed in it. ``x`` is as a call reads it: `evaluate_solver_source` calls a closure
        the library composed with the solver's own x. ``from_nodes`` is the solver's map to ``x`` where the iterates lie
        at the grid's nodes and ``x`` elsewhere: the source and the operator are evaluated at the nodes then
        (`read_where_the_iterates_lie`), and the coupling cost at ``x``.

        ``m`` is the density that the step reads (`density_the_hjb_step_reads`), whatever time the solver evaluates the
        source at. ``v_t`` is the value function at the level whose time is nearest to ``t``: t_n in HJB-FDM, HJB-GFDM and
        the weak form, and the later end of each substep in HJB-SL, t_{n+1} where there is one.
        """
        problem, out = self._problem, {}
        fields = hjb_source_fields(problem)
        v_t = _get_time_slice(self._u, t, problem.dt)
        m_t = density_the_hjb_step_reads(self._m, hjb_step)
        if "source_term_hjb" in fields:

            def source(at: NDArray) -> NDArray:
                return _call_problem_source(problem, "source_term_hjb", t=t, x=at, m=m_t, v=v_t)

            out["source_term_hjb"] = read_where_the_iterates_lie(source, x, from_nodes)
        if "coupling_cost" in fields:
            bound = coupling_binding_for(problem, self._binding, self._reader)
            out["coupling_cost"] = _coupling_part(bound.energy, bound.nodes, m_t, x, t)
        if "nonlocal_operator" in fields:
            out["nonlocal_operator"] = read_where_the_iterates_lie(
                lambda at: _applied(problem.nonlocal_operator, v_t), x, from_nodes
            )
        return out

    def __call__(self, t: float, x: NDArray, *, hjb_step: int, from_nodes: Any = None) -> NDArray:
        terms = list(self.parts(t, x, hjb_step=hjb_step, from_nodes=from_nodes).values())
        return sum(terms) if terms else np.zeros(x.shape[0])


def compose_fp_source(
    problem: MFGProblem,
    m_current: NDArray,
    v_current: NDArray,
) -> Callable[[float, NDArray], NDArray] | None:
    """A problem's FP source, composed for its solver.

    Args:
        problem: The problem
        m_current: The density iterate, shape (Nt+1, *shape)
        v_current: The value function's iterate, of the same shape

    Returns:
        A closure (t, x) -> array that evaluates ``source_term_fp`` with both iterates at the level whose time is
        nearest to t, or None if the problem declares none
    """
    has_source = problem.source_term_fp is not None

    if not has_source:
        return None

    def composed(t: float, x: NDArray) -> NDArray:
        m_t = _get_time_slice(m_current, t, problem.dt)
        v_t = _get_time_slice(v_current, t, problem.dt)
        return _call_problem_source(problem, "source_term_fp", t=t, x=x, m=m_t, v=v_t)

    return composed
