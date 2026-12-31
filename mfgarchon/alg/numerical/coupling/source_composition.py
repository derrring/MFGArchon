"""The sources that a problem declares, composed for its solvers.

`compose_hjb_source` and `compose_fp_source` read the problem's source fields and return a closure of (t, x), the HJB
one with the keyword ``hjb_step``, for ``solve_hjb_system(source_term=...)`` and
``solve_fp_system(source_term=...)``, or None when the problem declares none. The coupled solvers compose here, except
`GraphMFGSolver`, which adds the problem's sources to its coupling's.

- **HJB source.** The sum of ``source_term_hjb(t, x, v, m)``, the first variation of ``coupling_cost`` and
  ``nonlocal_operator @ v``. ``m`` is the density that the HJB step reads (`density_the_hjb_step_reads`), and ``v``
  the value function at the level whose time is nearest to t.
- **FP source.** ``source_term_fp(t, x, v, m)``, with both at the level whose time is nearest to t.

An obstacle is not among them. A soft wall is a potential, ``problem.state_penalty``, which the Hamiltonian
carries. A constraint on u is the HJB solver's: ``HJBFDMSolver(constraint=...)`` projects the solution of each time
step, which does not solve the variational inequality, and no other solver takes one (#2046).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.alg.numerical.gfdm_components.grid_collocation_mapper import GridCollocationMapper
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import density_the_hjb_step_reads
from mfgarchon.core.mfg_problem import (
    CouplingBinding,
    _call_problem_source,
    _coupling_part,
    problem_coupling_binding,
)
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes, points_are_grid_nodes
from mfgarchon.geometry.protocol import GeometryType
from mfgarchon.types.callable_protocols import SOURCE_TERM_SLOTS, bound_attribute

from .graph_coupling import _get_time_slice

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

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


def _at_the_points(
    problem: MFGProblem, x: NDArray, evaluate: Callable[[NDArray], Any], *, reads_an_iterate: bool
) -> Any:
    """``evaluate`` as one value per row of ``x``, or the one number it returns.

    On a grid a sweep's iterates lie at its nodes, so what reads one is evaluated there. Where ``x`` are other points,
    such as HJB-GFDM's collocation points, or the nodes in another order, the values are then taken to them as that
    solver takes its density. Off a grid the iterates lie at the solver's own points, ``x``.
    """
    geometry, mapper = problem.geometry, None
    if reads_an_iterate and geometry.geometry_type == GeometryType.CARTESIAN_GRID:
        nodes = np.asarray(geometry.get_spatial_grid(), dtype=float)
        axes = geometry_grid_axes(geometry)
        if axes is not None and not points_are_grid_nodes(x, nodes):
            points = np.asarray(x, dtype=float).reshape(-1, len(axes))
            mapper = GridCollocationMapper(points, tuple(axis.size for axis in axes), grid_axes=axes)
    values = evaluate(x if mapper is None else nodes)
    if np.size(values) == 1:
        return values
    return np.ravel(values) if mapper is None else mapper.map_grid_to_collocation(np.ravel(values))


def _problem_hjb_source_terms(
    problem: MFGProblem,
    m_current: NDArray,
    u_current: NDArray,
    t: float,
    x: NDArray,
    dt: float,
    binding: CouplingBinding | None = None,
    reader: str | None = None,
    *,
    hjb_step: int,
) -> dict[str, NDArray]:
    """The parts of a problem's HJB source, those it declares, by name.

    - ``"source"``: ``source_term_hjb(t, x, v_t, m)``
    - ``"coupling"``: the bound coupling cost's delta F / delta m at ``m`` (`_coupling_part`)
    - ``"nonlocal"``: ``nonlocal_operator @ v_t``

    They are inserted in this order, and every consumer sums them in it, so that two routes agree to the bit. What
    reads an iterate is evaluated where it lies and then taken to ``x`` (`_at_the_points`).

    ``m`` is the density that HJB step ``hjb_step`` reads (`density_the_hjb_step_reads`), whatever time the solver
    evaluates the source at. ``v_t`` is the value function at the level whose time is nearest to ``t``: t_n in HJB-FDM,
    HJB-GFDM and the weak form, and the later end of each substep in HJB-SL, t_{n+1} where there is one.

    ``dt`` is an argument because `GraphMFGSolver` carries its own. ``binding`` is the coupling cost's, from the
    HJB solver the source is for, and ``reader`` the name a refusal gives (`coupling_binding_for`).
    """
    out: dict[str, NDArray] = {}
    fields = hjb_source_fields(problem)
    needs_v = "source_term_hjb" in fields or "nonlocal_operator" in fields
    v_t = _get_time_slice(u_current, t, dt) if needs_v else None
    needs_m = "source_term_hjb" in fields or "coupling_cost" in fields
    m_t = density_the_hjb_step_reads(m_current, hjb_step) if needs_m else None
    if "source_term_hjb" in fields:

        def source(at: NDArray) -> NDArray:
            return _call_problem_source(problem, "source_term_hjb", t=t, x=at, m=m_t, v=v_t)

        reads = bound_attribute(problem, "source_term_hjb", SOURCE_TERM_SLOTS, role="source_term_hjb").passes
        out["source"] = _at_the_points(problem, x, source, reads_an_iterate=not {"m", "v"}.isdisjoint(reads))
    if "coupling_cost" in fields:
        bound = coupling_binding_for(problem, binding, reader)
        out["coupling"] = _coupling_part(bound.energy, bound.nodes, m_t, x, t)
    if "nonlocal_operator" in fields:
        out["nonlocal"] = _at_the_points(problem, x, lambda at: problem.nonlocal_operator @ v_t, reads_an_iterate=True)
    return out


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


class ComposedHJBSource:
    """The HJB source a problem declares, composed for a solver (`compose_hjb_source`).

    Called at ``(t, x)`` in HJB step ``hjb_step`` it is the sum of its parts, in the one order every consumer sums
    them in. The step is required: a time does not say which step reads the source, and the density is the step's
    (`density_the_hjb_step_reads`). `parts` is the same parts by the problem's field names, read through the same
    function (`_problem_hjb_source_terms`), so that a reader which meets a non-finite sum can name the part that made
    it.
    """

    _FIELDS: ClassVar[dict[str, str]] = {
        "source": "source_term_hjb",
        "coupling": "coupling_cost",
        "nonlocal": "nonlocal_operator",
    }

    def __init__(
        self,
        problem: MFGProblem,
        m_current: NDArray,
        u_current: NDArray,
        binding: CouplingBinding | None,
        reader: str | None,
    ) -> None:
        self._problem, self._m, self._u, self._binding, self._reader = problem, m_current, u_current, binding, reader

    def parts(self, t: float, x: Any, *, hjb_step: int) -> dict[str, NDArray]:
        """The parts at ``(t, x)`` in step ``hjb_step``, by the problem's field name: ``source_term_hjb``,
        ``coupling_cost``, ``nonlocal_operator``, those the problem declares. ``x`` as a call reads it:
        `evaluate_solver_source` calls a closure the library composed with the solver's own x."""
        raw = _problem_hjb_source_terms(
            self._problem, self._m, self._u, t, x, self._problem.dt, self._binding, self._reader, hjb_step=hjb_step
        )
        return {self._FIELDS[key]: value for key, value in raw.items()}

    def __call__(self, t: float, x: NDArray, *, hjb_step: int) -> NDArray:
        parts = _problem_hjb_source_terms(
            self._problem, self._m, self._u, t, x, self._problem.dt, self._binding, self._reader, hjb_step=hjb_step
        )
        terms = list(parts.values())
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
