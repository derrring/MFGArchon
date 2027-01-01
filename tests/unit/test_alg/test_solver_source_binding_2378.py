"""A solver's `source_term(t, x)` is evaluated through its binding (#2375 ruling 8, #2378 phase 5 part 3c).

The order was always (t, x), so ruling 8 did not reorder it and unnamed parameters can only mean
that order. What the binding adds is the refusal: a source written (x, t) used to receive time as
space without an error.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.types.callable_protocols import evaluate_solver_source

_X = np.linspace(0.0, 1.0, 5)


@pytest.mark.parametrize(
    "source",
    [lambda t, x: t + x[0], lambda x, t: t + x[0]],
    ids=["named", "in either order"],
)
def test_a_time_first_source_is_evaluated_at_t_and_x(source):
    np.testing.assert_array_equal(evaluate_solver_source(source, t=0.5, x=_X, dimension=1), 0.5 + _X)


def test_the_variational_lagrangian_callables_are_bound_time_first():
    """`VariationalMFGComponents`' Lagrangian and its derivatives read (t, x, v, m) by name."""
    from mfgarchon.types.callable_protocols import VARIATIONAL_LAGRANGIAN_SLOTS, bind_user_callable

    bound = bind_user_callable(lambda t, x, v, m: (t, x[0], v, m), VARIATIONAL_LAGRANGIAN_SLOTS, role="lagrangian_func")
    assert bound(t=1, x=(2,), v=3, m=4) == (1, 2, 3, 4)


def _plain(t, x):
    return t + x


def _wrapper(*a, **k):
    return _plain(*a, **k)


def test_remembering_a_binding_keeps_no_solve_s_arrays_alive():
    """#2406 review: the couplers build a closure per Picard iteration that captures that iteration's
    arrays. A cache holding the callable kept all of them alive after the solve; the binding plan is
    now remembered weakly, so a closure and its arrays go when the solve drops them."""
    import gc
    import weakref

    def closure_over(k):
        captured = np.full(1000, float(k))

        def source(t, x):
            return captured[0] * 0.0 + t + 0.0 * x[0]

        return source, weakref.ref(captured)

    alive = []
    for k in range(5):
        source, ref = closure_over(k)
        evaluate_solver_source(source, t=0.5, x=_X, dimension=1)
        alive.append(ref)
        del source
    gc.collect()
    assert [ref() is None for ref in alive] == [True] * 5


@pytest.mark.parametrize(
    ("solver", "field"),
    [
        (HJBFDMSolver, {"source_term_hjb": lambda t, x, v, m: 1.0 + 0.0 * x[0]}),
        (HJBFDMSolver, {"nonlocal_operator": np.eye(5)}),
        (FPFDMSolver, {"source_term_fp": lambda t, x: 1.0 + 0.0 * x[0]}),
    ],
)
def test_a_solve_on_its_own_refuses_the_source_it_does_not_apply(solver, field):
    """`solver.solve()` hands its step no source, so it would solve the problem without the one declared (#2666)."""
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
            volatility=0.3,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[5], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: x[0], T=0.2),
        Nt=4,
        **field,
    )
    with pytest.raises(NotImplementedError, match=next(iter(field))):
        solver(problem).solve()
