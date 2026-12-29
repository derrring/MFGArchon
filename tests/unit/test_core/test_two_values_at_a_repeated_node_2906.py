"""#2906, #2336: the two ends of a periodic axis are one point. An array with two values there is refused where the problem
is built or a solver is called, and a function where a solve reads it. Without the refusal the solve uses one of the two
values, or both, and reports convergence."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.coupling_costs import PotentialCost
from mfgarchon.core.hamiltonian import HamiltonianBase, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import ObstacleConstraint
from mfgarchon.types.callable_protocols import TwoValuesAtOnePointError
from mfgarchon.utils.validation import ValidationError

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

N, NT = 9, 4
X = np.linspace(0.0, 1.0, N)


def _build(
    d=1, length=1.0, m_initial=None, u_terminal=None, volatility=0.3, kind=None, hamiltonian=None, cost=None, **given
):
    return MFGProblem(
        model=Model(
            hamiltonian=hamiltonian or SeparableHamiltonian(QuadraticControlCost(1.0)),
            coupling_cost=cost,
            volatility=volatility,
            **({} if kind is None else {"volatility_kind": kind}),
        ),
        domain=TensorProductGrid(bounds=[(0.0, length)] * d, Nx_points=[N] * d, periodic_dims=tuple(range(d))),
        conditions=Conditions(
            m_initial=m_initial or (lambda x: 1.0 + 0.0 * x[0]), u_terminal=u_terminal or (lambda x: 0.0 * x[0]), T=0.4
        ),
        Nt=NT,
        **given,
    )


#: Each array that the check reads, as (the name it is refused under, the problem that holds f there).
INPUTS = [
    ("u_terminal", lambda f: _build(u_terminal=lambda x: f(x[0]))),
    ("m_initial", lambda f: _build(d=2, m_initial=lambda x: 1.0 + 0.5 * f(x[0]))),
    ("m_initial", lambda f: _build(d=2, m_initial=lambda x: 1e-12 * (1.0 + 0.5 * f(x[0])))),
    ("volatility", lambda f: _build(volatility=0.3 + 0.1 * f(X), kind="field")),
    ("volatility", lambda f: _build(volatility=np.array([0.3 + 0.1 * n * f(X) for n in range(NT + 1)]), kind="field")),
    (
        "volatility",
        lambda f: _build(d=2, volatility=np.array([[np.diag([0.3, 0.3 + 0.1 * v]) for v in f(X)]] * N), kind="tensor"),
    ),
]


def _wave(x):
    return np.sin(2 * np.pi * np.asarray(x))


def _single_precision(x):
    return np.sin(np.asarray(2 * np.pi * np.asarray(x) - 0.4, dtype=np.float32))


def _zero(x):
    z = 2 * np.pi * np.asarray(x) - 1.6
    return np.sin(z) ** 2 + np.cos(z) ** 2 - 1.0


def _indicator(x):
    return np.abs(np.asarray(x) - 0.5) < 0.2


def test_an_array_with_two_values_at_a_repeated_node_is_refused_by_name():
    """Each array holds x where a function of x modulo the period belongs. The control gives each a wave whose two values
    differ by rounding, in double precision and in single, and ``u_terminal`` a value that is zero up to the rounding of its
    terms: of size 1 on a short box, and of size L^2/T on a long one."""
    for name, build in INPUTS:
        with pytest.raises(ValidationError, match=rf"\({name}\)"):
            build(lambda x: np.asarray(x) * 1.0)
    for f in (_wave, _single_precision):
        assert f(0.0) != f(1.0)
        for _, build in INPUTS:
            build(f)
    assert _zero(0.0) != _zero(1.0)
    _build(length=1e-3, u_terminal=lambda x: _zero(x[0] / 1e-3))
    _build(length=1e5, u_terminal=lambda x: 1e10 * _zero(x[0] / 1e5))


STILL, FLAT = np.zeros((NT + 1, N)), np.ones((NT + 1, N))


def _two_waves(t, x):
    """Their difference is zero at t = 0.2 and 0.4 up to rounding, and of size 1 between."""
    return np.cos(2 * np.pi * (np.asarray(x) - 5.0 * t) + 0.7) - np.cos(2 * np.pi * np.asarray(x) + 0.7)


def _solve(problem):
    problem.solve(max_iterations=1)


def _with_a_potential(f):
    return SeparableHamiltonian(QuadraticControlCost(1.0), potential=lambda t, x: f(x[1]))


class _OwnHamiltonian(HamiltonianBase):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def __call__(self, t, x, p, m):
        return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) - self.f(x[0])

    def dp(self, t, x, p, m):
        return np.asarray(p)

    def dm(self, t, x, p, m):
        return 0.0 * np.asarray(m)


#: Each function that is read on the whole grid, as (the name it is refused under, a solve that reads f there).
FUNCTIONS = [
    ("potential", lambda f: _solve(_build(d=2, hamiltonian=_with_a_potential(f)))),
    ("PotentialCost", lambda f: _solve(_build(cost=PotentialCost(lambda x: f(x[0]))))),
    ("state_penalty", lambda f: _solve(_build(state_penalty=lambda x: 2.0 + f(x[0])))),
    ("source_term_hjb", lambda f: _solve(_build(source_term_hjb=lambda t, x: f(x[0])))),
    ("volatility", lambda f: _solve(_build(volatility=lambda t, x: 0.3 + 0.1 * f(x[0])))),
]

#: Each array that a solver is handed.
HANDED = [
    ("M_initial", lambda f: FPFDMSolver(_build()).solve_fp_system(1.0 + 0.5 * f(X), potential_field=STILL)),
    ("U_terminal", lambda f: HJBFDMSolver(_build()).solve_hjb_system(FLAT, f(X), STILL)),
    (
        "volatility",
        lambda f: HJBFDMSolver(_build()).solve_hjb_system(
            FLAT, 0.0 * X, STILL, volatility=0.3 + 0.1 * f(X), volatility_kind="field"
        ),
    ),
]


def _under_an_obstacle(f):
    """A source pushes u down onto the obstacle at every node."""
    HJBFDMSolver(_build(), constraint=ObstacleConstraint(-0.1 + 0.05 * f(X), constraint_type="lower")).solve_hjb_system(
        FLAT, 0.0 * X, STILL, source_term=lambda t, x: -10.0 + 0.0 * x[0]
    )


#: Each function that also reads the solution, whose two values at the ends can then differ.
OF_THE_SOLUTION = [
    ("source_term_fp", lambda f: _solve(_build(source_term_fp=lambda t, x, m: 0.1 * f(x[0]) * m))),
    ("_OwnHamiltonian", lambda f: _solve(_build(hamiltonian=_OwnHamiltonian(f)))),
]


@pytest.mark.filterwarnings("error:.*gives two values at one point")
def test_what_a_solve_reads_with_two_values_at_a_repeated_node_is_named():
    """Refused, or, for a function that also reads the solution, warned of where it reads equal values of it. The control
    gives each door a wave whose two values differ by rounding and an indicator, whose values are booleans, and a
    solve of each equation a function that is zero at one time, up to the rounding of its terms."""
    for doors, named in (
        (FUNCTIONS, lambda name: pytest.raises(TwoValuesAtOnePointError, match=rf"\b{name}\b")),
        (HANDED, lambda name: pytest.raises(ValidationError, match=rf"\b{name}\b")),
        ([("ObstacleConstraint", _under_an_obstacle)], lambda name: pytest.raises(ValueError, match=name)),
        (OF_THE_SOLUTION, lambda name: pytest.warns(UserWarning, match=f"{name}.*gives two values at one point")),
    ):
        for name, solve in doors:
            for f in (lambda x: np.asarray(x) * 1.0, lambda x: np.asarray(x) > 0.5):
                with named(name):
                    solve(f)
            for f in (_wave, _single_precision, _indicator):
                solve(f)
    with pytest.raises(TwoValuesAtOnePointError, match="source_term_hjb"):  # At one time only
        _solve(_build(source_term_hjb=lambda t, x: x[0] * (abs(t - 0.2) < 0.01)))
    dict(HANDED)["U_terminal"](_zero)
    assert _two_waves(0.4, 0.0) != _two_waves(0.4, 1.0)
    _solve(_build(source_term_hjb=lambda t, x: _two_waves(t, x[0])))
    _solve(_build(source_term_fp=lambda t, x: 0.1 * _two_waves(t, x[0])))
