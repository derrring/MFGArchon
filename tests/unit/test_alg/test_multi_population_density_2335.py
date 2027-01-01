"""Which density a Hamiltonian's terms read in a solve of several populations (#2335).

`m` is the population's own density, and a `coupling=` or `congestion_factor=` that declares `cross_density` is handed
one row per population. The doors that read them are the HJB residual, its Jacobian and the FP velocity.
"""

from __future__ import annotations

import functools
import logging
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FixedPointIterator
from mfgarchon.alg.numerical.coupling.fixed_point_utils import compute_fp_velocity_field
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPFVMSolver, FPSLSolver
from mfgarchon.alg.numerical.gfdm_components import TaylorLeastSquares
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver
from mfgarchon.core.hamiltonian import (
    CongestionHamiltonian,
    HamiltonianBase,
    HEvalState,
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
)
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.types.callable_protocols import FrozenSlotError

N, NT = 21, 10
NODES = np.linspace(0.0, 1.0, N)
COST = QuadraticControlCost(control_cost=1.0)
CENTRES = (0.25, 0.75)


@pytest.fixture(autouse=True)
def _quiet():
    """The solves stop early, and the library says so."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            yield
        finally:
            logging.disable(logging.NOTSET)


def _problem(hamiltonian, centre=0.4, length=1.0):
    mass = np.trapezoid(0.2 + np.exp(-40 * (NODES - centre) ** 2), NODES)
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=0.3),
        domain=TensorProductGrid(bounds=[(0.0, length)], Nx_points=[N], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(
            m_initial=lambda x: (0.2 + np.exp(-40 * (x[0] - centre) ** 2)) / mass,
            u_terminal=lambda x: 0.5 * (x[0] - 0.5) ** 2,
            T=0.4,
        ),
        Nt=NT,
    )


def _solve(hamiltonians, centres=CENTRES, hjb=HJBFDMSolver, fp=FPFDMSolver, lengths=(1.0, 1.0)):
    """Each population's (U, M) after four sweeps: the tolerance is not met."""
    problems = [_problem(h, c, L) for h, c, L in zip(hamiltonians, centres, lengths, strict=False)]
    multi = MultiPopulationProblem(populations=problems, population_names=[f"p{k}" for k in range(len(problems))])
    iterator = MultiPopulationIterator(multi, [hjb(p) for p in problems], [fp(p) for p in problems])
    result = iterator.solve(max_iterations=4, tolerance=1e-14)
    return list(zip(result.U, result.M, strict=True))


def _separable(coupling):
    return SeparableHamiltonian(COST, coupling=coupling)


def _congested(factor):
    return CongestionHamiltonian(COST, congestion_factor=factor, potential=lambda x: 0.5 * x[0])


@pytest.mark.parametrize(
    "make",
    [
        lambda: _separable(lambda m: m),
        lambda: SeparableHamiltonian(L1ControlCost(lambda_=1.0), coupling=lambda m: m),
        lambda: _congested(lambda m: 1.0 + 0.5 * m),
    ],
    ids=["separable", "separable, L1 cost", "congestion"],
)
def test_populations_whose_terms_read_m_alone_do_not_interact(make):
    """Mutant: population 0's density handed to every population as m."""
    for centre, together in zip(CENTRES, _solve([make(), make()]), strict=True):
        ((U, M),) = _solve([make()], [centre])
        np.testing.assert_array_equal(together[0], U)
        np.testing.assert_array_equal(together[1], M)


@pytest.mark.parametrize("fp", [FPFDMSolver, FPFVMSolver])
@pytest.mark.parametrize("term", ["coupling", "congestion_factor"])
def test_a_term_that_reads_the_other_population_reads_its_row(term, fp):
    """The other density written as its row and as the sum of the rows less m, which no order of the rows changes.
    Mutant: the rows in another order at one door."""

    def make(other):
        def read(m, cross_density):
            return 1.0 + 0.5 * m + 0.8 * other(m, cross_density)

        return _separable(read) if term == "coupling" else _congested(read)

    def row(k):  # a problem's own checks hand one row
        return lambda m, rows: rows[k] if len(rows) == 2 else 0.0 * m

    by_row = _solve([make(row(1)), make(row(0))], fp=fp)
    by_sum = _solve([make(lambda m, rows: rows.sum(axis=0) - m)] * 2, fp=fp)
    alone = _solve([make(lambda m, rows: 0.0 * m)] * 2, fp=fp)
    for (U, M), (U_sum, M_sum), (_, M_alone) in zip(by_row, by_sum, alone, strict=True):
        np.testing.assert_allclose(U, U_sum, rtol=0, atol=1e-12)
        np.testing.assert_allclose(M, M_sum, rtol=0, atol=1e-12)
        assert np.abs(M - M_alone).max() > 1e-3


def test_the_fp_velocity_reads_each_density_at_the_faces():
    """A face lies between two nodes, and a linear density's value there is the mean of theirs, which no node holds."""
    seen = []

    def factor(m, cross_density):
        if np.size(m) == N - 1:
            seen.append((np.array(m, dtype=float), np.array(cross_density, dtype=float)))
        return 1.0 + 0.0 * np.asarray(m)

    hamiltonian = _congested(factor)
    problem = _problem(hamiltonian)
    faces = 0.5 * (NODES[:-1] + NODES[1:])
    U = np.outer(np.linspace(1.0, 0.5, NT + 1), 0.7 * NODES + 0.4 * NODES**2)
    M, other = np.tile(0.3 + 2.0 * NODES, (NT + 1, 1)), np.tile(1.2 - 0.5 * NODES, (NT + 1, 1))
    seen.clear()
    compute_fp_velocity_field(problem, U, M, hamiltonian, cross_density=np.concatenate([M, other], axis=-1))
    assert seen
    for m, rows in seen:
        np.testing.assert_allclose(m, 0.3 + 2.0 * faces, rtol=0, atol=1e-13)
        np.testing.assert_allclose(rows, [0.3 + 2.0 * faces, 1.2 - 0.5 * faces], rtol=0, atol=1e-13)


@pytest.mark.parametrize("term", ["coupling", "congestion_factor"])
def test_with_one_population_a_term_that_declares_the_slot_reads_the_own_row(term):
    """H, its derivatives and the FP velocity read as for the term written for one population."""

    def make(value, slope):
        if term == "coupling":
            return SeparableHamiltonian(COST, coupling=value, coupling_dm=slope)
        return CongestionHamiltonian(COST, congestion_factor=value, congestion_factor_dm=slope)

    def total(cross_density):
        return np.asarray(cross_density).sum(axis=0)

    declaring = make(
        lambda m, cross_density: 1.0 + total(cross_density) ** 2, lambda m, cross_density: 2.0 * total(cross_density)
    )
    plain = make(lambda m: 1.0 + m**2, lambda m: 2.0 * m)
    x, p, m = (np.linspace(0.0, 1.0, 4),), np.linspace(-1.0, 1.0, 4).reshape(-1, 1), np.array([0.5, 0.9, 1.3, 1.7])
    for name in ("__call__", "dp", "dm"):
        read = [getattr(h, name)(t=0.0, x=x, p=p, m=m) for h in (declaring, plain)]
        np.testing.assert_array_equal(*read, err_msg=name)
    U = np.outer(np.linspace(1.0, 0.5, NT + 1), 0.7 * NODES + 0.4 * NODES**2)
    M = np.outer(np.linspace(1.0, 1.5, NT + 1), 0.2 + NODES**2)
    np.testing.assert_array_equal(*[compute_fp_velocity_field(_problem(h), U, M, h) for h in (declaring, plain)])


class _OwnCall(SeparableHamiltonian):
    """H = p^2 / 2 - m over a base whose coupling is 0.5 m."""

    def __call__(self, t, x, p, m):
        return 0.5 * np.sum(np.asarray(p, dtype=float) ** 2, axis=-1) - np.asarray(m, dtype=float)


class _OwnCallAndDp(CongestionHamiltonian):
    """The congestion factor 1 + m over a base whose factor is 1 + 0.5 m. The library's `optimal_control` is -dp."""

    def __call__(self, t, x, p, m):
        return 0.5 * np.sum(np.asarray(p, dtype=float) ** 2, axis=-1) / (1.0 + np.asarray(m, dtype=float))

    def dp(self, t, x, p, m):
        p, crowd = np.asarray(p, dtype=float), 1.0 + np.asarray(m, dtype=float)
        return p / crowd[:, np.newaxis] if p.ndim == 2 else p / crowd


@pytest.mark.parametrize("populations", [1, 2])
@pytest.mark.parametrize(
    ("own", "library"),
    [
        (lambda: _OwnCall(COST, coupling=lambda m: 0.5 * m), lambda: _separable(lambda m: m)),
        (
            lambda: _OwnCallAndDp(COST, congestion_factor=lambda m: 1.0 + 0.5 * m),
            lambda: CongestionHamiltonian(COST, congestion_factor=lambda m: 1.0 + m),
        ),
    ],
    ids=["separable", "congestion"],
)
def test_a_method_that_a_subclass_overrides_is_read_at_every_door(own, library, populations):
    """Mutant: a door that reads the library's terms instead of the method."""
    centres = CENTRES[:populations]
    pairs = zip(_solve([own()] * populations, centres), _solve([library()] * populations, centres), strict=True)
    for (U, M), (U_library, M_library) in pairs:
        np.testing.assert_allclose(U, U_library, rtol=0, atol=1e-12)
        np.testing.assert_allclose(M, M_library, rtol=0, atol=1e-12)


def test_a_control_assigned_on_the_instance_is_read_beside_another_population():
    """Mutant: the Hamiltonian taken for the library's by its type alone."""
    hamiltonian = CongestionHamiltonian(COST, congestion_factor=lambda m: 1.0 + 0.5 * m)
    hamiltonian.optimal_control = lambda t, x, p, m: -0.5 * p[:, 0] / (1.0 + m)
    x, m = np.linspace(0.0, 1.0, 4), np.array([0.5, 0.9, 1.3, 1.7])
    state = HEvalState(t=0.0, x=(x,), p=(x - 0.4)[:, None], m=m, cross_density=np.stack([m, m[::-1]]))
    read = hamiltonian.evaluate_optimal_control(state)
    np.testing.assert_allclose(np.ravel(read), -0.5 * (x - 0.4) / (1.0 + m), rtol=1e-14)


# --- Refused, since the solve would read another density ---------------------------------------------------------------


def _crowd(m, cross_density):
    return 1.0 + np.asarray(cross_density).sum(axis=0)


def _assigned_dp():
    hamiltonian = _separable(_crowd)
    hamiltonian.__dict__["dp"] = lambda t, x, p, m: np.asarray(p, dtype=float)  # past the class's write refusal
    return hamiltonian


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda: _OwnCall(COST, coupling=_crowd), "_OwnCall"),
        (lambda: _OwnCallAndDp(COST, congestion_factor=_crowd), "_OwnCallAndDp"),
        (_assigned_dp, r"\['dp'\]"),
    ],
    ids=["separable", "congestion", "assigned on the instance"],
)
def test_a_term_that_declares_the_slot_under_an_overridden_method_is_refused(make, why):
    """The method reads the own density as m, and is handed no rows."""
    with pytest.raises(NotImplementedError, match=why):
        _solve([make(), make()])


@pytest.mark.parametrize("wrap", [lambda f: f, staticmethod], ids=["method", "staticmethod"])
def test_a_family_method_that_declares_the_slot_is_refused(wrap):
    """It is handed no rows, so a default would be read in their place."""
    members = {"__call__": lambda self, t, x, p, m: 0.0, "dp": wrap(lambda *args, cross_density=None: 0.0)}
    with pytest.raises(TypeError, match="declares cross_density"):
        type("Declares", (HamiltonianBase,), members)


def test_a_term_with_the_slot_already_bound_is_refused():
    """The library hands the rows by keyword, which would replace the value bound (#2869)."""
    with pytest.raises(FrozenSlotError, match="cross_density"):
        _separable(functools.partial(_crowd, cross_density=np.zeros((1, 4))))


class _PointOnly(HamiltonianBase):
    def __call__(self, t, x, p, m):
        return 0.5 * float(p[0]) ** 2 - float(m)  # one point only, so a batch call raises


@pytest.mark.parametrize(
    ("hamiltonian", "method"),
    [
        (_PointOnly, "dp"),
        (_PointOnly, "dm"),
        (_PointOnly, "dx"),
        (lambda: _separable(lambda m: m), "dm"),
        (lambda: _congested(lambda m: 1.0 + m), "dm"),
    ],
    ids=["dp", "dm", "dx", "separable dm", "congestion dm"],
)
def test_a_loop_over_the_points_refuses_another_count_of_densities(hamiltonian, method):
    """Two rows of four densities, for four points: the loop would pair the points with the first row."""
    with pytest.raises(ValueError, match="4 points and was handed 8"):
        getattr(hamiltonian(), method)(t=0.0, x=(np.linspace(0.0, 1.0, 4),), p=np.zeros((4, 1)), m=np.ones(8))


def test_populations_whose_nodes_differ_are_refused():
    """As many nodes on [0, 2]: a row would be read at other points."""
    with pytest.raises(ValueError, match="sit on a grid other than population 0's"):
        _solve([_separable(lambda m: m)] * 2, lengths=(1.0, 2.0))


def test_an_hjb_solver_that_is_not_handed_the_rows_is_refused():
    """HJB-GFDM would solve each population with the own density alone (#1071)."""

    def gfdm(problem):
        return HJBGFDMSolver(problem, collocation_points=NODES[:, None], stencil=TaylorLeastSquares(k_neighbors=6))

    with pytest.raises(NotImplementedError, match="1071"):
        _solve([_separable(_crowd)] * 2, hjb=gfdm)


def test_a_drift_that_a_potential_does_not_give_is_refused():
    """FP-SL reads the drift as -grad of a potential over the control cost, and under congestion it is not (#1489)."""
    problem = _problem(_congested(lambda m: 1.0 + m))
    solver = FixedPointIterator(problem, HJBFDMSolver(problem), FPSLSolver(problem))
    with pytest.raises(ValueError, match="Cannot route the value function"):
        solver.solve(max_iterations=1, tolerance=1e-12, verbose=False)
