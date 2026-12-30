"""RegimeSwitchingIterator: the exchange between the regimes (#973). `test_outer_iteration.py` has its loop.

With the generator Q, regime k's value function takes `sum_j Q[k, j] u^j` and its density `sum_j Q[j, k] m^j`. The
outflow `Q[k, k] m^k` is an integrating factor of the FP solve, `m^k = exp(-q_k t) n^k` with `q_k = -Q[k, k]` (#1681),
which holds under homogeneous boundary data only.
"""

from __future__ import annotations

import logging
import warnings

import pytest

import numpy as np
from scipy.linalg import expm

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, dirichlet_bc, no_flux_bc

Q = np.array([[-0.5, 0.5], [1.5, -1.5]])
FAST = np.array([[-8.0, 8.0], [1.0, -1.0]])


@pytest.fixture(autouse=True)
def _quiet():
    """The fixtures are coarse, and their masses are not 1."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            yield
        finally:
            logging.disable(logging.NOTSET)


def _problem(u_terminal=0.0, mass=1.0, *, T=1.0, nt=10, bc=None, **sources):
    """A uniform density, a flat terminal cost and no coupling cost."""
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: 0.0 * m),
            volatility=0.3,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[5], boundary_conditions=bc or no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: mass + 0.0 * x[0], u_terminal=lambda x: u_terminal + 0.0 * x[0], T=T),
        Nt=nt,
        **sources,
    )


def _iterator(problems, generator=Q, fp_bc=None, **kw):
    fps = [FPFDMSolver(p) if fp_bc is None else FPFDMSolver(p, boundary_conditions=fp_bc) for p in problems]
    config = RegimeSwitchingConfig(transition_matrix=generator)
    return RegimeSwitchingIterator(
        problems, config, [HJBFDMSolver(p) for p in problems], fps, max_iterations=200, tolerance=1e-9, **kw
    )


@pytest.mark.parametrize("scheme", ["gauss_seidel", "jacobi"])
def test_flat_data_follow_the_markov_chain(scheme):
    """Nothing varies in x, so u(t) = expm(Q (T - t)) g + c (T - t) and m(t) = m(0) expm(Q t), each to first order in dt,
    with an HJB source c in every regime. Mutants: Q transposed, or a sign turned, in either equation; one regime's
    exchange, or the source, in place of the sum."""
    generator = np.array([[-0.9, 0.5, 0.4], [1.0, -1.5, 0.5], [0.2, 0.6, -0.8]])
    g, m0, c = np.array([2.0, 1.0, -1.0]), np.array([1.0, 0.4, 0.7]), 3.0
    source = {"source_term_hjb": lambda x, m, v, t: np.full(np.shape(m), c)}
    errors = []
    for nt in (10, 20):
        problems = [_problem(*data, nt=nt, **source) for data in zip(g, m0, strict=True)]
        undamped = DampingPolicy.constant(1.0)
        result = _iterator(problems, generator, update_scheme=scheme, damping=undamped).solve()
        assert result.converged
        t = np.linspace(0.0, 1.0, nt + 1)
        u = np.array([expm(generator * (1.0 - s)) @ g + c * (1.0 - s) for s in t]).T
        m = np.array([m0 @ expm(generator * s) for s in t]).T
        errors.append([np.abs(result.U - u[..., None]).max(), np.abs(result.M - m[..., None]).max()])
    assert np.max(errors[1]) < 0.06
    np.testing.assert_allclose(np.divide(*errors), 2.0, atol=0.2)


def test_a_regimes_fp_source_is_scaled_by_the_integrating_factor():
    """FP-FDM takes its source at the new time, and no mass crosses the walls, so each step of regime k's mass is

        M^k_{n+1} = exp(-q_k dt) M^k_n + dt (sum_{j != k} Q[j, k] M^j_{n+1} + c_k).

    Mutants: the source left outside the factor; one regime's source given to both."""
    c = (5.0, 3.0)
    problems = [_problem(source_term_fp=lambda x, m, v, t, value=value: np.full(np.shape(m), value)) for value in c]
    result = _iterator(problems).solve()
    assert result.converged
    mass, dt = np.array([p.geometry.integrate(m) for p, m in zip(problems, result.M, strict=True)]), problems[0].dt
    for k, j in ((0, 1), (1, 0)):
        stepped = np.exp(Q[k, k] * dt) * mass[k, :-1] + dt * (Q[j, k] * mass[j, 1:] + c[k])
        np.testing.assert_allclose(mass[k, 1:], stepped, rtol=1e-7)


def test_a_horizon_the_factor_cannot_span_is_refused():
    """exp(q_k T) = exp(80) leaves no digit of the density. The solve asks again, since the generator is the caller's
    array and may have been filled since."""
    problems = [_problem(T=10.0, nt=100) for _ in range(2)]
    with pytest.raises(ValueError, match="q_k=8"):
        _iterator(problems, FAST)
    generator = np.zeros((2, 2))
    iterator = _iterator(problems, generator)
    generator[:] = FAST
    with pytest.raises(ValueError, match="q_k=8"):
        iterator.solve()


def _on_a_segment():
    right = BCSegment(name="right", bc_type=BCType.DIRICHLET, value=0.2, boundary="x_max")
    return BoundaryConditions(
        dimension=1, segments=[right], default_bc=BCType.DIRICHLET, default_value=0.0, domain_bounds=[[0.0, 1.0]]
    )


def _by_default():
    left = BCSegment(name="left", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_min")
    return BoundaryConditions(
        dimension=1, segments=[left], default_bc=BCType.DIRICHLET, default_value=0.2, domain_bounds=[[0.0, 1.0]]
    )


@pytest.mark.parametrize("make", [_on_a_segment, _by_default])
def test_boundary_data_of_the_fp_solve_are_refused(make):
    """m = 0.2 on the wall would come back as 0.2 exp(-q_k t). The solve asks again, since a solver's condition may have
    been assigned since."""
    problems = [_problem(), _problem()]
    with pytest.raises(ValueError, match=r"\[0\.2\]"):
        _iterator(problems, fp_bc=make())
    iterator = _iterator(problems)
    for fp in iterator._fp:
        fp.boundary_conditions = make()
    with pytest.raises(ValueError, match=r"\[0\.2\]"):
        iterator.solve()


def test_a_dirichlet_wall_of_the_problem_is_no_boundary_data_of_the_fp_solve():
    """It is an exit: its value is u's, and the density is absorbed there (#2525)."""
    wall = dirichlet_bc(dimension=1, value=0.2)
    result = _iterator([_problem(0.2, bc=wall), _problem(0.2, bc=wall)]).solve()
    assert result.converged
    assert np.all(result.M[:, 1:, [0, -1]] == 0.0)
