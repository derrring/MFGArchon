"""A coupled solve with sources converges to a manufactured periodic pair, in u and in m.

The pair, on [0, 1] with k = 2 pi, where a, b and c are numbers:

    u*(t, x) = b exp(-t) sin(k x)
    m*(t, x) = 1 + a exp(-t) cos(k x)
    f(m)     = c m

Its two sources make it the exact solution of the coupled system: ``S_HJB = -d_t u* + H(x, m*, grad u*) - D Lap u*`` and
``S_FP = d_t m* + div(alpha* m*) - D Lap m*``, with ``D = sigma^2 / 2`` and ``alpha* = H.optimal_control(grad u*)``. The
HJB equation contains the density, and the FP equation the gradient of u.

A wrong diffusion, drift or coupling may still reach a fixed point and keep the mass. It does not converge to this pair.
"""

from __future__ import annotations

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FixedPointIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.utils.manufactured import ManufacturedPair, check_pair, fp_source, hjb_source

K = 2.0 * np.pi
SIGMA, A, B, C, T = 0.25, 0.2, 0.15, 0.3, 0.2

PAIR = ManufacturedPair(
    u=lambda t, x: B * np.exp(-t) * np.sin(K * x[0]),
    u_t=lambda t, x: -B * np.exp(-t) * np.sin(K * x[0]),
    grad_u=lambda t, x: (B * K * np.exp(-t) * np.cos(K * x[0]))[..., None],
    hess_u=lambda t, x: (-B * K**2 * np.exp(-t) * np.sin(K * x[0]))[..., None, None],
    m=lambda t, x: 1.0 + A * np.exp(-t) * np.cos(K * x[0]),
    m_t=lambda t, x: -A * np.exp(-t) * np.cos(K * x[0]),
    grad_m=lambda t, x: (-A * K * np.exp(-t) * np.sin(K * x[0]))[..., None],
    hess_m=lambda t, x: (-A * K**2 * np.exp(-t) * np.cos(K * x[0]))[..., None, None],
    name="a periodic pair",
)


def _hamiltonian() -> SeparableHamiltonian:
    return SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: C * m, coupling_dm=lambda m: C
    )


def _solved(nx: int) -> tuple[np.ndarray, np.ndarray]:
    """u at t = 0 and m at t = T, on ``nx`` nodes."""
    # Not the problem's own Hamiltonian: an error of that one must not reach the sources, which would make the pair the
    # exact solution of the wrong equation.
    of_hjb, of_fp = hjb_source(PAIR, _hamiltonian(), SIGMA), fp_source(PAIR, _hamiltonian(), SIGMA)
    problem = MFGProblem(
        model=Model(hamiltonian=_hamiltonian(), volatility=SIGMA),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[nx], periodic_dims=(0,)),
        conditions=Conditions(m_initial=lambda x: PAIR.m(0.0, x), u_terminal=lambda x: PAIR.u(T, x), T=T),
        Nt=4 * (nx - 1),
        source_term_hjb=lambda t, x: of_hjb(t, np.atleast_1d(x[0]).reshape(-1, 1)),
        source_term_fp=lambda t, x: of_fp(t, np.atleast_1d(x[0]).reshape(-1, 1)),
    )
    solver = FixedPointIterator(
        problem, hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem), damping=DampingPolicy.constant(1.0)
    )
    result = solver.solve(max_iterations=200, tolerance=1e-6, verbose=False)
    assert result.converged
    return result.U[0], result.M[-1]


def test_a_coupled_solve_with_sources_converges_to_the_exact_pair():
    """Upwind is of first order in the steps, which are halved together. So twice the fine solution less the coarse one is
    of second order, and its error shows a wrong coefficient that the error of either solution would hide."""
    (u, m), (u_fine, m_fine) = _solved(11), _solved(21)
    x = (np.linspace(0.0, 1.0, 11),)
    of_u = np.sqrt(np.mean((2.0 * u_fine[::2] - u - PAIR.u(0.0, x)) ** 2))
    of_m = np.sqrt(np.mean((2.0 * m_fine[::2] - m - PAIR.m(T, x)) ** 2))
    assert of_u < 2e-3, (of_u, of_m)
    assert of_m < 1.2e-2, (of_u, of_m)


def test_the_pairs_derivatives_are_its_own():
    """Against finite differences, since the sources take them on trust."""
    check_pair(PAIR, 0.12, np.linspace(0.05, 0.95, 61).reshape(-1, 1))
