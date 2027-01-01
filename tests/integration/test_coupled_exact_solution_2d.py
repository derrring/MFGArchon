r"""The coupled solve of each scheme in two dimensions, against an exact solution.

With ``D = sigma^2 / 2`` and ``H = |p|^2 / 2`` the change of variables of Cole and Hopf, ``u = -2 D log(phi)`` and
``m = phi psi``, turns the pair into two heat equations, ``phi`` backward and ``psi`` forward in time. Sums of cosines
solve both between walls that let nothing through. The running cost ``kappa m - kappa m*(t, x)`` is zero at the solution
``m = m*`` and nowhere else, so the solve has to find the density that its own coupling asks for. No source term enters,
which not every scheme takes.
"""

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

T, SIGMA, KAPPA = 0.3, 0.6, 2.0
D = SIGMA**2 / 2
#: The cosines of phi at T and of psi at 0, beside the constant 1: {(j, k): amplitude}. No symmetry between the axes.
PHI = {(1, 0): 0.5, (0, 2): 0.3, (1, 1): 0.15}
PSI = {(1, 0): -0.4, (0, 1): 0.3, (1, 1): 0.2}


def _rate(mode):
    return D * np.pi**2 * (mode[0] ** 2 + mode[1] ** 2)


#: The integral of phi psi over the unit square, which does not depend on the time.
MASS = 1 + sum(
    PHI[mode] * PSI[mode] * np.exp(-_rate(mode) * T) / 2 ** np.count_nonzero(mode) for mode in PHI.keys() & PSI.keys()
)


def _heat(elapsed, x, start):
    return 1 + sum(
        amplitude * np.exp(-_rate(mode) * elapsed) * np.cos(mode[0] * np.pi * x[0]) * np.cos(mode[1] * np.pi * x[1])
        for mode, amplitude in start.items()
    )


def _value(t, x):
    return -2 * D * np.log(_heat(T - t, x, PHI))


def _density(t, x):
    return _heat(T - t, x, PHI) * _heat(t, x, PSI) / MASS


def _errors(scheme, nodes, steps):
    """The largest errors of u and m over all nodes and times, each over the range of its exact field."""
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                QuadraticControlCost(control_cost=1.0),
                coupling=lambda m: KAPPA * m,
                coupling_dm=lambda m: KAPPA,
                potential=lambda t, x: -KAPPA * _density(t, x),
            ),
            volatility=SIGMA,
        ),
        domain=TensorProductGrid(
            bounds=[(0.0, 1.0)] * 2, Nx_points=[nodes] * 2, boundary_conditions=no_flux_bc(dimension=2)
        ),
        conditions=Conditions(m_initial=lambda x: _density(0.0, x), u_terminal=lambda x: _value(T, x), T=T),
        Nt=steps,
    )
    result = problem.solve(scheme=scheme, max_iterations=60, tolerance=1e-6, verbose=False)
    assert result.converged
    x = np.meshgrid(*[np.linspace(0.0, 1.0, nodes)] * 2, indexing="ij")
    times = np.linspace(0.0, T, steps + 1)
    exact = [np.array([field(t, x) for t in times]) for field in (_value, _density)]
    return np.array([np.abs(got - e).max() / np.ptp(e) for got, e in zip((result.U, result.M), exact, strict=True)])


@pytest.mark.parametrize("scheme", ["fdm_upwind", "fdm_centered", "sl_linear", "fvm_muscl"])
def test_the_coupled_solve_tends_to_the_exact_solution(scheme):
    """Half the step in space and in time halves a first-order error. A wrong coefficient leaves an error that stays."""
    coarse, fine = _errors(scheme, 7, 5), _errors(scheme, 13, 10)
    assert (fine < 0.65 * coarse).all(), (coarse, fine)
    assert (fine < 0.15).all(), fine
