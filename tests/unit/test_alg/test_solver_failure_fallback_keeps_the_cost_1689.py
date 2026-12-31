"""A failed inner solve does not return a value missing part of the cost (#1689 member 4).

The semi-Lagrangian n-D DPP step minimises dt * L(x, alpha, m, t) + U_next(x + alpha dt) per node with L-BFGS-B,
started at alpha = 0. For a non-smooth L that is the kink, and the line search often ends with ``success=False``.
The step then used U_next(x): the cost at alpha = 0 without its running cost. A constant potential V, which must
shift U by exactly V * (T - t), shifted it by less -- by between -0.0037 and 0.372 against 1.0 at V = 2 on this
fixture. The step now evaluates the cost of the control the minimiser returns, whatever `success` says.
"""

from __future__ import annotations

import warnings

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.hjb_solvers import HJBSemiLagrangianSolver
from mfgarchon.core.hamiltonian import L1ControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

N, NT, T = 11, 5, 0.5


def _solve(potential: float, monkeypatch=None, failures: list | None = None) -> np.ndarray:
    import mfgarchon.alg.numerical.hjb_solvers.hjb_semi_lagrangian as sl

    if monkeypatch is not None:
        real = sl.minimize

        def counting(fun, x0, *args, **kwargs):
            result = real(fun, x0, *args, **kwargs)
            failures.append(not result.success)
            if not result.success:
                # On a failed exit scipy's result.fun need not be the cost at result.x, so the step must not read it.
                result.fun = result.fun + 1.0
            return result

        monkeypatch.setattr(sl, "minimize", counting)
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[N, N], boundary_conditions=no_flux_bc(dimension=2)
    )
    hamiltonian = SeparableHamiltonian(
        control_cost=L1ControlCost(lambda_=1.0), potential=lambda t, x: potential * np.ones(np.shape(x[0]))
    )
    problem = MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=0.15),
        domain=grid,
        conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=T),
        Nt=NT,
    )
    x, y = np.meshgrid(*grid.coordinates, indexing="ij")
    terminal = (x - 0.5) ** 2 + (y - 0.3) ** 2
    density = np.ones((NT + 1, N, N))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(HJBSemiLagrangianSolver(problem).solve_hjb_system(density, terminal, np.zeros_like(density)))


def test_a_constant_potential_shifts_the_value_by_v_times_t(monkeypatch):
    failures: list[bool] = []
    shifted = _solve(2.0, monkeypatch, failures)
    assert any(failures), "the fixture no longer reaches a failed minimisation; the pin would pass vacuously"
    monkeypatch.undo()
    shift = shifted[0] - _solve(0.0)[0]
    assert np.max(np.abs(shift - 2.0 * T)) < 1e-9, (shift.min(), shift.max())
