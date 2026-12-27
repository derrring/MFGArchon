#!/usr/bin/env python3
"""The 1-D and n-D HJB-FDM specializations read the same density in step n: ``M[n + 1]`` (#2557).

The two paths are distinct code, ``base_hjb.solve_hjb_system_backward`` (1-D) and ``HJBFDMSolver._solve_hjb_nd``
(n-D), and distinct discretizations, whose values agree only at O(h). A comparison of values therefore cannot see an
O(dt) difference of level between them, so this pins the level at the seam.

Method. The density's level k is the constant k + 1. Each path's per-step solve is spied, and the level it is handed
when solving U^n recorded: the 1-D path through ``base_hjb.solve_hjb_timestep_newton`` (its third positional argument,
with ``t_idx_n`` naming the step), the n-D path through ``solver._solve_single_timestep``.
"""

import warnings

import pytest

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, base_hjb
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

N = 6
T = 0.2
SIGMA = 0.1


def _components() -> MFGComponents:
    """Separable LQ Hamiltonian with a linear running cost f(m) = m, so the density enters the HJB
    and the coupling time index is observable. Dimension-agnostic (sums over spatial dimensions)."""
    return MFGComponents(
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0),
            coupling=lambda m: m,
            coupling_dm=lambda m: 1.0,
        ),
    )


def _problem_1d(Nt: int) -> MFGProblem:
    geom = TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[N + 1],
        boundary_conditions=no_flux_bc(dimension=1),
    )
    return MFGProblem(geometry=geom, components=_components(), T=T, Nt=Nt, volatility=SIGMA)


def _problem_2d(Nt: int) -> MFGProblem:
    geom = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[N + 1, N + 1],
        boundary_conditions=no_flux_bc(dimension=2),
    )
    return MFGProblem(geometry=geom, components=_components(), T=T, Nt=Nt, volatility=SIGMA)


class TestHJBFDMCouplingIndexCrossPath:
    """The 1D and nD HJB-FDM paths read the density of the step, and agree."""

    @pytest.mark.parametrize("Nt", [5, 7])
    def test_1d_and_nd_read_the_density_of_the_step(self, monkeypatch, Nt):
        p1 = _problem_1d(Nt)
        p2 = _problem_2d(Nt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s1 = HJBFDMSolver(p1, solver_type="newton")
            s2 = HJBFDMSolver(p2, solver_type="fixed_point")

        # Density with strictly distinct, identifiable time slices: M[k] is the constant (k+1).
        shape_nd = s2.shape
        m1 = np.stack([np.full(N + 1, float(k + 1)) for k in range(Nt + 1)])
        m2 = np.stack([np.full(shape_nd, float(k + 1)) for k in range(Nt + 1)])
        u_terminal_1d = np.zeros(N + 1)
        u_terminal_nd = np.zeros(shape_nd)

        # --- 1D path: spy the module-level per-timestep solver. Positional args are
        # (U_{n+1}, U_n_prev, M_n_prev_picard, problem, ...); t_idx_n names the step being solved. ---
        captured_1d: list[tuple[int, float]] = []
        orig_1d = base_hjb.solve_hjb_timestep_newton

        def spy_1d(*args, **kwargs):
            captured_1d.append((kwargs.get("t_idx_n"), float(np.asarray(args[2]).flat[0])))
            return orig_1d(*args, **kwargs)

        monkeypatch.setattr(base_hjb, "solve_hjb_timestep_newton", spy_1d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s1.solve_hjb_system(m1, u_terminal_1d, U_coupling_prev=np.zeros((Nt + 1, N + 1)))

        # --- nD path: wrap the per-timestep solve; record the coupling slice in backward order. ---
        captured_nd: list[float] = []
        orig_nd = s2._solve_single_timestep

        def spy_nd(u_next, m_coupling, u_guess, volatility_at_n, volatility_tensor_at_n, **kw):
            captured_nd.append(float(np.asarray(m_coupling).flat[0]))
            return orig_nd(u_next, m_coupling, u_guess, volatility_at_n, volatility_tensor_at_n, **kw)

        monkeypatch.setattr(s2, "_solve_single_timestep", spy_nd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s2.solve_hjb_system(m2, u_terminal_nd, U_coupling_prev=np.zeros((Nt + 1, *shape_nd)))

        # The backward loop solves U^n for n = Nt-1, ..., 0, and step n reads M[n + 1], whose constant value is
        # n + 2. So both paths must produce [Nt + 1, Nt, ..., 2].
        expected = [float(m1[n + 1, 0]) for n in range(Nt - 1, -1, -1)]
        assert expected == [float(n + 2) for n in range(Nt - 1, -1, -1)]

        # (i) 1D per-call invariant: solving U^{t_idx} reads M[t_idx + 1].
        for t_idx, m_value in captured_1d:
            assert m_value == float(m1[t_idx + 1, 0]), (
                f"1D HJB-FDM read M[{int(m_value) - 1}] (value {m_value}) in step {t_idx}, not M[{t_idx + 1}]."
            )

        sequence_1d = [m_value for _, m_value in captured_1d]
        assert sequence_1d == expected, f"1D sequence of levels {sequence_1d} != M[n + 1] {expected}."
        assert captured_nd == expected, f"nD HJB-FDM sequence of levels {captured_nd} != M[n + 1] {expected}."

        # (ii) the two specializations read the same level.
        assert sequence_1d == captured_nd, (
            f"1D and nD HJB-FDM disagree on the level they read: 1D {sequence_1d} vs nD {captured_nd}."
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
