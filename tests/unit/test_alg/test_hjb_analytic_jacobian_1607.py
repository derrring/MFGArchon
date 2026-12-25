"""Issue #1607: the analytic inner-Newton Jacobian for HJBFDMSolver, the NumPy default since #1884.

`compute_hjb_jacobian` has two paths: the batch one, with the O(Nx) chain-rule Jacobian, and the per-point one, whose
O(Nx^2) Jacobian is a finite difference of the Hamiltonian. The batch path is the default, and is the one the
multi-population solves use; ``analytic_jacobian=False`` takes the per-point path.

Pinned invariants:
  1. The default (``analytic_jacobian=None``) is the batch path (#1884).
  2. The flag actually ROUTES: only ``analytic_jacobian=False`` reads H one node at a time. This discriminates the flag
     being a silent no-op -- the equivalence test below cannot (both paths agree, so a dead flag
     still "agrees"). Reverting the gate in hjb_fdm.py to ignore self._analytic_jacobian makes THIS
     test fail while leaving the equivalence test green.
  3. The solver computes on NumPy and refuses any other backend (#2844).
  4. The batch path converges to the SAME fixed point as the per-point path (to tolerance): the default's
     speed must not buy a different solution.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model, backends
from mfgarchon.alg.numerical.coupling import FixedPointIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _tiny_problem(Nx: int = 13, Nt: int = 6) -> MFGProblem:
    """A 1D LQ-MFG small enough that even the O(Nx^2) FD-Jacobian path solves in a few seconds."""
    ham = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: 0.05 * m,
        coupling_dm=lambda m: 0.05,
    )
    return MFGProblem(
        model=Model(hamiltonian=ham, volatility=0.2),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[Nx], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(
            u_terminal=lambda x: (x[0] - 0.5) ** 2,
            m_initial=lambda x: np.exp(-20 * (x[0] - 0.5) ** 2),
            T=0.5,
        ),
        Nt=Nt,
    )


def _per_point_reads(monkeypatch, **options) -> dict[str, float]:
    """How often an assembly reads H at a single node, ``problem.H()``, per call and node of one Picard sweep: 1 in a
    per-point residual, and at least 2, a difference, in a per-point Jacobian."""
    import mfgarchon.alg.numerical.hjb_solvers.base_hjb as base_hjb

    reads = {"compute_hjb_residual": 0, "compute_hjb_jacobian": 0}
    calls = dict(reads)
    inside: list[str] = []

    def _counted(name, original):
        def _call(*args, **kwargs):
            calls[name] += 1
            inside.append(name)
            try:
                return original(*args, **kwargs)
            finally:
                inside.pop()

        return _call

    read_at_a_node = MFGProblem.H

    def _read(self, *args, **kwargs):
        if inside:
            reads[inside[-1]] += 1
        return read_at_a_node(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(MFGProblem, "H", _read)
        for name in reads:
            patch.setattr(base_hjb, name, _counted(name, getattr(base_hjb, name)))
        p = _tiny_problem()
        FixedPointIterator(p, HJBFDMSolver(p, **options), FPFDMSolver(p)).solve(
            max_iterations=1, tolerance=1e-6, verbose=False
        )
    assert all(calls.values()), "the sweep must assemble the residual and the Jacobian"
    return {name: reads[name] / (calls[name] * p.geometry.get_grid_shape()[0]) for name in reads}


def test_the_default_is_the_batch_path(monkeypatch):
    """#1884: the default takes the batch path, with the analytic Jacobian."""
    assert _per_point_reads(monkeypatch) == {"compute_hjb_residual": 0, "compute_hjb_jacobian": 0}


def test_analytic_jacobian_chooses_the_path(monkeypatch):
    """The flag must actually ROUTE the solve, down to both assemblies.

    DISCRIMINATING (the reason this test exists): the equivalence test below passes even if the flag is
    a silent no-op, because a dead flag leaves both solvers on one path -> they trivially "agree." A
    no-op is the likelier regression than a wrong-operator wiring."""
    on = _per_point_reads(monkeypatch, analytic_jacobian=True)
    off = _per_point_reads(monkeypatch, analytic_jacobian=False)
    assert on == {"compute_hjb_residual": 0, "compute_hjb_jacobian": 0}
    assert off["compute_hjb_residual"] == 1.0
    assert off["compute_hjb_jacobian"] >= 2.0


@pytest.mark.parametrize("name", ["torch", "jax", "another"])
def test_a_backend_the_solver_does_not_compute_on_is_refused(monkeypatch, name):
    """#2844: with "torch", 1-D tensors gave wrong values with no error on every grid but a Dirichlet one, and in 2-D the
    option had no effect. No backend is made for the two known names, so neither package has to be installed."""
    monkeypatch.setitem(backends._BACKENDS, "another", type("AnotherBackend", (), {}))
    with pytest.raises(NotImplementedError, match=f"backend='{name}'"):
        HJBFDMSolver(_tiny_problem(), backend=name)


def test_analytic_jacobian_matches_fd_solution():
    """The analytic Jacobian (the NumPy default) must reach the SAME fixed point as the FD Jacobian (both
    solve the identical residual; only the Newton Jacobian approximation differs, so they share the
    root). Guards the numerics (invariant 4), NOT the flag wiring -- a silent no-op also passes this
    (both run FD -> trivially agree); the routing test above pins the wiring. (Observed on this
    problem at #1884: both converge in 20 iterations, max|dU| 1.3e-15, max|dM| 8.9e-16. At #1607 it was
    7e-8 and 2e-6. The bounds below are generous headroom.)"""
    p_fd, p_an = _tiny_problem(), _tiny_problem()

    res_fd = FixedPointIterator(p_fd, HJBFDMSolver(p_fd, analytic_jacobian=False), FPFDMSolver(p_fd)).solve(
        max_iterations=120, tolerance=1e-6, verbose=False
    )
    res_an = FixedPointIterator(p_an, HJBFDMSolver(p_an, analytic_jacobian=True), FPFDMSolver(p_an)).solve(
        max_iterations=120, tolerance=1e-6, verbose=False
    )

    assert res_fd.converged, "FD baseline must converge on the tiny problem"
    assert res_an.converged, "analytic path must converge on the tiny problem"
    assert np.max(np.abs(res_fd.U - res_an.U)) < 1e-4, "value function diverges between paths"
    assert np.max(np.abs(res_fd.M - res_an.M)) < 1e-3, "density diverges between paths"
