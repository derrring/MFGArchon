"""HJBFDMSolver computes on NumPy and refuses any other backend by name (#2844)."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model, backends
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _tiny_problem(Nx: int = 13, Nt: int = 6) -> MFGProblem:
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


@pytest.mark.parametrize("name", ["torch", "jax", "another"])
def test_a_backend_the_solver_does_not_compute_on_is_refused(monkeypatch, name):
    """#2844: with "torch", 1-D tensors gave wrong values with no error on every grid but a Dirichlet one, and in 2-D the
    option had no effect. No backend is made for the two known names, so neither package has to be installed."""
    monkeypatch.setitem(backends._BACKENDS, "another", type("AnotherBackend", (), {}))
    with pytest.raises(NotImplementedError, match=f"backend='{name}'"):
        HJBFDMSolver(_tiny_problem(), backend=name)
