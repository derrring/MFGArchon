"""The semi-Lagrangian pair's ``cfl_target`` goes from the HJB half to the FP half (#2448).

``create_paired_solvers`` reads it from ``hjb_config`` and hands it to the FP half, and each half's sub-step schedule
reads it.
"""

from __future__ import annotations

import math

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.factory import create_paired_solvers
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.types import NumericalScheme


def _problem():
    """The model/domain/conditions form, and a density whose grid-measure mass is exactly 1.

    Both matter to the warnings ratchet: the legacy ``MFGProblem(geometry=, components=)``
    form emits a PendingDeprecationWarning (#2184), and an unnormalised ``m_initial`` emits the #1887
    "mass is not 1" UserWarning. A new test should not be the thing that teaches either.
    """
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
            volatility=0.3,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(
            u_terminal=lambda x: np.squeeze(0.5 * (np.asarray(x[0]) - 0.5) ** 2),
            m_initial=lambda x: 1.0,  # uniform on [0, 1]: grid-measure mass is exactly 1
            T=0.1,
        ),
        Nt=4,
    )


class TestAnExplicitlySetFieldReachesTheSolver:
    @pytest.mark.parametrize("value", [0.5, 1.0, 1.5])
    def test_the_sl_cfl_number_asked_for_reaches_both_halves(self, value):
        """The HJB half's ``cfl_target`` is handed to the FP half by the pair factory, and both sub-step schedules read
        it (#2448). Above 1 is accepted, with the solvers' warning (#2458)."""
        hjb, fp = create_paired_solvers(_problem(), NumericalScheme.SL_LINEAR, hjb_config={"cfl_target": value})
        target = value
        assert hjb.cfl_target == fp.cfl_target == target
        # And both schedules read it, not only the attribute.
        x = np.linspace(0.0, 1.0, 21)
        cfl, n_hjb, _ = hjb._compute_cfl_and_substeps(10.0 * x, hjb.dt, np.ones(21), 0.0)
        assert cfl > 1
        assert n_hjb == math.ceil(cfl / target)
        assert fp._substeps(2.0)[0] == math.ceil(2.0 / target)
