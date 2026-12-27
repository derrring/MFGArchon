"""An array with a time axis that a problem holds has one row per time level, Nt + 1 (#3211).

Class 1: each row here returned an answer of another problem without an error. A field of 17 levels on 8 steps was
read as sigma(t/2), and a noise path of 21 values on 10 steps as theta(t/2); one of 6 was continued by its last value.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core import MFGComponents
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.stochastic import OrnsteinUhlenbeckProcess, StochasticMFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.validation import ValidationError

NX, NT = 11, 8


def _grid():
    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[NX], boundary_conditions=no_flux_bc(dimension=1))


def _hamiltonian():
    return SeparableHamiltonian(QuadraticControlCost(control_cost=1.0))


def _field(levels):
    return np.repeat(np.linspace(0.2, 0.8, levels)[:, None], NX, axis=1)


def _problem(Nt=NT, **volatility):
    return MFGProblem(
        model=Model(hamiltonian=_hamiltonian(), **(volatility or {"volatility": 0.3})),
        domain=_grid(),
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0 * x[0], T=1.0),
        Nt=Nt,
    )


def _override(solver):
    problem = _problem()
    u, m = np.asarray(problem.u_terminal), np.asarray(problem.m_initial)
    levels = np.repeat(u[None], NT + 1, axis=0)
    kwargs = {"volatility": _field(17), "volatility_kind": "field"}
    if solver is HJBFDMSolver:
        return solver(problem).solve_hjb_system(np.repeat(m[None], NT + 1, axis=0), u, levels, **kwargs)
    return solver(problem).solve_fp_system(m, potential_field=levels, **kwargs)


def _conditional(values):
    components = MFGComponents(
        hamiltonian=_hamiltonian(), m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0 * x[0]
    )
    problem = StochasticMFGProblem(
        geometry=_grid(),
        T=1.0,
        Nt=10,
        volatility=0.3,
        noise_process=OrnsteinUhlenbeckProcess(kappa=1.0, mu=0.0, sigma=0.2),
        conditional_hamiltonian=lambda x, p, m, theta: 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) - theta * x[0],
        components=components,
    )
    return problem.create_conditional_problem(np.linspace(0.0, 1.0, values))


DOORS = {
    "the constructor": ("volatility", 17, 9, lambda: _problem(volatility=_field(17), volatility_kind="field")),
    "solve(Nt=)": (
        "volatility",
        17,
        9,
        lambda: _problem(16, volatility=_field(17), volatility_kind="field").solve(Nt=NT),
    ),
    "an HJB override": ("volatility", 17, 9, lambda: _override(HJBFDMSolver)),
    "an FP override": ("volatility", 17, 9, lambda: _override(FPFDMSolver)),
    "a noise path too long": ("noise_path", 21, 11, lambda: _conditional(21)),
    "a noise path too short": ("noise_path", 6, 11, lambda: _conditional(6)),
}


@pytest.mark.parametrize("door", list(DOORS))
def test_an_array_with_another_number_of_time_levels_is_refused(door):
    name, given, levels, read = DOORS[door]
    with pytest.raises(ValidationError, match=rf"\b{name}\b.*\b{given}\b.*\b{levels}\b"):
        read()
