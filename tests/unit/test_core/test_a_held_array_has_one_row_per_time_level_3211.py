"""An array with a time axis that a problem holds has one row per time level, Nt + 1, of that problem's horizon (#3211,
#3230), and one over its domain's points is for those points (#3235).

Class 1: each case here was taken without an error and read for another problem. A field of 17 levels on 8 steps was
read as sigma(t/2), and so was one of 9 levels given for T = 1 and rebuilt at T = 2; a noise path of 21 values on 10
steps was read as theta(t/2), and one of 6 was continued by its last value. A field sampled on [0, 1] and rebuilt on
[0, 2] was read as sigma(x/2), and a jump operator and a source built from a kernel matrix or an energy at the nodes of
[0, 1] were applied on [0, 2].
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source, create_nonlocal_source
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core import MFGComponents
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.stochastic import OrnsteinUhlenbeckProcess, StochasticMFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.operators.integro_diff import GaussianJumps, LevyIntegroDiffOperator
from mfgarchon.utils.functional_calculus import FiniteDifferenceFunctionalDerivative
from mfgarchon.utils.validation import ValidationError

NX, NT = 11, 8


def _grid(end=1.0):
    return TensorProductGrid(bounds=[(0.0, end)], Nx_points=[NX], boundary_conditions=no_flux_bc(dimension=1))


def _hamiltonian():
    return SeparableHamiltonian(QuadraticControlCost(control_cost=1.0))


def _field(levels):
    return np.repeat(np.linspace(0.2, 0.8, levels)[:, None], NX, axis=1)


def _conditions(T=1.0):
    """A density of mass 1 on [0, 1] and on [0, 2]: a hat over [0, 0.8], whose corners are nodes of both grids."""
    return Conditions(
        m_initial=lambda x: 2.5 * np.maximum(1 - abs(x[0] - 0.4) / 0.4, 0), u_terminal=lambda x: 0.0 * x[0], T=T
    )


def _problem(Nt=NT, held_at_points=None, **volatility):
    model = Model(hamiltonian=_hamiltonian(), **(volatility or {"volatility": 0.3}))
    return MFGProblem(model=model, domain=_grid(), conditions=_conditions(), Nt=Nt, **(held_at_points or {}))


def _with_a_field(levels, Nt=NT):
    return _problem(Nt, volatility=_field(levels), volatility_kind="field")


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


def _moved(**given):
    """A problem on [0, 1] that holds ``given`` at its nodes, rebuilt on [0, 2] with as many."""
    problem = _problem(**given) if "volatility" in given else _problem(held_at_points=given)
    return problem.with_domain(_grid(2.0))


X, WEIGHTS = np.linspace(0.0, 1.0, NX), _grid().measure_weights().ravel()
_JUMPS = LevyIntegroDiffOperator(X, GaussianJumps(mu=0.1, sigma=0.1))
_KERNEL = np.exp(-((X[:, None] - 0.3) ** 2 + (X[None] - 0.3) ** 2) / 0.1)
_FD = FiniteDifferenceFunctionalDerivative(epsilon=1e-4)


def _energy(m):
    return float(np.sum(WEIGHTS * np.sin(3 * X) * m))


#: By door: the input the refusal names, then what the array was given for and what it is read for (levels, horizons, or
#: nothing for points, whose refusal prints none), then the read
DOORS = {
    "the constructor": [(("volatility", 17, 9), lambda: _with_a_field(17))],
    "a rebuild": [
        (("volatility", 17, 9), lambda: _with_a_field(17, Nt=16).solve(Nt=NT)),
        (("volatility", 1, 2), lambda: _with_a_field(9).with_conditions(_conditions(T=2.0))),
        (("volatility",), lambda: _moved(volatility=0.2 + 0.4 * X, volatility_kind="field")),
        (("nonlocal_operator",), lambda: _moved(nonlocal_operator=_JUMPS)),
        (("source_term_hjb",), lambda: _moved(source_term_hjb=create_nonlocal_source(_KERNEL, WEIGHTS))),
        (("source_term_hjb",), lambda: _moved(source_term_hjb=create_lions_source(_energy, _FD, weights=WEIGHTS))),
    ],
    "an HJB override": [(("volatility", 17, 9), lambda: _override(HJBFDMSolver))],
    "an FP override": [(("volatility", 17, 9), lambda: _override(FPFDMSolver))],
    "a noise path too long": [(("noise_path", 21, 11), lambda: _conditional(21))],
    "a noise path too short": [(("noise_path", 6, 11), lambda: _conditional(6))],
}


@pytest.mark.parametrize("door", list(DOORS))
def test_an_array_given_for_other_levels_or_points_is_refused(door):
    for tokens, read in DOORS[door]:
        with pytest.raises(ValidationError, match=".*".join(rf"\b{token}\b" for token in tokens)):
            read()
