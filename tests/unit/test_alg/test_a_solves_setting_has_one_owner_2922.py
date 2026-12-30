"""Which value a solve reads when a config and an argument may both state it (#2922).

The user's ruling of 2026-12-01: an argument is given when it is not None, and a config's field when the caller set it. A
setting given twice is refused by name, equal or not; one given nowhere takes the route's default; and nothing writes into
the caller's config. The owner is `mfgarchon.config.core.setting_given_once`.
"""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import (
    FictitiousPlayIterator,
    FixedPointIterator,
    NewtonMFGSolver,
    coupled_driver,
    damping_run,
)
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config import DampingPolicy, MFGSolverConfig, PicardConfig
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _problem() -> MFGProblem:
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
            volatility=0.3,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.5 * x[0], T=0.3),
        Nt=5,
    )


class _Stop(BaseException):
    """Ends a solve before its first sweep; no route catches it."""


@pytest.fixture
def driver(monkeypatch):
    """The settings that a route hands `CoupledDriver`, which checks them; the solve ends there."""
    seen: dict = {}
    start, start_damping = coupled_driver.CoupledDriver.__init__, damping_run.DampingRun.__init__

    def record(self, *args, **kwargs):
        seen.update(kwargs)
        start(self, *args, **kwargs)
        raise _Stop

    def record_damping(self, policy, *args, **kwargs):
        seen["damping"] = policy
        start_damping(self, policy, *args, **kwargs)

    monkeypatch.setattr(coupled_driver.CoupledDriver, "__init__", record)
    monkeypatch.setattr(damping_run.DampingRun, "__init__", record_damping)
    return seen


def _run(solve):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_Stop):
            solve()


def _config(**fields) -> MFGSolverConfig:
    return MFGSolverConfig(picard=PicardConfig(**fields))


def _iterator(cls, **kw):
    problem = _problem()
    return cls(problem, HJBFDMSolver(problem), FPFDMSolver(problem), **kw)


#: Each route that takes a config, and each place it takes one.
ROUTES = {
    "problem.solve": lambda config, **kw: _problem().solve(config=config, **kw),
    "FixedPoint, passed": lambda config, **kw: _iterator(FixedPointIterator).solve(config=config, **kw),
    "FixedPoint, held": lambda config, **kw: _iterator(FixedPointIterator, config=config).solve(**kw),
    "FictitiousPlay, passed": lambda config, **kw: _iterator(FictitiousPlayIterator).solve(config=config, **kw),
    "FictitiousPlay, held": lambda config, **kw: _iterator(FictitiousPlayIterator, config=config).solve(**kw),
}


@pytest.mark.parametrize("route", ROUTES)
def test_a_setting_is_read_from_where_it_is_given(driver, route):
    """The config's tolerance and the argument's budget apply together, and the config is as it was (#3032)."""
    config = _config(tolerance=1e-14)
    before = (config.model_dump(), set(config.picard.model_fields_set))
    _run(lambda: ROUTES[route](config, max_iterations=2, verbose=False))
    assert (driver["budget"], driver["tolerance"]) == (2, 1e-14)
    assert (config.model_dump(), set(config.picard.model_fields_set)) == before


@pytest.mark.parametrize(
    ("name", "in_config", "given"),
    [
        ("max_iterations", 7, 2),
        ("max_iterations", 100, 2),  # the field's default, set
        ("tolerance", 1e-3, 1e-3),
        ("absolute_tolerance", 1e-8, 1e-9),
        ("verbose", False, False),
    ],
)
@pytest.mark.parametrize("route", ROUTES)
def test_a_setting_given_twice_is_refused(route, name, in_config, given):
    with pytest.raises(ValueError, match=f"{name} is given more than once"):
        ROUTES[route](_config(**{name: in_config}), **{name: given})


def test_a_config_held_and_another_passed_are_two_statements(driver):
    """The same object held and passed states its settings once."""
    with pytest.raises(ValueError, match="max_iterations is given more than once"):
        _iterator(FixedPointIterator, config=_config(max_iterations=7)).solve(config=_config(max_iterations=3))
    _run(lambda: _iterator(FixedPointIterator, config=_config(tolerance=1e-14)).solve(config=_config(max_iterations=3)))
    assert (driver["budget"], driver["tolerance"]) == (3, 1e-14)
    config = _config(max_iterations=7)
    _run(lambda: _iterator(FixedPointIterator, config=config).solve(config=config))
    assert driver["budget"] == 7


def test_the_defaults_of_problem_solve(driver):
    """The settings docs/user/CONVENTIONS.md and the docstring of `MFGProblem.solve` state."""
    _run(lambda: _problem().solve())
    read = [driver[name] for name in ("budget", "tolerance", "absolute_tolerance", "verbose", "damping")]
    assert read == [100, 1e-6, None, True, DampingPolicy.aitken(0.5)]


def test_a_value_assigned_into_a_config_is_checked_where_it_is_read():
    """The config's classes do not check an assignment."""
    config = MFGSolverConfig()
    config.picard.tolerance = -5.0
    with pytest.raises(ValueError, match="tolerance"):
        _problem().solve(config=config)


@pytest.mark.parametrize("tolerance", [0.0, np.inf, np.nan])
@pytest.mark.parametrize("route", ["Driver", "Newton", "Graph", "RegimeSwitching", "MultiPopulation"])
def test_a_tolerance_is_a_finite_positive_bound(route, tolerance):
    """inf would call the first sweep converged, and NaN and 0 no sweep."""
    problems = [_problem(), _problem()]
    pairs = [HJBFDMSolver(p) for p in problems], [FPFDMSolver(p) for p in problems]
    adjacency, idle = AdjacencyCoupling(1.0 - np.eye(2)), RegimeSwitchingConfig(transition_matrix=np.zeros((2, 2)))
    multi = MultiPopulationProblem(populations=problems, population_names=["a", "b"])
    solve = {
        "Driver": lambda: _iterator(FixedPointIterator).solve(tolerance=tolerance),
        "Newton": lambda: _iterator(NewtonMFGSolver).solve(tolerance=tolerance),
        "Graph": lambda: GraphMFGSolver(problems, adjacency, *pairs, tolerance=tolerance),
        "RegimeSwitching": lambda: RegimeSwitchingIterator(problems, idle, *pairs, tolerance=tolerance),
        "MultiPopulation": lambda: MultiPopulationIterator(multi, *pairs).solve(tolerance=tolerance),
    }[route]
    with pytest.raises(ValueError, match="tolerance"):
        solve()


def test_a_config_loaded_from_its_record_is_the_config():
    """`model_dump(exclude_unset=True)` holds a field assigned into a section that the constructor was not given, which
    pydantic alone leaves out, so that the solve ran at the default budget (#3118)."""
    config = _config(tolerance=1e-7)
    config.picard.max_iterations = 4
    config.backend.type = "numpy"
    record = {"picard": {"tolerance": 1e-7, "max_iterations": 4}, "backend": {"type": "numpy"}}
    assert config.model_dump(exclude_unset=True) == record
    loaded = [
        MFGSolverConfig.model_validate(config.model_dump(exclude_unset=True, mode="json")),
        MFGSolverConfig.model_validate_json(config.model_dump_json(exclude_unset=True)),
    ]
    for again in loaded:
        assert again.model_dump() == config.model_dump()
        for section in MFGSolverConfig.model_fields:
            assert getattr(again, section).model_fields_set == getattr(config, section).model_fields_set, section
