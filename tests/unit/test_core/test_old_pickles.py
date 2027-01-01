"""A problem that an earlier layout pickled loads, and is the one that was saved (#3088; ruling of 2026-12-11).

One is a file written at 8be0c154. The others are today's state with what a later change added taken out and what it
replaced put back.
"""

from __future__ import annotations

import copy
import pickle
import sys
import types
from pathlib import Path

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.coupling_costs import PotentialCost
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import _BOUNDARY_CONDITIONS_AS_BUILT
from mfgarchon.core.model import _COMPOSED_BY_A_PROBLEM
from mfgarchon.geometry import Hyperrectangle, TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

pytestmark = pytest.mark.filterwarnings("ignore")

WRITTEN_AT_8BE0C154 = Path(__file__).resolve().parent / "fixtures" / "problem_pickled_at_8be0c154_3028.pickle"
ITS_MODULE = "tests.unit.test_core.test_a_problems_derived_state_has_one_owner_3028"


# The file names these three by the module they were in
def m0(x):
    return np.exp(-8 * (np.asarray(x[0], dtype=float) - 0.4) ** 2)


def g(x):
    return 0.3 * (np.asarray(x[0], dtype=float) - 0.5) ** 2


def V(t, x):
    return 0.4 * np.asarray(x[0], dtype=float)


def wall(x):
    return (np.asarray(x[0], dtype=float) < 0.15).astype(float)


def H():
    return SeparableHamiltonian(QuadraticControlCost(1.0), potential=V)


def grid(bounds=(0.0, 1.0)):
    return TensorProductGrid(bounds=[bounds], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))


def problem(**given):
    components = MFGComponents(m_initial=m0, u_terminal=g, hamiltonian=H())
    inputs = {"geometry": grid(), "components": components, "volatility": 0.3, "T": 0.5, "Nt": 10, **given}
    return MFGProblem(**inputs)


def solved(problem, **given):
    result = problem.solve(max_iterations=2, tolerance=1e-6, verbose=False, **given)
    return np.concatenate([np.ravel(result.U), np.ravel(result.M)])


def loaded(state):
    made = MFGProblem.__new__(MFGProblem)
    made.__setstate__(state)
    return made


def before_the_problem_held_its_operators(state):
    """They were in the components' private slots, and nothing marked them as derived."""
    derived = vars(loaded(dict(state)))
    components = copy.copy(state["components"])
    for slot, own in (("_hamiltonian_class", "_hamiltonian"), ("_lagrangian_class", "_lagrangian")):
        operator = copy.copy(derived[own])
        vars(operator).pop(_COMPOSED_BY_A_PROBLEM, None)
        f = vars(operator)["_potential"]
        if isinstance(f, types.FunctionType):
            vars(operator)["_potential"] = types.FunctionType(
                f.__code__, f.__globals__, f.__name__, f.__defaults__, f.__closure__
            )
        vars(components)[slot] = operator
    return {**state, "components": components}


def before_a_volatility_had_a_kind(state):
    state["volatility_field"] = state.pop("_volatility")
    del state["_volatility_kind"]
    return {**state, "sigma": 9.0}


def before_a_problem_had_a_geometry(state):
    return {**state, "geometry": None, "xmin": -0.5, "xmax": 1.0, "Nx": 20}


def before_a_problem_had_a_geometry_by_axes(state):
    return {**state, "geometry": None, "xmin": [-0.5], "xmax": [1.0], "Nx": [20]}


@pytest.mark.parametrize(
    ("earlier", "given"),
    [
        (before_the_problem_held_its_operators, {}),
        (before_the_problem_held_its_operators, {"state_penalty": wall, "state_penalty_scale": 5.0}),
        (before_a_volatility_had_a_kind, {}),
        (before_a_volatility_had_a_kind, {"volatility": np.linspace(0.2, 0.4, 21), "volatility_kind": "field"}),
        (before_a_problem_had_a_geometry, {"geometry": grid((-0.5, 1.0))}),
        (before_a_problem_had_a_geometry_by_axes, {"geometry": grid((-0.5, 1.0))}),
    ],
)
def test_a_problem_of_an_earlier_layout_solves_as_it_was_saved(earlier, given):
    """It is a built problem as well, and what it composed with its wall is its own, not another problem's input."""
    now = problem(**given)
    then = loaded(earlier(now.__getstate__()))
    np.testing.assert_array_equal(solved(then), solved(now))
    assert then.volatility_kind == now.volatility_kind
    with pytest.raises(NotImplementedError, match=r"\bT\b"):
        then.T = 0.6
    with pytest.raises(NotImplementedError, match="u_terminal"):
        then.components.u_terminal = m0
    if "state_penalty" in given:
        with pytest.raises(ValueError, match="hamiltonian="):
            Model(hamiltonian=then.hamiltonian_class)


def test_a_problem_of_the_models_form_loads_from_an_earlier_layout():
    """Its components were plain ones, which another problem took, without the model's coupling cost; and it held no
    record of the boundary conditions that it was built with, which a rebuild compares."""
    now = MFGProblem(
        model=Model(hamiltonian=H(), volatility=0.3, coupling_cost=PotentialCost(g)),
        domain=grid(),
        conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5),
        Nt=10,
        state_penalty=wall,
        state_penalty_scale=5.0,
    )
    state = now.__getstate__()
    state["components"] = copy.copy(state["components"])
    state["components"].__class__ = MFGComponents
    del state[_BOUNDARY_CONDITIONS_AS_BUILT]
    then = loaded(state)
    np.testing.assert_array_equal(solved(then, Nt=8), solved(now, Nt=8))
    with pytest.raises(ValueError, match=r"MFGProblem\(components="):
        problem(components=then.components)
    then.components.boundary_conditions = no_flux_bc(dimension=1)
    with pytest.raises(NotImplementedError, match=r"components\.boundary_conditions"):
        then.solve(Nt=8)


def test_an_implicit_domain_of_an_earlier_layout_keeps_its_number_of_points():
    """Its volume gave the number, and its problem's arrays have that length; the domain held it under this name."""
    domain = Hyperrectangle(np.array([[0.0, 31.4]]))
    vars(domain)["_num_spatial_points_cached"] = 314
    assert pickle.loads(pickle.dumps(domain)).num_spatial_points == 314


def test_the_file_that_was_written_at_8be0c154_loads(monkeypatch):
    monkeypatch.setitem(sys.modules, ITS_MODULE, sys.modules[__name__])
    then = pickle.loads(WRITTEN_AT_8BE0C154.read_bytes())
    # The file holds numbers that another machine computed.
    np.testing.assert_allclose(solved(then), solved(problem()), rtol=1e-12, atol=0)
