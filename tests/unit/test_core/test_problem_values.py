"""What a problem makes of the numbers, functions and arrays that it is given: the density and its mass, the terminal
value, the time steps, the volatility and the diffusion, and which boundary conditions are its own.

`volatility` is Sigma and `diffusion` is A = Sigma Sigma^T / 2.
"""

from __future__ import annotations

import re
import types
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source, create_nonlocal_source
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import (
    CongestionHamiltonian,
    DualHamiltonian,
    HamiltonianBase,
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
    SeparableLagrangian,
)
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import Hyperrectangle, TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
from mfgarchon.operators.integro_diff import GaussianJumps, LevyIntegroDiffOperator
from mfgarchon.utils.functional_calculus import FiniteDifferenceFunctionalDerivative
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient
from mfgarchon.utils.validation import ValidationError

pytestmark = pytest.mark.filterwarnings("ignore")

X = np.linspace(0.0, 1.0, 11)
SHAPE = (5, 4)
H = SeparableHamiltonian(QuadraticControlCost(1.0))


def grid(shape=(11,), bounds=None):
    bounds = bounds or [(0.0, 1.0)] * len(shape)
    return TensorProductGrid(bounds=bounds, Nx_points=list(shape), boundary_conditions=no_flux_bc(dimension=len(shape)))


def one(x):
    return np.ones(np.shape(x[0]))


class NoPotential(HamiltonianBase):
    def __call__(self, t, x, p, m):
        return 0.5 * np.sum(np.atleast_1d(p) ** 2, axis=-1)


def components(**given):
    return MFGComponents(**{"hamiltonian": H, "m_initial": one, "u_terminal": lambda x: 0.0, **given})


def by_components(**inputs):
    return MFGProblem(**{"geometry": grid(), "components": components(), "T": 0.4, "Nt": 4, **inputs})


def by_model(Nt=4, domain=None, T=0.4, inputs=None, **volatility):
    return MFGProblem(
        model=Model(hamiltonian=H, **(volatility or {"volatility": 0.3})),
        domain=domain or grid(),
        conditions=Conditions(m_initial=one, u_terminal=lambda x: 0.0, T=T),
        Nt=Nt,
        **(inputs or {}),
    )


# ------------------------------------------------------------------------------------- the density and the terminal value


@pytest.mark.parametrize("dimension", [1, 2, 3, 4])
@pytest.mark.parametrize("form", ["a grid", "its bounds and intervals"])
def test_a_function_is_read_at_the_nodes_and_the_density_is_not_rescaled(form, dimension):
    """The mass of a density that is affine along each axis is exact in the trapezoid's weights."""
    bounds, intervals = [(0.0, 1.0), (0.0, 2.0), (-1.0, 1.0), (0.5, 1.0)][:dimension], [6, 4, 3, 2][:dimension]
    shape = tuple(n + 1 for n in intervals)
    given = {
        "a grid": {"geometry": grid(shape, bounds)},
        "its bounds and intervals": {"geometry": None, "spatial_bounds": bounds, "spatial_discretization": intervals},
    }[form]

    def density(x):
        return np.prod([1.0 + 0.5 * axis for axis in np.broadcast_arrays(*x)], axis=0)

    def terminal(x):
        return sum((k + 1) * axis**2 for k, axis in enumerate(np.broadcast_arrays(*x)))

    problem = by_components(components=components(m_initial=density, u_terminal=terminal), **given)
    nodes = np.meshgrid(*[np.linspace(*ends, n) for ends, n in zip(bounds, shape, strict=True)], indexing="ij")
    np.testing.assert_allclose(problem.m_initial, density(nodes), rtol=1e-15)
    np.testing.assert_allclose(problem.u_terminal, terminal(nodes), rtol=0, atol=1e-14)
    assert problem.spatial_shape == problem.m_initial.shape == shape
    exact = np.prod([(b - a) + 0.25 * (b**2 - a**2) for a, b in bounds])
    assert (problem.initial_mass, problem.initial_mass_measure) == (pytest.approx(exact, rel=1e-14), "grid")


def about_the_mass(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return [str(w.message) for w in caught if "initial density mass" in str(w.message)]


def test_a_mass_that_is_not_one_or_not_known_is_reported():
    """The solve runs with the density as it is."""
    box = Hyperrectangle(np.array([[0.0, 2.0], [0.0, 2.0]]))
    assert about_the_mass(by_components) == []
    (off_one,) = about_the_mass(lambda: by_components(components=components(m_initial=lambda x: 2.0 * one(x))))
    assert re.search(r"\b2\b.*\bgrid\b", off_one)
    (unknown,) = about_the_mass(lambda: by_model(domain=box))
    assert "Hyperrectangle" in unknown


# ------------------------------------------------------------------------------------------------- what is refused at once

FIELD, TENSOR = {"volatility_kind": "field"}, {"volatility_kind": "tensor"}
PLANE = {"geometry": grid(SHAPE)}

REFUSED = {
    "a negative density": (
        ValueError, r"m_initial.*min=-5\.0", {"components": components(m_initial=lambda x: x[0] - 0.5)}
    ),
    "no mass": (ValueError, "m_initial", {"components": components(m_initial=lambda x: 0.0 * x[0])}),
    "no terminal value": (ValidationError, "u_terminal", {"components": components(u_terminal=None)}),
    "T = 0": (ValueError, r"\bT\b", {"T": 0.0}),
    "T < 0": (ValueError, r"\bT\b", {"T": -1.0}),
    "T given twice": (ValueError, "time_domain", {"time_domain": (0.4, 4)}),
    "a grid and bounds": (ValueError, "spatial_bounds", {"spatial_bounds": [(0.0, 1.0)]}),
    "no bounds": (ValueError, "spatial_bounds", {"geometry": None, "spatial_bounds": []}),
    "intervals of another dimension": (
        ValueError, "spatial_discretization",
        {"geometry": None, "spatial_bounds": [(0.0, 1.0)], "spatial_discretization": [4, 4]},
    ),
    "two grids": (NotImplementedError, "fp_geometry", {"geometry": None, "hjb_geometry": grid(), "fp_geometry": grid((21,))}),
    "HJB's grid alone": (ValueError, "fp_geometry", {"geometry": None, "hjb_geometry": grid()}),
    "a third grid": (ValueError, "fp_geometry", {"hjb_geometry": (g := grid()), "fp_geometry": g}),
    "a wall, and a Hamiltonian that holds no potential": (
        NotImplementedError, "NoPotential",
        {"components": components(hamiltonian=NoPotential()), "state_penalty": lambda x: 5.0 * (x[0] > 0.5)},
    ),
    "Sigma and A": (ValueError, "diffusion=, volatility=", {"volatility": 0.5, "diffusion": 0.1}),
    "Sigma < 0": (ValueError, "volatility", {"volatility": -1.0}),
    "Sigma < 0, a 0-d array": (ValueError, "volatility", {"volatility": np.array(-1.0)}),
    "A < 0": (ValueError, "(?i)diffusion", {"diffusion": -0.1}),
    "A < 0 at a node": (ValueError, "(?i)diffusion", {"diffusion": 0.1 - 0.2 * X, **FIELD}),
    "an array with no kind": (ValueError, "volatility_kind", {"volatility": 0.1 + X}),
    "an array A with no kind": (ValueError, "volatility_kind", {"diffusion": 0.1 + X}),
    "a kind for a number": (ValueError, "volatility_kind", {"volatility": 0.3, **FIELD}),
    "another kind": (ValueError, "'diagonal'", {"volatility": 0.1 + X, "volatility_kind": "diagonal"}),
    "a list of 7 values": (ValidationError, r"volatility.*\(7,\)", {"volatility": [0.2] * 7, **FIELD}),
    "a list of 7 values of A": (ValidationError, r"volatility.*\(7,\)", {"diffusion": [0.02] * 7, **FIELD}),
    "a tensor in 1-D": (ValueError, "volatility_kind='tensor'", {"volatility": np.array([[0.3]]), **TENSOR}),
    "a tensor of 3-D in 2-D": (ValueError, r"\(3, 3\)", {**PLANE, "volatility": np.eye(3), **TENSOR}),
    "tensors on another grid": (ValueError, r"\(3, 4, 2, 2\)", {**PLANE, "volatility": np.zeros((3, 4, 2, 2)), **TENSOR}),
    "three noises in 2-D": (ValueError, r"\b3 noise", {**PLANE, "volatility": np.full((2, 3), 0.1), **TENSOR}),
    "three noises at each node": (ValueError, r"\b3 noise", {**PLANE, "volatility": np.full((5, 4, 2, 3), 0.1), **TENSOR}),
}  # fmt: skip


@pytest.mark.parametrize("name", REFUSED)
def test_an_input_that_poses_no_problem_or_two_is_refused(name):
    error, said, inputs = REFUSED[name]
    with pytest.raises(error, match=said):
        by_components(**inputs)


@pytest.mark.parametrize("Nt", [0, -1, True, 1.0])
def test_a_number_of_time_steps_is_a_positive_integer(Nt):
    problem = by_model()
    for door in (by_model, lambda Nt: by_components(Nt=Nt), lambda Nt: problem.solve(Nt=Nt, verbose=False)):
        with pytest.raises(ValueError if type(Nt) is int else TypeError, match=rf"\bNt\b.*{re.escape(repr(Nt))}"):
            door(Nt)


def test_the_horizon_and_its_steps_may_be_given_as_one_pair():
    problem = by_components(T=None, Nt=None, time_domain=(0.4, 4))
    assert (problem.T, problem.Nt) == (0.4, 4)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("volatility", None, TypeError),  # no volatility is not a volatility of 0
        ("discount_rate", "0.5", TypeError),
        ("discount_rate", True, TypeError),
        ("discount_rate", 10**400, ValueError),  # no float holds it
        ("discount_rate", np.nan, ValueError),
        ("discount_rate", lambda t, x, m: m, TypeError),
    ],
    ids=["none", "text", "a bool", "too large", "nan", "reads m"],
)
def test_a_model_refuses_what_is_no_volatility_or_no_discount(field, value, error):
    with pytest.raises(error, match=field):
        by_model(**{field: value})


def test_the_boundary_conditions_are_declared_once():
    """The components' own go to the grid that the problem builds, and are refused beside a grid that has others."""
    exits = components(boundary_conditions=dirichlet_bc(dimension=1, value=0.0))
    built = by_components(geometry=None, spatial_bounds=[(0.0, 1.0)], components=exits)
    assert built.get_boundary_conditions().type == built.geometry.get_boundary_conditions().type == "dirichlet"
    with pytest.raises(ValueError, match=r"components\.boundary_conditions"):
        by_components(components=exits).get_boundary_conditions()


# --------------------------------------------------------------------------------------- the volatility and the diffusion

ROOT = np.array([[0.3, 0.1], [0.1, 0.2]])  # Sigma, symmetric
A = np.array([[0.05, 0.025], [0.025, 0.025]])  # Sigma Sigma^T / 2
AT_NODES = 1.0 + np.arange(20.0).reshape(SHAPE)

#: The problem's other inputs, Sigma and A.
PAIRS = {
    "numbers": ({}, 0.4, 0.08),
    "a field": (FIELD, 0.1 + X, 0.5 * (0.1 + X) ** 2),
    "a field of t": (FIELD, np.arange(1.0, 6.0)[:, None] + X, 0.5 * (np.arange(1.0, 6.0)[:, None] + X) ** 2),
    "a list": (FIELD, [0.2] * 11, [0.02] * 11),
    "a tensor": ({**PLANE, **TENSOR}, ROOT, A),
    "a tensor at each node": (
        {**PLANE, **TENSOR}, ROOT * AT_NODES[..., None, None], A * AT_NODES[..., None, None] ** 2
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", PAIRS)
def test_a_volatility_and_its_diffusion_pose_one_problem(name):
    inputs, sigma, a = PAIRS[name]
    for problem in (by_components(volatility=sigma, **inputs), by_components(diffusion=a, **inputs)):
        np.testing.assert_allclose(problem.volatility, sigma, rtol=1e-13)
        np.testing.assert_allclose(problem.diffusion, a, rtol=1e-13)


@pytest.mark.parametrize("kind", [None, "field", "tensor"])
def test_a_function_of_the_volatility_or_the_diffusion_poses_one_problem(kind):
    """Its values are one per point unless the kind says that they are a matrix, which it must where their shape could be
    either."""
    at = tuple(np.random.default_rng(0).uniform(size=(2, 7)))
    m = np.linspace(1.0, 2.0, 7)

    def size(t, x, m):
        return (1.0 + t) * (0.3 + 0.1 * x[0] + x[1] ** 2) * m

    if kind == "tensor":
        sigma, a = lambda t, x, m: ROOT, lambda t, x, m: A
        expected = ROOT, A
    else:
        sigma, a = size, lambda t, x, m: 0.5 * size(t, x, m) ** 2
        expected = size(0.3, at, m), 0.5 * size(0.3, at, m) ** 2
    declared = {**PLANE, "volatility_kind": kind}
    for problem in (by_components(volatility=sigma, **declared), by_components(diffusion=a, **declared)):
        np.testing.assert_allclose(problem.volatility(0.3, at, m), expected[0], rtol=1e-13)
        np.testing.assert_allclose(problem.diffusion(0.3, at, m), expected[1], rtol=1e-13)


def test_a_matrix_that_a_function_returns_is_not_guessed():
    at = tuple(np.random.default_rng(0).uniform(size=(2, 7)))
    by_sigma = by_components(**PLANE, volatility=lambda t, x, m: ROOT)
    by_a = by_components(**PLANE, diffusion=lambda t, x, m: A)
    corners = by_components(geometry=grid((2, 2)), volatility=lambda t, x, m: 0.3 * one(x))
    x = tuple(np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij"))
    for read in (
        lambda: by_sigma.diffusion(0.0, at, None),
        lambda: by_a.volatility(0.0, at, None),
        lambda: corners.diffusion(0.0, x, np.ones((2, 2))),
    ):
        with pytest.raises(ValueError, match=r"\(2, 2\)"):
            read()


def test_one_value_per_point_on_a_grid_whose_last_axes_are_3_by_3_is_no_tensor():
    shape = (4, 3, 3)
    m = 1.0 + np.random.default_rng(0).uniform(size=shape)

    def solved(**diffusion):
        problem = by_components(geometry=grid(shape), Nt=2, **diffusion)
        return FPFDMSolver(problem).solve_fp_system(m, potential_field=np.zeros((3, *shape)))

    number = solved(diffusion=0.02)
    assert np.abs(number[-1] - number[0]).max() > 0.01
    np.testing.assert_allclose(solved(diffusion=lambda t, x, m: 0.02 * one(x)), number, rtol=1e-13)
    np.testing.assert_allclose(solved(diffusion=np.full(shape, 0.02), **FIELD), number, rtol=1e-13)


@pytest.mark.parametrize(
    ("hamiltonian", "error", "said"),
    [
        (SeparableHamiltonian(L1ControlCost(2.0)), NotImplementedError, "L1ControlCost"),
        (CongestionHamiltonian(QuadraticControlCost(2.0), congestion_factor=lambda m: 1.0 + m), NotImplementedError, "Congestion"),
        (DualHamiltonian(SeparableLagrangian(QuadraticControlCost(2.0))), NotImplementedError, "DualHamiltonian"),
        (None, ValueError, "Hamiltonian"),
    ],
    ids=["another cost", "congestion", "a dual", "none"],
)  # fmt: skip
def test_a_drift_coefficient_is_read_from_a_quadratic_cost_alone(hamiltonian, error, said):
    """The drift is -grad(u) / lambda for that cost."""
    assert (
        fp_drift_coefficient(types.SimpleNamespace(hamiltonian_class=SeparableHamiltonian(QuadraticControlCost(2.0))))
        == 0.5
    )
    with pytest.raises(error, match=said):
        fp_drift_coefficient(types.SimpleNamespace(hamiltonian_class=hamiltonian, dimension=1))


# ------------------------------------------------------------------------- an array belongs to its points and time levels


def in_time(levels):
    return np.repeat(np.linspace(0.2, 0.8, levels)[:, None], 11, axis=1)


def solve_with(solver, sigma):
    problem = by_model()
    levels = np.ones((5, 11))
    given = {"volatility": sigma, **FIELD}
    if solver is HJBFDMSolver:
        return solver(problem).solve_hjb_system(levels, levels[-1], levels, **given)
    return solver(problem).solve_fp_system(levels[0], potential_field=levels, **given)


def moved(**inputs):
    given = {"volatility": 0.1 + X, **FIELD} if not inputs else {"inputs": inputs}
    return by_model(**given).with_domain(grid(bounds=[(0.0, 2.0)]))


WEIGHTS = np.full(11, 0.1)
JUMPS = LevyIntegroDiffOperator(X, GaussianJumps(mu=0.1, sigma=0.1))
LIONS = create_lions_source(lambda m: float(np.sum(m)), FiniteDifferenceFunctionalDerivative(), weights=WEIGHTS)
NONLOCAL = create_nonlocal_source(np.ones((11, 11)), WEIGHTS)

MOVED = {
    "a build": ("volatility", lambda: by_model(volatility=in_time(17), **FIELD)),
    "solve(Nt=)": ("volatility", lambda: by_model(Nt=16, volatility=in_time(17), **FIELD).solve(Nt=8)),
    "another T": (
        "volatility",
        lambda: by_model(volatility=in_time(5), **FIELD).with_conditions(Conditions(m_initial=one, u_terminal=one, T=2.0)),
    ),
    "an HJB solve's own": ("volatility", lambda: solve_with(HJBFDMSolver, in_time(17))),
    "an FP solve's own": ("volatility", lambda: solve_with(FPFDMSolver, in_time(17))),
    "another domain, a field": ("volatility", moved),
    "another domain, an operator": ("nonlocal_operator", lambda: moved(nonlocal_operator=JUMPS)),
    "another domain, a kernel": ("source_term_hjb", lambda: moved(source_term_hjb=NONLOCAL)),
    "another domain, a functional": ("source_term_hjb", lambda: moved(source_term_hjb=LIONS)),
    "another domain, an FP source": ("source_term_fp", lambda: moved(source_term_fp=LIONS)),
}  # fmt: skip


@pytest.mark.parametrize("name", MOVED)
def test_an_array_is_not_moved_to_other_points_or_time_levels(name):
    """It would be read at the wrong place or time (#3211)."""
    said, build = MOVED[name]
    with pytest.raises(ValidationError, match=rf"\b{said}\b"):
        build()


@pytest.mark.parametrize("solver", [HJBFDMSolver, FPFDMSolver])
def test_one_value_is_not_spread_over_the_points(solver):
    with pytest.raises(ValueError, match="volatility"):
        solve_with(solver, np.array([0.2]))
