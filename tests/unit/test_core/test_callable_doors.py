"""Each place where the library reads a function that a user hands over. It gives the function the points it means, axis by
axis, and refuses one that reads a batch otherwise than its points. What a function may be is `test_callables.py`."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPFVMSolver, FPParticleSolver, FPSLSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver, HJBSemiLagrangianSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_howard import HJBHowardSolver
from mfgarchon.alg.numerical.meshless_galerkin.discretization import discretization_from_cloud
from mfgarchon.alg.numerical.meshless_galerkin.fp_solver import MeshlessGalerkinFPSolver
from mfgarchon.alg.numerical.meshless_galerkin.hjb_solver import MeshlessGalerkinHJBSolver
from mfgarchon.alg.numerical.meshless_galerkin.voronoi_cells import clipped_voronoi_cells
from mfgarchon.alg.numerical.pde_solvers.implicit_heat import ImplicitHeatSolver
from mfgarchon.alg.optimization.variational_problem import VariationalMFGComponents, VariationalMFGProblem
from mfgarchon.core.coupling_costs import CombinedCost, PotentialCost
from mfgarchon.core.hamiltonian import (
    DualLagrangian,
    HamiltonianBase,
    HEvalState,
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
    refuse_a_hamiltonian_whose_reads_disagree,
)
from mfgarchon.core.measure_field import FunctionalMeasureField
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.factory import lq_mfg_initial_density, lq_mfg_terminal_cost
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc
from mfgarchon.geometry.boundary.applicator_graph import NodeBC
from mfgarchon.geometry.boundary.applicator_meshfree import SDFParticleBCHandler
from mfgarchon.geometry.boundary.ghost import compute_normal_from_sdf
from mfgarchon.geometry.boundary.nitsche_1d import Nitsche1DPoissonSolver
from mfgarchon.geometry.boundary.types import sdf_region_holds
from mfgarchon.geometry.cloud_geodesic import compute_geodesic_distance
from mfgarchon.geometry.collocation import ImplicitDomainCollocation
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.geometry.implicit import Hypersphere, ImplicitDomain
from mfgarchon.geometry.implicit.sdf_utils import sdf_gradient
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.geometry.predicates import sdf_region
from mfgarchon.geometry.sdf_gradient import outward_normal_from_sdf
from mfgarchon.geometry.visibility import segments_clear
from mfgarchon.operators.interaction import PotentialEnergy
from mfgarchon.operators.level_set.core import LevelSetEvolver
from mfgarchon.types.callable_protocols import (
    FrozenSlotError,
    NoEntryPerPointError,
    ReadsDisagreeError,
)
from mfgarchon.utils.drift_helpers import composite_drift
from mfgarchon.utils.manufactured import ManufacturedPair
from mfgarchon.utils.numerical.particle.sampling import sample_from_density
from mfgarchon.utils.pde_coefficients import CoefficientField, resolve_diffusion_source
from mfgarchon.utils.validation import ValidationError
from mfgarchon.utils.validation.functions import _call_h
from tests.conftest import network_model_form

pytestmark = pytest.mark.filterwarnings("ignore")

SHAPE, NT, T = (6, 5), 2, 0.4
AXES = [np.linspace(0.0, 1.0, SHAPE[0]), np.linspace(0.0, 2.0, SHAPE[1])]
NODES = np.stack(np.meshgrid(*AXES, indexing="ij"), axis=-1).reshape(-1, 2)


def grid(shape=SHAPE):
    d = len(shape)
    return TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)][:d], Nx_points=list(shape), boundary_conditions=no_flux_bc(dimension=d)
    )


def problem(shape=SHAPE, hamiltonian=None, volatility=0.3, u_terminal=lambda x: 0.0, m_initial=lambda x: 0.5, **given):
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian or SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=volatility),
        domain=grid(shape),
        conditions=Conditions(u_terminal=u_terminal, m_initial=m_initial, T=T),
        Nt=NT,
        **given,
    )


def plane(x):
    """The function that most doors are handed. Its two coordinates cannot be taken for one another."""
    return 0.2 + 0.3 * x[0] + 0.1 * (x[1] if len(x) > 1 else 0.0)


def plane_at(points):
    return plane(tuple(np.reshape(points, (len(points), -1)).T))


def past(x):
    """The region 0.3 x + 0.1 y < 0.2."""
    return plane(x) < 0.4


#: Points of the grid's box, none close to that region's edge.
CLOUD = np.random.default_rng(0).random((100, 2)) * [1.0, 2.0]
CLOUD = CLOUD[np.abs(plane_at(CLOUD) - 0.4) > 0.03][:60]


# ------------------------------------------------------------------------------------------------- read on a batch


def terminal(f):
    """Finite at T alone."""
    return problem(u_terminal=lambda t, x: f(x) / t).get_u_terminal().ravel()


def initial(f):
    return problem(m_initial=lambda t, x: f(x) + 10.0 * t).get_m_initial().ravel()


def level_set(velocity):
    x, y = grid().meshgrid()
    return LevelSetEvolver(grid()).evolve_step(np.hypot(x - 0.5, y - 1.0) - 0.4, velocity=velocity, dt=0.01)


def heat(f):
    """With no diffusion one step from 0 is dt f."""
    solver = ImplicitHeatSolver(grid(), alpha=0.0, bc=no_flux_bc(dimension=2), forcing=lambda t, x: f(x) + 10.0 * t)
    return solver.solve_step(np.zeros(SHAPE), 0.5).ravel()


def marked(domain, points=None, **how):
    domain.mark_region("part", **how)
    return domain.get_region_mask("part", points) if points is not None else domain.get_region_mask("part")


def soft_wall(f):
    held = problem(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), state_penalty=f).hamiltonian_class
    return -held(t=0.0, x=tuple(CLOUD.T), p=np.zeros((60, 2)), m=np.ones(60))


def walled_potential(f):
    """A potential with a wall beside it, read on after the problem is built. At p = 0 the Hamiltonian is minus the two."""
    read = {"by": plane}
    given = SeparableHamiltonian(QuadraticControlCost(1.0), potential=lambda t, x: read["by"](x) + 10.0 * t)
    held = problem(hamiltonian=given, state_penalty=lambda x: x[0], state_penalty_scale=3.0).hamiltonian_class
    read["by"] = f
    return -held(t=0.5, x=tuple(CLOUD.T), p=np.zeros((60, 2)), m=np.ones(60))


def network():
    built = GridNetwork(width=3, height=4)
    built.create_network()
    return built


def variational(**given):
    components = {
        "lagrangian_func": lambda t, x, v, m: 0.5 * v**2,
        "terminal_cost_func": lambda x: 0.0 * x[0],
        "m_initial": lambda x: 1.0,
    }
    return VariationalMFGProblem(
        xmin=0.0, xmax=1.0, Nx=10, T=T, Nt=4, components=VariationalMFGComponents(**components | given)
    )


def in_a_variational_problem(name, function, jax):
    """The compiled read stands on a comparison made when the problem is built, so the other is given its function after."""
    if jax:
        return variational(**{name: function})
    held = variational()
    held.use_jax = False
    setattr(held.components, name, function)
    return held


def a_lagrangian(f, jax):
    function = lambda t, x, v, m: f(x) + 10.0 * t + 100.0 * v + 1000.0 * m  # noqa: E731
    held = in_a_variational_problem("lagrangian_func", function, jax)
    return np.asarray(held.evaluate_lagrangian(0.5, held.x, 1.0 + held.x, 2.0 + held.x))


def a_terminal_cost(f, jax):
    held = in_a_variational_problem("terminal_cost_func", f, jax)
    return np.asarray(held.evaluate_terminal_cost(held.x))


def a_diffusion(f):
    """Read by hand, at other points than the problem's own reads."""
    read = {"by": plane}
    built = problem(volatility=lambda t, x, m: read["by"](x) + 0.1 * t)
    read["by"] = f
    return built.diffusion(0.5, tuple(CLOUD.T), np.ones(60))


def an_implied_volatility(f):
    """A problem given its diffusion D holds the volatility sqrt(2 D)."""
    read = {"by": plane}
    components = MFGComponents(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), m_initial=lambda x: 0.5, u_terminal=lambda x: 0.0
    )
    built = MFGProblem(
        geometry=grid(), T=T, Nt=NT, components=components, diffusion=lambda t, x: read["by"](x) + 0.1 * t
    )
    read["by"] = f
    return built.volatility(0.5, tuple(CLOUD.T), np.ones(60))


def second_step(drift, volatility):
    """Where 40 particles, far from the walls, stand at t_1, and what each moves from there to t_2."""
    solver = FPParticleSolver(problem(), num_particles=40, density_mode="hybrid", seed=0)
    start = [0.4, 0.8] + 0.1 * CLOUD[:40]
    solver.solve_fp_system(
        np.ones(SHAPE), initial_particles=start, drift_field=drift, volatility=volatility, show_progress=False
    )
    before, after = (np.asarray(solver._particle_history[level]) for level in (1, 2))
    return before, after - before


def a_particles_drift(f):
    """The drift, from the step, less the function's value at the same points."""
    before, step = second_step(lambda t, x, m: np.stack([0.1 * f(x) + 0.1 * t, 0.0 * x[0]], axis=-1), 0.0)
    return step / (T / NT) - np.stack([0.1 * plane_at(before) + 0.1 * T / NT, 0.0 * before[:, 0]], axis=-1)


def a_particles_volatility(f):
    """The volatility, as the step over the one of volatility 0.01 with the same draws, less the function's value."""
    still = lambda t, x, m: 0.0 * x[0]  # noqa: E731
    before, step = second_step(still, lambda t, x, m: 0.02 * f(x) + 0.05 * t)
    return step / (second_step(still, 0.01)[1] / 0.01) - (0.02 * plane_at(before) + 0.05 * T / NT)[:, None]


def pair(f):
    zero = dict.fromkeys(("u", "u_t", "grad_u", "hess_u", "m", "m_t", "grad_m"), lambda t, x: 0.0 * x[0])
    return ManufacturedPair(**zero, hess_m=lambda t, x: f(x) + 10.0 * t).at("hess_m", 0.5, CLOUD)


def half_plane_sample(f):
    """Particles drawn where the region holds, as many as asked, from a density that is 0 outside it."""
    density = plane_at(NODES).reshape(SHAPE) < 0.4
    drawn = sample_from_density(density.astype(float), AXES, 200, seed=0, navigable=f)
    return past(tuple(drawn.T))


def clear(f):
    return segments_clear(CLOUD[:30], CLOUD[30:], f)


AT_NODES, AT_CLOUD, LINE = plane_at(NODES), plane_at(CLOUD), np.linspace(0.0, 1.0, 11)
INSIDE = AT_CLOUD < 0.4
SLOPE = np.array([0.3, 0.1])

#: Each door by the name that it gives its function: what it returns with the function it is handed, that function, and
#: what it must return.
ON_A_BATCH = {
    "u_terminal": (terminal, plane, AT_NODES / T),
    "m_initial": (initial, plane, AT_NODES),
    "state_penalty": (soft_wall, plane, AT_CLOUD),
    "potential of a problem with a wall": (walled_potential, plane, AT_CLOUD + 5.0 + 3.0 * CLOUD[:, 0]),
    "velocity of a level set": (level_set, plane, level_set(AT_NODES.reshape(SHAPE))),
    "forcing of the heat equation": (heat, plane, 0.5 * AT_NODES),
    "predicate of a grid's region": (lambda f: marked(grid(), predicate=f), past, AT_NODES < 0.4),
    "predicate of a network's region": (
        lambda f: marked(network(), predicate=f),
        past,
        plane_at(network().get_node_positions()) < 0.4,
    ),
    "predicate of a domain's region": (
        lambda f: marked(Hypersphere(center=[0.5, 1.0], radius=2.0), CLOUD, predicate=f),
        past,
        INSIDE,
    ),
    "sdf_region of a domain": (
        lambda f: marked(Hypersphere(center=[0.5, 1.0], radius=2.0), CLOUD, sdf_region=lambda x: f(x) - 0.4),
        plane,
        INSIDE,
    ),
    "sdf of a region": (lambda f: sdf_region(lambda x: f(x) - 0.4)(CLOUD), plane, INSIDE),
    "domain of a meshless method": (
        lambda f: discretization_from_cloud(NODES, delta=1.2, degree=1, domain=f)._w.sum(),
        lambda x: (x[0] < 0.75) & (x[1] < 0.5),
        0.375,
    ),
    "u_exact of Nitsche's method": (
        lambda f: Nitsche1DPoissonSolver(8).compute_l2_error(plane_at(np.linspace(0.0, 1.0, 9)), f),
        plane,
        0.0,
    ),
    "PotentialEnergy's V": (
        lambda f: PotentialEnergy(np.zeros(2), 1.0, V=f).flat_derivative_at(np.ones(2), CLOUD),
        plane,
        AT_CLOUD,
    ),
    "PotentialCost's V": (
        lambda f: PotentialCost(f).bind(problem()).flat_derivative_at(np.ones(30), CLOUD),
        plane,
        AT_CLOUD,
    ),
    "field_fn of a measure field": (
        lambda f: FunctionalMeasureField(lambda t, x, mu: f(x) + 10.0 * t + 100.0 * mu).evaluate(0.5, CLOUD, 7.0),
        plane,
        AT_CLOUD + 705.0,
    ),
    "gradient_fn of a measure field": (
        lambda f: FunctionalMeasureField(
            lambda t, x, mu: 0.0 * x[0], gradient_fn=lambda t, x, mu: f(x) + 10.0 * t + 100.0 * mu
        ).spatial_gradient(0.5, CLOUD, 7.0),
        plane,
        AT_CLOUD + 705.0,
    ),
    "field_fn of a measure field with no gradient": (
        lambda f: FunctionalMeasureField(lambda t, x, mu: f(x) * (10.0 * t + mu)).spatial_gradient(0.5, CLOUD, 7.0),
        plane,
        np.tile(12.0 * SLOPE, (60, 1)),
    ),
    "ManufacturedPair.hess_m": (pair, plane, AT_CLOUD + 5.0),
    "drift of a sum": (
        lambda f: composite_drift([lambda t, x: 10.0 * t, lambda x, m: f(x) * m])(0.5, tuple(CLOUD.T), 1.0 + AT_CLOUD),
        plane,
        5.0 + AT_CLOUD * (1.0 + AT_CLOUD),
    ),
    "lagrangian_func of a variational problem": (
        functools.partial(a_lagrangian, jax=False),
        plane,
        plane_at(LINE) + 5.0 + 100.0 * (1.0 + LINE) + 1000.0 * (2.0 + LINE),
    ),
    "lagrangian_func of a compiled problem": (
        functools.partial(a_lagrangian, jax=True),
        plane,
        plane_at(LINE) + 5.0 + 100.0 * (1.0 + LINE) + 1000.0 * (2.0 + LINE),
    ),
    "terminal_cost_func of a variational problem": (
        functools.partial(a_terminal_cost, jax=False),
        plane,
        plane_at(LINE),
    ),
    "terminal_cost_func of a compiled problem": (functools.partial(a_terminal_cost, jax=True), plane, plane_at(LINE)),
    "volatility of a problem": (a_diffusion, plane, 0.5 * (AT_CLOUD + 0.05) ** 2),
    "diffusion of a problem": (an_implied_volatility, plane, np.sqrt(2.0 * (AT_CLOUD + 0.05))),
    "drift of the particles": (a_particles_drift, plane, np.zeros((40, 2))),
    "volatility of the particles": (a_particles_volatility, plane, np.zeros((40, 2))),
    "volatility of a solver": (
        lambda f: (
            CoefficientField(lambda t, x, m: f(x) + 0.1 * t, 0.1, "volatility", dimension=2)
            .evaluate_at(1, tuple(AXES), np.ones(SHAPE), 0.5)
            .ravel()
        ),
        plane,
        AT_NODES + 0.05,
    ),
    # A distance is negative inside, so the obstacles below are {0.3 x + 0.1 y < 0.2}
    "sdf_func of a gradient": (lambda f: sdf_gradient(CLOUD, f), plane, np.tile(SLOPE, (60, 1))),
    "sdf of the normals": (
        lambda f: outward_normal_from_sdf(f, CLOUD),
        plane,
        np.tile(SLOPE / np.hypot(*SLOPE), (60, 1)),
    ),
    "obstacle_sdf of a line of sight": (
        lambda f: clear(lambda x: f(x) - 0.4),
        plane,
        ~(INSIDE[:30] | INSIDE[30:]),
    ),
    "obstacles_sdf of a geodesic distance": (
        lambda f: np.isfinite(
            compute_geodesic_distance(
                CLOUD, int(np.argmax(AT_CLOUD)), k_neighbors=59, max_edge_length=9.0, obstacles_sdf=lambda x: f(x) - 0.4
            )
        ).ravel(),
        plane,
        ~INSIDE,
    ),
    "sdf of the Voronoi cells": (
        lambda f: sum(
            cell.area for cell in clipped_voronoi_cells(CLOUD[INSIDE], [(0.0, 1.0), (0.0, 2.0)], lambda x: f(x) - 0.4)
        ),
        plane,
        2.0 / 3.0,
    ),
    "navigable of a sample": (half_plane_sample, past, np.ones(200, dtype=bool)),
}


def misread(body):
    """The same at one point, and on a batch every row another."""

    def read(x):
        value = body(x)
        return value if np.ndim(x[0]) == 0 else ~value if np.asarray(value).dtype == bool else value + 0.7

    return read


@pytest.mark.parametrize("name", ON_A_BATCH)
def test_a_function_is_read_at_the_points_that_its_door_means(name):
    door, body, value = ON_A_BATCH[name]
    np.testing.assert_allclose(door(body), value, rtol=0, atol=1e-7)


@pytest.mark.parametrize("name", ON_A_BATCH)
def test_a_function_that_reads_a_batch_otherwise_is_refused_at_its_door(name):
    door, body, _ = ON_A_BATCH[name]
    with pytest.raises(ReadsDisagreeError, match="^" + name.split(" of ")[0]):
        door(misread(body))


@pytest.mark.parametrize("name", ["lagrangian_func", "terminal_cost_func"])
def test_a_compiled_problem_compares_a_function_at_its_own_points(name):
    """The same components were compiled on [0, 1] before, where this function reads a batch as its points."""
    pytest.importorskip("jax")
    past_one = lambda x: 0.7 * ((np.ndim(x[0]) > 0) & (x[0] > 1.0))  # noqa: E731
    function = {"lagrangian_func": lambda t, x, v, m: past_one(x) + 0.0 * v, "terminal_cost_func": past_one}[name]
    components = variational(**{name: function}).components
    with pytest.raises(ReadsDisagreeError, match=name):
        VariationalMFGProblem(xmin=0.0, xmax=2.0, Nx=10, T=T, Nt=4, components=components)


def test_each_derivative_of_a_lagrangian_is_its_own_function():
    sizes = {"dx": 1.0, "dv": 2.0, "dm": 3.0}

    def derivative(size):
        return lambda t, x, v, m: size * (x[0] + 10.0 * t + 100.0 * v + 1000.0 * m)

    held = variational(**{f"lagrangian_{name}_func": derivative(size) for name, size in sizes.items()})
    got = held.compute_lagrangian_derivatives(0.5, 0.3, 2.0, 3.0)
    assert got == {name: pytest.approx(size * 3205.3, rel=1e-14) for name, size in sizes.items()}


def test_a_volatility_that_returns_one_number_moves_the_particles_as_the_number():
    still = lambda t, x, m: 0.0 * x[0]  # noqa: E731
    np.testing.assert_array_equal(second_step(still, lambda t, x, m: 0.3)[1], second_step(still, 0.3)[1])


def test_the_conditions_that_the_library_ships_are_their_formulas():
    x = (np.array([0.0, 0.2, 0.3, 0.8]),)
    waves = 5.0 * np.cos(np.pi * x[0]) + 2.0 * np.sin(2.0 * np.pi * x[0])
    np.testing.assert_allclose(lq_mfg_terminal_cost(Lx=2.0)(x), waves, rtol=0, atol=1e-14)
    bumps = 2.0 * np.exp(-200.0 * (x[0] - 0.2) ** 2) + np.exp(-200.0 * (x[0] - 0.8) ** 2)
    np.testing.assert_allclose(lq_mfg_initial_density()(x), bumps, rtol=0, atol=1e-14)


# --------------------------------------------------------------------------------------- read at one point at a time


def alone(x):
    """`plane` at one point, whose coordinates are numbers: an array of one is not a point."""
    if any(np.ndim(entry) for entry in x):
        raise AssertionError(f"handed {x}")
    return plane(x)


def from_plane(at):
    """A distance that is 0 at ``at``."""
    return lambda x: alone(x) - plane(at)


NORMALS = {
    "a boundary's normal": lambda f, at: walls(f, len(at)).get_outward_normal(at),
    "compute_normal_from_sdf": lambda f, at: compute_normal_from_sdf(at, f),
    "outward_normal_from_sdf": outward_normal_from_sdf,
    "sdf_gradient": lambda f, at: sdf_gradient(at, f) / np.linalg.norm(sdf_gradient(at, f)),
}


def walls(distance, d):
    wall = BCSegment(name="wall", bc_type=BCType.NEUMANN, value=0.0)
    return BoundaryConditions(segments=[wall], dimension=d, domain_sdf=distance)


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("name", NORMALS)
def test_a_normal_at_one_point_is_the_gradient_of_the_distance(name, d):
    at = np.array([0.5, 0.7])[:d]
    np.testing.assert_allclose(NORMALS[name](from_plane(at), at), SLOPE[:d] / np.linalg.norm(SLOPE[:d]), atol=1e-6)


@pytest.mark.parametrize("d", [1, 2])
def test_a_region_given_by_its_distance_holds_the_points_inside(d):
    points = np.array([[0.2, 0.3], [0.5, 0.7], [0.8, 0.9]])[:, :d]
    at, inside = points[1], [True, True, False]
    assert [walls(from_plane(at), d).is_on_boundary(point) for point in points] == [False, True, False]
    part = BCSegment(name="part", bc_type=BCType.DIRICHLET, value=0.0, sdf_region=from_plane(at))
    np.testing.assert_array_equal(sdf_region_holds(part, points, 1e-12), inside)
    np.testing.assert_array_equal([part.matches_point(point, None, None) for point in points], inside)


def test_a_particle_is_reflected_where_the_distance_is_zero():
    """The wall is the line 0.3 x + 0.1 y = 0.2, so the reflected point is the mirror image."""
    outside, normal = ~INSIDE, SLOPE / np.hypot(*SLOPE)
    ends, start = CLOUD[outside], CLOUD[INSIDE][0]
    handler = SDFParticleBCHandler(
        lambda x: plane(x) - 0.4, dimension=2, max_bisection_iterations=60, bisection_tolerance=1e-15
    )
    moved, _ = handler.apply_bc(np.tile(start, (len(ends), 1)), ends)
    mirrored = ends - 2.0 * ((AT_CLOUD[outside] - 0.4) / np.hypot(*SLOPE))[:, None] * normal
    np.testing.assert_allclose(moved, mirrored, rtol=0, atol=1e-6)


class Disc(ImplicitDomain):
    dimension = 2

    def signed_distance(self, x):
        return np.linalg.norm(np.atleast_2d(np.asarray(x, dtype=float)), axis=1) - 0.5

    def get_bounding_box(self):
        return np.array([[-0.5, 0.5], [-0.5, 0.5]])


def test_a_geometrys_own_distance_takes_its_points_as_an_array():
    """It is no function of a coordinate tuple, whether the class is the library's or a user's."""
    rim, ball = np.array([[0.5, 0.0], [0.0, 0.5], [0.3, 0.4]]), Hypersphere(center=[0.0, 0.0], radius=0.5)
    np.testing.assert_allclose(Disc().get_boundary_normal(rim), 2.0 * rim, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ImplicitDomainCollocation(Disc())._compute_normals(rim), 2.0 * rim, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sdf_gradient(rim, ball.signed_distance), 2.0 * rim, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(
        marked(Disc(), 1.1 * rim - [0.1, 0.0], sdf_region=ball.signed_distance), [True, False, True]
    )


def nitsche_load(f):
    return Nitsche1DPoissonSolver(4).assemble_load_vector(f)


AT_ONE_POINT = {
    # Each element's midpoint value, half to each of its ends
    "Nitsche's f": (
        nitsche_load,
        np.convolve(plane_at(np.array([0.125, 0.375, 0.625, 0.875])), [0.125, 0.125]),
    ),
    # From x the next vertex is f(x) length / elements on
    "a mesh's refinement": (
        lambda f: Mesh1D((0.0, 1.0), 4, "adaptive", refinement_function=f).generate_mesh().vertices.ravel()[:3],
        [0.0, 0.05, 0.05 + 0.25 * plane((0.05,))],
    ),
    "a volatility at a node": (lambda f: resolve_diffusion_source(f, index=7, points=CLOUD), AT_CLOUD[7]),
    "a volatility at a node on a line": (lambda f: resolve_diffusion_source(f, index=7, points=LINE), 0.41),
    "a volatility at the centre": (lambda f: resolve_diffusion_source(f, points=CLOUD), AT_CLOUD.mean()),
}


@pytest.mark.parametrize("name", AT_ONE_POINT)
def test_a_function_is_read_at_each_point_alone(name):
    door, value = AT_ONE_POINT[name]
    np.testing.assert_allclose(door(alone), value, rtol=0, atol=1e-13)


# ------------------------------------------------------------------------------------------------ read at a node


def test_a_condition_on_a_network_is_read_at_each_node():
    built = network_model_form(
        network(), T=T, Nt=NT, volatility=0.0, m_initial=lambda t, x: t + x + 1.0, u_terminal=lambda t, x: t * x
    )
    np.testing.assert_array_equal(built.get_m_initial().ravel(), np.arange(12) + 1.0)
    np.testing.assert_array_equal(built.get_u_terminal().ravel(), T * np.arange(12))


def test_a_nodes_condition_is_read_by_its_names():
    condition = NodeBC(
        nodes=lambda offset=2, num_nodes=None: [num_nodes - offset], value=lambda node, t: 10.0 * t + node
    )
    assert condition.get_nodes(5) == [3]
    assert condition.get_value(3, 0.5) == 8.0


def test_a_networks_hamiltonian_is_read_by_its_names():
    held = NetworkHamiltonian(
        hamiltonian_func=lambda m, p, neighbors, node, t: (
            t + 10.0 * node + 1e2 * p[node] + 1e4 * m[node] + sum(neighbors)
        )
    ).bind(network())
    # A corner of the 3 x 4 grid, beside the nodes on both of its sides
    beside = np.flatnonzero(network().get_adjacency_matrix()[11])
    assert held(t=0.5, x=11, p=np.arange(12.0), m=2.0 * np.arange(12.0)) == 0.5 + 110.0 + 1100.0 + 22e4 + sum(beside)


@pytest.mark.parametrize("equation", ["hjb", "fp"])
def test_a_coupling_between_nodes_is_read_by_its_names(equation):
    """The HJB's source at t_0 reads the other nodes' densities at t_1, and the FP's at t_0."""
    rng = np.random.default_rng(1)
    values, densities = rng.random((3, 3, 5)), rng.random((3, 3, 5))
    adjacency = np.array([[0.0, 1.0, 0.0], [2.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    coupling = AdjacencyCoupling(
        adjacency,
        **{f"coupling_{equation}": lambda t, m_j, v_j, j, i: t + 10.0 * i + 100.0 * j + 1e3 * v_j + 1e4 * m_j},
    )
    source = getattr(coupling, f"compute_{equation}_source")(1, list(values), list(densities), 0.5)
    read = source(0.5, np.zeros((5, 1)), **({"hjb_step": 1} if equation == "hjb" else {}))
    level = 2 if equation == "hjb" else 1
    expected = sum(
        adjacency[1, j] * (0.5 + 10.0 + 100.0 * j + 1e3 * values[j][1] + 1e4 * densities[j][level]) for j in (0, 2)
    )
    np.testing.assert_allclose(read, expected, rtol=1e-14)


# ------------------------------------------------------------------------------- what a problem's own functions return


@pytest.mark.parametrize("name", ["u_terminal", "m_initial"])
@pytest.mark.parametrize(
    ("function", "error"),
    [
        (lambda x: np.ones(SHAPE), NoEntryPerPointError),
        (lambda x: np.ones(SHAPE[::-1]), NoEntryPerPointError),
        (lambda x: np.ones(30), NoEntryPerPointError),
        (lambda x: np.ones(2), NoEntryPerPointError),
        (lambda x, y: x + y, ValidationError),
        (lambda t: t, TypeError),
    ],
    ids=["the grid's shape", "its transpose", "flat", "one per axis", "two coordinates", "no x"],
)
def test_a_condition_that_is_not_a_function_of_a_point_is_refused(name, function, error):
    with pytest.raises(error, match=name) as refusal:
        problem(**{name: function})
    assert refusal.type is error


SOURCES = ["source_term_hjb", "source_term_fp"]


def solved(**given):
    result = problem(**given).solve(max_iterations=1, tolerance=1e-3, verbose=False)
    return np.stack([result.U, result.M])


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize(
    ("function", "each"),
    [
        (lambda t, x: AT_NODES.reshape(SHAPE), plane),
        (lambda t, x: 0.5, lambda x: 0.5 + 0.0 * x[0]),
    ],
    ids=["the grid's shape", "one number"],
)
def test_a_source_that_returns_a_field_is_read_node_by_node(source, function, each):
    given = solved(**{source: function})
    np.testing.assert_allclose(given, solved(**{source: lambda t, x: each(x)}), rtol=0, atol=1e-13)
    assert np.abs(given - solved()).max() > 1e-3


@pytest.mark.parametrize("source", SOURCES)
def test_a_source_that_takes_the_density_whole_is_read(source):
    """The density is not uniform, so its mean cannot be read at one point."""
    start = {"m_initial": lambda x: 0.25 + 0.5 * x[0]}
    given = solved(**start, **{source: lambda x, m: 0.5 * (m - np.mean(m))})
    assert np.abs(given - solved(**start)).max() > 1e-3


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("shape", [SHAPE[::-1], (30,), (6, 1), (2,)])
def test_a_source_with_no_entry_for_each_point_is_refused(source, shape):
    with pytest.raises(NoEntryPerPointError, match=source):
        solved(**{source: lambda t, x: np.ones(shape)})


def test_a_noise_matrix_is_read_as_the_problem_says():
    sigma, at = np.array([[0.3, 0.1], [0.1, 0.2]]), tuple(np.zeros((2, 4)))

    def diffusion(**kind):
        model = Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=lambda t, x, m: sigma, **kind
        )
        conditions = Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 0.5, T=T)
        return MFGProblem(model=model, domain=grid(), conditions=conditions, Nt=NT).diffusion(0.0, at, None)

    np.testing.assert_allclose(diffusion(volatility_kind="tensor"), 0.5 * sigma @ sigma.T, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match=r"volatility.*\(2, 2\)"):
        diffusion()


def test_a_volatility_of_another_length_is_refused():
    field = CoefficientField(lambda t, x, m: np.zeros(7), 0.1, "volatility")
    with pytest.raises(ValueError, match="volatility"):
        field.evaluate_at(0, np.linspace(0.0, 1.0, 5), np.ones(5), 0.0)


@pytest.mark.parametrize(
    "holder",
    [lambda V: PotentialCost(V).bind(problem()), lambda V: PotentialEnergy(np.zeros(2), 1.0, V=V)],
    ids=["a cost", "an energy"],
)
def test_a_potential_energy_does_not_take_the_time(holder):
    """It would be read at t = 0 at every time."""
    with pytest.raises(TypeError, match="V takes t"):
        holder(lambda t, x: x[0])


# ------------------------------------------------------------------------------------ a slot that is already filled


def h(t, x, p, m):
    return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + m


@pytest.mark.parametrize(
    "door",
    [
        lambda: CoefficientField(functools.partial(lambda t, x, m: 0.2 + t, t=0.45), 0.1, "volatility"),
        lambda: problem(volatility=functools.partial(lambda t, x, m: 0.2 + t, t=0.45)),
        lambda: DualLagrangian(functools.partial(h, m=0.5)),
        lambda: _call_h(
            functools.partial(SeparableHamiltonian(QuadraticControlCost(1.0)).dm, m=0.5), 0.0, 0.0, 1.0, 7.0
        ),
    ],
    ids=["a solver's volatility", "a problem's volatility", "a Hamiltonian's dual", "a validated method"],
)
def test_a_door_that_passes_every_slot_refuses_one_that_is_filled(door):
    """The value handed would replace the one that the user filled in."""
    with pytest.raises(FrozenSlotError):
        door()


# -------------------------------------------------------------------- a refusal reaches the caller through every solver


class Turning:
    """Right until ``on``, and then a batch's rows in reverse, or one row too many."""

    def __init__(self, how):
        self.how, self.on = how, False

    def __call__(self, value):
        value = np.array(value, dtype=float)
        if not self.on or value.size < 2:
            return value
        return value.ravel()[::-1].reshape(value.shape) if self.how == "reversed" else np.append(value, 0.0)


@pytest.mark.parametrize("failure", ["raise", "record", "fallback"])
@pytest.mark.parametrize(("how", "error"), [("reversed", ReadsDisagreeError), ("one more", NoEntryPerPointError)])
def test_a_refusal_in_a_solve_is_not_a_failed_step(how, error, failure):
    """It reaches the caller as itself, whatever the solver does where Newton's method fails."""
    turning = Turning(how)
    potential = SeparableHamiltonian(QuadraticControlCost(1.0), potential=lambda x: turning(plane(x)))
    built = problem(hamiltonian=potential)
    solver = HJBFDMSolver(built, on_inner_failure=failure)
    turning.on = True
    with pytest.raises(error, match="potential") as refusal:
        built.solve(hjb_solver=solver, fp_solver=FPFDMSolver(built), max_iterations=1, verbose=False)
    assert refusal.type is error


def test_a_refusal_in_howards_first_look_is_not_a_missing_feature():
    turning = Turning("reversed")
    built = problem((11,), SeparableHamiltonian(QuadraticControlCost(1.0), potential=lambda x: turning(plane(x))))
    points = np.linspace(0.0, 1.0, 13)[:, None]
    turning.on = True
    solver = HJBGFDMSolver(built, collocation_points=points, delta=0.3, inner_solver="howard")
    with pytest.raises(ReadsDisagreeError, match="potential"):
        solver.solve_hjb_system(np.ones((NT + 1, 13)), points[:, 0], np.zeros((NT + 1, 13)))


class Holding(HamiltonianBase):
    """A user's Hamiltonian that holds one of the library's."""

    def __init__(self, held):
        super().__init__()
        self.held = held

    def __call__(self, t, x, p, m):
        return self.held(t=t, x=x, p=p, m=m)


class HoldingOnePoint(Holding):
    reads_a_batch = False


def wrong_potential():
    turning = Turning("reversed")
    turning.on = True
    return SeparableHamiltonian(QuadraticControlCost(1.0), potential=lambda x: turning(plane(x)))


@pytest.mark.parametrize("derivative", ["dp", "dm"])
def test_a_refusal_is_not_answered_by_reading_point_by_point(derivative):
    """The library's own derivative does that for a Hamiltonian that cannot read a batch."""
    x = np.linspace(0.1, 0.9, 5)
    with pytest.raises(ReadsDisagreeError, match="potential"):
        getattr(Holding(wrong_potential()), derivative)(t=0.25, x=(x,), p=2.0 * x[:, None], m=0.5 + x)


@pytest.mark.parametrize("hamiltonian", [Holding, HoldingOnePoint])
def test_a_refusal_is_not_a_hamiltonian_that_reads_one_point(hamiltonian):
    with pytest.raises(ReadsDisagreeError, match="potential"):
        refuse_a_hamiltonian_whose_reads_disagree(hamiltonian(wrong_potential()), grid((11,)).get_spatial_grid())


def hjb(solver, f, **settings):
    built = problem((11,))
    level = np.zeros((NT + 1, 11))
    return solver(built, **settings).solve_hjb_system(1.0 + level, level[0], level, source_term=f)


def howard(f):
    built = problem((11,))
    solver = HJBHowardSolver(
        built,
        HJBGFDMSolver(built, **NODE_CLOUD),
        alpha_star=lambda t_idx, x, p, m: f(x)[:, None] if np.ndim(x[0]) else np.array([f(x)]),
        control_lagrangian=lambda alpha: 0.5 * np.sum(alpha**2, axis=-1),
    )
    return solver.solve_hjb_system(None, np.ones(11))


def fp(solver, f=None, **settings):
    call = {name: settings.pop(name) for name in ("drift_field", "volatility", "potential_field") if name in settings}
    built = problem((11,), m_initial=lambda x: 1.0)
    return solver(built, **settings).solve_fp_system(np.ones(11), source_term=f, **call)


NODE_CLOUD = {"collocation_points": np.linspace(0.0, 1.0, 11)[:, None], "delta": 0.35}

IN_A_SOLVER = {
    "the FDM's HJB source": lambda f: hjb(HJBFDMSolver, lambda t, x: f(x)),
    "the semi-Lagrangian HJB source": lambda f: hjb(HJBSemiLagrangianSolver, lambda t, x: f(x)),
    "the GFDM's source": lambda f: hjb(HJBGFDMSolver, lambda t, x: f(x), **NODE_CLOUD),
    "the weak form's HJB source": lambda f: hjb(MeshlessGalerkinHJBSolver, lambda t, x: f(x), **NODE_CLOUD),
    "Howard's policy": howard,
    "the FDM's FP source": lambda f: fp(FPFDMSolver, lambda t, x: f(x)),
    "the finite volumes' source": lambda f: fp(FPFVMSolver, lambda t, x: f(x)),
    "the semi-Lagrangian FP source": lambda f: fp(
        FPSLSolver, lambda t, x: f(x), potential_field=np.zeros((NT + 1, 11))
    ),
    "the weak form's FP source": lambda f: fp(MeshlessGalerkinFPSolver, lambda t, x: f(x), **NODE_CLOUD),
    "the FDM's drift": lambda f: fp(FPFDMSolver, drift_field=lambda t, x, m: f(x)),
    "the FDM's volatility": lambda f: fp(FPFDMSolver, volatility=lambda t, x, m: f(x)),
    "the particles' drift": lambda f: fp(FPParticleSolver, drift_field=lambda t, x, m: f(x), num_particles=50),
    "the particles' volatility": lambda f: fp(
        FPParticleSolver,
        drift_field=lambda t, x, m: 0.0 * x[0],
        volatility=lambda t, x, m: f(x),
        num_particles=50,
    ),
}


@pytest.mark.parametrize("name", IN_A_SOLVER)
def test_a_solver_refuses_a_function_that_reads_a_batch_otherwise(name):
    assert np.isfinite(IN_A_SOLVER[name](plane)).all()
    with pytest.raises(ReadsDisagreeError):
        IN_A_SOLVER[name](misread(plane))


def test_the_finite_volumes_read_their_source_where_a_step_starts():
    """A uniform density grows by dt times the source, at t = 0 and at t = 0.2."""
    solved = fp(FPFVMSolver, lambda t, x: 1.0 + t + 0.0 * x[0])
    np.testing.assert_allclose(solved.mean(axis=1), [1.0, 1.2, 1.44], rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------ an array that a user's method is handed


def left(array, value):
    return value


def halved(array, value):
    array *= 0.5
    return value


def halved_unseen(array, value):
    """The same write through the array's memory, as compiled code makes it: numpy does not check it."""
    if np.ndim(array):
        memory = array.__array_interface__
        np.asarray(SimpleNamespace(__array_interface__=memory | {"data": (memory["data"][0], False)}))[...] *= 0.5
    return value


class Written(SeparableHamiltonian):
    def __init__(self, *, control=left, value=left):
        super().__init__(QuadraticControlCost(1.0))
        self._write = {"control": control, "value": value}

    def optimal_control(self, t, x, p, m):
        return self._write["control"](m, super().optimal_control(t=t, x=x, p=p, m=m))

    def __call__(self, t, x, p, m):
        return self._write["value"](p, super().__call__(t=t, x=x, p=p, m=m))


class OnlyAValue(HamiltonianBase):
    def __init__(self, write):
        super().__init__()
        self.write = write

    def __call__(self, t, x, p, m):
        return self.write(p, 0.5 * np.sum(p**2, axis=-1) - m)


class WrittenL1(L1ControlCost):
    def __init__(self, write):
        super().__init__()
        self.write = write

    def evaluate(self, p):
        return self.write(p, super().evaluate(p))

    def lagrangian(self, alpha):
        return self.write(alpha, super().lagrangian(alpha))


class Energy:
    """F[m] is the integral of m^2 / 4."""

    def __init__(self, write, weights=None):
        self.write, self.weights = write, weights

    def bind(self, problem):
        return Energy(self.write, np.asarray(problem.spatial_measure().weights, dtype=float).ravel())

    def energy(self, m, *, t=0.0):
        return 0.25 * float(np.sum(self.weights * m**2))

    def flat_derivative(self, m, *, t=0.0):
        return self.write(m, 0.5 * m)

    def second_variation(self, m, *, t=0.0):
        return None


def in_a_solve(hamiltonian=None, **costs):
    model = Model(hamiltonian=hamiltonian or SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3, **costs)
    conditions = Conditions(u_terminal=lambda x: 0.1 * x[0], m_initial=lambda x: 1.0, T=T)
    result = MFGProblem(model=model, domain=grid((11,)), conditions=conditions, Nt=NT).solve(verbose=False)
    return np.stack([result.U, result.M])


def value_and_gradient(write):
    p = np.linspace(-1.0, 1.0, 5)[:, None]
    state = HEvalState(t=0.0, x=np.linspace(0.0, 1.0, 5)[:, None], p=p, m=np.ones(5))
    both = Written(value=write).evaluate(state, 0.3)
    return np.stack([both.H, both.dH_dp.ravel(), p.ravel()])


def regularized(write):
    cost, unit = WrittenL1(write).regularize(0.5), np.linspace(-1.0, 1.0, 5)[:, None]
    return np.stack([cost.evaluate(3.0 * unit), cost.lagrangian(1.0 * unit)])


def numerical_derivative(write):
    x = np.linspace(0.0, 1.0, 5)
    return OnlyAValue(write).dm(t=0.0, x=(x,), p=(1.0 - x)[:, None], m=1.0 + x)


WRITTEN = {
    "a control": lambda write: in_a_solve(Written(control=write)),
    "a coupling cost": lambda write: in_a_solve(coupling_cost=Energy(write)),
    "a sum of coupling costs": lambda write: in_a_solve(coupling_cost=CombinedCost([Energy(write), Energy(left)])),
    "a terminal coupling": lambda write: in_a_solve(terminal_coupling=Energy(write)),
    "one state that two methods read": value_and_gradient,
    "a regularized cost": regularized,
    "a numerical derivative": numerical_derivative,
}


@pytest.mark.parametrize("name", WRITTEN)
def test_a_method_cannot_change_the_array_that_it_is_handed(name):
    with pytest.raises(ValueError, match="read-only"):
        WRITTEN[name](halved)
    np.testing.assert_array_equal(WRITTEN[name](halved_unseen), WRITTEN[name](left))


# ------------------------------------------------------------------------------------------------------- known defect


class Capped(HamiltonianBase):
    """V is a spike capped by its largest value away from the peak, taken over the batch, or over the grid."""

    def __init__(self, over):
        super().__init__()
        self.over = over

    def __call__(self, t, x, p, m):
        def spike(at):
            return 0.2 / (np.abs(at - 0.37) + 2e-2)

        nodes = np.asarray(x[0], dtype=float)
        among = nodes if self.over == "the batch" else np.linspace(0.0, 1.0, 101)
        cap = np.max(spike(among), where=np.abs(among - 0.37) > 0.06, initial=0.0)
        return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + 0.3 * np.asarray(m) + np.minimum(spike(nodes), cap)


@pytest.mark.parametrize(
    "over",
    [
        "the grid",
        pytest.param(
            "the batch",
            marks=pytest.mark.xfail(
                strict=True, raises=pytest.fail.Exception, reason="#3044: a class's reads in a solve are not compared"
            ),
        ),
    ],
)
def test_a_hamiltonian_written_as_a_class_is_compared_where_a_solve_reads_it(over):
    """The construction's check reads no node near the peak, where alone the two reads differ."""
    built = problem((101,), Capped(over))
    solve = functools.partial(built.solve, max_iterations=1, tolerance=1e-6, verbose=False)
    if over == "the grid":
        solve()
    else:
        with pytest.raises(ReadsDisagreeError):
            solve()
