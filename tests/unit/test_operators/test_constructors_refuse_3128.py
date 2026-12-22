"""Which geometries the operator constructors refuse, each by name and when the operator is built (#3128)."""

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFVMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import Hyperrectangle, Mesh2D, TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.operators import advection_operator, divergence_operator, gradient_operator, laplacian_operator
from mfgarchon.operators.differential.constructors import _gap_spread
from tests.conftest import network_model_form

BC = no_flux_bc(dimension=2)
CONSTRUCTORS = {
    "laplacian_operator": laplacian_operator,
    "gradient_operator": gradient_operator,
    "divergence_operator": divergence_operator,
    "advection_operator": lambda geometry, bc: advection_operator(geometry, np.ones((2, 5, 5)), bc=bc),
}


def _box():
    return Hyperrectangle(np.array([[0.0, 1.0], [0.0, 1.0]]))


def _mesh():
    import skfem

    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata

    mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    mesh.mesh_data = skfem_to_meshdata(skfem.MeshTri().refined(2))
    return mesh


def _network():
    network = GridNetwork(width=3, height=3)
    network.create_network()
    return network


NOT_A_GRID = {
    "implicit": (_box, "Hyperrectangle.*no finite differences"),
    "mesh": (_mesh, "Mesh2D.*The FEM solvers"),
    "network": (_network, r"GridNetwork.*get_graph_laplacian\(\)"),
}


@pytest.mark.parametrize("kind", CONSTRUCTORS)
@pytest.mark.parametrize("geometry", NOT_A_GRID)
def test_a_geometry_that_is_no_grid_is_refused_by_name(kind, geometry):
    build, says = NOT_A_GRID[geometry]
    with pytest.raises(TypeError, match=f"{kind} needs a CartesianGrid with uniform spacing, and got a {says}"):
        CONSTRUCTORS[kind](build(), bc=BC)


@pytest.mark.parametrize("kind", CONSTRUCTORS)
def test_a_graded_axis_is_refused_by_number(kind):
    axes = [np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 5) ** 2]
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * 2,
        Nx_points=[5, 5],
        spacing_type="custom",
        custom_coordinates=axes,
        boundary_conditions=BC,
    )
    with pytest.raises(ValueError, match=rf"{kind} needs .* graded on axes \[1\].* 0\.86 on axis 1"):
        CONSTRUCTORS[kind](grid, bc=BC)


@pytest.mark.parametrize(
    ("nodes", "even"),
    [
        (np.linspace(0.0, 1.0, 21), True),
        (np.linspace(0.0, 1.0, 21).astype(np.float32), True),
        (np.arange(11), True),
        (list(range(11)), True),
        (np.round(np.linspace(0.0, 1.0, 31), 6), False),
    ],
    ids=["float64", "float32", "integer", "list of int", "rounded by hand"],
)
def test_an_axis_is_even_up_to_the_rounding_of_its_own_nodes(nodes, even):
    assert (_gap_spread(np.asarray(nodes)) == 0.0) is even


@pytest.mark.parametrize("kind", CONSTRUCTORS)
def test_no_condition_is_refused_where_an_axis_has_walls(kind):
    """The control is the torus, where ``None`` is true."""
    cylinder = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[5, 5], periodic_dims=(0,), boundary_conditions=BC)
    with pytest.raises(ValueError, match=r"\[1\]"):
        CONSTRUCTORS[kind](cylinder, bc=None)
    torus = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[5, 5], periodic_dims=(0, 1))
    CONSTRUCTORS[kind](torus, bc=None)


def _problem(domain, *, on_a_network):
    if on_a_network:
        return network_model_form(domain, T=0.1, Nt=2, volatility=0.0)
    model = Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.3)
    conditions = Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.1)
    return MFGProblem(model=model, domain=domain, conditions=conditions, Nt=2)


@pytest.mark.parametrize("geometry", NOT_A_GRID)
def test_fp_fvm_refuses_a_geometry_that_is_no_grid_when_it_is_built(geometry):
    build, says = NOT_A_GRID[geometry]
    problem = _problem(build(), on_a_network=geometry == "network")
    with pytest.raises(TypeError, match=f"FPFVMSolver needs .* got a {says}"):
        FPFVMSolver(problem)
