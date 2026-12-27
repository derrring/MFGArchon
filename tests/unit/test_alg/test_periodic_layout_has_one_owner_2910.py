"""#2910: how many distinct nodes each wrapping axis spans on a Cartesian grid has one owner, `periodic_axis_spans`, and
its readers report what it says.

The oracles of the approved plan (#2910, issuecomment-6724735013), stage 1:
- cross-reader identity: each reader gives the span the rule gives. The rule, written here independently of the code:
  an axis that does not wrap has no span; one that wraps spans n - 1 distinct nodes where its last node repeats node 0
  (endpoint-inclusive), and n where it is distinct (endpoint-exclusive);
- twin nodes equal: on an endpoint-inclusive grid every FP solver returns node 0 and its repeat equal, from a value
  field whose repeat differs from node 0 (#2909 review 3, SF5).
FP-Particle's row is ``xfail(strict=True)``: its density does not close at the seam, which is #2804 and not a matter of
who decides the layout. When it turns green its strict XPASS fails the run and prints the reason, which says what to do.
"""

import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.fixed_point_utils import compute_fp_velocity_field
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPFVMSolver, FPParticleSolver, FPSLSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBSemiLagrangianSolver, HJBWENOSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.grids.tensor_grid import periodic_axis_spans
from tests.conftest import periodic_user_grid

N = 9

#: domain -> (the grid's keywords besides its bounds and nodes, the span the rule gives on each axis of an
#: endpoint-inclusive 9 x 9 grid). "uniform" is the torus, keyed as before #3125, when a uniform periodic BC declared it.
DOMAINS = {
    "uniform": (lambda: {"periodic_dims": (0, 1)}, (N - 1, N - 1)),
    "cylinder, x wraps": (
        lambda: {"periodic_dims": (0,), "boundary_conditions": no_flux_bc(dimension=2)},
        (N - 1, None),
    ),
    "cylinder, y wraps": (
        lambda: {"periodic_dims": (1,), "boundary_conditions": no_flux_bc(dimension=2)},
        (None, N - 1),
    ),
}


def _grid(**kwargs):
    return TensorProductGrid(bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[N, N], **kwargs)


@pytest.mark.parametrize("domain", list(DOMAINS))
def test_the_layout_owner_gives_the_span_the_rule_gives(domain):
    make, expected = DOMAINS[domain]
    assert periodic_axis_spans(_grid(**make())) == expected


def _mixed(**kwargs):
    """Axis 0 endpoint-inclusive (11 nodes, x[-1] = 1), axis 1 endpoint-exclusive (10 nodes, y[-1] = 0.9)."""
    return TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[11, 10],
        spacing_type="custom",
        custom_coordinates=[np.linspace(0, 1, 11), np.linspace(0, 1, 10, endpoint=False)],
        **kwargs,
    )


#: case -> (the axes the grid declares periodic, the spans the rule gives). On a grid whose axes differ in layout the owner
#: reads each periodic axis's layout on its own (#2916 review 1, X1).
MIXED = {
    "a cylinder over the inclusive axis": ((0,), (10, None)),
    "a cylinder over the exclusive axis": ((1,), (None, 10)),
}


@pytest.mark.parametrize("case", list(MIXED))
def test_a_grid_whose_axes_differ_binds_the_layout_of_the_axes_its_bc_wraps(case):
    axes, spans = MIXED[case]
    assert periodic_axis_spans(_mixed(periodic_dims=axes, boundary_conditions=no_flux_bc(dimension=2))) == spans


def test_the_layout_owner_reads_each_wrapped_axis_of_a_grid_whose_axes_differ():
    assert periodic_axis_spans(_mixed(periodic_dims=(0, 1))) == (10, 10)


class _Recording(SeparableHamiltonian):
    """The library quadratic H, recording where the velocity builder asks for its control."""

    def __init__(self):
        super().__init__(QuadraticControlCost(control_cost=1.0))
        self.points = []

    def evaluate_optimal_control(self, state):
        self.points.append(np.asarray(state.x, dtype=float).ravel())
        return super().evaluate_optimal_control(state)


def _problem_1d(n=21):
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], periodic_dims=(0,))
    return MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.3),
        domain=grid,
        conditions=Conditions(
            m_initial=lambda x: 1.0 + 0.5 * np.cos(2 * np.pi * np.asarray(x[0])), u_terminal=lambda x: 0.0, T=0.3
        ),
        Nt=6,
    )


def test_the_velocity_builder_asks_at_the_faces():
    """The faces sit midway between neighbours, inside the domain (#2909 review 3, SF10). The face across the wrap is
    #2904's census's to pin."""
    problem, n = _problem_1d(), 21
    x = np.linspace(0.0, 1.0, n)
    U = np.stack([0.3 * np.sin(2 * np.pi * x) + 0.2 * x] * 2)
    recording = _Recording()
    compute_fp_velocity_field(problem, U, np.ones_like(U), recording)
    np.testing.assert_allclose(np.concatenate(recording.points[:1]), 0.5 * (x[:-1] + x[1:]), atol=1e-14)


class _Problem:
    def __init__(self, geometry, bc):
        self.geometry, self.dt, self._bc = geometry, 0.05, bc

    def get_boundary_conditions(self):
        return self._bc


@pytest.mark.parametrize(
    "solver",
    [
        "FP-FDM",
        "FP-FVM",
        "FP-SL",
        pytest.param(
            "FP-Particle",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="remove this xfail: #2804 is fixed, and the particle density now closes at the seam",
            ),
        ),
    ],
)
def test_every_fp_solver_returns_twin_nodes_equal(solver):
    problem, n = _problem_1d(), 21
    x = np.linspace(0.0, 1.0, n)
    m0 = 1.0 + 0.5 * np.cos(2 * np.pi * x)
    U = np.stack([0.3 * np.sin(2 * np.pi * x) + 0.2 * x] * (problem.Nt + 1))
    make = {
        "FP-FDM": lambda: FPFDMSolver(problem),
        "FP-FVM": lambda: FPFVMSolver(problem),
        "FP-SL": lambda: FPSLSolver(problem),
        "FP-Particle": lambda: FPParticleSolver(problem, num_particles=4000, seed=0),
    }[solver]
    M = np.asarray(make().solve_fp_system(m0, potential_field=U, show_progress=False))
    np.testing.assert_allclose(M[:, 0], M[:, -1], atol=1e-12 * np.abs(M).max())


_QUADRATIC = SeparableHamiltonian(QuadraticControlCost(control_cost=1.0))


def _on(domain):
    """The problem the FP solvers read; its m_initial is never solved from (each solve is handed m0), so the mass report
    MFGProblem makes for it is silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(
            model=Model(hamiltonian=_QUADRATIC, volatility=0.3),
            domain=domain,
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.5),
            Nt=6,
        )


def _solve(problem, mesh, solver):
    """``solver``'s value function or density from a periodic U and m0 on ``mesh``."""
    U = np.stack([sum(0.3 * np.sin(2 * np.pi * x + k) for k, x in enumerate(mesh))] * (problem.Nt + 1))
    m0 = 1.0 + 0.5 * np.prod([np.cos(2 * np.pi * x) for x in mesh], axis=0)
    M = np.stack([m0] * (problem.Nt + 1))
    name, _, how = solver.partition(", ")
    if name.startswith("HJB"):
        return np.asarray(HJB[name](problem).solve_hjb_system(M, U[-1], U))
    fp = (
        FPFVMSolver(problem, reconstruction="muscl" if "muscl" in how else "upwind")
        if name == "FP-FVM"
        else FPFDMSolver(problem)
    )
    if "nodes" in how:
        nodal = np.stack([0.5 * np.cos(2 * np.pi * x + 0.7) for x in mesh], axis=-1)
        drift = np.stack([nodal[..., 0] if len(mesh) == 1 else nodal] * (problem.Nt + 1))
        return np.asarray(fp.solve_fp_system(m0, drift_field=drift, show_progress=False))
    if "value" in how:
        return np.asarray(fp.solve_fp_system(m0, potential_field=U, show_progress=False))
    velocity = compute_fp_velocity_field(problem, U, M, _QUADRATIC)
    return np.asarray(fp.solve_fp_system(m0, drift_field=velocity, show_progress=False))


HJB = {"HJB-FDM": HJBFDMSolver, "HJB-WENO": HJBWENOSolver, "HJB-SL": HJBSemiLagrangianSolver}

#: (dimension, solver) -> what its refusal of the exclusive layout says, where it is refused.
EXCLUSIVE_LIMITS = {
    (1, "velocity"): r"has 20 faces, one per node, and 20 face velocities cannot be told from velocities at the nodes",
    (1, "HJB-SL"): r"axis 0 of this UserGrid is periodic and its last node, of 20, is distinct from node 0",
    (2, "HJB-SL"): r"axis 0 of this UserGrid is periodic and its last node, of 8, is distinct from node 0",
}


@pytest.mark.parametrize(
    ("dimension", "solver"),
    [(d, route) for d in (1, 2, 3) for route in ("value", "velocity")]
    + [
        (d, solver)
        for d in (1, 2)
        for solver in (
            "HJB-FDM",
            "HJB-WENO",
            "HJB-SL",
            "FP-FVM, value, upwind",
            "FP-FVM, value, muscl",
            "FP-FVM, nodes, upwind",
        )
    ],
)
def test_one_torus_in_two_layouts_gives_one_density(dimension, solver):
    """The oracle of the exclusive layout, one torus in two layouts (#2916 review 1, approver's ruling on item 3): the
    n nodes x = k / n of an exclusive user grid are the first n of an inclusive TensorProductGrid of n + 1 nodes, so on
    them a solver's answer must agree, or the exclusive grid is refused by name (`EXCLUSIVE_LIMITS`). "value" and
    "velocity" are FP-FDM's two routes. The user grid answers its own index maps (`periodic_user_grid`)."""
    n = {1: 20, 2: 8, 3: 4}[dimension]
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * dimension,
        Nx_points=[n + 1] * dimension,
        periodic_dims=tuple(range(dimension)),
    )
    route = f"FP-FDM, {solver}" if solver in ("value", "velocity") else solver
    oracle = _solve(_on(grid), np.meshgrid(*grid.coordinates, indexing="ij"), route)
    exclusive, mesh = periodic_user_grid(dimension, n, "exclusive")
    if (dimension, solver) in EXCLUSIVE_LIMITS:
        with pytest.raises(NotImplementedError, match=EXCLUSIVE_LIMITS[dimension, solver]):
            _solve(_on(exclusive), mesh, route)
        return
    shared = (slice(None), *[slice(0, n)] * dimension)
    np.testing.assert_allclose(_solve(_on(exclusive), mesh, route)[shared], oracle[shared], rtol=0, atol=1e-10)
    if dimension == 1 and solver.startswith("FP-FVM, value"):
        # The builder's n faces of the inclusive grid, the seam's among them, are the ones FP-FVM forms from U.
        faces = _solve(_on(grid), np.meshgrid(*grid.coordinates, indexing="ij"), route.replace("value", "velocity"))
        np.testing.assert_allclose(faces, oracle, rtol=0, atol=1e-12)
        with pytest.raises(NotImplementedError, match="so it has 20 faces, and a face-centered drift_field of 19"):
            FPFVMSolver(_on(exclusive)).solve_fp_system(np.ones(20), drift_field=np.ones((7, 19)))


def test_the_builder_checks_u_against_the_grid_before_reading_the_layout():
    """#2756's shape check runs before the layout's 1-D check (#2916 review 2, B2): a U one node short on a periodic
    TensorProductGrid is refused for its shape, not as the exclusive layout its node count would suggest."""
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], periodic_dims=(0,))
    U = np.ones((2, 20))
    with pytest.raises(ValueError, match=r"U has spatial shape \(20,\).* no tensor grid of that shape .*\(#2756\)"):
        compute_fp_velocity_field(_Problem(grid, grid.get_boundary_conditions()), U, U, _QUADRATIC)


def test_data_with_two_values_at_a_repeated_node_are_refused():
    """#2906: x[0] and x[-1] of a periodic axis are one point, and data that differ there were solved in silence.
    Refused at the build; through the value function; and where only the FP step reads them, by name. Rounding is no
    second value: not on a box so long that every entry of the Laplacian is small, nor in data that are zero up to it."""

    def solve(length=1.0, m_initial=None, u_terminal=None, potential=None, rtol=None, **sources):
        problem = MFGProblem(
            model=Model(
                hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0), potential=potential),
                volatility=0.3 * length,
            ),
            domain=TensorProductGrid(bounds=[(0.0, length)], Nx_points=[21], periodic_dims=(0,)),
            conditions=Conditions(
                m_initial=m_initial or (lambda x: (1.0 + 0.0 * x[0]) / length),
                u_terminal=u_terminal or (lambda x: np.sin(2 * np.pi * x[0] / length)),
                T=0.5,
            ),
            Nt=10,
            **sources,
        )
        pair = {"hjb_solver": HJBFDMSolver(problem, newton_tolerance=rtol), "fp_solver": FPFDMSolver(problem)}
        return problem.solve(**pair, max_iterations=50, tolerance=rtol or 1e-6, verbose=False)

    with pytest.raises(ValueError, match="m_initial"):
        solve(m_initial=lambda x: 1.0 + 0.5 * x[0])
    with pytest.raises(ValueError, match="value function"):
        solve(potential=lambda t, x: x[0])
    with pytest.raises(ValueError, match="source_term_fp"):
        solve(source_term_fp=lambda t, x: 0.1 * (x[0] - 0.5))
    assert solve(length=1e7, rtol=1e-3).converged

    def zero(x):
        return np.sin(2 * np.pi * x[0] - 1.6) ** 2 + np.cos(2 * np.pi * x[0] - 1.6) ** 2 - 1.0

    assert zero((0.0,)) != zero((1.0,))
    assert solve(u_terminal=zero, source_term_fp=lambda t, x: zero(x)).converged


def test_an_array_whose_spacing_fits_neither_layout_is_refused():
    """12 nodes at h = 0.1 on a period of 1.0 give L/h = 10, neither 11 (the last node the first's twin) nor 12: an array
    that still holds its ghost nodes, say. The layout owner refuses it (`periodic_layout`), asked through
    `periodic_spans` when the matrix is assembled; a reader that wrapped it as either layout would return a wrong
    result (#3125)."""
    from mfgarchon.operators import LaplacianOperator

    laplacian = LaplacianOperator(spacings=(0.1,), field_shape=(12,), periods={0: 1.0})
    with pytest.raises(ValueError, match="neither"):
        laplacian.as_scipy_sparse()
