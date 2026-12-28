"""P1 FP-FEM replaces a density step that goes negative by the flux-corrected one (#2888).

Both tests run on triangles with obtuse angles, where even a pure-diffusion step is no M-matrix step, and count the
corrected steps, so a fixture that stops reaching the correction fails.
"""

import pytest
import skfem

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical import weak_form_fp_solver
from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver
from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc
from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

NT = 10
pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")


@pytest.fixture
def corrected(monkeypatch):
    """One entry for each corrected step."""
    calls, limited = [], weak_form_fp_solver.limited
    monkeypatch.setattr(weak_form_fp_solver, "limited", lambda *args: (calls.append(1), limited(*args))[1])
    return calls


def _solver(n: int, sigma: float, m_initial, horizon: float, walls: BoundaryConditions | None = None) -> FPFEMSolver:
    """The unit square in ``n`` x ``n`` nodes, those inside moved by up to 0.3 of a spacing; the control is ``-grad u``."""
    s = np.linspace(0.0, 1.0, n)
    mesh = skfem.MeshTri.init_tensor(s, s)
    points = mesh.p.copy()
    inside = ((points > 1e-9) & (points < 1 - 1e-9)).all(axis=0)
    points[:, inside] += 0.3 / (n - 1) * np.random.default_rng(0).uniform(-1, 1, size=(2, inside.sum()))
    domain = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    domain.mesh_data = skfem_to_meshdata(skfem.MeshTri(points, mesh.t))
    domain.boundary_conditions = no_flux_bc(dimension=2)
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=sigma),
        domain=domain,
        conditions=Conditions(m_initial=m_initial, u_terminal=lambda x: 0.0, T=horizon),
        Nt=NT,
    )
    return FPFEMSolver(problem, boundary_conditions=walls)


def test_a_corrected_step_is_non_negative_and_closes_the_mass_balance(corrected):
    """A crowd driven onto a Robin wall that lets it out, J.n = D (alpha/beta) m. Over a step the mass falls by dt times
    the integral of J.n, on P1 with a lumped boundary mass the trapezoid rule over the wall's nodes. A step whose negative
    values are clipped breaks the balance, and so does a correction that leaves the wall's mass out of what a node holds.
    """
    sigma, rate, horizon = 0.2, 50.0, 0.5
    walls = BoundaryConditions(
        dimension=2,
        segments=[
            BCSegment(name="x_max", bc_type=BCType.ROBIN, alpha=rate, beta=1.0, boundary="x_max"),
            *(BCSegment(name=f, bc_type=BCType.NO_FLUX, boundary=f) for f in ("x_min", "y_min", "y_max")),
        ],
    )
    solver = _solver(17, sigma, lambda x: np.exp(-((x[0] - 0.4) ** 2 + (x[1] - 0.4) ** 2) / 0.03), horizon, walls)
    x = solver.dof_points
    u = 2.0 * ((x[:, 0] - 1.2) ** 2 + (x[:, 1] - 0.5) ** 2)
    m = solver.solve_fp_system(np.asarray(solver.problem.m_initial).ravel(), np.tile(u, (NT + 1, 1)))
    assert len(corrected) == NT

    wall = np.flatnonzero(x[:, 0] > 1 - 1e-9)
    wall = wall[np.argsort(x[wall, 1])]
    let_out = sigma**2 / 2 * rate * np.trapezoid(m[1:, wall], x[wall, 1], axis=1)
    mass = m @ solver.problem.spatial_measure().weights
    assert m.min() >= -1e-15 * m.max()
    assert let_out.max() > 0.1 * mass[0]
    np.testing.assert_allclose(np.diff(mass), -horizon / NT * let_out, rtol=0, atol=1e-13 * mass[0])


def test_the_corrected_step_keeps_the_order(corrected):
    """m = exp(-u/D)/Z is stationary for the control -grad u, whatever u. Its L1 error falls by about 4 when h is halved,
    while the correction acts on both meshes. The low-order step alone, first order, gains 2.3 here."""
    sigma = 0.15
    height, diffusion = 0.3, sigma**2 / 2

    def u(x):
        return height * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])

    fine = np.meshgrid(np.linspace(0, 1, 801), np.linspace(0, 1, 801), indexing="ij")
    total = np.trapezoid(np.trapezoid(np.exp(-u(fine) / diffusion), fine[1], axis=1), fine[0][:, 0])

    def exact(x):
        return np.exp(-u(x) / diffusion) / total

    errors = []
    for n in (33, 65):
        corrected.clear()
        solver = _solver(n, sigma, exact, horizon=0.5)
        x = solver.dof_points.T
        m = solver.solve_fp_system(exact(x), np.tile(u(x), (NT + 1, 1)))
        assert len(corrected) > NT / 4
        errors.append(solver.problem.spatial_measure().weights @ np.abs(m[-1] - exact(x)))
    assert errors[1] < errors[0] / 3.3, errors
