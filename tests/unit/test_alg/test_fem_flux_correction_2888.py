"""P1 FP-FEM replaces a density step that breaks a sign of the exact one by the flux-corrected one (#2888).

The tests run on triangles with obtuse angles, where even a pure-diffusion step is no M-matrix step. Those of a density
count the corrected steps, so a fixture that stops reaching the correction fails.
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
from mfgarchon.geometry.meshes.mesh_3d import Mesh3D

NT = 10
pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")


@pytest.fixture
def corrected(monkeypatch):
    """One entry for each corrected step."""
    calls, limited = [], weak_form_fp_solver.limited
    monkeypatch.setattr(weak_form_fp_solver, "limited", lambda *args: (calls.append(1), limited(*args))[1])
    return calls


def _obtuse(n: int) -> skfem.MeshTri:
    """The unit square in ``n`` x ``n`` nodes, those inside moved by up to 0.3 of a spacing."""
    s = np.linspace(0.0, 1.0, n)
    mesh = skfem.MeshTri.init_tensor(s, s)
    points = mesh.p.copy()
    inside = ((points > 1e-9) & (points < 1 - 1e-9)).all(axis=0)
    points[:, inside] += 0.3 / (n - 1) * np.random.default_rng(0).uniform(-1, 1, size=(2, inside.sum()))
    return skfem.MeshTri(points, mesh.t)


def _solver(mesh, sigma: float, m_initial, horizon: float, walls=None, order: int = 1) -> FPFEMSolver:
    """On ``mesh``, of the unit square or cube, or on ``_obtuse(mesh)``; the control is ``-grad u``."""
    mesh = _obtuse(mesh) if isinstance(mesh, int) else mesh
    if mesh.dim() == 2:
        domain = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    else:
        domain = Mesh3D(domain_type="box", bounds=(0.0, 1.0) * 3)
    domain.mesh_data = skfem_to_meshdata(mesh)
    domain.boundary_conditions = no_flux_bc(dimension=mesh.dim())
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=sigma),
        domain=domain,
        conditions=Conditions(m_initial=m_initial, u_terminal=lambda x: 0.0, T=horizon),
        Nt=NT,
    )
    return FPFEMSolver(problem, order=order, boundary_conditions=walls)


def _exits(dimension: int, *sides: str) -> BoundaryConditions:
    segments = [BCSegment(name=side, bc_type=BCType.DIRICHLET, value=0.0, boundary=side) for side in sides]
    return BoundaryConditions(dimension=dimension, segments=segments, default_bc=BCType.NO_FLUX)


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

    wall = np.flatnonzero(x[:, 0] > 1 - 1e-9)
    wall = wall[np.argsort(x[wall, 1])]
    let_out = sigma**2 / 2 * rate * np.trapezoid(m[1:, wall], x[wall, 1], axis=1)
    mass = m @ solver.problem.spatial_measure().weights
    assert m.min() >= 0
    assert let_out.max() > 0.1 * mass[0]
    np.testing.assert_allclose(np.diff(mass), -horizon / NT * let_out, rtol=0, atol=1e-13 * mass[0])
    assert len(corrected) == NT


def test_no_mass_enters_through_an_exit(corrected):
    """m = 0 on x = 1 lets mass out and none in, so the mass never rises. The drift leads away from the exit, and the first
    Galerkin steps stay non-negative while they let mass in; the later ones go negative too.

    A step on another element is not corrected, and ``entered`` is what each exit lets in, net. On order-2 tetrahedra a
    crowd that only leaves lets in none. On quadrilaterals with exits at x = 0 and x = 1 and u = x, the first moment X of m
    changes over a step by dt times (-mass + what enters at x = 1), and the mass by dt times what enters at both. So the
    two are known from the density alone.
    """
    solver = _solver(17, 0.25, lambda x: 1.0, 0.5, _exits(2, "x_max"))
    x = solver.dof_points[:, 0]
    m = solver.solve_fp_system(np.where(x > 1 - 1e-9, 0.0, 1.0), np.tile(x, (NT + 1, 1)))
    mass = m @ solver.problem.spatial_measure().weights
    assert np.diff(mass).max() <= 1e-13 * mass[0], mass
    assert len(corrected) == NT

    s = np.linspace(0.0, 1.0, 5)
    tetrahedra = skfem.MeshTet2.from_mesh(skfem.MeshTet.init_tensor(s, s, s))
    solver = _solver(tetrahedra, 0.8, lambda x: 1.0, 0.5, _exits(3, "x_max"), order=2)
    x = solver.dof_points[:, 0]
    m = solver.solve_fp_system(np.where(x > 1 - 1e-9, 0.0, np.cos(np.pi * x / 2)), np.zeros((NT + 1, x.size)))
    assert m.min() >= 0
    assert np.diff(m @ solver.problem.spatial_measure().weights).max() < 0
    assert solver.last_negative_density["entered_largest"] == 0

    s = np.linspace(0.0, 1.0, 11)
    solver = _solver(skfem.MeshQuad.init_tensor(s, s), 0.2, lambda x: 1.0, 0.5, _exits(2, "x_min", "x_max"))
    x, weights = solver.dof_points[:, 0], solver.problem.spatial_measure().weights
    m = solver.solve_fp_system(np.where((x > 1e-9) & (x < 1 - 1e-9), 1.0, 0.0), np.tile(x, (NT + 1, 1)))
    mass, moment = m @ weights, m @ (weights * x)
    at_1 = np.diff(moment) + 0.5 / NT * mass[1:]
    at_0 = np.diff(mass) - at_1
    assert at_1.max() > 1e-3 * mass[0]
    assert np.diff(mass).max() < 0
    entered = (np.maximum(at_0, 0) + np.maximum(at_1, 0)) / (np.maximum(m[1:], 0) @ weights)
    np.testing.assert_allclose(solver.last_negative_density["entered"][1:], entered, rtol=0, atol=1e-12)


@pytest.mark.parametrize("signed", [False, True])
def test_the_corrected_step_keeps_the_order(corrected, signed):
    """The L1 error at T falls by about 4 when h is halved.

    From a density: m = exp(-u/D)/Z is stationary for the control -grad u, whatever u, and the correction acts on both
    meshes. The low-order step alone, first order, gains 2.3 here. From data of both signs: cos(pi x) cos(pi y) falls by
    1 + 2 pi^2 D dt a step without a drift. Neither sign's part needs a correction here, so none is made. Corrected as one
    density, where a node gives what it holds and no more, the error stays where it is.
    """
    sigma = 0.3 if signed else 0.15
    height, diffusion = 0.0 if signed else 0.3, sigma**2 / 2

    def u(x):
        return height * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])

    fine = np.meshgrid(np.linspace(0, 1, 801), np.linspace(0, 1, 801), indexing="ij")
    total = np.trapezoid(np.trapezoid(np.exp(-u(fine) / diffusion), fine[1], axis=1), fine[0][:, 0])

    def exact(x, steps):
        if signed:
            return np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]) / (1 + 2 * np.pi**2 * diffusion * 0.5 / NT) ** steps
        return np.exp(-u(x) / diffusion) / total

    errors = []
    for n in (33, 65):
        corrected.clear()
        solver = _solver(n, sigma, lambda x: 1.0, horizon=0.5)
        x = solver.dof_points.T
        m = solver.solve_fp_system(exact(x, 0), np.tile(u(x), (NT + 1, 1)))
        assert signed or len(corrected) > NT / 4
        errors.append(solver.problem.spatial_measure().weights @ np.abs(m[-1] - exact(x, NT)))
    assert errors[1] < errors[0] / 3.3, errors
