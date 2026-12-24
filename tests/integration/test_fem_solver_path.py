"""Integration tests for the FEM solver *classes* (not raw assembly).

Before these, no test instantiated ``HJBFEMSolver`` / ``FPFEMSolver`` — ``test_fem_coupled_mfg.py``
hand-rolls a driftless Picard loop on raw ``K``/``M`` and never touches the solver classes, so the
FEM solver path was unverified. These tests pin the three things the FEM-readiness survey found
broken and that this change fixes:

1. the factory can build a FEM pair (the ``_scheme_family``/duality wiring),
2. the FP advection operator is mass-conserving (the ``-C^T`` fix),
3. a pre-built mesh can be injected without gmsh (the ``generate_mesh`` memoization).

The seams of the coupled-FEM chain are closed: the BC accessor returns a real ``BoundaryConditions`` (seam 1),
``meshdata_to_skfem`` tags axis-aligned named walls so Dirichlet segments resolve (seam 2, #607), and
``FixedPointIterator`` takes an unstructured mesh, so coupled FEM is exercised through ``problem.solve``.
"""

from __future__ import annotations

import pytest

import numpy as np

skfem = pytest.importorskip("skfem", reason="scikit-fem required for FEM tests")


def _fem_problem(refine: int = 2, mesh=None, side: float = 1.0, m_initial=lambda x: 1.0):
    """A gmsh-free 2D FEM MFG problem on a square: a skfem built-in mesh injected as MeshData."""
    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.boundary import no_flux_bc
    from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

    mesh = skfem.MeshTri.init_sqsymmetric().refined(refine) if mesh is None else mesh
    geom = Mesh2D(domain_type="rectangle", bounds=(0.0, side, 0.0, side))
    geom.mesh_data = skfem_to_meshdata(mesh)
    # BC attaches to the GEOMETRY; MFGProblem(boundary_conditions=) is refused (#2667). The geometry BC accessor
    # then surfaces it to the solver.
    geom.boundary_conditions = no_flux_bc(dimension=2)
    components = MFGComponents(
        m_initial=m_initial,
        u_terminal=lambda x: 0.0,
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0),
            # f(m) = m is a congestion cost (#2375 ruling 3), so the MFG is monotone, which is what
            # this test wants: with the sign reversed the coupling aggregates and the coupled fixed
            # point diverges.
            coupling=lambda m: m,
            coupling_dm=lambda m: 1.0,
        ),
    )
    problem = MFGProblem(
        geometry=geom,
        T=0.2,
        Nt=5,
        volatility=0.3,
        components=components,
    )
    return problem, mesh


@pytest.mark.integration
class TestFEMSolverPath:
    @pytest.mark.parametrize("order", [1, 2])
    def test_fp_advection_is_mass_conserving(self, order):
        """The FP advection operator must have zero column sums (mass conservation). The raw
        convective form ``C[i,j] = ∫ φ_i (v·∇φ_j)`` does NOT (column sums ≈ ∫ v·∇φ_j); the
        operator is assembled as ``-C^T`` whose column sums vanish since ``Σ_i φ_i = 1``. A random
        value function gives a non-divergence-free drift, so this fails on the prior ``+C``.

        Parametrized over P1 and P2: the ``-C^T`` mass-conservation property is *order-agnostic*
        (partition of unity ``Σ_i φ_i = 1`` holds for any Lagrange order), so P2 must conserve
        mass exactly as P1 does — a regression guard for the P2 FEM path (#470)."""
        from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver

        problem, _ = _fem_problem()
        fp = FPFEMSolver(problem, order=order)
        u_n = np.random.RandomState(0).rand(fp._basis.N)
        # The library's control reads neither t nor m (#2903).
        advection = fp._build_advection(u_n, t=0.0, m_n=np.ones_like(u_n))
        max_col_sum = float(np.abs(np.asarray(advection.sum(axis=0)).ravel()).max())
        assert max_col_sum < 1e-12, f"FP advection (P{order}) not mass-conserving: max|col sum|={max_col_sum:.2e}"

    def test_gmsh_free_mesh_injection_is_returned_as_is(self):
        """generate_mesh() returns a pre-populated mesh_data unchanged (gmsh-free injected-mesh
        path / idempotent memoization) — gmsh is not importable in the default install."""
        from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
        from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

        mesh_data = skfem_to_meshdata(skfem.MeshTri.init_sqsymmetric().refined(1))
        geom = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
        geom.mesh_data = mesh_data
        assert geom.generate_mesh() is mesh_data


@pytest.mark.integration
class TestFEMBoundaryConditionResolution:
    """Seam 1 of the coupled-FEM chain: the FEM solver must receive a real ``BoundaryConditions``
    (or ``None``), NOT the boundary-handler metadata dict that ``UnstructuredMesh.
    get_boundary_conditions()`` used to return — that dict shadowed the real BC and crashed the
    bc_adapter with ``'dict' object has no attribute 'segments'``."""

    def test_mesh_bc_accessor_returns_bc_or_none_not_dict(self):
        from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
        from mfgarchon.geometry.boundary import no_flux_bc
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions
        from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

        geom = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
        geom.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_sqsymmetric().refined(1))
        # no BC attached -> None (previously a {"type": "unstructured_mesh", ...} metadata dict)
        assert geom.get_boundary_conditions() is None
        # attached BC -> the real object
        geom.boundary_conditions = no_flux_bc(dimension=2)
        assert isinstance(geom.get_boundary_conditions(), BoundaryConditions)

    def test_fem_solver_receives_real_boundary_conditions(self):
        from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions

        problem, _ = _fem_problem()  # helper attaches no_flux_bc to the geometry
        fp = FPFEMSolver(problem)
        assert isinstance(fp._bc, BoundaryConditions)
        assert fp._is_pure_neumann()  # no-flux is natural/Neumann

    def test_robin_fem_bc_no_longer_raises_in_condensation_adapter(self):
        """Robin is now an OPERATOR AUGMENTATION (D-scaled FacetBasis boundary mass + load folded
        into ``M/dt + D*K`` via the solver's ``_robin_operator_terms`` hook), not a condensation
        case (Issue #1237). So the coefficient-blind condensation adapter treats Robin as a no-op
        (Robin dofs stay free) rather than raising. Full physics is covered in test_fem_robin_bc.py."""
        from mfgarchon.alg.numerical.fem.assembly import assemble_stiffness, create_basis
        from mfgarchon.alg.numerical.fem.bc_adapter import apply_bc_to_fem_system
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions
        from mfgarchon.geometry.boundary.types import BCSegment, BCType

        mesh = skfem.MeshTri.init_sqsymmetric().refined(1).with_boundaries({"x_min": lambda x: np.isclose(x[0], 0.0)})
        basis = create_basis(mesh, order=1)
        A = assemble_stiffness(basis)
        rhs = np.zeros(basis.N)
        bc = BoundaryConditions(
            dimension=2,
            segments=[BCSegment(name="wall", bc_type=BCType.ROBIN, alpha=1.0, beta=1.0, value=0.0, boundary="x_min")],
            default_bc=BCType.NO_FLUX,
        )
        A_out, rhs_out = apply_bc_to_fem_system(A, rhs, basis, bc)  # must not raise
        # No Dirichlet segment -> no condensation; system returned unchanged (Robin handled upstream).
        assert A_out.shape == A.shape
        assert np.array_equal(rhs_out, rhs)

    def test_coupled_fem_no_flux_runs_and_conserves_mass(self):
        """A coupled FEM solve on a mesh reports the density's mass (#3065). The square has side 2 and uneven triangles,
        and the density 1 + x, which P1 holds exactly, has mass 8 on it: at no flux every level has it, since the FP
        advection is the ``-C^T`` form. The report names the measure and says the mass is not 1.

        An order-2 mesh, whose edge midpoints are vertices in no cell, has no measure at each of its points. Its P2 solve
        runs, the user is told the mass is not known and why, and the result has no mass error rather than a number."""
        x = 2.0 * np.linspace(0.0, 1.0, 7) ** 1.7
        mesh = skfem.MeshTri.init_tensor(x, np.linspace(0.0, 2.0, 5))
        with pytest.warns(UserWarning, match=r"initial density mass 8 on the mesh measure, not 1"):
            problem, _ = _fem_problem(mesh=mesh, side=2.0, m_initial=lambda x: 1.0 + x[0])
        assert problem.initial_mass == pytest.approx(8.0, rel=1e-13)
        result = problem.solve(max_iterations=40, verbose=False)
        assert np.ptp(result.M[-1]) < 0.9 * np.ptp(result.M[0]), "the density did not move, so nothing was conserved"
        np.testing.assert_allclose(problem.spatial_measure().integrate(result.M), 8.0, rtol=1e-12)
        assert 0.0 <= result.mass_conservation_error < 1e-12

        order_2 = skfem.MeshTri2.from_mesh(mesh)
        outside = order_2.p.shape[1] - mesh.p.shape[1]
        with pytest.warns(
            UserWarning,
            match=rf"initial density mass is not known: {outside} of this Mesh2D's {order_2.p.shape[1]} points are in no",
        ):
            problem, _ = _fem_problem(mesh=order_2, side=2.0, m_initial=lambda x: 1.0 + x[0])
        assert problem.initial_mass_measure == "point-average"
        assert problem.solve(scheme="fem_p2", max_iterations=3, verbose=False).mass_conservation_error is None


@pytest.mark.integration
class TestFEMFacetBoundaryTags:
    """Seam 2 of the coupled-FEM chain (#607): meshdata_to_skfem tags axis-aligned wall facets as
    named boundaries (x_min/x_max/...), so a BCSegment(boundary="x_min") resolves to the correct
    facet set. Before this, mesh.boundaries was None and the Dirichlet path crashed with
    "argument of type 'NoneType' is not iterable"."""

    def test_named_axis_walls_are_tagged(self):
        from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver

        problem, _ = _fem_problem()
        fp = FPFEMSolver(problem)
        assert set(fp._skfem_mesh.boundaries) == {"x_min", "x_max", "y_min", "y_max"}

    def test_dirichlet_segment_resolves_to_correct_wall_dofs(self):
        from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver
        from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
        from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
        from mfgarchon.core.mfg_components import MFGComponents
        from mfgarchon.core.mfg_problem import MFGProblem
        from mfgarchon.geometry.boundary.conditions import BCSegment, BCType, BoundaryConditions
        from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

        geom = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
        geom.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_sqsymmetric().refined(2))
        geom.boundary_conditions = BoundaryConditions(
            segments=[BCSegment(name="inlet", bc_type=BCType.DIRICHLET, boundary="x_min", value=0.0)],
            dimension=2,
            default_bc=BCType.NO_FLUX,
        )
        components = MFGComponents(
            m_initial=lambda x: 1.0,
            u_terminal=lambda x: 0.0,
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
            ),
        )
        problem = MFGProblem(geometry=geom, T=0.2, Nt=5, volatility=0.3, components=components)
        fp = FPFEMSolver(problem)
        dofs, _vals = fp._dirichlet_dofs_and_values()  # previously raised NoneType-not-iterable
        assert len(dofs) > 0
        # every constrained dof is on the x_min wall, not the whole boundary
        assert np.allclose(fp._skfem_mesh.p[0, dofs], 0.0)
        assert len(dofs) < len(fp._skfem_mesh.boundary_nodes())  # a wall, not all boundary

    def test_named_boundary_untagged_fails_loud_but_none_falls_back(self):
        """Issue #1489 (F3): a NAMED boundary absent from mesh.boundaries must RAISE (silently applying
        a one-wall Dirichlet to the whole boundary is the bug); only boundary=None falls back to the
        whole boundary — and that fallback resolves ALL boundary DOFs, incl. P2 edge DOFs (F2)."""
        from mfgarchon.alg.numerical.fem.assembly import create_basis
        from mfgarchon.alg.numerical.fem.bc_adapter import get_dirichlet_dofs_and_values
        from mfgarchon.geometry.boundary.conditions import BCSegment, BCType, BoundaryConditions

        mesh = skfem.MeshTri.init_sqsymmetric().refined(1)  # raw skfem mesh: boundaries is None
        assert mesh.boundaries is None
        basis = create_basis(mesh, order=2)  # P2, so the fallback must include edge DOFs (F2)

        named = BCSegment(name="d", bc_type=BCType.DIRICHLET, boundary="x_min", value=0.0)
        with pytest.raises(ValueError, match=r"names boundary='x_min', which this mesh does not resolve"):
            get_dirichlet_dofs_and_values(basis, BoundaryConditions(dimension=2, segments=[named]))

        whole = BCSegment(name="all", bc_type=BCType.DIRICHLET, boundary=None, value=0.0)
        dofs, _ = get_dirichlet_dofs_and_values(basis, BoundaryConditions(dimension=2, segments=[whole]))
        # F2: get_dofs on the boundary facets includes P2 edge-midpoint DOFs (> vertex-only count)
        assert len(dofs) == len(set(basis.get_dofs(mesh.boundary_facets()).flatten().tolist()))
        assert len(dofs) > len(mesh.boundary_nodes())  # strictly more than vertices-only (the F2 bug)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_fem_solvers_fail_loud_on_non_mesh_geometry():
    """Issue #1489: a FEM solver on a non-mesh geometry (TensorProductGrid, no mesh_data attribute)
    must raise a CLEAR ValueError naming the geometry, not a cryptic AttributeError. The prior guard
    accessed `.mesh_data` directly, so it AttributeError'd before the message that named TensorProductGrid.

    And a mesh with vertices in no element among the used ones, one of them at the origin, where FP-FEM returned NaN
    (#3147). The scikit-fem call the message names makes a mesh both solvers accept. An order-2 mesh, whose edge
    midpoints follow the vertices and are in no element, is accepted as it is."""
    from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver
    from mfgarchon.alg.numerical.fem.hjb_fem_solver import HJBFEMSolver
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import no_flux_bc

    geom = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
    comp = MFGComponents(
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
        ),
    )
    problem = MFGProblem(geometry=geom, T=0.2, Nt=5, volatility=0.3, components=comp)
    for solver_cls in (HJBFEMSolver, FPFEMSolver):
        with pytest.raises(ValueError, match=r"mesh_data|Mesh2D"):
            solver_cls(problem)

    _, mesh = _fem_problem()
    lone = skfem.MeshTri(np.insert(mesh.p, [5, 5], [[0.3, 0.0], [0.7, 0.0]], axis=1), mesh.t + 2 * (mesh.t >= 5))
    for solver_cls in (HJBFEMSolver, FPFEMSolver):
        with pytest.raises(ValueError, match=r"in no element among those its elements use: 2, the first at index 5\."):
            solver_cls(_fem_problem(mesh=lone)[0])
        solver_cls(_fem_problem(mesh=lone.remove_unused_nodes())[0])
        solver_cls(_fem_problem(mesh=skfem.MeshTri2.from_mesh(mesh))[0])
