"""#2775: a coupling loop refuses an HJB or FP solver built for a geometry whose points are not those of the problem it
solves, or an HJB solver that would solve with another discount, through one owner, `assert_paired_solver_geometry`."""

from __future__ import annotations

import types
import warnings
from functools import partial

import pytest
import skfem

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FixedPointIterator, MFGResidual, NewtonMFGSolver
from mfgarchon.alg.numerical.coupling.fictitious_play import FictitiousPlayIterator
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.fem import HJBFEMSolver
from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver
from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPParticleSolver
from mfgarchon.alg.numerical.gfdm_components import TaylorLeastSquares
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver
from mfgarchon.alg.numerical.meshless_galerkin import MeshlessGalerkinFPSolver, MeshlessGalerkinHJBSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import Hyperrectangle, Hypersphere, PointCloudGeometry, TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

# Each coupler, as (the name its refusal carries, how it is built from the problem solved and one HJB / FP pair).
_COUPLERS = [
    ("FixedPointIterator", lambda p, h, f: FixedPointIterator(p, h, f)),
    ("FictitiousPlayIterator", lambda p, h, f: FictitiousPlayIterator(p, h, f)),
    ("NewtonMFGSolver", lambda p, h, f: NewtonMFGSolver(p, h, f)),
    ("MFGResidual", lambda p, h, f: MFGResidual(p, h, f)),
    (
        r"MultiPopulationIterator\[population 0\]",
        lambda p, h, f: MultiPopulationIterator(
            MultiPopulationProblem(populations=[p], population_names=["a"]), [h], [f]
        ),
    ),
    (
        r"GraphMFGSolver\[node 0\]",
        lambda p, h, f: GraphMFGSolver([p, p], AdjacencyCoupling(np.ones((2, 2)) - np.eye(2)), [h, h], [f, f]),
    ),
    (
        r"RegimeSwitchingIterator\[regime 0\]",
        lambda p, h, f: RegimeSwitchingIterator(
            [p, p], RegimeSwitchingConfig(transition_matrix=np.array([[-0.1, 0.1], [0.2, -0.2]])), [h, h], [f, f]
        ),
    ),
]


def _problem(domain, conditions=None, *, T=0.3, Nt=4, volatility=0.3, rate=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the density's mass on these measures is not this pin's subject
        return MFGProblem(
            model=Model(
                hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
                volatility=volatility,
                discount_rate=rate,
            ),
            domain=domain,
            conditions=conditions
            or Conditions(
                u_terminal=lambda x: sum((xi - 0.7) ** 2 for xi in x),
                m_initial=lambda x: np.exp(-10 * sum((xi - 0.3) ** 2 for xi in x)),
                T=T,
            ),
            Nt=Nt,
        )


def _mesh(moved):
    """skfem's ``init_sqsymmetric().refined(2)`` on [0, 1]^2, 81 vertices; ``moved`` moves its interior by up to
    0.03."""
    mesh = skfem.MeshTri.init_sqsymmetric().refined(2)
    if moved:
        p = mesh.p.copy()
        inside = (p[0] > 1e-12) & (p[0] < 1 - 1e-12) & (p[1] > 1e-12) & (p[1] < 1 - 1e-12)
        p[:, inside] += 0.03 * np.vstack([np.sin(7 * p[1, inside]), np.cos(5 * p[0, inside])])
        mesh = skfem.MeshTri(p, mesh.t)
    return _on_the_square(mesh)


def _on_the_square(mesh):
    geometry = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    geometry.mesh_data = skfem_to_meshdata(mesh)
    geometry.boundary_conditions = no_flux_bc(dimension=2)
    return geometry


def _grid(upper=1.0):
    return TensorProductGrid(bounds=[(0.0, upper)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))


def _box():
    problem = _problem(Hyperrectangle(np.array([[0.0, 1.0]])))
    problem.components.boundary_conditions = no_flux_bc(dimension=1)
    return problem


_CLOUD = np.linspace(0.0, 1.0, 21)[:, None]  # the grid's 21 nodes, bit for bit
_MOVED_CLOUD = _CLOUD.copy()
_MOVED_CLOUD[1:-1, 0] += 0.02 * np.sin(9 * _CLOUD[1:-1, 0])
_ULP_CLOUD = _CLOUD.copy()
_ULP_CLOUD[10, 0] = np.nextafter(_CLOUD[10, 0], 1.0)


class _CountOnly:
    """A solver to the protocol that reports ``n_dof`` and declares no ``dof_points``."""

    def __init__(self, problem, n_dof):
        self.problem, self.n_dof = problem, n_dof

    def solve_hjb_system(self, *args, **kwargs):  # pragma: no cover - refused before any solve
        raise AssertionError("never reached")

    solve_fp_system = solve_hjb_system


def test_a_pair_whose_halves_hold_their_values_at_other_points_is_refused():
    """#2775's no-cost control and its class, each refused by name when the loop is built.

    - HJB-FEM built on a mesh, the problem solved on the same mesh with its interior moved, 81 vertices each: every
      loop. At bbf94e5e the loops that run on a mesh solved it, FixedPointIterator 3.711e-02 off the pair built on the
      solved mesh (FictitiousPlayIterator refuses every mesh). The FP side too.
    - A meshless Galerkin pair on two clouds of 21 points, the interior of one moved by up to 1.959e-02: at bbf94e5e and
      at fc6c77ea it solved, M 7.675e-02 off the pair on one cloud. A meshless pair sharing one cloud that is not the
      grid's nodes, since the loop hands both halves the problem's data at its nodes: the nodes reversed, at bbf94e5e U
      4.000e-01 and M 8.433e-01 off the pair on the nodes once put back in their order; the moved cloud, U 1.468e-02 and
      M 4.766e-02 off. A meshless HJB on the moved cloud beside an FDM FP: at bbf94e5e, M 7.572e-02 off the HJB on the
      grid's nodes. HJB-FEM P2 beside FP-FEM P1 or P2 on one mesh, whose 289 DOFs are not its 81 vertices.
    - A grid whose coordinates differ from the solved one's by 1.1e-16, and a cloud one ulp off the nodes at one point:
      both comparisons are exact. An FP alone declaring a cloud off the nodes.
    - On an implicit domain, a Hyperrectangle or a Hypersphere, any pair with a declared side: its data have no fixed
      points to check them against (#2778).
      At bbf94e5e a meshless pair on one cloud there, and a meshless HJB beside a particle FP, solved, and fail the
      relabelling oracle by amounts that change from run to run. The refusal reads no points, so numpy's global random
      state, which the domain samples from, does not move.
    - An equal Hyperrectangle built separately, and a grid against a Hyperrectangle either way round: an implicit
      domain is one geometry only as one object.
    - Node, regime or population 1's pair built for node 0's geometry, not its own: each pair is read against its own
      problem.
    - A solver with no ``problem``, on either side; a protocol pair that reports ``n_dof`` only, in either order and as
      floats; and a declared ``dof_points`` that raises AttributeError, which is not read as no declaration.
    - For a problem with a discount, an HJB solver whose ``solve_hjb_system`` does not name the rate: a solver to the
      protocol, and a subclass with a method of its own or of a mixin, where it is built.
    - An HJB solver built for a problem with another rate, or with one where the solved problem has none, or the reverse,
      whether or not it names the rate. Two functions that return one value are two rates.
    """
    solved, built = _problem(_mesh(moved=True)), _problem(_mesh(moved=False))
    for name, make in _COUPLERS:
        with pytest.raises(ValueError, match=rf"^{name}: the HJB solver was built for a Mesh2D whose points are not"):
            make(solved, HJBFEMSolver(built), FPFEMSolver(solved))
    with pytest.raises(
        ValueError, match=r"^FixedPointIterator: the FP solver was built for a Mesh2D whose points are not"
    ):
        FixedPointIterator(solved, HJBFEMSolver(solved), FPFEMSolver(built))

    grid, box = _problem(_grid()), _box()
    points = np.linspace(0.0, 1.0, 101)[:, None]
    gfdm_on_box = HJBGFDMSolver(box, collocation_points=points, stencil=TaylorLeastSquares(delta=0.3, k_neighbors=6))
    for side, hjb, fp in (
        ("HJB", MeshlessGalerkinHJBSolver(box, points, delta=0.05), MeshlessGalerkinFPSolver(box, points, delta=0.05)),
        ("HJB", MeshlessGalerkinHJBSolver(box, points, delta=0.05), FPParticleSolver(box, seed=7)),
        ("FP", gfdm_on_box, MeshlessGalerkinFPSolver(box, points, delta=0.05)),
    ):
        state = np.random.get_state()
        with pytest.raises(
            ValueError,
            match=rf"^FixedPointIterator: the {side} solver declares the points its DOFs sit at, .* Hyperrectangle",
        ):
            FixedPointIterator(box, hjb, fp)
        now = np.random.get_state()
        assert np.array_equal(state[1], now[1]), "the refusal read the implicit domain's points"
        assert state[2:] == now[2:], "the refusal read the implicit domain's points"
    sphere = _problem(Hypersphere(center=[0.5, 0.5], radius=0.5))  # every implicit domain, not one class of it
    declares = _CountOnly(sphere, None)
    declares.dof_points = np.zeros((3, 2))
    with pytest.raises(ValueError, match=r"^FixedPointIterator: the HJB solver declares the points .* Hypersphere"):
        FixedPointIterator(sphere, declares, _CountOnly(sphere, None))
    with pytest.raises(
        ValueError,
        match=r"^FixedPointIterator: the HJB solver was built for a Hypersphere that is not the problem's own",
    ):
        FixedPointIterator(
            sphere, _CountOnly(_problem(Hypersphere(center=[0.5, 0.5], radius=0.5)), None), _CountOnly(sphere, None)
        )
    reversed_nodes = np.ascontiguousarray(_CLOUD[::-1])
    for side, hjb, fp in (
        (
            "HJB",
            MeshlessGalerkinHJBSolver(grid, reversed_nodes, delta=0.18),
            MeshlessGalerkinFPSolver(grid, reversed_nodes, delta=0.18),
        ),
        (
            "HJB",
            MeshlessGalerkinHJBSolver(grid, _MOVED_CLOUD, delta=0.18),
            MeshlessGalerkinFPSolver(grid, _MOVED_CLOUD, delta=0.18),
        ),
        (
            "FP",
            MeshlessGalerkinHJBSolver(grid, _CLOUD, delta=0.18),
            MeshlessGalerkinFPSolver(grid, _MOVED_CLOUD, delta=0.18),
        ),
        (
            "FP",
            MeshlessGalerkinHJBSolver(grid, _CLOUD, delta=0.18),
            MeshlessGalerkinFPSolver(grid, _ULP_CLOUD, delta=0.18),
        ),
        ("HJB", MeshlessGalerkinHJBSolver(grid, _MOVED_CLOUD, delta=0.18), FPFDMSolver(grid)),
        ("FP", HJBFDMSolver(grid), MeshlessGalerkinFPSolver(grid, _MOVED_CLOUD, delta=0.18)),
        ("HJB", HJBFEMSolver(solved, order=2), FPFEMSolver(solved)),
        ("HJB", HJBFEMSolver(solved, order=2), FPFEMSolver(solved, order=2)),
    ):
        with pytest.raises(
            ValueError,
            match=rf"^FixedPointIterator: the {side} solver holds its values at points that are not those of",
        ):
            FixedPointIterator(hjb.problem, hjb, fp)

    with pytest.raises(
        ValueError, match=r"^FixedPointIterator: the HJB solver .* whose points are not .*other coordinates"
    ):
        FixedPointIterator(grid, HJBFDMSolver(_problem(_grid(upper=np.nextafter(1.0, 2.0)))), FPFDMSolver(grid))
    gfdm = HJBGFDMSolver(_box(), collocation_points=_CLOUD, stencil=TaylorLeastSquares(delta=0.3, k_neighbors=6))
    for at, hjb, fp in (
        (box, gfdm, FPParticleSolver(box, seed=7)),
        (grid, gfdm, FPFDMSolver(grid)),
        (box, HJBFDMSolver(grid), FPParticleSolver(box, seed=7)),
    ):
        with pytest.raises(
            ValueError,
            match=r"^FixedPointIterator: the HJB solver was built for a \w+ that is not the problem's own \w+ object",
        ):
            FixedPointIterator(at, hjb, fp)

    near, far = _problem(_grid()), _problem(_grid(2.0))
    q = RegimeSwitchingConfig(transition_matrix=np.array([[-0.1, 0.1], [0.2, -0.2]]))
    hjbs, fps = [HJBFDMSolver(far), HJBFDMSolver(far)], [FPFDMSolver(far), FPFDMSolver(far)]
    for name, make in (
        (
            r"GraphMFGSolver\[node 1\]",
            lambda: GraphMFGSolver([far, near], AdjacencyCoupling(np.ones((2, 2)) - np.eye(2)), hjbs, fps),
        ),
        (r"RegimeSwitchingIterator\[regime 1\]", lambda: RegimeSwitchingIterator([far, near], q, hjbs, fps)),
        (
            r"MultiPopulationIterator\[population 1\]",
            lambda: MultiPopulationIterator(
                MultiPopulationProblem(populations=[far, near], population_names=["a", "b"]), hjbs, fps
            ),
        ),
    ):
        with pytest.raises(
            ValueError, match=rf"^{name}: the HJB solver was built for a TensorProductGrid whose points"
        ):
            make()

    class NoProblem:
        def solve_hjb_system(self, *args, **kwargs):  # pragma: no cover - refused before any solve
            raise AssertionError("never reached")

        solve_fp_system = solve_hjb_system

    for side, hjb, fp in (("HJB", NoProblem(), FPFDMSolver(grid)), ("FP", HJBFDMSolver(grid), NoProblem())):
        with pytest.raises(TypeError, match=rf"^FixedPointIterator: the {side} solver, NoProblem, has no `problem`"):
            FixedPointIterator(grid, hjb, fp)
    untimed = NoProblem()
    untimed.problem = types.SimpleNamespace(geometry=grid.geometry, T=grid.T)
    with pytest.raises(TypeError, match=r"NoProblem.*Nt"):
        FixedPointIterator(grid, untimed, FPFDMSolver(grid))
    for counts in ((21, 25), (25, 21), (21.0, 25.0)):
        with pytest.raises(
            ValueError, match=r"^FixedPointIterator: paired HJB and FP solvers report different DOF counts"
        ):
            FixedPointIterator(grid, _CountOnly(grid, counts[0]), _CountOnly(grid, counts[1]))

    class DeclaresAndFails(_CountOnly):
        @property
        def dof_points(self):
            raise AttributeError("a declared dof_points that fails to read")

    with pytest.raises(AttributeError, match="a declared dof_points that fails to read"):
        FixedPointIterator(grid, DeclaresAndFails(grid, None), FPFDMSolver(grid))

    class SolvesItself(HJBFDMSolver):
        def solve_hjb_system(self, M_density, U_terminal, U_coupling_prev, source_term=None, volatility=None):
            raise AssertionError("never reached")  # pragma: no cover

    class TakesAStep(NoProblem, HJBFDMSolver):
        pass

    half, third, again = (_problem(_grid(), rate=rate) for rate in (0.5, lambda t: 1 / 3, lambda t: 1 / 3))
    other = _problem(_grid(), rate=-3.0)
    for at, built_for in ((half, grid), (grid, half), (half, other), (half, third), (third, again)):
        with pytest.raises(ValueError, match=r"^FixedPointIterator: the HJB solver was built for .* discount_rate="):
            FixedPointIterator(at, HJBFDMSolver(built_for), FPFDMSolver(at))
    with pytest.raises(ValueError, match=r"^FixedPointIterator: the HJB solver was built for .* discount_rate="):
        FixedPointIterator(grid, _CountOnly(half, 21), FPFDMSolver(grid))
    for make in (
        lambda: FixedPointIterator(half, _CountOnly(half, 21), FPFDMSolver(half)),
        lambda: SolvesItself(half),
        lambda: TakesAStep(half),
    ):
        with pytest.raises(NotImplementedError, match="discount_rate"):
            make()


@pytest.mark.parametrize(
    ("other", "named"),
    [({"T": 0.300001}, "T=0.300001"), ({"Nt": 8}, "Nt=8"), ({"volatility": 0.6}, "volatility|σ")],
    ids=["T", "Nt", "volatility"],
)
def test_a_pair_built_for_another_time_grid_or_volatility_is_refused(other, named):
    """The loop would solve the equations that the two solvers were built for, and report them as the problem's."""
    solved, built = _problem(_grid()), _problem(_grid(), **other)
    for name, make in _COUPLERS:
        if name == "MFGResidual" and "volatility" in other:
            continue  # the Newton solver that builds it compares them
        for of_hjb, of_fp in ((built, built), (built, solved), (solved, built)):
            with pytest.raises(ValueError, match=rf"^{name}.*({named})"):
                make(solved, HJBFDMSolver(of_hjb), FPFDMSolver(of_fp))


def test_a_pair_on_the_solved_points_or_undeclared_on_an_implicit_domain_is_admitted():
    """Each loop constructs where the check admits the pair: a half that declares points declares the solved problem's,
    and a half that declares none was built for the solved geometry; on an implicit domain, neither half declares:

    - HJB-FDM built from an equal grid built separately, an equal discount rate and a T that differs by rounding, through
      every loop; at bbf94e5e the pair on an equal grid solved equal to the one built from the problem itself;
    - a meshless pair on one cloud, and a meshless HJB on the grid's nodes beside an FDM FP; and one whose caller moves
      its cloud after building it, which declares the points it was built on (#2779);
    - HJB-FEM P1 beside FP-FEM P1 on a mesh whose DOF coordinates, computed through scikit-fem's element map, are off
      its vertices by a rounding error (#3145);
    - HJB-FEM P1 beside a particle FP. It does not solve, at bbf94e5e or here, for a reason outside this check: the
      particle FP cannot sample its initial density on a mesh (#2757);
    - HJB-GFDM at its own collocation points beside a particle FP on an implicit domain, built from the problem
      solved or from a rebuild that shares its domain object: compared by identity only;
    - a meshless pair on a PointCloudGeometry of its cloud, which the implicit-domain refusal advises.
    """
    solved, twin = _problem(_grid(), rate=2), _problem(_grid(), T=3 * 0.1, rate=2.0)
    assert twin.T != solved.T
    for _, make in _COUPLERS:
        make(solved, HJBFDMSolver(twin), FPFDMSolver(solved))
    grid = _problem(_grid())
    FixedPointIterator(
        grid, MeshlessGalerkinHJBSolver(grid, _CLOUD, delta=0.18), MeshlessGalerkinFPSolver(grid, _CLOUD, delta=0.18)
    )
    FixedPointIterator(grid, MeshlessGalerkinHJBSolver(grid, _CLOUD, delta=0.18), FPFDMSolver(grid))
    moved_later = _CLOUD.copy()
    hjb, fp = (
        MeshlessGalerkinHJBSolver(grid, moved_later, delta=0.18),
        MeshlessGalerkinFPSolver(grid, moved_later, delta=0.18),
    )
    moved_later[:] = _MOVED_CLOUD  # the caller moves its array after the solvers are built (#2779)
    for solver in (hjb, fp):
        assert np.array_equal(solver.dof_points, _CLOUD)
    FixedPointIterator(grid, hjb, fp)
    corners_and_center = np.array([[0.0, 1.0, 1.0, 0.0, 0.1], [0.0, 0.0, 1.0, 1.0, 0.1]])
    fan = np.array([[2, 0, 0, 1], [3, 3, 1, 2], [4, 4, 4, 4]])  # the last side read gives 1 + (0.1 - 1), not 0.1
    rounded = _problem(_on_the_square(skfem.MeshTri(corners_and_center, fan)))
    for solver in (hjb, fp, HJBFEMSolver(rounded, order=2), FPFEMSolver(rounded, order=2)):
        assert not solver.dof_points.flags.writeable
    hjb, fp = HJBFEMSolver(rounded), FPFEMSolver(rounded)
    assert not np.array_equal(hjb.basis.doflocs.T, rounded.geometry.get_spatial_grid()), "the mesh shows no rounding"
    FixedPointIterator(rounded, hjb, fp)
    mesh = _problem(_mesh(moved=False))
    FixedPointIterator(mesh, HJBFEMSolver(mesh), FPParticleSolver(mesh, seed=7))
    box = _problem(Hyperrectangle(np.array([[0.0, 1.0]])))
    points = np.linspace(0.0, 1.0, 101)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the rebuild's density mass is not this pin's subject
        rebuild = box.with_conditions(
            Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: np.exp(-10 * (x[0] - 0.6) ** 2), T=0.3)
        )
    # Each given its boundary conditions after the rebuild, which refuses ones set before it since it drops them
    # (#3018 stage 2); on an implicit domain this is the one way to give them until #2684
    box.components.boundary_conditions = no_flux_bc(dimension=1)
    rebuild.components.boundary_conditions = no_flux_bc(dimension=1)
    assert rebuild.geometry is box.geometry
    for built in (box, rebuild):
        FixedPointIterator(
            box,
            HJBGFDMSolver(built, collocation_points=points, stencil=TaylorLeastSquares(delta=0.3, k_neighbors=6)),
            FPParticleSolver(box, seed=7),
        )
    cloud = _problem(PointCloudGeometry(points.copy()))
    cloud.components.boundary_conditions = no_flux_bc(dimension=1)
    FixedPointIterator(
        cloud, MeshlessGalerkinHJBSolver(cloud, points, delta=0.05), MeshlessGalerkinFPSolver(cloud, points, delta=0.05)
    )


@pytest.mark.parametrize(
    ("solver", "data", "level"),
    [
        (partial(HJBGFDMSolver, stencil=TaylorLeastSquares(delta=0.5)), "u_terminal", -1),
        (partial(MeshlessGalerkinFPSolver, delta=0.5), "m_initial", 0),
    ],
    ids=["HJBGFDMSolver", "MeshlessGalerkinFPSolver"],
)
def test_a_solver_alone_refuses_a_function_read_at_random_points(solver, data, level):
    """With as many points as the domain draws the values fit, and would be read at the wrong points. Values of the
    user's own are at the solver's points."""
    points = TensorProductGrid(
        bounds=[(0.0, 1.0)] * 2, Nx_points=[6, 6], boundary_conditions=no_flux_bc(dimension=2)
    ).get_spatial_grid()
    given = {"u_terminal": lambda x: x[0] ** 2, "m_initial": lambda x: 1.0 + x[0]}

    def alone(given):
        box = Hyperrectangle(np.array([[0.0, 1.0], [0.0, 1.0]]))
        box.num_spatial_points = 36
        hamiltonian = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))
        components = MFGComponents(hamiltonian=hamiltonian, boundary_conditions=no_flux_bc(dimension=2), **given)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return solver(MFGProblem(geometry=box, components=components, T=0.3, Nt=4, volatility=0.3), points)

    with pytest.raises(NotImplementedError, match=data):
        alone(given).solve()
    values = given[data](points.T)
    np.testing.assert_allclose(alone({**given, data: values}).solve()[level], values, atol=1e-12)
