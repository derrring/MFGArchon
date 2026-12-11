"""#3080: which configuration of the meshless Galerkin pair a coupled solve accepts, read from one owner,
`meshless_galerkin.pairing`, which compares what the two halves built.

Each row is a class-1 pin: it turns red under the mutant named beside it (#3057 §3 v1.2, §4).

- A pair mismatched in one member is refused, naming the key, through `FictitiousPlayIterator`, a coupler #1489's guard
  never ran in. Mutant: that key dropped from `pair_mismatch`.
- One mismatched pair through each other coupler's constructor and `MFGResidual`; on the three multi-slot couplers the
  mismatch is in slot 1, whose HJB half equals slot 0's FP half. Mutants: the owner's call removed beside one geometry
  call; the owner handed `hjb_solvers[0]` in the loop.
- `create_paired_solvers` refuses a conflicting `delta` through the owner. Mutant: the builder skips the owner.
- Configurations that build the same operators are admitted: a `backend` mismatch, a `domain` that clips no quadrature
  point against `None`, two equal domain predicates, an ``(N, 1)`` cloud against an ``(N,)`` one, and a scale of 0 on
  both halves. Mutants: backend compared, the predicate compared, the configs compared instead of what was built, the
  factory's old comparison of the two configs, a scale of 0 refused.
- A write to the caller's cloud after construction leaves the HJB's solution unchanged. Mutant: `np.asarray` restored
  where the discretization takes its nodes.
- `check_solver_duality` reports a pair on different nodes `NOT_DUAL` and the matched pair `DISCRETE_DUAL`. Mutants: its
  Case 3c removed; the nodes dropped from `pair_mismatch`.
- Both constructors refuse a negative or non-finite `streamline_diffusion_scale`. Mutants: either refusal removed.
- Safe Mode refuses `MESHLESS_GALERKIN` by name (#2569). Mutant: the refusal removed, which leaves Python's
  `TypeError` for the missing `collocation_points`.
"""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FixedPointIterator, MFGResidual, NewtonMFGSolver
from mfgarchon.alg.numerical.coupling.block_iterators import BlockIterator
from mfgarchon.alg.numerical.coupling.fictitious_play import FictitiousPlayIterator
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.meshless_galerkin import MeshlessGalerkinFPSolver, MeshlessGalerkinHJBSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.factory import create_paired_solvers
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
from mfgarchon.types import NumericalScheme
from mfgarchon.utils.adjoint_validation import DualityStatus, check_solver_duality

CLOUD = np.linspace(0.0, 1.0, 21)[:, None]  # the grid's 21 nodes
DELTA = 0.15


def _problem(bc=None) -> MFGProblem:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the density's mass on this grid is not this pin's subject
        return MFGProblem(
            model=Model(
                hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.2
            ),
            domain=TensorProductGrid(
                bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=bc or no_flux_bc(dimension=1)
            ),
            conditions=Conditions(
                u_terminal=lambda x: 0.1 * np.cos(np.pi * x[0]),
                m_initial=lambda x: 1.0 + 0.5 * np.cos(np.pi * x[0]),
                T=0.5,
            ),
            Nt=5,
        )


def _pair(problem, hjb=None, fp=None):
    """A meshless pair on the grid's nodes, each half at the defaults but for ``delta`` and its own overrides."""
    return (
        MeshlessGalerkinHJBSolver(problem, CLOUD, **{"delta": DELTA, **(hjb or {})}),
        MeshlessGalerkinFPSolver(problem, CLOUD, **{"delta": DELTA, **(fp or {})}),
    )


@pytest.mark.parametrize(
    ("key", "bc", "hjb", "fp"),
    [
        ("delta", None, {}, {"delta": 0.2}),
        ("degree", None, {}, {"degree": 1}),
        ("n_gauss", None, {}, {"n_gauss": 6}),
        ("domain", None, {}, {"domain": lambda x: x[0] <= 0.97}),
        ("nitsche_penalty", "dirichlet", {}, {"nitsche_penalty": 40.0}),
        (
            "streamline_diffusion_scale",
            None,
            {"streamline_diffusion_scale": 1.0, "use_newton": True},
            {"streamline_diffusion_scale": 2.0},
        ),
    ],
)
def test_a_pair_mismatched_in_one_member_is_refused_naming_it(key, bc, hjb, fp):
    problem = _problem(dirichlet_bc(value=0.0, dimension=1) if bc else None)
    with pytest.raises(ValueError, match=f"FictitiousPlayIterator: .*{key}"):
        FictitiousPlayIterator(problem, *_pair(problem, hjb, fp))


_SINGLE = {
    "FixedPointIterator": lambda p, h, f: FixedPointIterator(p, h, f),
    "BlockIterator": lambda p, h, f: BlockIterator(p, h, f),
    "NewtonMFGSolver": lambda p, h, f: NewtonMFGSolver(p, h, f),
    "MFGResidual": lambda p, h, f: MFGResidual(p, h, f),
}


@pytest.mark.parametrize("route", sorted(_SINGLE))
def test_each_construction_site_refuses_the_mismatched_pair(route):
    problem = _problem()
    with pytest.raises(ValueError, match=f"{route}: .*delta"):
        _SINGLE[route](problem, *_pair(problem, fp={"delta": 0.2}))


_SLOTTED = {
    "MultiPopulationIterator[population 1]": lambda p, h, f: MultiPopulationIterator(
        MultiPopulationProblem(populations=[p, p], population_names=["a", "b"]), h, f
    ),
    "RegimeSwitchingIterator[regime 1]": lambda p, h, f: RegimeSwitchingIterator(
        [p, p], RegimeSwitchingConfig(transition_matrix=np.array([[-0.1, 0.1], [0.2, -0.2]])), h, f
    ),
    "GraphMFGSolver[node 1]": lambda p, h, f: GraphMFGSolver(
        [p, p], AdjacencyCoupling(np.ones((2, 2)) - np.eye(2)), h, f
    ),
}


@pytest.mark.parametrize("route", sorted(_SLOTTED))
def test_each_slot_is_paired_with_its_own_partner(route):
    """Slot 0 is matched at delta 0.15; slot 1's HJB half is at 0.2 and its FP half at 0.15, so slot 1's HJB half
    compared with slot 0's FP half, or slot 0's HJB half with slot 1's FP half, would agree."""
    problem = _problem()
    hjb_0, fp_0 = _pair(problem)
    hjb_1, fp_1 = _pair(problem, hjb={"delta": 0.2})
    with pytest.raises(ValueError, match=f"{route.replace('[', r'\[').replace(']', r'\]')}: .*delta"):
        _SLOTTED[route](problem, [hjb_0, hjb_1], [fp_0, fp_1])


def test_the_factory_refuses_a_conflicting_key_through_the_owner():
    problem = _problem()
    with pytest.raises(ValueError, match=r"create_paired_solvers: .*delta"):
        create_paired_solvers(
            problem,
            NumericalScheme.MESHLESS_GALERKIN,
            hjb_config={"collocation_points": CLOUD, "delta": DELTA},
            fp_config={"delta": 0.2},
        )


def _clips_nothing(x):
    return x[0] <= 1.0


def _clips_the_last_cell_a(x):
    return x[0] <= 0.97


def _clips_the_last_cell_b(x):
    return x[0] <= 0.97


@pytest.mark.parametrize(
    ("hjb", "fp"),
    [
        pytest.param({"backend": "numpy"}, {"backend": "jax"}, id="backend"),
        pytest.param({"domain": None}, {"domain": _clips_nothing}, id="a_domain_that_clips_nothing"),
        pytest.param({"domain": _clips_the_last_cell_a}, {"domain": _clips_the_last_cell_b}, id="two_equal_domains"),
        pytest.param({}, {"collocation_points": CLOUD[:, 0]}, id="an_n_by_1_cloud_and_an_n_cloud"),
        pytest.param({"streamline_diffusion_scale": 0.0}, {"streamline_diffusion_scale": 0.0}, id="scale_0_on_both"),
    ],
)
def test_configurations_that_build_the_same_operators_are_admitted(hjb, fp):
    if fp.get("backend") == "jax":
        pytest.importorskip("jax")
    problem = _problem()
    hjb_solver, fp_solver = create_paired_solvers(
        problem,
        NumericalScheme.MESHLESS_GALERKIN,
        hjb_config={"collocation_points": CLOUD, "delta": DELTA, **hjb},
        fp_config=fp,
    )
    FictitiousPlayIterator(problem, hjb_solver, fp_solver)


def test_a_write_to_the_callers_cloud_after_construction_moves_nothing():
    """On a Dirichlet wall, whose Nitsche block is assembled at the first solve from the nodes the half built on."""
    problem = _problem(dirichlet_bc(value=0.0, dimension=1))
    m = np.ones((problem.Nt + 1, 21))
    u_terminal = 0.1 * np.cos(np.pi * CLOUD[:, 0])
    reference = MeshlessGalerkinHJBSolver(problem, CLOUD.copy(), delta=DELTA, use_newton=True).solve_hjb_system(
        m, u_terminal, None
    )
    cloud = CLOUD.copy()
    solver = MeshlessGalerkinHJBSolver(problem, cloud, delta=DELTA, use_newton=True)
    cloud *= 0.9  # the caller reuses its array
    np.testing.assert_array_equal(solver.solve_hjb_system(m, u_terminal, None), reference)


def test_check_solver_duality_reads_the_owner():
    problem = _problem()
    hjb, fp = _pair(problem)
    assert check_solver_duality(hjb, fp, warn_on_mismatch=False).status == DualityStatus.DISCRETE_DUAL
    moved = CLOUD.copy()
    moved[1:-1, 0] += 0.02 * np.sin(9 * CLOUD[1:-1, 0])
    result = check_solver_duality(hjb, MeshlessGalerkinFPSolver(problem, moved, delta=DELTA), warn_on_mismatch=False)
    assert result.status == DualityStatus.NOT_DUAL
    assert "collocation_points" in result.message


_HALVES = {
    "hjb": lambda p, scale: MeshlessGalerkinHJBSolver(
        p, CLOUD, delta=DELTA, streamline_diffusion_scale=scale, use_newton=True
    ),
    "fp": lambda p, scale: MeshlessGalerkinFPSolver(p, CLOUD, delta=DELTA, streamline_diffusion_scale=scale),
}


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
@pytest.mark.parametrize("half", sorted(_HALVES))
def test_both_constructors_refuse_a_scale_outside_its_domain(half, value):
    problem = _problem()
    with pytest.raises(ValueError, match="streamline_diffusion_scale"):
        _HALVES[half](problem, value)


def test_safe_mode_refuses_the_scheme_by_name_2569():
    with pytest.raises(NotImplementedError, match="MESHLESS_GALERKIN"):
        _problem().solve(scheme=NumericalScheme.MESHLESS_GALERKIN, max_iterations=1, verbose=False)
