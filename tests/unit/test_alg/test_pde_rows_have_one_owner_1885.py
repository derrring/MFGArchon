"""#1885: the rows of an HJB step's residual that hold the PDE, P, have one owner per path, and the stop's bound reads it.

CONVENTIONS.md § *The measure*, *What a tolerance bounds*. #1885 plan v1.3, approved in 7575160952; its section 1 states
the fact and its owners:

- on a tensor grid (1-D and n-D FDM, Newton and fixed point), the complement of `applicator_fdm.dirichlet_wall_rows`;
- on GFDM's point set, the complement of the rows its BC writer replaces, which `HJBGFDMSolver._keeps_pde_row` decides
  for the writer and for `_pde_rows` alike.

The check reads both sides at the first step of a solve, where U^{n+1} is the terminal value. The P the bound reads is
`hjb_step_threshold`'s ``pde_rows``. The writer's is read from the residual handed beside it: a constant ``c`` in the
potential reaches the residual as ``-c`` on exactly the rows that hold the PDE, and not at all on a row the BC replaced.
On every path and BC kind the two must be the same rows, every interior row must be reached (the positive control), and
no row may be reached in part. FDM refuses Robin, and GFDM refuses it unless alpha = 0 and beta = 1, which it writes as
the Neumann row n.grad u = g in place of the PDE row, ghost nodes off or on; that case is checked on both GFDM paths.
`base_hjb.solve_hjb_system_backward` called directly (R1') has no BC gate and runs Robin: its writer replaces no row
there before the stop, so P is every row; that case is checked on R1' (`r1prime`).

The axes the census names: the path (FDM 1-D; n-D Newton; n-D fixed point; GFDM with ghost nodes off and on), the BC
kind (no-flux, Neumann g, Dirichlet g, periodic, Dirichlet g on x_min with Neumann elsewhere; on GFDM, Robin(0, 1) with
g, alone and on x_min with Neumann elsewhere), and a BC given after the solver was built (#1885's draw, D2), which
GFDM re-reads at the solve. A grid a built problem holds refuses a new BC (#3092), so that BC goes to the problem's
components, on a grid that declares none.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.hjb_solvers import base_hjb, hjb_gfdm
from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_gfdm import HJBGFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    dirichlet_bc,
    mixed_bc,
    neumann_bc,
    no_flux_bc,
    robin_bc,
)

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

C, G = 7.0, 0.5
KINDS = ("no-flux", "neumann", "dirichlet", "periodic", "mixed")
#: The "periodic" kind's stand-in for a BC: a grid periodic on every axis, which conditions no face (#3125).
PERIODIC = object()
PATHS = {  # name: (dimension, nodes per axis)
    "fdm_1d": (1, 11),
    "fdm_nd_newton": (2, 9),
    "fdm_nd_fixed_point": (2, 9),
    "gfdm": (2, 9),
    "gfdm_ghost_nodes": (2, 9),
    "r1prime": (1, 11),
}


class _Captured(BaseException):
    """Raised from the bound's owner on its first call, carrying what it was handed; a BaseException, so no handler in
    the solver can hold it."""

    def __init__(self, pde_rows, residual):
        self.pde_rows = np.asarray(pde_rows, dtype=bool).ravel().copy()
        self.residual = np.asarray(residual, dtype=float).ravel().copy()


def _bc(kind: str, dim: int, g: float):
    if kind == "no-flux":
        return no_flux_bc(dimension=dim)
    if kind == "neumann":
        return neumann_bc(value=g, dimension=dim)
    if kind == "dirichlet":
        return dirichlet_bc(value=g, dimension=dim)
    if kind == "periodic":
        return PERIODIC
    if kind == "robin":
        return robin_bc(dimension=dim, alpha=0.0, beta=1.0, value=g)
    if kind == "mixed_robin":
        left = BCSegment(name="L", bc_type=BCType.ROBIN, alpha=0.0, beta=1.0, value=g, boundary="x_min")
        return mixed_bc([left], dimension=dim, default_bc=BCType.NEUMANN, default_value=0.0)
    left = BCSegment(name="L", bc_type=BCType.DIRICHLET, value=g, boundary="x_min")
    return mixed_bc([left], dimension=dim, default_bc=BCType.NEUMANN, default_value=0.0)


def _problem(dim: int, n: int, bc, c: float, *, late: bool = False) -> MFGProblem:
    """``late``: the BC is the components', on a grid that declares none, so a BC given after the build is read."""

    def potential(t, x):
        return c + sum(np.cos(np.pi * np.asarray(x[i], dtype=float)) for i in range(dim))

    walls = {"periodic_dims": tuple(range(dim))} if bc is PERIODIC else {"boundary_conditions": bc}
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * dim, Nx_points=[n] * dim, **walls)
    if late:
        grid.set_boundary_conditions(None)
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0),
                coupling=lambda m: np.asarray(m),
                coupling_dm=lambda m: np.ones_like(np.asarray(m)),
                potential=potential,
            ),
            volatility=0.3,
        ),
        domain=grid,
        conditions=Conditions(
            u_terminal=lambda x: 0.1 * sum(np.cos(np.pi * np.asarray(x[i], dtype=float)) for i in range(dim)),
            m_initial=lambda x: 1.0 + 0.0 * np.asarray(x[0], dtype=float),
            T=1.0,
        ),
        Nt=4,
    )
    if late:
        problem.components.boundary_conditions = bc
    return problem


def _solver(path: str, problem: MFGProblem):
    if path.startswith("fdm"):
        return HJBFDMSolver(problem, solver_type="fixed_point" if "fixed_point" in path else "newton")
    extra = {"use_ghost_nodes": True} if path == "gfdm_ghost_nodes" else {}
    return HJBGFDMSolver(
        problem, collocation_points=problem.geometry.get_collocation_points(), monotonicity_scheme="none", **extra
    )


def _edge(problem: MFGProblem) -> np.ndarray:
    nodes = np.asarray(problem.geometry.get_spatial_grid(), dtype=float).reshape(
        -1, len(problem.geometry.get_grid_shape())
    )
    return np.any(np.isclose(nodes, 0.0) | np.isclose(nodes, 1.0), axis=1)


def _first_bound(path: str, problem: MFGProblem, monkeypatch, *, swap_to=None) -> _Captured:
    """What the first step's bound is handed: its P and the residual at U^{n+1}. ``swap_to`` gives the problem's
    components that BC after the solver is built."""

    def spy(rtol, measure, u_next, residual_at_u_next, pde_rows, prob):
        raise _Captured(pde_rows, residual_at_u_next)

    monkeypatch.setattr(base_hjb, "hjb_step_threshold", spy)
    monkeypatch.setattr(hjb_gfdm, "hjb_step_threshold", spy)
    solver = None if path == "r1prime" else _solver(path, problem)
    if swap_to is not None:
        problem.components.boundary_conditions = swap_to
    shape = tuple(problem.geometry.get_grid_shape())
    nodes = np.asarray(problem.geometry.get_spatial_grid(), dtype=float).reshape(-1, len(shape))
    terminal = 0.1 * np.cos(np.pi * nodes).sum(axis=1)
    nt = problem.Nt
    try:
        if solver is None:
            base_hjb.solve_hjb_system_backward(
                np.ones((nt + 1, *shape)),
                terminal.reshape(shape),
                np.zeros((nt + 1, *shape)),
                problem,
                volatility=0.3,
                bc=problem.geometry.get_boundary_conditions(),
                on_failure="record",
                failures=[],
            )
        else:
            solver.solve_hjb_system(
                M_density=np.ones((nt + 1, *shape)),
                U_terminal=terminal if path.startswith("gfdm") else terminal.reshape(shape),
                U_coupling_prev=np.zeros((nt + 1, *shape)),
            )
    except _Captured as captured:
        monkeypatch.undo()
        return captured
    raise AssertionError(f"{path}: the solve never handed its bound a step")


def _disagreement(path: str, kind: str, monkeypatch, *, swap_from=None) -> np.ndarray:
    """The rows where the P the bound reads and the rows the constant reaches differ."""
    dim, n = PATHS[path]
    reads = []
    for c in (0.0, C):
        build = _bc(swap_from, dim, G) if swap_from else _bc(kind, dim, G)
        problem = _problem(dim, n, build, c, late=swap_from is not None)
        reads.append(_first_bound(path, problem, monkeypatch, swap_to=_bc(kind, dim, G) if swap_from else None))
    (zero, shifted), edge = reads, _edge(_problem(dim, n, _bc(kind, dim, G), 0.0))
    assert np.array_equal(zero.pde_rows, shifted.pde_rows), f"{path}, {kind}: P moved with the constant"
    moved = shifted.residual - zero.residual
    reached = np.abs(moved + C) < 1e-9 * C
    untouched = np.abs(moved) < 1e-9 * C
    assert reached[~edge].all(), f"{path}, {kind}: c reaches {int(reached[~edge].sum())} of the interior rows; void"
    assert (reached | untouched).all(), f"{path}, {kind}: {int((~reached & ~untouched).sum())} rows reached in part"
    return np.flatnonzero(zero.pde_rows != reached)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("path", [p for p in PATHS if p != "r1prime"])
def test_the_rows_the_bound_reads_as_the_pde_are_the_rows_the_writer_left(path, kind, monkeypatch):
    assert _disagreement(path, kind, monkeypatch).tolist() == []


@pytest.mark.parametrize("kind", ["robin", "mixed_robin"])
@pytest.mark.parametrize("path", ["gfdm", "gfdm_ghost_nodes"])
def test_gfdm_reads_robin_with_alpha_0_and_beta_1_as_its_writer_does(path, kind, monkeypatch):
    assert _disagreement(path, kind, monkeypatch).tolist() == []


@pytest.mark.parametrize("kind", ["robin", "mixed_robin"])
def test_solve_hjb_system_backward_called_directly_reads_robin_as_its_writer_does(kind, monkeypatch):
    assert _disagreement("r1prime", kind, monkeypatch).tolist() == []


# Not GFDM with ghost nodes from Dirichlet to no-flux: the solver builds its ghost nodes once, at construction, for the
# NEUMANN and NO_FLUX points of the BC it is given then (`apply_ghost_nodes_to_neighborhoods`, called from
# `HJBGFDMSolver.__init__` only), and a point keeps its PDE row only if it has one (`_keeps_pde_row`). Built on Dirichlet it has none, so a no-flux BC given later leaves the PDE rows the
# Dirichlet BC left, and the swap moves nothing this compares.
@pytest.mark.parametrize(
    ("path", "swap_from", "kind"),
    [
        ("fdm_nd_newton", "no-flux", "dirichlet"),
        ("fdm_nd_newton", "dirichlet", "no-flux"),
        ("fdm_nd_newton", "no-flux", "mixed"),
        ("gfdm_ghost_nodes", "no-flux", "dirichlet"),
        ("gfdm_ghost_nodes", "no-flux", "mixed"),
    ],
)
def test_a_bc_the_geometry_is_given_after_the_solver_is_built_moves_both(path, swap_from, kind, monkeypatch):
    assert _disagreement(path, kind, monkeypatch, swap_from=swap_from).tolist() == []
