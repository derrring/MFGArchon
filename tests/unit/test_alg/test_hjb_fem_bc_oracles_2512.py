"""HJB-FEM against exact solutions, on every boundary condition it declares, in 1-D and 2-D (#2512 (a)).

P1 elements, so the error falls at second order. Each cell is run on both arms of the step:

- **Picard**, the default, is handed the exact solution as its previous iterate, so H is frozen at the exact
  solution and the nonlinearity is not solved on this arm. That isolates the step's boundary treatment,
  including the Dirichlet lift, which only Picard reads.
- **Newton** solves the nonlinear step itself.

**Fixtures.** Each solution is ``u = psi(x) + w(t) phi(x)`` with ``w`` linear in t, so the time error is small
beside the spatial one and the ratios are spatial. When this file was written, ``Nt`` 5 -> 40 moved the finest
1-D error at 40 cells by at most 3.7%.
- Data that carry a value differ from wall to wall.
- The optimal drift ``-grad u`` points into every wall that carries a flux datum (NEUMANN, ROBIN).
- The no-flux and reflecting solutions are even about no midline.
- Dirichlet data are time-independent: the solver reads ``value(x)``, with no ``t``. In 2-D they are per-face
  callables that agree at the corners, as the corner guard requires.
- The 2-D cells have a discount, of both signs, on the value at the next level, as the step reads it. Newton's is handed
  to the solve, over another one of the problem's.
- The 2-D domain is [0, 1] x [0, LY] with LY = 0.6, so dx != dy and the extent is not square (#2547).

**Assertions per arm.**
- The error ratio, in (3.0, 5.0).
- Each level's error, two-sided, within a factor of 1.25 either way of the value recorded here.
- Dirichlet nodes equal ``g`` to 1e-12 at every time.

A level outside its band in either direction fails with ``outside_band_message``, which says what can have
moved. Find what changed, then re-measure and record the level.
REFLECTING has no code of its own here: it takes the NEUMANN/NO_FLUX arm. Its cells are the NO_FLUX
solutions under REFLECTING segments, so they pin that the type keeps reaching that arm.

**Two arms the cells do not reach, pinned separately.**
- A terminal datum that disagrees with ``g``: every cell's terminal datum already equals ``g`` on its
  Dirichlet nodes, so the step's own imposition of ``g`` is invisible there.
- The uniform spelling (``dirichlet_bc``, ``neumann_bc``, ``robin_bc``): its segment has no ``boundary`` and
  takes the whole-boundary arm, which the per-face cells never call. It must solve as the per-face spelling
  with the same datum on every face.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
import skfem

import numpy as np
from scipy.special import erfc

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fem.hjb_fem_solver import HJBFEMSolver
from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, dirichlet_bc, neumann_bc, robin_bc
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

if TYPE_CHECKING:
    from collections.abc import Callable

T, SIGMA = 0.5, 0.8
D = SIGMA**2 / 2
P = np.pi


def outside_band_message(name: str, n: int, got: float, want: float, band: float, retire: str | None = None) -> str:
    """The message a cell's level outside its recorded band fails with: what can have moved, and what to do (#3064).

    ``retire`` is a defect pin's retirement instruction (AGENTS.md § *Admission*, class 3), appended verbatim: what to
    do when what changed is the defect's fix."""
    message = (
        f"{name}: error {got:.4e} at n = {n} is outside [{want / band:.4e}, {want * band:.4e}] around the recorded "
        f"{want:.4e}: the cell's solve moved, which a change to its exact solution, its boundary treatment or the "
        "solver can each cause; find what changed before re-measuring the record"
    )
    return message if retire is None else f"{message}. {retire}"


def _w(t):
    return 0.5 * (1.0 + 0.8 * (T - t))


_DW = -0.4  # dw/dt


def _rate(t, x):
    return (1.0 + t) * np.cos(2.0 * x[0])


@dataclass
class Field:
    """A scalar field on points X of shape (N, d): value, gradient (N, d), Laplacian."""

    f: Callable
    grad: Callable
    lap: Callable


@dataclass
class Cell:
    dim: int
    segments: Callable[[], list]
    psi: Field
    phi: Field
    levels: tuple
    nt: int
    dirichlet: dict = field(default_factory=dict)  # face -> g(X) for the exact-wall check

    def u(self, t, X):
        return self.psi.f(X) + _w(t) * self.phi.f(X)

    def source(self, t, x):
        X = np.asarray(x, dtype=float).reshape(-1, self.dim)
        grad = self.psi.grad(X) + _w(t) * self.phi.grad(X)
        lap = self.psi.lap(X) + _w(t) * self.phi.lap(X)
        discount = _rate(t, X.T) * self.u(t + T / self.nt, X) if self.dim == 2 else 0.0
        return -_DW * self.phi.f(X) + discount + 0.5 * np.sum(grad**2, axis=-1) - D * lap


def _seg(face, bc_type, value=0.0, alpha=1.0, beta=0.0):
    return BCSegment(name=face, bc_type=bc_type, boundary=face, value=value, alpha=alpha, beta=beta)


def _x(X):
    return X[..., 0]


def _y(X):
    return X[..., 1]


def _col(*cols):
    return np.stack(cols, axis=-1)


# ------------------------------------------------------------------------------------------------- 1-D fields
_SIN1 = Field(
    lambda X: np.sin(P * _x(X)) + 0.5 * np.sin(2 * P * _x(X)),
    lambda X: _col(P * np.cos(P * _x(X)) + P * np.cos(2 * P * _x(X))),
    lambda X: -(P**2) * np.sin(P * _x(X)) - 2 * P**2 * np.sin(2 * P * _x(X)),
)
_COS1 = Field(
    lambda X: np.cos(P * _x(X)) + 0.5 * np.cos(2 * P * _x(X)),
    lambda X: _col(-P * np.sin(P * _x(X)) - P * np.sin(2 * P * _x(X))),
    lambda X: -(P**2) * np.cos(P * _x(X)) - 2 * P**2 * np.cos(2 * P * _x(X)),
)


def _poly1(c0, c1, c2):
    return Field(
        lambda X: c0 + c1 * _x(X) + c2 * _x(X) ** 2,
        lambda X: _col(c1 + 2 * c2 * _x(X)),
        lambda X: 2 * c2 + 0.0 * _x(X),
    )


# p satisfies the homogeneous Robin pair (1, 1) at x = 0 and (2, 0.5) at x = 1.
_P1D = Field(
    lambda X: 1 + _x(X) - 1.5 * _x(X) ** 2,
    lambda X: _col(1 - 3 * _x(X)),
    lambda X: -3.0 + 0.0 * _x(X),
)

# ------------------------------------------------------------------------------------------------- 2-D fields
# The 2-D domain is [0, 1] x [0, LY] with n cells each way, so dx != dy and the extent is not square: a square
# grid is a symmetry, and it hides any defect that confuses the two axes (#2547). KY = pi / LY.
LY = 0.6
KY = P / LY
_SIN2 = Field(
    lambda X: (
        np.sin(P * _x(X)) * np.sin(KY * _y(X))
        + 0.5 * np.sin(2 * P * _x(X)) * np.sin(KY * _y(X))
        + 0.3 * np.sin(P * _x(X)) * np.sin(2 * KY * _y(X))
    ),
    lambda X: _col(
        P * np.cos(P * _x(X)) * np.sin(KY * _y(X))
        + P * np.cos(2 * P * _x(X)) * np.sin(KY * _y(X))
        + 0.3 * P * np.cos(P * _x(X)) * np.sin(2 * KY * _y(X)),
        KY * np.sin(P * _x(X)) * np.cos(KY * _y(X))
        + 0.5 * KY * np.sin(2 * P * _x(X)) * np.cos(KY * _y(X))
        + 0.6 * KY * np.sin(P * _x(X)) * np.cos(2 * KY * _y(X)),
    ),
    lambda X: (
        -(P**2 + KY**2) * np.sin(P * _x(X)) * np.sin(KY * _y(X))
        - 0.5 * (4 * P**2 + KY**2) * np.sin(2 * P * _x(X)) * np.sin(KY * _y(X))
        - 0.3 * (P**2 + 4 * KY**2) * np.sin(P * _x(X)) * np.sin(2 * KY * _y(X))
    ),
)
_COS2 = Field(
    lambda X: np.cos(P * _x(X)) + 0.5 * np.cos(KY * _y(X)) + 0.4 * np.cos(2 * P * _x(X)) * np.cos(KY * _y(X)),
    lambda X: _col(
        -P * np.sin(P * _x(X)) - 0.8 * P * np.sin(2 * P * _x(X)) * np.cos(KY * _y(X)),
        -0.5 * KY * np.sin(KY * _y(X)) - 0.4 * KY * np.cos(2 * P * _x(X)) * np.sin(KY * _y(X)),
    ),
    lambda X: (
        -(P**2) * np.cos(P * _x(X))
        - 0.5 * KY**2 * np.cos(KY * _y(X))
        - 0.4 * (4 * P**2 + KY**2) * np.cos(2 * P * _x(X)) * np.cos(KY * _y(X))
    ),
)


def _poly2(c0, a1, b1, a2, b2, cxy=0.0):
    return Field(
        lambda X: c0 + a1 * _x(X) + b1 * _x(X) ** 2 + a2 * _y(X) + b2 * _y(X) ** 2 + cxy * _x(X) * _y(X),
        lambda X: _col(a1 + 2 * b1 * _x(X) + cxy * _y(X), a2 + 2 * b2 * _y(X) + cxy * _x(X)),
        lambda X: 2 * b1 + 2 * b2 + 0.0 * _x(X),
    )


# q(y) = 1 + 0.5 y + QC y^2 satisfies the homogeneous Robin pair (0.5, 1) at y = 0 and (1.5, 2) at y = LY.
_QC = -(2.5 + 0.75 * LY) / (1.5 * LY**2 + 4 * LY)
_PQ = Field(
    lambda X: (1 + _x(X) - 1.5 * _x(X) ** 2) * (1 + 0.5 * _y(X) + _QC * _y(X) ** 2),
    lambda X: _col(
        (1 - 3 * _x(X)) * (1 + 0.5 * _y(X) + _QC * _y(X) ** 2),
        (1 + _x(X) - 1.5 * _x(X) ** 2) * (0.5 + 2 * _QC * _y(X)),
    ),
    lambda X: -3.0 * (1 + 0.5 * _y(X) + _QC * _y(X) ** 2) + (1 + _x(X) - 1.5 * _x(X) ** 2) * (2 * _QC),
)
_ALL = ("x_min", "x_max", "y_min", "y_max")

_LEVELS_1D, _NT_1D = (10, 20, 40), 10
_LEVELS_2D, _NT_2D = (16, 32, 64), 6

CELLS: dict[str, Cell] = {
    "dirichlet_1d": Cell(
        1,
        lambda: [_seg("x_min", BCType.DIRICHLET, 0.4), _seg("x_max", BCType.DIRICHLET, -0.7)],
        _poly1(0.4, -1.1, 0.0),
        _SIN1,
        _LEVELS_1D,
        _NT_1D,
        dirichlet={"x_min": lambda X: 0.4 + 0.0 * _x(X), "x_max": lambda X: -0.7 + 0.0 * _x(X)},
    ),
    "neumann_1d": Cell(
        # outward du/dn: x_min -0.6, x_max -0.25, so the drift points into both walls
        1,
        lambda: [
            _seg("x_min", BCType.NEUMANN, -0.6),
            _seg("x_max", BCType.NEUMANN, -0.25),
        ],
        _poly1(0.3, 0.6, -0.425),
        _COS1,
        _LEVELS_1D,
        _NT_1D,
    ),
    "no_flux_1d": Cell(
        1,
        lambda: [_seg("x_min", BCType.NO_FLUX), _seg("x_max", BCType.NO_FLUX)],
        _poly1(0.3, 0.0, 0.0),
        _COS1,
        _LEVELS_1D,
        _NT_1D,
    ),
    "reflecting_1d": Cell(
        1,
        lambda: [_seg("x_min", BCType.REFLECTING), _seg("x_max", BCType.REFLECTING)],
        _poly1(0.3, 0.0, 0.0),
        _COS1,
        _LEVELS_1D,
        _NT_1D,
    ),
    "robin_1d": Cell(
        # (alpha, beta, g): x_min (1, 1, -0.5), x_max (2, 0.5, 2.15); u_x > 0 at 0, < 0 at 1: drift into both walls
        1,
        lambda: [
            _seg("x_min", BCType.ROBIN, -0.5, alpha=1.0, beta=1.0),
            _seg("x_max", BCType.ROBIN, 2.15, alpha=2.0, beta=0.5),
        ],
        _poly1(0.2, 0.7, 0.0),
        _P1D,
        _LEVELS_1D,
        _NT_1D,
    ),
    "dirichlet_2d": Cell(
        # psi is harmonic and gives each face its own linear datum; the four agree at the corners
        2,
        lambda: [
            BCSegment(name="x_min", bc_type=BCType.DIRICHLET, boundary="x_min", value=lambda x: 0.3 - 0.2 * x[1]),
            BCSegment(name="x_max", bc_type=BCType.DIRICHLET, boundary="x_max", value=lambda x: 0.8 + 0.2 * x[1]),
            BCSegment(name="y_min", bc_type=BCType.DIRICHLET, boundary="y_min", value=lambda x: 0.3 + 0.5 * x[0]),
            BCSegment(
                name="y_max",
                bc_type=BCType.DIRICHLET,
                boundary="y_max",
                value=lambda x: (0.3 - 0.2 * LY) + (0.5 + 0.4 * LY) * x[0],
            ),
        ],
        _poly2(0.3, 0.5, 0.0, -0.2, 0.0, cxy=0.4),
        _SIN2,
        _LEVELS_2D,
        _NT_2D,
        dirichlet={
            "x_min": lambda X: 0.3 - 0.2 * _y(X),
            "x_max": lambda X: 0.8 + 0.2 * _y(X),
            "y_min": lambda X: 0.3 + 0.5 * _x(X),
            "y_max": lambda X: (0.3 - 0.2 * LY) + (0.5 + 0.4 * LY) * _x(X),
        },
    ),
    "neumann_2d": Cell(
        # outward du/dn: x_min -0.6, x_max -0.25, y_min -0.3, y_max -0.45 -- the drift points into every wall
        2,
        lambda: [
            _seg(f, BCType.NEUMANN, g)
            for f, g in (("x_min", -0.6), ("x_max", -0.25), ("y_min", -0.3), ("y_max", -0.45))
        ],
        _poly2(0.3, 0.6, -0.425, 0.3, (-0.45 - 0.3) / (2 * LY)),
        _COS2,
        _LEVELS_2D,
        _NT_2D,
    ),
    "no_flux_2d": Cell(
        2, lambda: [_seg(f, BCType.NO_FLUX) for f in _ALL], _poly2(0.3, 0, 0, 0, 0), _COS2, _LEVELS_2D, _NT_2D
    ),
    "reflecting_2d": Cell(
        2, lambda: [_seg(f, BCType.REFLECTING) for f in _ALL], _poly2(0.3, 0, 0, 0, 0), _COS2, _LEVELS_2D, _NT_2D
    ),
    "robin_2d": Cell(
        # alpha u + beta du/dn = alpha * 0.5 on every face, with a different (alpha, beta) per face
        2,
        lambda: [
            _seg("x_min", BCType.ROBIN, 0.5, alpha=1.0, beta=1.0),
            _seg("x_max", BCType.ROBIN, 1.0, alpha=2.0, beta=0.5),
            _seg("y_min", BCType.ROBIN, 0.25, alpha=0.5, beta=1.0),
            _seg("y_max", BCType.ROBIN, 0.75, alpha=1.5, beta=2.0),
        ],
        _poly2(0.5, 0, 0, 0, 0),
        _PQ,
        _LEVELS_2D,
        _NT_2D,
    ),
}


# ------------------------------------------------------------------------------------------------- harness


def _geometry(dim: int, n: int):
    if dim == 1:
        geometry = Mesh1D(bounds=(0.0, 1.0), num_elements=n)
        geometry.generate_mesh()
        return geometry
    xs, ys = np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, LY, n + 1)
    geometry = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, LY))
    geometry.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_tensor(xs, ys))
    return geometry


def _on_face(X: np.ndarray, face: str) -> np.ndarray:
    axis = {"x": 0, "y": 1}[face[0]]
    top = 1.0 if axis == 0 else LY
    return np.isclose(X[:, axis], 0.0 if face.endswith("min") else top)


def _solve(cell: Cell, n: int, newton: bool, bc=None, terminal_offset: float = 0.0):
    """(U, exact, X) for ``cell`` at ``n`` cells, under ``bc`` if given, with ``terminal_offset`` added to the
    terminal datum on the cell's Dirichlet nodes."""
    geometry = _geometry(cell.dim, n)
    geometry.boundary_conditions = bc or BoundaryConditions(dimension=cell.dim, segments=cell.segments())
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(lambda_=1.0),
                coupling=lambda m: 0.0 * np.asarray(m),
                coupling_dm=lambda m: 0.0 * np.asarray(m),
            ),
            volatility=SIGMA,
            discount_rate=None if cell.dim == 1 else 1.5 if newton else _rate,
        ),
        domain=geometry,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
        Nt=cell.nt,
    )
    solver = HJBFEMSolver(problem, order=1)
    X = solver._disc.dof_coordinates
    dt = problem.dt
    exact = np.array([cell.u(k * dt, X) for k in range(cell.nt + 1)])
    terminal = exact[-1].copy()
    on_dirichlet = np.zeros(X.shape[0], dtype=bool)
    for face in cell.dirichlet:
        on_dirichlet |= _on_face(X, face)
    terminal[on_dirichlet] += terminal_offset
    U = np.asarray(
        solver.solve_hjb_system(
            M_density=np.ones((cell.nt + 1, X.shape[0])),
            U_terminal=terminal,
            U_coupling_prev=None if newton else exact,
            source_term=lambda t, x: cell.source(t, np.stack(x, axis=-1)),
            use_newton=newton,
            newton_tolerance=1e-12,
            discount_rate=_rate if newton and cell.dim == 2 else None,
        )
    )
    return U, exact, X


def _dirichlet_miss(cell: Cell, U: np.ndarray, X: np.ndarray) -> float:
    """max |U - g| over the cell's Dirichlet nodes, at every time level of ``U``."""
    miss = 0.0
    for face, g in cell.dirichlet.items():
        on = _on_face(X, face)
        miss = max(miss, float(np.abs(U[:, on] - g(X[on])).max()))
    return miss


def solve_level(cell: Cell, n: int, newton: bool) -> tuple[float, float]:
    """(max error over every node and time level, max |U - g| over the Dirichlet nodes)."""
    U, exact, X = _solve(cell, n, newton)
    return float(np.abs(U - exact).max()), _dirichlet_miss(cell, U, X)


@pytest.fixture(autouse=True)
def _quiet(caplog):
    caplog.set_level(logging.WARNING, logger="mfgarchon")


# ---------------------------------------------------------------------------------------------- the record
# The max error over every node and time level, per level (picard, newton): the 1-D cells' measured at e8905019, the 2-D
# ones' when they were given a discount.
MEASURED = {
    "dirichlet_1d": ((6.0141e-02, 1.5629e-02, 3.9632e-03), (3.9455e-02, 9.8267e-03, 2.4625e-03)),
    "neumann_1d": ((9.6124e-02, 2.6721e-02, 7.0035e-03), (7.6583e-02, 2.0180e-02, 5.2771e-03)),
    "no_flux_1d": ((9.2005e-02, 2.5571e-02, 6.6673e-03), (7.7766e-02, 2.0181e-02, 5.1132e-03)),
    "reflecting_1d": ((9.2005e-02, 2.5571e-02, 6.6673e-03), (7.7766e-02, 2.0181e-02, 5.1132e-03)),
    "robin_1d": ((6.0632e-03, 1.6027e-03, 4.1217e-04), (8.2084e-03, 2.2413e-03, 5.8807e-04)),
    "dirichlet_2d": ((1.8413e-02, 4.7188e-03, 1.1876e-03), (1.8285e-02, 4.6824e-03, 1.1759e-03)),
    "neumann_2d": ((3.0697e-02, 8.6558e-03, 2.4604e-03), (3.6949e-02, 1.0117e-02, 2.7741e-03)),
    "no_flux_2d": ((3.1234e-02, 8.6130e-03, 2.3056e-03), (4.1707e-02, 1.1333e-02, 2.9554e-03)),
    "reflecting_2d": ((3.1234e-02, 8.6130e-03, 2.3056e-03), (4.1707e-02, 1.1333e-02, 2.9554e-03)),
    "robin_2d": ((3.2385e-03, 8.7207e-04, 2.3320e-04), (3.7341e-03, 1.0057e-03, 2.6837e-04)),
}
LEVEL_BAND = 1.25
RATIO_BAND = (3.0, 5.0)


def test_every_declared_bc_type_has_a_cell_in_both_dimensions():
    declared = {t.value for t in HJBFEMSolver._SUPPORTED_BC_TYPES}
    for name, cell in CELLS.items():
        carried = {s.bc_type.value for s in cell.segments()}
        assert carried == {name.rsplit("_", 1)[0]}, f"{name} carries {sorted(carried)}"
    for dim in (1, 2):
        covered = {s.bc_type.value for cell in CELLS.values() if cell.dim == dim for s in cell.segments()}
        assert declared <= covered, f"{dim}-D: declared {sorted(declared)}, oracle cells for {sorted(covered)}"
    assert set(CELLS) == set(MEASURED)


@pytest.mark.parametrize("arm", ["picard", "newton"])
@pytest.mark.parametrize("name", sorted(CELLS))
def test_an_exact_solution_is_reproduced_at_second_order(name: str, arm: str):
    cell = CELLS[name]
    rows = [solve_level(cell, n, newton=arm == "newton") for n in cell.levels]
    errors = [r[0] for r in rows]

    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    lo, hi = RATIO_BAND
    assert all(lo < r < hi for r in ratios), f"{name} [{arm}]: ratios {ratios} outside ({lo}, {hi}); errors {errors}"

    recorded = MEASURED[name][arm == "newton"]
    for n, got, want in zip(cell.levels, errors, recorded, strict=True):
        assert want / LEVEL_BAND <= got <= want * LEVEL_BAND, outside_band_message(
            f"{name} [{arm}]", n, got, want, LEVEL_BAND
        )

    for n, (_, wall) in zip(cell.levels, rows, strict=True):
        assert wall < 1e-12, f"{name} [{arm}]: a Dirichlet node misses g by {wall:.3e} at n = {n}"


@pytest.mark.parametrize("arm", ["picard", "newton"])
@pytest.mark.parametrize("name", ["dirichlet_1d", "dirichlet_2d"])
def test_the_step_imposes_g_when_the_terminal_datum_misses_it(name: str, arm: str):
    cell = CELLS[name]
    U, _, X = _solve(cell, cell.levels[0], newton=arm == "newton", terminal_offset=0.3)
    assert _dirichlet_miss(cell, U[-1:], X) > 0.29, "the terminal datum was meant to miss g by 0.3"
    miss = _dirichlet_miss(cell, U[:-1], X)
    assert miss < 1e-12, f"{name} [{arm}]: a Dirichlet node misses g by {miss:.3e} before t = T"


def test_newton_ends_at_the_right_layer_of_a_dearer_exit():
    """u = -2 D log w, with w the heat solution for w(T) = 1 and w = exp(-0.1 / 2 D) at x = 1. The step has a second
    solution, off by 0.086 here and by more on a finer mesh, whose layer is two cells wide. Newton from the next level's
    values with the exit's value put in ends there (#2888)."""
    geometry = _geometry(1, 160)
    geometry.boundary_conditions = BoundaryConditions(
        dimension=1, segments=[_seg("x_max", BCType.DIRICHLET, 0.1)], default_bc=BCType.NO_FLUX
    )
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=0.2),
        domain=geometry,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=1.0),
        Nt=5,
    )
    solver = HJBFEMSolver(problem)
    x, D = solver.dof_points[:, 0], 0.2**2 / 2
    images = erfc((1 - x) / np.sqrt(4 * D)) + erfc((1 + x) / np.sqrt(4 * D))
    exact = -2 * D * np.log1p(np.expm1(-0.1 / (2 * D)) * images)
    assert np.abs(solver.solve()[0] - exact).max() < 0.086 / 10


_UNIFORM = {
    "dirichlet": (lambda: dirichlet_bc(dimension=2, value=0.4), {"bc_type": BCType.DIRICHLET, "value": 0.4}),
    "neumann": (lambda: neumann_bc(dimension=2, value=-0.3), {"bc_type": BCType.NEUMANN, "value": -0.3}),
    "robin": (
        lambda: robin_bc(dimension=2, alpha=2.0, beta=0.5, value=0.6),
        {"bc_type": BCType.ROBIN, "value": 0.6, "alpha": 2.0, "beta": 0.5},
    ),
}


@pytest.mark.parametrize("arm", ["picard", "newton"])
@pytest.mark.parametrize("kind", sorted(_UNIFORM))
def test_the_uniform_spelling_solves_as_the_same_datum_on_every_face(kind: str, arm: str):
    cell, n, newton = CELLS["no_flux_2d"], _LEVELS_2D[0], arm == "newton"
    uniform, per_face = _UNIFORM[kind]
    faces = BoundaryConditions(dimension=2, segments=[_seg(f, **per_face) for f in _ALL])

    U_uniform = _solve(cell, n, newton, bc=uniform())[0]
    U_faces = _solve(cell, n, newton, bc=faces)[0]
    U_natural = _solve(cell, n, newton)[0]

    assert np.abs(U_faces - U_natural).max() > 1e-2, "the datum was meant to move the solution"
    np.testing.assert_allclose(U_uniform, U_faces, rtol=0.0, atol=1e-12)
