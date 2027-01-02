"""Meshless Galerkin HJB and FP against exact solutions, on every boundary condition they declare, in 1-D and 2-D (#3057, #2512 (a)).

The solvers are ``MeshlessGalerkinHJBSolver`` and ``MeshlessGalerkinFPSolver`` as the pair's factory builds them:
degree-2 MLS, ``n_gauss=4``, no streamline diffusion, the HJB by Picard (``use_newton=False``, the default; these cells
make no claim about Newton). The cloud is the grid's nodes on [0, 1] or [0, 1] x [0, 0.6].

The exact solutions and sources are HJB-FEM's (``test_hjb_fem_bc_oracles_2512.py``) and FP-FEM's
(``test_fp_fem_bc_oracles_2512.py``), imported by basename.
- **HJB:** Picard with the exact U as the coupling iterate, as HJB-FEM's file does. The error is U's L2 at t = 0.
- **FP:** driven by ``potential_field = -x.v``, so the drift is v, as the pair hands it. The error is m's L1 at T.
- Both norms are under the problem's measure, ``problem.spatial_measure()`` (#2566).

**A cell asserts the returned array**, what ``problem.solve()`` gives a user. The MLS reconstruction
``sum_j phi_j(x_i) U_j`` is recorded beside every reading, each level within ``LEVEL_FACTOR``, and decides no order
part: which of the two a meshless array holds is #2672's.

**Ladders: delta ~ h.** ``delta`` is an absolute support radius, so refining the cloud under a fixed delta is not a
convergence ladder.
- 1-D: n = 41, 81, 161, 321 at delta = 4h. n = 41 is the default delta = 0.1.
- 2-D: 11, 16, 21 nodes per axis at delta = 4 dx, and 26 at the default delta = 0.1 (2.5 dx).
- A test over 30 s is ``@slow``: every default-delta cell, and the FP's 21.

**Expected orders**, each written before its first run:
- **The field: 3** (degree-2 MLS, in L2, and in L1 on a bounded domain). A rate is one-sided: the finest pair's error
  ratio above ``2**order / ORDER_BAND``. Every level is recorded two-sided within ``LEVEL_FACTOR``, so an improvement
  or a regression still turns a level red.
- **The wall, on the array, with the reconstruction beside:**
  - HJB Dirichlet: ``|U - g|`` at the wall nodes over the solved levels, order 3;
  - FP exit: ``|M|`` at the exit nodes over levels 1 to Nt, order 3;
  - HJB no-flux: ``du_h/dn`` at the wall from the MLS gradient, order 2, and the solver's lumped nodal gradient there,
    which H reads, order 2;
  - FP no-flux: ``J_h.n = v.n m_h - D dm_h/dn`` at the wall nodes, order 2.

**Unmet parts** are ``-`` lines in ``scripts/oracle_pins.txt``, each naming the issue whose fix closes it, decided by
measuring the default against ``n_gauss=8``, and against the consistent-mass projection ``M^-1 R_d`` #3072's plan names,
with and without 8 points. In 1-D each is pinned by a change detector whose message is its retirement
instruction; in 2-D the levels are recorded and pin it.
- **#3071, the quadrature rule along delta ~ h.** At the default 4 points the order is lost next to a wall, and 8
  points everywhere restores it: every 1-D wall reading except the lumped gradient; the HJB Dirichlet and FP exit 1-D
  field rates; and the 2-D HJB Dirichlet field, whose array stalls (rate -0.33).
- **#3072, the lumped nodal gradient.** At a wall node it is order 1 at any rule: in 1-D, and in 2-D 0.51, 0.25 and
  0.17 against an exact 0. HJB no-flux's 1-D field and its lumped wall gradient need both fixes, so those parts name
  #3071 and #3072: with the consistent-mass projection alone their finest ratios are 7.92, then 5.06 at 321 -> 641,
  and 2.47; with 8 points as well, 25.9 and 7.99. The FP cells cannot see #3072: their potential is linear, for which
  the lumped projection is exact.
- **#3070, the dense (Q, N) assembly.** It puts the asymptotic 2-D levels out of reach, so every 2-D order part, the
  field's and each wall reading's, is unmet. A 2-D part also names what its 1-D part names: #3070's fix brings the
  2-D levels where the 1-D loss shows (from about h = 1/160 in 1-D), and at 26 and 31 nodes the 2-D HJB no-flux field
  and slope still meet their orders.
- **#2672, what a meshless array holds.** Where the array and the reconstruction stay apart at ``n_gauss=8``: the 2-D
  HJB Dirichlet wall, the 2-D FP exit reading and the 2-D FP no-flux J.n.
- **#3060, the FP's negative values.** At delta = 4 dx the 2-D exit's array goes negative on the exit face; at the
  default delta it stays nonnegative.

**Reflecting and Neumann** route to the no-flux cell.
- Reflecting solves as no-flux bit for bit.
- A NEUMANN(0) solves as no-flux bit for bit: the HJB's g = 0, and the FP's shared NEUMANN(0) (#2512 row B3).
- The HJB refuses g != 0, since it assembles no boundary load. The FP refuses a shared value and one of its own.
- **A Dirichlet density** m = g != 0 handed to the FP is refused (#2581, A-4).
- ``test_meshless_galerkin_declares_bcs.py``, ``test_fp_reads_shared_neumann_as_zero_flux_2512.py`` and
  ``test_weak_form_fp_explicit_bc_2532.py`` pin the refusals in 1-D; this file pins them in 2-D.

**Rivals**, live at the coarsest level: HJB Dirichlet under no-flux, HJB no-flux under Dirichlet(0), FP exit under
no-flux, and FP no-flux under an exit.
"""

from __future__ import annotations

import functools
import inspect
import logging

import pytest
import test_fp_fem_bc_oracles_2512 as ff
import test_hjb_fem_bc_oracles_2512 as hf
from test_fp_reads_shared_neumann_as_zero_flux_2512 import OWN_REFUSAL, SHARED_REFUSAL

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.meshless_galerkin.fp_solver import MeshlessGalerkinFPSolver
from mfgarchon.alg.numerical.meshless_galerkin.hjb_solver import MeshlessGalerkinHJBSolver
from mfgarchon.alg.numerical.meshless_galerkin.mls_basis import monomial_exponents, shape_functions_and_grads
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BoundaryConditions, dirichlet_bc, neumann_bc, no_flux_bc

LY = hf.LY
LEVELS = {1: (41, 81, 161, 321), 2: (11, 16, 21)}
RATIO = 4.0  # delta = RATIO * dx along the ladders
DEFAULT_N = 26  # 2-D nodes per axis at the solvers' default delta
DEFAULT_DELTA = inspect.signature(MeshlessGalerkinHJBSolver).parameters["delta"].default
SLOW_FP_2D = (21,)  # a test over 30 s is @slow
ROUNDING = 100 * np.finfo(float).eps  # relative to a level's largest value
LEVEL_FACTOR = 1.25
ORDER_BAND = 1.25
FACES = {1: ("x_min", "x_max"), 2: ("x_min", "x_max", "y_min", "y_max")}
NORMALS = {"x_min": (-1.0, 0.0), "x_max": (1.0, 0.0), "y_min": (0.0, -1.0), "y_max": (0.0, 1.0)}

ORACLE = [
    ("hjb", "dirichlet_1d"),
    ("hjb", "no_flux_1d"),
    ("hjb", "dirichlet_2d"),
    ("hjb", "no_flux_2d"),
    ("fp", "dirichlet_exit_1d"),
    ("fp", "no_flux_1d"),
    ("fp", "dirichlet_exit_2d"),
    ("fp", "no_flux_2d"),
]
# (kind, cell, reading, expected order), 1-D: the finest pair's ratio above 2**order / ORDER_BAND.
ORDER_MET = [
    ("fp", "no_flux_1d", "field array", 3),
]
# (kind, cell, reading, expected order, bound, the issues whose fix closes it): the finest pair's ratio stays below the
# bound, 2**order / ORDER_BAND, with two exceptions.
# - FP exit's field, whose rate falls through order 3 along the ladder (3.72, 3.31, 2.71, then 2.25 at 321 -> 641): its
#   bound is order 3's own ratio, 8, which n_gauss=8 (ratios 14 to 16) crosses.
# - HJB no-flux's field, which needs both fixes: its bound, 12, lies above each fix alone (n_gauss=8 4.25, H at the exact
#   gradient 6.32, the consistent-mass gradient 7.92, whose next pair is 5.06) and below both (23.4 and 25.9).
ORDER_UNMET = [
    ("hjb", "dirichlet_1d", "field array", 3, 2**3 / ORDER_BAND, "#3071"),
    ("hjb", "dirichlet_1d", "wall array", 3, 2**3 / ORDER_BAND, "#3071"),
    ("hjb", "no_flux_1d", "field array", 3, 12.0, "#3071 and #3072"),
    ("hjb", "no_flux_1d", "slope", 2, 2**2 / ORDER_BAND, "#3071"),
    ("hjb", "no_flux_1d", "lumped", 2, 2**2 / ORDER_BAND, "#3071 and #3072"),
    ("fp", "dirichlet_exit_1d", "field array", 3, 2**3, "#3071"),
    ("fp", "dirichlet_exit_1d", "wall array", 3, 2**3 / ORDER_BAND, "#3071"),
    ("fp", "no_flux_1d", "flux array", 2, 2**2 / ORDER_BAND, "#3071"),
]
# The rival condition each oracle cell is separated from, at the coarsest level.
RIVAL = {"dirichlet": "no_flux", "no_flux": "dirichlet_zero"}
RIVAL_FP = {"dirichlet_exit": "no_flux", "no_flux": "exit"}
ROUTES = [(kind, dim, route) for kind in ("hjb", "fp") for dim in (1, 2) for route in ("reflecting", "neumann_zero")]

# Measured at cf7da4adb: each reading at each ladder level, and at the 2-D default delta. The HJB's 2-D cells had no
# discount then, and read within LEVEL_FACTOR of it with one.
MEASURED: dict[tuple[str, str], dict[str, tuple[float, ...]]] = {
    ("hjb", "dirichlet_1d"): {
        "field array": (1.7626e-04, 1.4108e-05, 2.7985e-06, 1.0085e-06),
        "field recon": (1.4754e-04, 1.0729e-05, 8.1281e-07, 1.6963e-07),
        "wall array": (8.8617e-05, 1.1954e-05, 5.9484e-06, 3.5415e-06),
        "wall recon": (1.0240e-04, 1.2231e-05, 4.8404e-06, 3.0562e-06),
    },
    ("hjb", "no_flux_1d"): {
        "field array": (2.0095e-04, 7.6163e-06, 1.9688e-07, 4.7389e-08),
        "field recon": (1.9496e-04, 7.5118e-06, 2.4405e-07, 4.9506e-08),
        "slope": (4.4666e-05, 2.1395e-05, 1.3688e-05, 7.2219e-06),
        "lumped": (6.9265e-02, 3.3860e-02, 1.6832e-02, 8.4037e-03),
    },
    ("hjb", "dirichlet_2d"): {
        "field array": (8.6544e-02, 2.1706e-02, 2.3872e-02),
        "field recon": (2.9437e-02, 7.4154e-03, 2.8669e-03),
        "wall array": (1.8664e-01, 6.8029e-02, 8.9874e-02),
        "wall recon": (1.7753e-02, 6.3712e-03, 2.2554e-03),
    },
    ("hjb", "no_flux_2d"): {
        "field array": (4.7180e-02, 1.1416e-02, 3.6825e-03),
        "field recon": (4.6942e-02, 1.1459e-02, 3.6926e-03),
        "slope": (1.5029e-02, 6.5710e-03, 2.6210e-03),
        "lumped": (5.0566e-01, 2.4845e-01, 1.7417e-01),
    },
    ("fp", "dirichlet_exit_1d"): {
        "field array": (1.8546e-06, 1.4084e-07, 1.4212e-08, 2.1760e-09),
        "field recon": (1.2787e-06, 8.4769e-08, 5.9417e-09, 5.1809e-10),
        "wall array": (1.3339e-06, 3.3266e-07, 1.2246e-07, 5.5589e-08),
        "wall recon": (1.4639e-06, 3.2691e-07, 1.1163e-07, 4.9232e-08),
    },
    ("fp", "no_flux_1d"): {
        "field array": (5.3504e-07, 2.6844e-08, 1.9078e-09, 1.6490e-10),
        "field recon": (8.2617e-07, 4.5359e-08, 2.6658e-09, 1.6974e-10),
        "flux array": (1.0757e-05, 2.6799e-06, 6.8951e-07, 3.4979e-07),
        "flux recon": (1.1231e-05, 2.7359e-06, 6.9631e-07, 3.5009e-07),
    },
    ("fp", "dirichlet_exit_2d"): {
        "field array": (1.9247e-03, 4.9727e-04, 1.9360e-04),
        "field recon": (1.4393e-03, 3.9068e-04, 1.3753e-04),
        "wall array": (1.9840e-03, 4.4533e-04, 1.3815e-03),
        "wall recon": (2.6727e-04, 5.3504e-05, 2.7268e-05),
    },
    ("fp", "no_flux_2d"): {
        "field array": (2.8100e-03, 7.2343e-04, 2.6773e-04),
        "field recon": (2.0568e-03, 5.5542e-04, 1.9439e-04),
        "flux array": (8.6470e-02, 2.5704e-02, 1.0772e-02),
        "flux recon": (1.5869e-02, 5.7396e-03, 3.0741e-03),
    },
}
DEFAULT_MEASURED: dict[tuple[str, str], dict[str, float]] = {
    ("hjb", "dirichlet_2d"): {
        "field array": 5.1661e-04,
        "field recon": 3.2650e-04,
        "wall array": 6.5838e-04,
        "wall recon": 3.3886e-04,
    },
    ("hjb", "no_flux_2d"): {
        "field array": 1.6038e-04,
        "field recon": 1.6101e-04,
        "slope": 4.3309e-03,
        "lumped": 1.5022e-01,
    },
    ("fp", "dirichlet_exit_2d"): {
        "field array": 1.6398e-05,
        "field recon": 1.3383e-05,
        "wall array": 1.0797e-05,
        "wall recon": 8.8636e-06,
    },
    ("fp", "no_flux_2d"): {
        "field array": 2.4063e-05,
        "field recon": 1.9457e-05,
        "flux array": 5.6110e-03,
        "flux recon": 5.2206e-03,
    },
}


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _dim(name: str) -> int:
    return 1 if name.endswith("_1d") else 2


def _cloud(dim: int, n: int) -> tuple[list[tuple[float, float]], np.ndarray, float]:
    bounds = [(0.0, 1.0)] if dim == 1 else [(0.0, 1.0), (0.0, LY)]
    axes = [np.linspace(lo, hi, n) for lo, hi in bounds]
    return bounds, np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim), axes[0][1] - axes[0][0]


def _problem(dim: int, n: int, bc: BoundaryConditions, sigma: float, T: float, nt: int, hjb: bool) -> MFGProblem:
    bounds, _, _ = _cloud(dim, n)
    grid = TensorProductGrid(bounds=bounds, Nx_points=[n] * dim, boundary_conditions=bc)
    coupling = {"coupling": lambda m: 0.0 * np.asarray(m), "coupling_dm": lambda m: 0.0 * np.asarray(m)} if hjb else {}
    model = Model(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0), **coupling),
        volatility=sigma,
        discount_rate=hf._rate if hjb and dim == 2 else None,
    )
    area = 1.0 if dim == 1 else LY
    return MFGProblem(
        model=model,
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0 / area, u_terminal=lambda x: 0.0, T=T),
        Nt=nt,
    )


def _bc(kind: str, name: str, route: str | None) -> BoundaryConditions:
    """The cell's own condition, or the rival or routed one ``route`` names."""
    dim = _dim(name)
    if route is None:
        segments = hf.CELLS[name].segments() if kind == "hjb" else ff.CELLS[name].faces()
    elif route == "reflecting":
        reflecting = f"reflecting_{dim}d"
        segments = hf.CELLS[reflecting].segments() if kind == "hjb" else ff.CELLS[reflecting].faces()
    elif route == "exit":
        segments = ff.CELLS[f"dirichlet_exit_{dim}d"].faces()
    else:
        return {
            "no_flux": no_flux_bc,
            "neumann_zero": neumann_bc,
            "dirichlet_zero": lambda dimension: dirichlet_bc(dimension=dimension, value=0.0),
        }[route](dimension=dim)
    return BoundaryConditions(dimension=dim, segments=segments)


def _wall(X: np.ndarray, delta: float, faces) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per face: its nodes, its outward normal, and phi and dphi/dn at those nodes."""
    dim = X.shape[1]
    out = {}
    for face in faces:
        on = hf._on_face(X, face)
        normal = np.array(NORMALS[face][:dim])
        phi, grad = shape_functions_and_grads(X[on], X, delta, monomial_exponents(dim, 2), "numpy")
        out[face] = (on, normal, phi, np.einsum("qjd,d->qj", grad, normal))
    return out


def _reconstruction(X: np.ndarray, delta: float) -> np.ndarray:
    return shape_functions_and_grads(X, X, delta, monomial_exponents(X.shape[1], 2), "numpy")[0]


@functools.cache
def hjb(name: str, n: int, route: str | None = None, default_delta: bool = False) -> dict:
    """The returned U and its readings, for HJB-FEM's cell ``name`` at ``n`` nodes per axis."""
    cell = hf.CELLS[name]
    problem = _problem(cell.dim, n, _bc("hjb", name, route), hf.SIGMA, hf.T, cell.nt, hjb=True)
    _, X, dx = _cloud(cell.dim, n)
    delta = DEFAULT_DELTA if default_delta else RATIO * dx
    solver = MeshlessGalerkinHJBSolver(problem, X, **({} if default_delta else {"delta": delta}))
    exact = np.array([cell.u(k * problem.dt, X) for k in range(cell.nt + 1)])
    U = np.asarray(
        solver.solve_hjb_system(
            M_density=np.ones((cell.nt + 1, X.shape[0])),
            U_terminal=exact[-1].copy(),
            U_coupling_prev=exact,
            source_term=lambda t, x: cell.source(t, np.stack(x, axis=-1)),
        )
    )
    l2 = problem.spatial_measure().l2_norm
    shape = (cell.nt + 1, *([n] * cell.dim))
    readings = {
        "field array": float(l2((U - exact).reshape(shape))[0]),
        "field recon": float(l2((U @ _reconstruction(X, delta).T - exact).reshape(shape))[0]),
    }
    solved = U[:-1]
    if cell.dirichlet:
        wall = _wall(X, delta, cell.dirichlet)
        readings["wall array"] = max(
            float(np.abs(solved[:, wall[f][0]] - g(X[wall[f][0]])).max()) for f, g in cell.dirichlet.items()
        )
        readings["wall recon"] = max(
            float(np.abs(solved @ wall[f][2].T - g(X[wall[f][0]])).max()) for f, g in cell.dirichlet.items()
        )
    else:
        wall = _wall(X, delta, FACES[cell.dim])
        readings["slope"] = max(float(np.abs(solved @ dn.T).max()) for _, _, _, dn in wall.values())
        readings["lumped"] = max(
            float(np.abs(solver._nodal_gradient(level)[on] @ normal).max())
            for level in solved
            for on, normal, _, _ in wall.values()
        )
    return {"array": U, **readings}


@functools.cache
def fp(name: str, n: int, route: str | None = None, default_delta: bool = False) -> dict:
    """The returned M and its readings, for FP-FEM's cell ``name`` at ``n`` nodes per axis."""
    cell = ff.CELLS[name]
    problem = _problem(cell.dim, n, _bc("fp", name, route), ff.SIGMA, ff.T, ff.NT, hjb=False)
    _, X, dx = _cloud(cell.dim, n)
    delta = DEFAULT_DELTA if default_delta else RATIO * dx
    solver = MeshlessGalerkinFPSolver(problem, X, **({} if default_delta else {"delta": delta}))
    v = ff.VEL[: cell.dim]
    M = np.asarray(
        solver.solve_fp_system(
            M_initial=cell.m(0.0, X),
            potential_field=np.broadcast_to(-(X @ v), (ff.NT + 1, X.shape[0])).copy(),
            source_term=lambda t, x: cell.source(t, np.stack(x, axis=-1)),
        )
    )
    l1 = problem.spatial_measure().l1_norm
    exact = cell.m(ff.T, X)
    shape = (1, *([n] * cell.dim))
    later = M[1:]
    readings = {
        "field array": float(l1((M[-1] - exact).reshape(shape))[0]),
        "field recon": float(l1((_reconstruction(X, delta) @ M[-1] - exact).reshape(shape))[0]),
        "lowest": float(later.min()),
    }
    if name.startswith("dirichlet_exit"):
        on, _, phi_b, _ = _wall(X, delta, ("x_max",))["x_max"]
        readings["wall array"] = float(np.abs(later[:, on]).max())
        readings["wall recon"] = float(np.abs(later @ phi_b.T).max())
    else:
        wall = _wall(X, delta, FACES[cell.dim]).values()
        readings["flux array"] = max(
            float(np.abs((normal @ v) * later[:, on] - ff.D * (later @ dn.T)).max()) for on, normal, _, dn in wall
        )
        readings["flux recon"] = max(
            float(np.abs((normal @ v) * (later @ phi_b.T) - ff.D * (later @ dn.T)).max())
            for _, normal, phi_b, dn in wall
        )
    return {"array": M, **readings}


def run(kind: str, name: str, n: int, route: str | None = None, default_delta: bool = False) -> dict:
    return (hjb if kind == "hjb" else fp)(name, n, route, default_delta)


def _off(got: dict, recorded: dict, index: int | None = None) -> dict:
    """reading: (measured, recorded), for each recorded reading outside LEVEL_FACTOR of its record."""
    out = {}
    for key, want in recorded.items():
        want = want if index is None else want[index]
        if not want / LEVEL_FACTOR < got[key] < want * LEVEL_FACTOR:
            out[key] = (got[key], want)
    return out


def _levels():
    params = []
    for kind, name in ORACLE:
        dim = _dim(name)
        for n in LEVELS[dim]:
            slow = kind == "fp" and dim == 2 and n in SLOW_FP_2D
            params.append(
                pytest.param(kind, name, n, id=f"{kind}-{name}-{n}", marks=[pytest.mark.slow] if slow else [])
            )
    return params


def _order_id(case: tuple) -> str:
    """kind-cell-reading, the reading's space as an underscore: a manifest target is one whitespace-free token."""
    return "-".join(case[:3]).replace(" ", "_")


def _finest_ratio(kind: str, name: str, reading: str) -> float:
    coarse, fine = LEVELS[1][-2:]
    return run(kind, name, coarse)[reading] / run(kind, name, fine)[reading]


def test_every_declared_bc_type_has_a_cell_in_both_dimensions():
    """Dirichlet and no-flux by an oracle cell, reflecting and Neumann by the routing pins, in 1-D and 2-D. A type added
    to either declaration without one fails here."""
    covered = {"dirichlet", "no_flux"} | {route.split("_")[0] for _, _, route in ROUTES}
    for kind, cls in (("hjb", MeshlessGalerkinHJBSolver), ("fp", MeshlessGalerkinFPSolver)):
        declared = {t.value for t in cls._SUPPORTED_BC_TYPES}
        assert declared == covered, f"{cls.__name__}: declared {sorted(declared)}, covered {sorted(covered)}"
        for dim in (1, 2):
            cells = {name.removesuffix(f"_{dim}d") for k, name in ORACLE if k == kind and _dim(name) == dim}
            assert {c.split("_exit")[0] for c in cells} == {"dirichlet", "no_flux"}, (kind, dim, cells)
    assert set(ORACLE) == set(MEASURED)


@pytest.mark.parametrize(("kind", "name", "n"), _levels())
def test_each_reading_is_at_its_record(kind: str, name: str, n: int):
    """Every reading at this level, the array's and the reconstruction's, within LEVEL_FACTOR of its record."""
    off = _off(run(kind, name, n), MEASURED[(kind, name)], LEVELS[_dim(name)].index(n))
    assert not off, f"{kind} {name} n = {n}: reading: (measured, recorded) outside a factor {LEVEL_FACTOR}: {off}"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kind", "name"), sorted(DEFAULT_MEASURED), ids=["-".join(c) for c in sorted(DEFAULT_MEASURED)]
)
def test_the_default_delta_reading_is_at_its_record(kind: str, name: str):
    """26 nodes per axis at the solvers' default delta = 0.1, the one 2-D level that measures what a user gets by default."""
    off = _off(run(kind, name, DEFAULT_N, default_delta=True), DEFAULT_MEASURED[(kind, name)])
    assert not off, f"{kind} {name} at the default delta: reading: (measured, recorded) outside {LEVEL_FACTOR}: {off}"


@pytest.mark.parametrize(("kind", "name", "reading", "order"), ORDER_MET, ids=[_order_id(c) for c in ORDER_MET])
def test_a_reading_converges_at_its_order(kind: str, name: str, reading: str, order: int):
    ratio = _finest_ratio(kind, name, reading)
    assert ratio > 2**order / ORDER_BAND, (
        f"{kind} {name}: the {reading} ratio on the finest pair is {ratio:.3f}, at or below 2**{order} / {ORDER_BAND}"
    )


@pytest.mark.parametrize(
    ("kind", "name", "reading", "order", "bound", "issues"), ORDER_UNMET, ids=[_order_id(c) for c in ORDER_UNMET]
)
def test_an_unmet_reading_stays_below_its_order(
    kind: str, name: str, reading: str, order: int, bound: float, issues: str
):
    """A change detector, not an oracle part: the reading falls below its order next to a wall (#3071, #3072)."""
    ratio = _finest_ratio(kind, name, reading)
    assert ratio < bound, (
        f"{kind} {name}: the {reading} ratio on the finest pair is {ratio:.3f}, now above {bound:.2f}. "
        f"If the fix of {issues} has landed, move this case to ORDER_MET, re-record MEASURED, and replace its `-` part in "
        f"scripts/oracle_pins.txt with test_a_reading_converges_at_its_order's target."
    )


@pytest.mark.parametrize(
    ("n", "default_delta"),
    [pytest.param(n, False, id=f"1d-{n}") for n in LEVELS[1]]
    + [pytest.param(DEFAULT_N, True, id="2d-default-delta", marks=pytest.mark.slow)],
)
def test_the_exit_density_stays_nonnegative(n: int, default_delta: bool):
    name = "dirichlet_exit_2d" if default_delta else "dirichlet_exit_1d"
    lowest = run("fp", name, n, default_delta=default_delta)["lowest"]
    assert lowest >= 0.0, f"fp {name} n = {n}: the returned array's lowest value over levels 1..Nt is {lowest:.3e}"


@pytest.mark.parametrize("n", [pytest.param(n, marks=[pytest.mark.slow] if n in SLOW_FP_2D else []) for n in LEVELS[2]])
def test_the_2d_exit_density_goes_negative_3060(n: int):
    """A change detector, not an oracle part: at delta = 4 dx the returned array goes negative at an exit node (#3060).

    Its sign alone, below a rounding tolerance: the level is the cell's ``wall array`` record, and #3071's fix moves that
    level but leaves the array negative."""
    reading = run("fp", "dirichlet_exit_2d", n)
    lowest, tol = reading["lowest"], ROUNDING * float(np.abs(reading["array"][1:]).max())
    assert lowest < -tol, (
        f"fp dirichlet_exit_2d n = {n}: the returned array's lowest value over levels 1..Nt is {lowest:.3e}, no longer "
        f"below -{tol:.1e}, the rounding scale of its largest value. If #3060's fix has landed, replace this test with "
        "a nonnegativity case in test_the_exit_density_stays_nonnegative and the `-` positivity part of "
        "fp_meshless/dirichlet_exit_2d in scripts/oracle_pins.txt with its target."
    )


@pytest.mark.parametrize(("kind", "name"), ORACLE, ids=["-".join(c) for c in ORACLE])
def test_the_rival_condition_misses_the_record(kind: str, name: str):
    """At the coarsest level, the field under the rival condition lands outside the level band around the record."""
    base = name.removesuffix(f"_{_dim(name)}d")
    route = (RIVAL if kind == "hjb" else RIVAL_FP)[base]
    n = LEVELS[_dim(name)][0]
    got = run(kind, name, n, route)["field array"]
    want = MEASURED[(kind, name)]["field array"][0]
    assert not want / LEVEL_FACTOR <= got <= want * LEVEL_FACTOR, (
        f"{kind} {name}: under {route} the field error is {got:.4e}, inside the band around the recorded {want:.4e}: "
        f"the fixture no longer separates the two conditions"
    )


@pytest.mark.parametrize(("kind", "dim", "route"), ROUTES, ids=["-".join(map(str, c)) for c in ROUTES])
def test_a_routed_condition_solves_as_no_flux(kind: str, dim: int, route: str):
    """Reflecting, and a NEUMANN(0), give the no-flux cell's array bit for bit at its coarsest level."""
    name = f"no_flux_{dim}d"
    n = LEVELS[dim][0]
    routed, no_flux = run(kind, name, n, route)["array"], run(kind, name, n)["array"]
    assert np.array_equal(routed, no_flux), f"{kind} {dim}-D {route}: max diff {np.abs(routed - no_flux).max():.3e}"


def _problem_2d(bc: BoundaryConditions) -> tuple[MFGProblem, np.ndarray]:
    _, X, _ = _cloud(2, 11)
    return _problem(2, 11, bc, ff.SIGMA, ff.T, 4, hjb=False), X


def test_the_hjb_refuses_a_neumann_value_2d():
    problem, X = _problem_2d(neumann_bc(dimension=2, value=0.7))
    with pytest.raises(NotImplementedError, match="assembles no boundary load, so its natural condition is du/dn = 0"):
        MeshlessGalerkinHJBSolver(problem, X, delta=0.4)


def test_the_fp_refuses_a_shared_neumann_value_naming_both_readings_2d():
    problem, X = _problem_2d(neumann_bc(dimension=2, value=0.7))
    with pytest.raises(NotImplementedError, match=SHARED_REFUSAL) as excinfo:
        MeshlessGalerkinFPSolver(problem, X, delta=0.4)
    message = str(excinfo.value)
    assert "du/dn = g" in message
    assert "a mass flux through the wall is not a Neumann condition" in message


def test_the_fp_refuses_a_neumann_of_its_own_2d():
    """A NEUMANN handed to the solver means dm/dn = g, which it does not implement: refused, g = 0 included."""
    problem, X = _problem_2d(no_flux_bc(dimension=2))
    with pytest.raises(NotImplementedError, match=OWN_REFUSAL):
        MeshlessGalerkinFPSolver(problem, X, delta=0.4, boundary_conditions=neumann_bc(dimension=2))
    MeshlessGalerkinFPSolver(problem, X, delta=0.4, boundary_conditions=no_flux_bc(dimension=2))


def test_the_fp_refuses_a_dirichlet_density_2d():
    """m = g != 0 at a wall: no oracle checks a meshless density (#2581, A-4). The exit, g = 0, constructs."""
    problem, X = _problem_2d(no_flux_bc(dimension=2))
    with pytest.raises(NotImplementedError, match="would be a prescribed density m = g"):
        MeshlessGalerkinFPSolver(problem, X, delta=0.4, boundary_conditions=dirichlet_bc(dimension=2, value=0.7))
    MeshlessGalerkinFPSolver(problem, X, delta=0.4, boundary_conditions=dirichlet_bc(dimension=2, value=0.0))
