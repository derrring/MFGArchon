"""HJB-WENO against exact solutions, on every boundary condition it declares, in 1-D and 2-D (#3057, #2512 (a)).

The solver is ``HJBWENOSolver(problem)`` on its default configuration: WENO5 reconstruction, CFL 0.3, TVD-RK3, Strang
splitting in 2-D, and explicit sub-steps that the diffusion limit sets inside each outer step. Its order is 2:
- In 1-D there is no split, so the cap is the central difference for diffusion. The outer dt plays no part: at n = 161,
  Nt = 80, 160 and 320 give errors equal to five digits on all three 1-D cells.
- In 2-D both the central diffusion and Strang's split are second order.

The ratio bands are HJB-FDM's shifted by one in rate. FDM's 1-D band (1.6, 2.6) is rate (p - 0.32, p + 0.38) at p = 1,
which gives (3.2, 5.2) at p = 2; its 2-D band (1.5, 2.5) gives (3.0, 5.0). The wall, seam and level assertions are
HJB-FDM's (``test_hjb_fdm_bc_oracles_2512.py``, imported by basename). WENO has no inner iteration:
``inner_solve_failures()`` returns None, so the converged-inner-solve check in ``assert_cell`` is vacuous here.

**1-D: HJB-FDM's exact solutions, with their source terms.** WENO honours a nonzero Neumann. Ladders, measured at
7d3260670 (every ladder tried); the ratios rise toward 4 from below:
- (41, 81) / Nt (20, 40): 2.73 (neumann), 3.64 (no_flux), 1.35 (periodic).
- (81, 161) / Nt (40, 80): 3.84, 3.96, 3.51; about 16 s a cell.
- (161, 321) / Nt (80, 160): 3.98, 3.99, 3.94; about 105 s a cell.
Neumann and no-flux are asymptotic at (81, 161), within 4%, and take it. Periodic is still rising there, so it takes
(161, 321) and is ``slow``.

**2-D: source-free Cole-Hopf solutions,** because the multi-D path refuses a source term (#3062, pinned in ``test_weno_mms_order_1991.py``). With
H = |p|^2 / 2, u = -2 D log w solves -u_t + |grad u|^2 / 2 - D lap u = 0 exactly whenever w > 0 solves w_t + D lap w = 0.
w is a sum of separable heat modes; on a wall du/dn = -2 D (dw/dn) / w, so no-flux is dw/dn = 0 (cosine modes), and
Neumann du/dn = g is the Robin condition dw/dn = -(g / 2D) w, met by every term when every axis factor meets it. The
grid is n x n points on [0, 1] x [0, 0.6], so h_y = 0.6 h_x: equal spacings would be a symmetry that hides a ghost
reading the other axis's spacing (#2547). T = 0.1. Ladders, measured at 7d3260670 (every one tried), with the ratios in
the order no-flux uniform, no-flux per face, periodic, Neumann uniform, Neumann per face:
- n x n, (11, 21, 41) / Nt (4, 8, 16) at T = 0.3, the wall cells only: 3.45 -> 4.24, 3.84 -> 3.98, 7.89 -> 4.30,
  5.66 -> 4.36; 868 to 985 s a cell at n = 41.
- h_y = 1.5 h_x, (11 x 5, 21 x 9, 41 x 17, 81 x 33) / Nt (2, 4, 8, 16): 22.24 -> 1.82 -> 4.33, 3.06 -> 3.79 -> 3.97,
  2.77 -> 3.56 -> 3.71, 9.07 -> 5.30 -> 4.99, 5.02 -> 6.33 -> 4.58; 672 to 756 s a cell at 81 x 33.
- n x n, (11, 21, 41) / Nt (2, 4, 8): 2.89 -> 4.40, 3.68 -> 3.95, 2.91 -> 3.76, 8.35 -> 4.61, 6.01 -> 3.09; 287 to 313 s
  a cell at n = 41.
The 2-D cells take the last ladder's (21, 41) / Nt (4, 8), and are ``slow``. **Regime unconfirmed:** only no-flux per
face has its two ratios within 10% of each other, and the Neumann per-face pair, 3.09, sits just inside the band. A
third level is owed when #1411's analytic speed makes (41, 81) affordable.

**The Neumann per-face pair's low ratio comes from its y_max face under the default WENO weights** (#3064 review 1, S1;
the runs, their commands and their sha are in #3057 comments 7498237123 and 7500385706). That face converges at 1.611
from n = 21 to 41. On levels n = 21, 31, 41, 51 with Nt = (n - 1) / 5 its local rates are 1.444, 1.845, 1.925, rising
toward 2; with ``weno_epsilon=1e8``, which makes the weights linear, they are 1.984 and 2.017 over 21, 31, 41. The
default weights' error on that face is 0.739 of the linear weights' at n = 21 and 0.967 at 41: they lower the coarse
error by an amount that fades with h. The uniform cell's data set per face, which reaches the same reflection fill,
converge at 1.975 to 2.067 on every face over those levels, so the fill is not the cause.

**Rivals.** Each fixture separates its condition from the rival one: periodic for no-flux, no-flux for periodic, and
Neumann 0 for a nonzero Neumann. ``RIVALS`` records the rival's errors. At one level the test solves the cell and the
rival live: the cell must reproduce its record there, and the rival's error must lie outside the level band around the
cell's. The level is the ladder's coarsest or, where a solve there costs 14 s or more, the one below it
(``RIVAL_BELOW``), so the regular gate keeps the test.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest
from test_hjb_fdm_bc_oracles_2512 import (
    CELLS as FDM_CELLS,
)
from test_hjb_fdm_bc_oracles_2512 import (
    LEVEL_BAND,
    LY,
    Cell,
    _faces,
    assert_cell,
    ladder,
    outside_band_message,
    solve_level,
)

import numpy as np
from scipy.optimize import brentq

from mfgarchon.alg.numerical.hjb_solvers.hjb_weno import HJBWENOSolver
from mfgarchon.geometry.boundary import BCType, neumann_bc, no_flux_bc, periodic_bc

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.geometry.boundary import BoundaryConditions

WENO = HJBWENOSolver
RATIO_BAND = {1: (3.2, 5.2), 2: (3.0, 5.0)}
_ALL_FACES = ("x_min", "x_max", "y_min", "y_max")


# ----------------------------------------------------------------------------------------- Cole-Hopf solutions
XTOL = 1e-14  # brentq's tolerance on each Robin exponent


@dataclass(frozen=True)
class Mode:
    """One axis factor f with f'' = mu f."""

    kind: str  # "one", "cos", "sin", "cosh_robin", "cos_robin", "lin_robin"
    k: float = 0.0  # wavenumber, or the Robin exponent
    c: float = 0.0  # phase (cos, sin), or the Robin coefficient alpha0
    mu: float = 0.0

    def f(self, z):
        return {
            "one": lambda: np.ones_like(z),
            "cos": lambda: np.cos(self.k * z + self.c),
            "sin": lambda: np.sin(self.k * z + self.c),
            "cosh_robin": lambda: np.cosh(self.k * z) + (self.c / self.k) * np.sinh(self.k * z),
            "cos_robin": lambda: np.cos(self.k * z) + (self.c / self.k) * np.sin(self.k * z),
            "lin_robin": lambda: 1.0 + self.c * z,
        }[self.kind]()

    def fp(self, z):
        return {
            "one": lambda: np.zeros_like(z),
            "cos": lambda: -self.k * np.sin(self.k * z + self.c),
            "sin": lambda: self.k * np.cos(self.k * z + self.c),
            "cosh_robin": lambda: self.k * np.sinh(self.k * z) + self.c * np.cosh(self.k * z),
            "cos_robin": lambda: -self.k * np.sin(self.k * z) + self.c * np.cos(self.k * z),
            "lin_robin": lambda: self.c * np.ones_like(z),
        }[self.kind]()


ONE = Mode("one")


def _cos(k: float, c: float = 0.0) -> Mode:
    return Mode("cos", k, c, -(k**2))


def _sin(k: float, c: float = 0.0) -> Mode:
    return Mode("sin", k, c, -(k**2))


def _roots(residual, lo: float, hi: float, steps: int = 8000) -> list[float]:
    zs = np.linspace(lo, hi, steps)
    vals = np.array([residual(z) for z in zs])
    idx = np.nonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
    return [brentq(residual, zs[i], zs[i + 1], xtol=XTOL, rtol=4 * np.finfo(float).eps, maxiter=500) for i in idx]


def robin_modes(g_min: float, g_max: float, length: float, D: float) -> dict[str, Mode]:
    """Axis factors on [0, L] for the outward Neumann slopes g_min at z = 0 and g_max at z = L, i.e. X'(0) = a0 X(0) and
    X'(L) = a1 X(L) with a0 = g_min / 2D and a1 = -g_max / 2D (the outward normal is -z at 0 and +z at L):
    - "cosh": cosh(a z) + (a0 / a) sinh(a z), mu = a^2, the first such root positive on [0, L];
    - "cos": cos(k z) + (a0 / k) sin(k z), mu = -k^2, the first root;
    - "lin": 1 + a0 z, mu = 0, only when a0 = a1 (1 + a0 L).
    Each residual is in product form, so it has no poles; a sign-changing hyperbolic root is a genuine mode and skipped.
    """
    a0, a1 = g_min / (2 * D), -g_max / (2 * D)
    out = {}

    def hyp(a):
        return (a * np.sinh(a * length) + a0 * np.cosh(a * length)) - a1 * (
            np.cosh(a * length) + (a0 / a) * np.sinh(a * length)
        )

    for a in _roots(hyp, 1e-3, 40.0):
        mode = Mode("cosh_robin", a, a0, a**2)
        if (mode.f(np.linspace(0.0, length, 2001)) > 0).all():
            out["cosh"] = mode
            break

    def trig(k):
        return (-k * np.sin(k * length) + a0 * np.cos(k * length)) - a1 * (
            np.cos(k * length) + (a0 / k) * np.sin(k * length)
        )

    k = _roots(trig, 1e-3, 3 * np.pi / length)[0]
    out["cos"] = Mode("cos_robin", k, a0, -(k**2))
    if abs(a0 - a1 * (1.0 + a0 * length)) < 1e-14:
        out["lin"] = Mode("lin_robin", 0.0, a0, 0.0)
    return out


@dataclass
class ColeHopf:
    T: float
    D: float
    terms: list  # (c, [Mode per axis]); w = sum c prod_d X_d(x_d) exp(D sum_d mu_d (T - t))
    source = None  # u solves the HJB exactly with no source term, and none is handed to the solver

    @property
    def dim(self) -> int:
        return len(self.terms[0][1])

    def w_and_grad(self, t: float, X: list[np.ndarray]):
        w = np.zeros_like(X[0], dtype=float)
        grad = [np.zeros_like(w) for _ in X]
        for c, modes in self.terms:
            decay = np.exp(self.D * sum(m.mu for m in modes) * (self.T - t))
            vals = [m.f(X[i]) for i, m in enumerate(modes)]
            w += c * decay * np.prod(vals, axis=0)
            for i, m in enumerate(modes):
                others = np.prod([vals[j] for j in range(len(X)) if j != i], axis=0)
                grad[i] += c * decay * m.fp(X[i]) * others
        return w, grad

    def u(self, t: float, X: list[np.ndarray]) -> np.ndarray:
        return -2.0 * self.D * np.log(self.w_and_grad(t, X)[0])

    def grad_u(self, t: float, X: list[np.ndarray]) -> list[np.ndarray]:
        w, gw = self.w_and_grad(t, X)
        return [-2.0 * self.D * g / w for g in gw]


S2 = 0.5
D2 = S2**2 / 2
T2 = 0.1
KY = np.pi / LY
G_UNIFORM = dict.fromkeys(_ALL_FACES, -0.5)
G_FACED = {"x_min": -0.4, "x_max": -0.9, "y_min": -0.6, "y_max": -0.2}


def _robin_axes(g: dict) -> tuple[dict, dict]:
    return robin_modes(g["x_min"], g["x_max"], 1.0, D2), robin_modes(g["y_min"], g["y_max"], LY, D2)


_xu, _yu = _robin_axes(G_UNIFORM)
_xf, _yf = _robin_axes(G_FACED)
# u(0) != u(1) along each axis on the wall-carrying fixtures, and u is not symmetric about either seam on the periodic one,
# so the rival condition misreads every face. The positivity margin of w is checked below before any solve.
# The do-nothing answer U(0) = u(T) misses u(0) on the n = 41 grid by 2.706e-02 (no-flux), 1.507e-01 (periodic),
# 9.775e-02 (Neumann uniform) and 3.163e-01 (Neumann per face), measured at 7d3260670 (#3057).
CH_NO_FLUX = ColeHopf(
    T2, D2, [(1.6, [ONE, ONE]), (0.6, [_cos(np.pi), ONE]), (0.4, [ONE, _cos(KY)]), (0.3, [_cos(np.pi), _cos(KY)])]
)
CH_PERIODIC = ColeHopf(
    T2,
    D2,
    [
        (1.5, [ONE, ONE]),
        (0.5, [_sin(2 * np.pi, 0.3), ONE]),
        (0.4, [ONE, _sin(2 * KY, 1.1)]),
        (0.3, [_sin(2 * np.pi, 0.2), _cos(2 * KY, 0.7)]),
    ],
)
# The linear x factor 1 - 2x exists because g = -0.5 equals -4D at D = 0.125: 1 + a0 x meets both x walls only when
# a0 = a1 (1 + a0). On y, L = 0.6 and it does not, so y takes the root modes.
CH_NEUMANN_UNIFORM = ColeHopf(
    T2, D2, [(1.0, [_xu["cosh"], _yu["cosh"]]), (0.4, [_xu["lin"], _yu["cosh"]]), (0.25, [_xu["cosh"], _yu["cos"]])]
)
CH_NEUMANN_FACED = ColeHopf(
    T2, D2, [(1.0, [_xf["cosh"], _yf["cosh"]]), (0.3, [_xf["cos"], _yf["cosh"]]), (0.3, [_xf["cosh"], _yf["cos"]])]
)


# ------------------------------------------------------------------------------------------------------ cells
_NEUMANN_FACED_BC = {f: (BCType.NEUMANN, g) for f, g in G_FACED.items()}
LADDER_2D = {"levels": (21, 41), "nts": (4, 8)}
CELLS: dict[str, Cell] = {
    "neumann_1d": replace(FDM_CELLS["neumann_1d"], levels=(81, 161), nts=(40, 80)),
    "no_flux_1d": replace(FDM_CELLS["no_flux_1d"], levels=(81, 161), nts=(40, 80)),
    "periodic_1d": replace(FDM_CELLS["periodic_1d"], levels=(161, 321), nts=(80, 160)),
    "neumann_uniform_2d": Cell(
        lambda: neumann_bc(dimension=2, value=-0.5), CH_NEUMANN_UNIFORM, S2, **LADDER_2D, slopes=G_UNIFORM
    ),
    "neumann_faced_2d": Cell(lambda: _faces(2, _NEUMANN_FACED_BC), CH_NEUMANN_FACED, S2, **LADDER_2D, slopes=G_FACED),
    "no_flux_uniform_2d": Cell(
        lambda: no_flux_bc(dimension=2), CH_NO_FLUX, S2, **LADDER_2D, slopes=dict.fromkeys(_ALL_FACES, 0.0)
    ),
    "no_flux_faced_2d": Cell(
        lambda: _faces(2, dict.fromkeys(_ALL_FACES, (BCType.NO_FLUX, 0.0))),
        CH_NO_FLUX,
        S2,
        **LADDER_2D,
        slopes=dict.fromkeys(_ALL_FACES, 0.0),
    ),
    "periodic_uniform_2d": Cell(lambda: periodic_bc(dimension=2), CH_PERIODIC, S2, **LADDER_2D, seam=True),
    "periodic_faced_2d": Cell(
        lambda: _faces(2, dict.fromkeys(_ALL_FACES, (BCType.PERIODIC, 0.0))), CH_PERIODIC, S2, **LADDER_2D, seam=True
    ),
}
SLOW = {"periodic_1d"} | {name for name in CELLS if name.endswith("_2d")}
# The cells whose call can pass the suite's 900 s (pytest.ini, and nightly.yml's --timeout=900) on a slow runner: at
# most 447 s on a normal night, and 870 to 900 s on 12-20's runner, which killed two (#3117). Their 1800 s is above
# 447 s times 2.65, the upper decile of that night's slowdown test by test (1185 s), and inside the nightly job's
# 300 minutes, of which that night's unit shard used 8458 s. Cutting their cost is #3106.
STATED_TIMEOUT = {name for name in CELLS if name.endswith("_2d")}


# Errors at t = 0 per level, and each wall-carrying cell's largest second-order slope miss at the finest level, measured
# at 7d3260670 (#3057). The two no-flux 2-D cells differ: the ghost buffer fills a uniform no-flux by polynomial
# extrapolation at WENO's order 5, and the same condition set per face by reflection (#3063).
MEASURED = {
    "neumann_1d": (4.2647e-05, 1.1104e-05),
    "no_flux_1d": (6.0052e-05, 1.5179e-05),
    "periodic_1d": (1.7838e-04, 4.5283e-05),
    "neumann_uniform_2d": (3.0666e-04, 6.6536e-05),
    "neumann_faced_2d": (4.5116e-04, 1.4582e-04),
    "no_flux_uniform_2d": (8.5500e-05, 1.9421e-05),
    "no_flux_faced_2d": (7.3582e-05, 1.8619e-05),
    "periodic_uniform_2d": (4.9849e-04, 1.3267e-04),
    "periodic_faced_2d": (4.9849e-04, 1.3267e-04),
}
SLOPE_MEASURED = {
    "neumann_1d": 4.25e-05,
    "no_flux_1d": 4.32e-05,
    "neumann_uniform_2d": 1.35e-03,
    "neumann_faced_2d": 1.44e-03,
    "no_flux_uniform_2d": 1.72e-04,
    "no_flux_faced_2d": 1.67e-04,
}

# The rival condition per cell, and what it gave at 7d3260670 (#3057), beside the cell's own record.
# - neumann_1d under Neumann 0 (no_flux_bc): errors 1.3747e-01, 1.3778e-01 at n = 81, 161.
# - no_flux_1d under periodic: errors 4.6935e+00, 5.2483e+01 at n = 81, 161.
# - periodic_1d under no-flux: error 8.0506e-01 at n = 161 (7.9859e-01 at n = 81); the seam opens by 0.84.
# - neumann_uniform_2d under Neumann 0: errors 1.4452e-01, 1.4245e-01 at n = 11, 21.
# - neumann_faced_2d under Neumann 0: errors 2.3512e-01, 2.3129e-01 at n = 11, 21.
# - no_flux_{uniform,faced}_2d under periodic: errors 1.2107e-01, 1.2472e-01 at n = 11, 21.
# - periodic_{uniform,faced}_2d under no-flux: errors 7.6037e-02, 7.9955e-02 at n = 11, 21; the seam opens by 0.1.
RIVALS: dict[str, tuple[str, Callable[[], BoundaryConditions]]] = {
    "neumann_1d": ("no-flux (Neumann 0)", lambda: no_flux_bc(dimension=1)),
    "no_flux_1d": ("periodic", lambda: periodic_bc(dimension=1)),
    "periodic_1d": ("no-flux", lambda: no_flux_bc(dimension=1)),
    "neumann_uniform_2d": ("no-flux (Neumann 0)", lambda: no_flux_bc(dimension=2)),
    "neumann_faced_2d": ("no-flux (Neumann 0)", lambda: no_flux_bc(dimension=2)),
    "no_flux_uniform_2d": ("periodic", lambda: periodic_bc(dimension=2)),
    "no_flux_faced_2d": ("periodic", lambda: periodic_bc(dimension=2)),
    "periodic_uniform_2d": ("no-flux", lambda: no_flux_bc(dimension=2)),
    "periodic_faced_2d": ("no-flux", lambda: no_flux_bc(dimension=2)),
}
# Where the ladder's coarsest level costs 14 s or more a solve, the live rival runs one level below it: n, Nt and the
# cell's own error there, measured at 7d3260670 (#3057).
RIVAL_BELOW = {
    "periodic_1d": (81, 40, 6.2621e-04),
    "neumann_uniform_2d": (11, 2, 2.5615e-03),
    "neumann_faced_2d": (11, 2, 2.7110e-03),
    "no_flux_uniform_2d": (11, 2, 2.4668e-04),
    "no_flux_faced_2d": (11, 2, 2.7057e-04),
    "periodic_uniform_2d": (11, 2, 1.4515e-03),
    "periodic_faced_2d": (11, 2, 1.4515e-03),
}
_COLE_HOPF = sorted(name for name, cell in CELLS.items() if isinstance(cell.exact, ColeHopf))


def _type_of(name: str) -> str:
    return "no_flux" if name.startswith("no_flux") else name.split("_")[0]


def _cell_param(name: str):
    if name in STATED_TIMEOUT:
        return pytest.param(name, marks=[pytest.mark.slow, pytest.mark.timeout(1800)])
    return pytest.param(name, marks=pytest.mark.slow) if name in SLOW else name


def test_every_declared_bc_type_has_a_cell_in_both_dimensions():
    declared = {t.value for t in WENO._SUPPORTED_BC_TYPES}
    for dim in (1, 2):
        covered = {_type_of(name) for name in CELLS if name.endswith(f"_{dim}d")}
        assert declared == covered, f"{dim}-D: declared {sorted(declared)}, oracle cells for {sorted(covered)}"
    assert set(CELLS) == set(MEASURED) == set(RIVALS)
    assert set(RIVAL_BELOW) <= set(CELLS)


@pytest.mark.parametrize("name", _COLE_HOPF)
def test_a_cole_hopf_fixture_is_positive_meets_its_slopes_and_separates_before_any_solve(name: str):
    """No solve, and no check of the PDE: that u = -2D log w solves the HJB is the module docstring's derivation.
    w > 0 on a fine grid over [0, T]; the analytic wall slope meets g on every face at t = 0 and t = T; the
    solution is not symmetric across any face pair (u(0) != u(L) on a wall, a nonzero slope at a seam); and the solve has
    something to do: the do-nothing answer U(0) = u(T) misses u(0) by at least 100 times the finest recorded error."""
    cell = CELLS[name]
    exact = cell.exact
    extent = (1.0, LY)
    X = list(np.meshgrid(np.linspace(0.0, 1.0, 201), np.linspace(0.0, LY, 121), indexing="ij"))
    for t in (0.0, exact.T / 2, exact.T):
        w_min = float(exact.w_and_grad(t, X)[0].min())
        assert w_min > 0.0, f"{name}: w reaches {w_min:.3e} at t = {t}; u = -2D log w is undefined"
    for face, g in cell.slopes.items():
        axis = {"x": 0, "y": 1}[face[0]]
        axes = [np.linspace(0.0, 1.0, 201), np.linspace(0.0, LY, 121)]
        axes[axis] = np.array([0.0 if face.endswith("min") else extent[axis]])
        Xf = list(np.meshgrid(*axes, indexing="ij"))
        for t in (0.0, exact.T):
            du = exact.grad_u(t, Xf)[axis]
            miss = float(np.abs((-du if face.endswith("min") else du) - g).max())
            assert miss < 1e-12, f"{name}: the exact outward slope on {face} misses g = {g} by {miss:.3e} at t = {t}"
    u0 = exact.u(0.0, X)
    for axis in (0, 1):
        if cell.seam:
            seam_slope = float(np.abs(exact.grad_u(0.0, X)[axis].take(0, axis=axis)).max())
            assert seam_slope > 0.05, f"{name}: the slope across the seam along axis {axis} is {seam_slope:.3e}"
        else:
            gap = float(np.abs(u0.take(0, axis=axis) - u0.take(-1, axis=axis)).max())
            assert gap > 0.05, f"{name}: u at the two walls along axis {axis} differs by only {gap:.3e}"
    do_nothing = float(np.abs(exact.u(exact.T, X) - u0).max())
    assert do_nothing >= 100 * MEASURED[name][-1], (
        f"{name}: the do-nothing answer misses u(0) by {do_nothing:.3e}, under 100 times the recorded error"
    )


@pytest.mark.parametrize("name", [_cell_param(name) for name in sorted(CELLS)])
def test_an_exact_solution_is_reproduced_to_its_order_level_and_wall(name: str):
    cell = CELLS[name]
    assert_cell(name, cell, ladder(cell, WENO), MEASURED[name], SLOPE_MEASURED.get(name), RATIO_BAND[cell.dim])


@pytest.mark.parametrize("name", sorted(CELLS))
def test_the_rival_condition_misses_the_record(name: str):
    """At one level, the ladder's coarsest or the one ``RIVAL_BELOW`` names, the cell is solved live and reproduces its
    record there, and the fixture under the rival condition gives an error outside the level band around the cell's.
    A fixture edit that moves the cell fails the first assertion, and one that removes the separation the second."""
    cell = CELLS[name]
    rival_name, rival_bc = RIVALS[name]
    n, nt, recorded = RIVAL_BELOW.get(name, (cell.levels[0], cell.nts[0], MEASURED[name][0]))
    own = solve_level(cell, n, nt, WENO).error
    assert recorded / LEVEL_BAND <= own <= recorded * LEVEL_BAND, outside_band_message(
        name, n, own, recorded, LEVEL_BAND
    )
    got = solve_level(replace(cell, bc=rival_bc), n, nt, WENO).error
    assert not (own / LEVEL_BAND <= got <= own * LEVEL_BAND), (
        f"{name}: at n = {n} under {rival_name} the error is {got:.4e}, inside the band around the cell's {own:.4e}; "
        f"the fixture no longer separates the two conditions"
    )
