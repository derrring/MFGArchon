"""FPParticleSolver against exact densities, on every boundary condition it declares, in 1-D and 2-D (#3057, #2512 (a)).

The solver is the family's default configuration: ``kde_bandwidth="scott"``, ``kde_method=REFLECTION``,
``kde_normalization=NONE``, and in 1-D ``kde_boundary_smoothing=True``. Every solve takes the ``potential_field=U`` arm,
as the pair hands it, so the drift is alpha = -grad U. The error is the density's at T, in L1 under the problem's
measure, ``problem.spatial_measure().l1_norm`` (#2566).

**The fixtures are source-free.** The solver refuses ``source_term`` (#2020), so FP-FDM's manufactured densities, which
need one, are not reused. Each density below solves d_t m + div(alpha m) - D Lap m = 0, D = sigma^2 / 2, sigma = 0.6,
on [0, 1]^d up to T = 0.5:
- **No flux**, a constant drift a (1-D) or (a, b) (2-D), U = -(a x + b y), with (a, b) = (0.4, 0.3) ("plus", towards
  x_max and y_max) or its negative ("minus"). On each axis m = g + c e^{-lam t} phi, with g = e^{2 beta x} the Gibbs
  density, phi = e^{beta x} (cos pi x + (beta / pi) sin pi x), beta = a / (2D) and lam = D (beta^2 + pi^2). The flux
  a m - D m' vanishes at x = 0 and 1 for both terms. The 2-D density is the product of the axes', since the operator is
  a sum of 1-D ones. **Positivity:** c = 0.25 keeps m above 0.24 g on every axis (min m / g is 0.92, 0.24, 0.89 and
  0.42 at a = 0.4, -0.4, 0.3 and -0.3); the bound is c < 0.329, set by a = -0.4.
- **Periodic**, U = 0.1 sin 2 pi x (+ 0.05 sin 2 pi y), m0 = prod (1 + 0.4 sin(2 pi x_i + phase_i)), phases 0.7 and 0.3.
  The reference is **spectrally converged, not closed form**: a Fourier-Galerkin solve per axis on modes -24..24, by
  the matrix exponential, the 2-D one the product. Doubling the modes moves it by at most 9e-15 on 41 nodes, and with
  the drift off it matches the exact decaying mode to rounding; ``test_the_periodic_reference_is_spectrally_converged``
  keeps both live.
- **Exit**, the shared ``DIRICHLET(0.7)`` on x_max, which the FP reads as an exit (m = 0, the HJB's exit cost 0.7), and
  NO_FLUX elsewhere, drift-free: m = cos(pi x / 2) (e^{-D k1 t} + 0.5 cos(pi y) e^{-D k2 t}), k1 = (pi / 2)^2,
  k2 = k1 + pi^2, the first mode alone in 1-D.
- **Uniform** (2-D, #2760's reading), m_initial = 1 under no flux and no drift, read at t = 0 only.

**Ladders: N alone along dt ~ h, at the default bandwidth** (7481569689, item 2). Scott's rule gives
b ~ N^{-1/(d+4)} and an L1 error O(N^{-2/(d+4)}), so N ~ h^{-(d+4)/2} makes it O(h):
- 1-D: n = 21, 41, 81, 161, Nt = 10, 20, 40, 80, N = 2000, 11314, 64000, 362039;
- 2-D: n = 11, 21, 41, Nt = 5, 10, 20, N = 2000, 16000, 128000.
The finest levels, 1-D 161 and 2-D 41, take 24 to 33 s a solve in one process and are ``@slow``. Each level runs seeds 0
to 3, and each reading is their mean, so a record is a change detector: it moves with the solver or with the way the
solver draws its samples. ``SPREAD`` records each L1 level's range over the seeds. The standard error of a level's mean
that a range implies, range / (2.06 x 2) over the mean, is at most 0.17 (no_flux_1d_minus at n = 21), inside
``LEVEL_FACTOR``, FP-FDM's 1.25. A wall reading is noisier, so its record detects a change at these seeds only. In 1-D
it is the end node. In 2-D a face has two: the mean of |error| over its interior nodes, which keeps a node's order since
the bias at each node is the exact normal slope times the same power of h (below), and the largest, kept beside it
since the exact density varies along each face (the product above). The four corners give one reading, the largest.

**Expected orders.** A rate is the least-squares slope of log(mean L1) on log h, one-sided: above
``2**order / ORDER_BAND``.
- **No flux and periodic: 1**, the derivation above.
- **No flux, the walls: 1/2, derived.** b ~ h^{1/2}. The even reflection forces the estimate's normal slope to zero at
  the wall, where the exact slope is (a / D) m, so the pointwise bias is O(b) = O(h^{1/2}); over the layer of width b it
  weighs O(h) in L1. **1-D meets it.** Fitted over every level, against the floor 1/2 - log2(ORDER_BAND) = 0.18, the
  wall node's order is 0.45 and 0.46 at no_flux_1d_plus's x_min and x_max and 0.39 and 0.67 at no_flux_1d_minus's, each
  clear of the floor by more than its standard error over the seeds, at most 0.18 (#3057 comment 7534306683).
  ``test_the_1d_wall_error_converges_at_order_one_half`` asserts it over every level and is ``@slow``: over the regular
  gate's three levels the plus fixture's x_min is 0.45 with a standard error of 0.33, which reaches the floor. **2-D
  does not** (#3074 and #2760, below).
- **Exit: 1/2.** The exit is checked at the end of each step only, so a path that crosses x_max and comes back within a
  step survives; that costs O(dt^{1/2}), order 1/2 along dt ~ h. Measured at n = 81, N = 64000 with Nt alone refined,
  40, 160 and 640: L1 1.852e-2, 1.196e-2 and 8.415e-3, whose successive differences fall by 1.85 per factor 4 in dt
  (f04ae83a5). #2786, the Brownian-bridge correction, is the change that would raise it to 1. The largest |M| at the
  exit over steps 1 to Nt is recorded beside it as a level.

**Unmet parts**, each a ``-`` line in ``scripts/oracle_pins.txt`` under a comment naming its issue, and each pinned here
by a change detector whose failure message is its retirement instruction. Each fails under a fix-like mutant: of the
estimator the solver calls, ``kde_boundary.reflection_kde``, or for #2760 of the sampler.
- **#1557, the exit slope.** The reading is (M[n-1] - M[n-1-k]) / (k h) at T, over the exact density's same
  difference; 2-D takes the mean over the exit's interior nodes. **k = 2 in 1-D:** the 1-D default
  ``kde_boundary_smoothing`` sets the last two nodes to their average, so k = 1 reads 0 there by construction, with or
  without images; k = 1 in 2-D, where no smoothing runs. At the head it falls towards the zero the even image forces:
  0.447, 0.328, 0.211, 0.189 in 1-D and 0.410, 0.290, 0.194 in 2-D (``MEASURED``). With no image across x_max it is
  0.76 to 0.86 and 1.02 to 1.15 (seeds 0 and 1; #1557's comment 7531106755). k = 1 under each choice of images and
  smoothing is in #1557's comment 7531694632. The detector holds it below 0.5 at 1-D 41 and 81 and 2-D 21.
- **#2804 and #1557, the periodic seam**, max over steps of |M[:, 0] - M[:, -1]| (2-D, both axes). Wrapping the
  images across the seam closes it to rounding in 2-D. In 1-D the default smoothing also averages each copy of the
  seam with its own neighbour, and the seam is 0 only with both fixed.
- **#3074, the mass**, max over steps of |mass(t) / mass(0) - 1| under the problem's measure, in the no-flux and
  periodic cells. ``reflection_kde`` scales each slice on a rectangle sum over every node, not on the problem's
  trapezoid measure; normalising on the measure takes the drift to rounding in 2-D. In 1-D the smoothing (#1557) leaves
  a residual that closes only with it. #3074's fix also moves L1 levels, the 2-D exit's among them, so its PR
  re-records them. #2760's fix lowers the 2-D mass drift without closing it, so the 2-D cases turn red under it too.
- **#3074 and #2760, the 2-D walls.** On the faces the drift points into, x_max and y_max under "plus" and x_min and
  y_min under "minus", the face mean's order over every level is 0.12, 0.23, 0.03 and 0.11, each within its standard
  error of the floor, while the L1 error falls at 0.95; the other four faces fall at 0.61 to 0.87. With #3074's
  fix-like mutant or #2760's alone, three of the four fall at 0.28 to 0.36 and minus's y_min stays at 0.13 and 0.22;
  with both, the four fall at 0.30 to 0.38. Each mutant raises those faces' readings at every level (#3057 comment
  7534306683). ``WALLS_2D`` holds every 2-D wall reading, and the detector bands each at its record.
- **#2760, the start at the wall**, uniform_2d: the density at t = 0 in the wall and corner cells over its interior
  mean, less 1. The sampler weights a node by m alone, not by its cell's measure: 0.34, 0.27 at the wall and 0.79, 0.64
  at a corner at n = 11, 21. A trapezoid-shaped m_initial, the sampler's fix seen from outside, starts at -0.02 to 0.01
  (#2760's comment 7530332675). The band is on the excess, which the fix takes to 0, and not on the ratio, which the
  fix moves by a factor of 1.26 at the wall at n = 21, barely past the band's 1.25.

**Routes.** NEUMANN(0) and REFLECTING solve as no flux, and the FP's own DIRICHLET(0) as the shared exit, bit for bit.
An explicit DIRICHLET(g != 0) is a prescribed density, which an absorbing particle wall cannot impose, and is refused
(#2519). A shared NEUMANN value and a NEUMANN of the solver's own are refused as for every FP family (#2512 row B3).
``test_fp_reads_shared_neumann_as_zero_flux_2512.py`` and ``test_fp_particle_absorbing_mass_2519.py`` pin the refusals
in 1-D; this file pins them in 2-D.

**Rivals**, live at the coarsest level: no flux under periodic, periodic under no flux, and the exit under no flux.
"""

from __future__ import annotations

import functools
import logging

import pytest
from test_fp_reads_shared_neumann_as_zero_flux_2512 import OWN_REFUSAL, SHARED_REFUSAL
from test_hjb_fdm_bc_oracles_2512 import outside_band_message

import numpy as np
from scipy.linalg import expm

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    BoundaryConditions,
    dirichlet_bc,
    neumann_bc,
    no_flux_bc,
)

SIGMA, T = 0.6, 0.5
D = SIGMA**2 / 2
C_NO_FLUX = 0.25
DRIFT = {"plus": (0.4, 0.3), "minus": (-0.4, -0.3)}
AMPLITUDES, PHASES, MODES = (0.1, 0.05), (0.7, 0.3), 24
EXIT_VALUE = 0.7
LEVELS = {1: (21, 41, 81, 161), 2: (11, 21, 41)}
COARSEST_INTERVALS, COARSEST_NT, COARSEST_N = {1: 20, 2: 10}, {1: 10, 2: 5}, 2000
SEEDS = (0, 1, 2, 3)
LEVEL_FACTOR = 1.25
ORDER_BAND = 1.25
SLOPE_CUT = 0.5

#: name: (dimension, kind, drift sign)
FIXTURES = {
    "no_flux_1d_plus": (1, "no_flux", "plus"),
    "no_flux_1d_minus": (1, "no_flux", "minus"),
    "no_flux_2d_plus": (2, "no_flux", "plus"),
    "no_flux_2d_minus": (2, "no_flux", "minus"),
    "periodic_1d": (1, "periodic", None),
    "periodic_2d": (2, "periodic", None),
    "dirichlet_exit_1d": (1, "exit", None),
    "dirichlet_exit_2d": (2, "exit", None),
    "uniform_2d": (2, "uniform", None),
}
ORACLE = [name for name in FIXTURES if not name.startswith("uniform")]
ORDER = {"no_flux": 1.0, "periodic": 1.0, "exit": 0.5}
WALL_ORDER = 0.5
#: (kind, dimension): the readings the cell meets, recorded per level in MEASURED and asserted in
#: test_each_reading_is_at_its_record. The 2-D no-flux walls are not met (#3074, #2760); WALLS_2D holds them.
MET = {
    ("no_flux", 1): ("l1", "x_min", "x_max"),
    ("no_flux", 2): ("l1",),
    ("periodic", 1): ("l1",),
    ("periodic", 2): ("l1",),
    ("exit", 1): ("l1", "exit |M|"),
    ("exit", 2): ("l1", "exit |M|"),
}
#: The 2-D wall readings. Their n = 41 records are read by no test: they are the baseline the fix that lands second
#: re-fits each face's order from (test_the_2d_wall_error_stays_at_its_record_3074_2760).
WALLS_2D = (*(f"{face}{stat}" for face in ("x_min", "x_max", "y_min", "y_max") for stat in ("", " mean")), "corners")
WALL_FACES_1D = ("x_min", "x_max")
RIVAL = {"no_flux": "periodic", "periodic": "no_flux", "exit": "no_flux"}
ROUTES = [(d, route) for d in (1, 2) for route in ("neumann_zero", "reflecting")]
SLOPE_LEVELS = [("dirichlet_exit_1d", 41), ("dirichlet_exit_1d", 81), ("dirichlet_exit_2d", 21)]

# Measured at f04ae83a5: each reading's mean over SEEDS, at each level of LEVELS.
MEASURED: dict[str, dict[str, tuple[float, ...]]] = {
    "no_flux_1d_plus": {
        "l1": (2.2933e-01, 1.1914e-01, 6.5440e-02, 3.5961e-02),
        "x_min": (2.0544e-01, 1.5358e-01, 1.1027e-01, 8.0575e-02),
        "x_max": (1.4555e00, 1.1723e00, 7.5561e-01, 5.7944e-01),
        "mass": (1.6209e-02, 7.4234e-03, 2.7207e-03, 9.8102e-04),
    },
    "no_flux_1d_minus": {
        "l1": (2.9446e-02, 1.5182e-02, 7.9782e-03, 4.3068e-03),
        "x_min": (1.5719e-01, 1.1738e-01, 9.4559e-02, 6.8053e-02),
        "x_max": (2.5349e-02, 1.1658e-02, 1.0896e-02, 5.5562e-03),
        "mass": (2.8877e-02, 1.4108e-02, 6.2404e-03, 2.4497e-03),
    },
    "no_flux_2d_plus": {
        "l1": (1.3434e00, 6.9496e-01, 3.5765e-01),
        "x_min": (2.8837e00, 1.2169e00, 8.6934e-01),
        "x_max": (6.6360e00, 8.4837e00, 6.1587e00),
        "y_min": (2.4166e00, 1.4362e00, 1.0080e00),
        "y_max": (5.1639e00, 7.8549e00, 5.5994e00),
        "x_min mean": (1.2133e00, 5.6508e-01, 4.1069e-01),
        "x_max mean": (2.7736e00, 2.6596e00, 2.3483e00),
        "y_min mean": (1.0438e00, 6.3496e-01, 4.4664e-01),
        "y_max mean": (1.8027e00, 1.7089e00, 1.3165e00),
        "corners": (1.2081e01, 1.2355e01, 7.8452e00),
        "mass": (8.0579e-02, 3.4805e-02, 1.3696e-02),
    },
    "no_flux_2d_minus": {
        "l1": (3.6368e-02, 1.8905e-02, 9.7696e-03),
        "x_min": (1.4373e-01, 1.8042e-01, 1.7108e-01),
        "x_max": (4.3718e-02, 1.8476e-02, 1.5746e-02),
        "y_min": (7.5355e-02, 1.4054e-01, 1.5482e-01),
        "y_max": (4.2607e-02, 3.2732e-02, 1.7880e-02),
        "x_min mean": (5.3243e-02, 5.1770e-02, 5.1211e-02),
        "x_max mean": (2.1659e-02, 8.6519e-03, 6.4495e-03),
        "y_min mean": (3.2791e-02, 2.8696e-02, 2.8118e-02),
        "y_max mean": (1.9118e-02, 1.2724e-02, 6.7901e-03),
        "corners": (2.5198e-01, 2.6314e-01, 2.1528e-01),
        "mass": (1.4605e-01, 6.6623e-02, 2.7838e-02),
    },
    "periodic_1d": {
        "l1": (8.2687e-02, 4.1324e-02, 2.3241e-02, 1.1363e-02),
        "mass": (2.5098e-02, 1.2488e-02, 5.8867e-03, 2.6659e-03),
        "seam": (3.7237e-01, 2.8947e-01, 1.7326e-01, 1.2834e-01),
    },
    "periodic_2d": {
        "l1": (1.9080e-01, 9.8580e-02, 5.0299e-02),
        "mass": (8.6832e-02, 4.5262e-02, 2.1383e-02),
        "seam": (7.6866e-01, 4.9503e-01, 3.1818e-01),
    },
    "dirichlet_exit_1d": {
        "l1": (4.4948e-02, 2.8274e-02, 1.8520e-02, 1.2705e-02),
        "slope": (4.4747e-01, 3.2830e-01, 2.1098e-01, 1.8907e-01),
        "exit |M|": (1.8379e-01, 1.3075e-01, 8.9197e-02, 6.4474e-02),
    },
    "dirichlet_exit_2d": {
        "l1": (7.8905e-02, 5.0141e-02, 2.9641e-02),
        "slope": (4.1026e-01, 2.9021e-01, 1.9352e-01),
        "exit |M|": (3.4332e-01, 2.4260e-01, 1.6871e-01),
    },
    "uniform_2d": {
        "l1": (8.6318e-02, 3.8519e-02, 1.7908e-02),
        "wall": (3.445e-01, 2.722e-01, 2.120e-01),
        "corner": (7.884e-01, 6.356e-01, 4.756e-01),
    },
}
# The L1 error's (min, max) over SEEDS at each level.
SPREAD: dict[str, tuple[tuple[float, float], ...]] = {
    "no_flux_1d_plus": (
        (1.9546e-01, 2.6535e-01),
        (1.0764e-01, 1.3537e-01),
        (4.8985e-02, 8.1783e-02),
        (3.3694e-02, 3.6741e-02),
    ),
    "no_flux_1d_minus": (
        (2.1284e-02, 4.1915e-02),
        (1.3289e-02, 1.7997e-02),
        (7.4381e-03, 8.7119e-03),
        (3.8827e-03, 4.5467e-03),
    ),
    "no_flux_2d_plus": ((1.2017e00, 1.5137e00), (6.6245e-01, 7.2073e-01), (3.5112e-01, 3.6999e-01)),
    "no_flux_2d_minus": ((3.3302e-02, 4.0976e-02), (1.8399e-02, 1.9258e-02), (9.3867e-03, 9.9530e-03)),
    "periodic_1d": (
        (5.0535e-02, 1.0243e-01),
        (3.4431e-02, 4.9268e-02),
        (2.0028e-02, 2.7465e-02),
        (1.0467e-02, 1.3482e-02),
    ),
    "periodic_2d": ((1.8146e-01, 2.0422e-01), (9.2827e-02, 1.0521e-01), (4.8075e-02, 5.1783e-02)),
    "dirichlet_exit_1d": (
        (3.7623e-02, 4.8557e-02),
        (2.5241e-02, 3.0592e-02),
        (1.7621e-02, 1.9393e-02),
        (1.2321e-02, 1.3057e-02),
    ),
    "dirichlet_exit_2d": ((7.2138e-02, 8.9010e-02), (4.8785e-02, 5.1340e-02), (2.9408e-02, 3.0009e-02)),
}


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _no_flux_axis(a: float):
    beta = a / (2 * D)
    lam = D * (beta**2 + np.pi**2)

    def m(t: float, x: np.ndarray) -> np.ndarray:
        phi = np.exp(beta * x) * (np.cos(np.pi * x) + beta / np.pi * np.sin(np.pi * x))
        return np.exp(2 * beta * x) + C_NO_FLUX * np.exp(-lam * t) * phi

    return m


def spectral_axis(amplitude: float, phase: float, modes: int = MODES):
    """m_t = -(alpha m)' + D m'' on the unit circle, alpha = -U', U = amplitude sin 2 pi x,
    m0 = 1 + 0.4 sin(2 pi x + phase), by Fourier-Galerkin on modes -modes..modes and the matrix exponential."""
    k = np.arange(-modes, modes + 1)
    A = np.diag(-D * (2 * np.pi * k) ** 2).astype(complex)
    for i, kk in enumerate(k):
        for j in (i - 1, i + 1):
            if 0 <= j < len(k):
                A[i, j] += 2j * np.pi * kk * np.pi * amplitude
    m0 = np.zeros(len(k), complex)
    m0[modes] = 1.0
    m0[modes + 1] = 0.4 * np.exp(1j * phase) / 2j
    m0[modes - 1] = -0.4 * np.exp(-1j * phase) / 2j

    def m(t: float, x: np.ndarray) -> np.ndarray:
        return np.real(np.exp(2j * np.pi * np.multiply.outer(np.asarray(x), k)) @ (expm(A * t) @ m0))

    return m


def exact(name: str, t: float, axes: list[np.ndarray]) -> np.ndarray:
    d, kind, sign = FIXTURES[name]
    if kind == "no_flux":
        out = np.ones_like(axes[0])
        for axis, a in zip(axes, DRIFT[sign][:d], strict=True):
            out = out * _no_flux_axis(a)(t, axis)
        return out
    if kind == "periodic":
        out = np.ones_like(axes[0])
        for axis, amplitude, phase in zip(axes, AMPLITUDES[:d], PHASES[:d], strict=True):
            out = out * spectral_axis(amplitude, phase)(t, axis)
        return out
    if kind == "exit":
        k1, k2 = (np.pi / 2) ** 2, (np.pi / 2) ** 2 + np.pi**2
        x = axes[0]
        if d == 1:
            return np.cos(np.pi * x / 2) * np.exp(-D * k1 * t)
        return np.cos(np.pi * x / 2) * (np.exp(-D * k1 * t) + 0.5 * np.cos(np.pi * axes[1]) * np.exp(-D * k2 * t))
    return np.ones_like(axes[0])


def potential(name: str, axes: list[np.ndarray]) -> np.ndarray:
    d, kind, sign = FIXTURES[name]
    if kind == "no_flux":
        return -sum(a * axis for a, axis in zip(DRIFT[sign][:d], axes, strict=True))
    if kind == "periodic":
        return sum(amplitude * np.sin(2 * np.pi * axis) for amplitude, axis in zip(AMPLITUDES[:d], axes, strict=True))
    return np.zeros_like(axes[0])


def _exit(d: int, value: float) -> BoundaryConditions:
    return BoundaryConditions(
        dimension=d,
        segments=[BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=value, boundary="x_max")],
        default_bc=BCType.NO_FLUX,
    )


def shared_bc(name: str, route: str | None) -> BoundaryConditions | None:
    """The fixture's own condition, or the rival or routed one ``route`` names; None, every axis periodic (#3125)."""
    d, kind, _ = FIXTURES[name]
    chosen = route or {"no_flux": "no_flux", "uniform": "no_flux", "periodic": "periodic", "exit": "exit"}[kind]
    return {
        "no_flux": lambda: no_flux_bc(dimension=d),
        "periodic": lambda: None,
        "exit": lambda: _exit(d, EXIT_VALUE),
        "neumann_zero": lambda: neumann_bc(dimension=d),
        "reflecting": lambda: BoundaryConditions(dimension=d, segments=[], default_bc=BCType.REFLECTING),
        "own_dirichlet_zero": lambda: no_flux_bc(dimension=d),
    }[chosen]()


def ladder(d: int, n: int) -> tuple[int, int]:
    """(Nt, N) at n nodes per axis: Nt ~ 1/h, N ~ h^-(d+4)/2."""
    refinement = (n - 1) / COARSEST_INTERVALS[d]
    return round(COARSEST_NT[d] * refinement), round(COARSEST_N * refinement ** ((d + 4) / 2))


def _problem(d: int, n: int, nt: int, bc: BoundaryConditions | None) -> MFGProblem:
    """``bc`` None: every axis periodic, declared by the grid (#3125)."""
    walls = {"periodic_dims": tuple(range(d))} if bc is None else {"boundary_conditions": bc}
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, **walls)
    model = Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=SIGMA)
    return MFGProblem(
        model=model,
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
        Nt=nt,
    )


@functools.cache
def solve(name: str, n: int, seed: int, route: str | None = None) -> dict:
    """The returned density and its readings, for fixture ``name`` at n nodes per axis and one seed."""
    d, kind, _ = FIXTURES[name]
    nt, N = ladder(d, n)
    problem = _problem(d, n, nt, shared_bc(name, route))
    own = {"boundary_conditions": _exit(d, 0.0)} if route == "own_dirichlet_zero" else {}
    axes = np.meshgrid(*[np.linspace(0.0, 1.0, n)] * d, indexing="ij")
    U = potential(name, axes)
    M = np.asarray(
        FPParticleSolver(problem, num_particles=N, seed=seed, **own).solve_fp_system(
            exact(name, 0.0, axes), potential_field=np.broadcast_to(U, (nt + 1, *U.shape)).copy(), show_progress=False
        )
    )
    measure = problem.spatial_measure()
    error = M[-1] - exact(name, T, axes)
    out = {"M": M, "l1": float(measure.l1_norm(error[None])[0])}
    e = np.abs(error)
    if kind == "no_flux":
        if d == 1:
            out.update({"x_min": float(e[0]), "x_max": float(e[-1])})
        else:
            faces = {"x_min": e[0, 1:-1], "x_max": e[-1, 1:-1], "y_min": e[1:-1, 0], "y_max": e[1:-1, -1]}
            out.update({face: float(f.max()) for face, f in faces.items()})
            out.update({f"{face} mean": float(f.mean()) for face, f in faces.items()})
            out["corners"] = float(max(e[0, 0], e[0, -1], e[-1, 0], e[-1, -1]))
    if kind in ("no_flux", "periodic"):
        mass = measure.l1_norm(M)
        out["mass"] = float(np.abs(mass / mass[0] - 1).max())
    if kind == "periodic":
        seams = (
            [np.abs(M[:, 0] - M[:, -1]).max()]
            if d == 1
            else [
                np.abs(M[:, 0, :] - M[:, -1, :]).max(),
                np.abs(M[:, :, 0] - M[:, :, -1]).max(),
            ]
        )
        out["seam"] = float(max(seams))
    if kind == "exit":
        k = 2 if d == 1 else 1
        want = exact(name, T, axes)
        ratio = (M[-1][-1, ...] - M[-1][-1 - k, ...]) / (want[-1, ...] - want[-1 - k, ...])
        out["slope"] = float(ratio if d == 1 else ratio[1:-1].mean())
        out["exit |M|"] = float(np.abs(M[1:, -1, ...]).max())
    if kind == "uniform":
        start = M[0]
        interior = start[1:-1, 1:-1].mean()
        walls = np.concatenate([start[0, 1:-1], start[-1, 1:-1], start[1:-1, 0], start[1:-1, -1]])
        out["wall"] = float(walls.mean() / interior) - 1.0
        out["corner"] = float(np.mean([start[0, 0], start[0, -1], start[-1, 0], start[-1, -1]]) / interior) - 1.0
    return out


def level(name: str, n: int, route: str | None = None) -> dict[str, float]:
    """Each reading's mean over SEEDS."""
    rows = [solve(name, n, seed, route) for seed in SEEDS]
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "M"}


def _dim(name: str) -> int:
    return FIXTURES[name][0]


def _kind(name: str) -> str:
    return FIXTURES[name][1]


def _slow(name: str, n: int) -> list:
    return [pytest.mark.slow] if n == LEVELS[_dim(name)][-1] else []


def _gate_levels(name: str) -> tuple[int, ...]:
    return LEVELS[_dim(name)][:-1]


def _band(name: str, reading: str, n: int, retire: str | None = None) -> None:
    got = level(name, n)[reading]
    want = MEASURED[name][reading][LEVELS[_dim(name)].index(n)]
    assert want / LEVEL_FACTOR < got < want * LEVEL_FACTOR, outside_band_message(
        f"{name}, the {reading} reading", n, got, want, LEVEL_FACTOR, retire
    )


def test_every_declared_bc_type_has_a_cell_in_both_dimensions():
    """No flux, periodic and the Dirichlet exit by an oracle fixture, Neumann and reflecting by the routing pins, the
    Dirichlet density by its route to the exit and its refusal, in 1-D and 2-D. A type added to the declaration without
    one fails here."""
    # and a domain periodic on every axis, which the family accepts and the geometry declares (#3125)
    declared = {t.value for t in FPParticleSolver._SUPPORTED_BC_TYPES} | {"periodic"}
    for d in (1, 2):
        kinds = {_kind(name) for name in ORACLE if _dim(name) == d}
        covered = {{"exit": "dirichlet"}.get(kind, kind) for kind in kinds}
        covered |= {route.removesuffix("_zero") for dim, route in ROUTES if dim == d}
        assert declared == covered, f"{d}-D: declared {sorted(declared)}, covered {sorted(covered)}"
    assert set(FIXTURES) == set(MEASURED)
    assert set(ORACLE) == set(SPREAD)


def test_the_periodic_reference_is_spectrally_converged():
    """Doubling the modes moves the reference by rounding, and with the drift off it is the exact decaying mode."""
    x = np.linspace(0.0, 1.0, 41)
    for amplitude, phase in zip(AMPLITUDES, PHASES, strict=True):
        doubled = np.abs(spectral_axis(amplitude, phase)(T, x) - spectral_axis(amplitude, phase, 2 * MODES)(T, x))
        assert doubled.max() < 1e-12, f"amplitude {amplitude}: modes {MODES} against {2 * MODES}: {doubled.max():.1e}"
        free = spectral_axis(0.0, phase)(T, x)
        mode = 1 + 0.4 * np.exp(-4 * np.pi**2 * D * T) * np.sin(2 * np.pi * x + phase)
        assert np.abs(free - mode).max() < 1e-13, f"phase {phase}: drift-free {np.abs(free - mode).max():.1e}"


@pytest.mark.parametrize("sign", sorted(DRIFT))
def test_the_no_flux_density_stays_above_a_fifth_of_its_gibbs_density(sign: str):
    """m / g on every axis over [0, 1] x [0, T]: the positivity bound the docstring states for C_NO_FLUX."""
    x, t = np.linspace(0.0, 1.0, 401), np.linspace(0.0, T, 51)
    for a in DRIFT[sign]:
        gibbs = np.exp(a / D * x)
        lowest = min(float((_no_flux_axis(a)(s, x) / gibbs).min()) for s in t)
        assert lowest > 0.2, f"a = {a}: min m / g is {lowest:.3f}"


def _record_cases():
    return [
        pytest.param(name, n, id=f"{name}-{n}", marks=_slow(name, n)) for name in ORACLE for n in LEVELS[_dim(name)]
    ]


@pytest.mark.parametrize(("name", "n"), _record_cases())
def test_each_reading_is_at_its_record(name: str, n: int):
    """The L1 error and the wall readings the cell meets, at this level, each within LEVEL_FACTOR of its record."""
    for reading in MET[_kind(name), _dim(name)]:
        _band(name, reading, n)


def _fitted_order(levels: tuple[int, ...], errors: list[float]) -> float:
    """The least-squares slope of log(error) on log h."""
    return float(np.polyfit(np.log([1.0 / (n - 1) for n in levels]), np.log(errors), 1)[0])


def _rate_cases():
    return [
        pytest.param(name, span, id=f"{name}-{span}", marks=[pytest.mark.slow] if span == "all" else [])
        for name in ORACLE
        for span in ("gate", "all")
    ]


@pytest.mark.parametrize(("name", "span"), _rate_cases())
def test_the_l1_error_converges_at_its_order(name: str, span: str):
    """The least-squares order of the mean L1 errors over the regular gate's levels, or over every level."""
    levels = _gate_levels(name) if span == "gate" else LEVELS[_dim(name)]
    errors = [level(name, n)["l1"] for n in levels]
    order = _fitted_order(levels, errors)
    expected = ORDER[_kind(name)]
    assert 2**order > 2**expected / ORDER_BAND, (
        f"{name}: the L1 order over n = {levels} is {order:.3f}, at or below {expected} - log2({ORDER_BAND}); "
        f"errors {errors}"
    )


@pytest.mark.parametrize(("name", "n"), SLOPE_LEVELS, ids=[f"{name}-{n}" for name, n in SLOPE_LEVELS])
def test_the_exit_slope_is_held_near_zero_1557(name: str, n: int):
    """A change detector, not an oracle part: the even image, and in 1-D the end-node averaging, hold the estimate's
    slope at the exit near the zero a reflecting wall has (#1557)."""
    slope = level(name, n)["slope"]
    assert slope < SLOPE_CUT, (
        f"{name} n = {n}: the exit slope over the exact one is {slope:.3f}, no longer below {SLOPE_CUT}. "
        "If #1557's fix has landed, record the slope at each level beside the cell's other readings, re-record the "
        "exit |M| levels in MEASURED, which the fix lowers, delete this test, and replace the `-` part of "
        "fp_particle/dirichlet_exit_1d and _2d in scripts/oracle_pins.txt with that test's targets. Then send the "
        "exit's particles to a reflecting wall instead and check that the new records turn red: the 2-D rate alone "
        "passes that."
    )


def _wall_rate_cases():
    return [
        pytest.param(name, face, id=f"{name}-{face}", marks=[pytest.mark.slow])
        for name in ORACLE
        if _kind(name) == "no_flux" and _dim(name) == 1
        for face in WALL_FACES_1D
    ]


@pytest.mark.parametrize(("name", "face"), _wall_rate_cases())
def test_the_1d_wall_error_converges_at_order_one_half(name: str, face: str):
    """The least-squares order of the wall node's mean error over every level; the regular gate's three levels leave
    no_flux_1d_plus's x_min within a seed standard error of the floor, so the gate does not assert it."""
    levels = LEVELS[_dim(name)]
    errors = [level(name, n)[face] for n in levels]
    order = _fitted_order(levels, errors)
    assert 2**order > 2**WALL_ORDER / ORDER_BAND, (
        f"{name}: the {face} wall error's order over n = {levels} is {order:.3f}, at or below {WALL_ORDER} - "
        f"log2({ORDER_BAND}); errors {errors}"
    )


def _detector_cases(kind: str):
    return [
        pytest.param(name, n, id=f"{name}-{n}") for name in FIXTURES if _kind(name) == kind for n in _gate_levels(name)
    ]


@pytest.mark.parametrize(("name", "n"), _detector_cases("periodic"))
def test_the_seam_stays_at_its_record_2804(name: str, n: int):
    """A change detector, not an oracle part: the even images, and in 1-D the end-node averaging, keep the seam's two
    copies apart (#2804, #1557)."""
    _band(
        name,
        "seam",
        n,
        retire="If #2804's fix, or #1557's, has landed, assert the seam closed in the cell (to rounding, both axes in "
        "2-D), delete this test, and replace the seam's `-` part of fp_particle/periodic_1d and _2d in "
        "scripts/oracle_pins.txt with that test's targets.",
    )


@pytest.mark.parametrize(("name", "n"), _detector_cases("no_flux") + _detector_cases("periodic"))
def test_the_mass_drift_stays_at_its_record_3074(name: str, n: int):
    """A change detector, not an oracle part: the estimator scales each slice on a rectangle sum over every node, not on
    the problem's measure, so the grid mass drifts where no particle leaves (#3074). In 1-D #1557's end-node averaging
    moves the mass too, and in 2-D #2760's fix lowers it; a case turns red under any of these fixes."""
    retire = (
        "If #3074's fix has landed, re-record every level in MEASURED it moves, the no_flux, periodic and 2-D exit L1 "
        "levels among them. In 2-D, assert the mass constant to rounding in the cell, delete the 2-D cases of this "
        "test, and replace the mass `-` parts of fp_particle/no_flux_2d and periodic_2d in scripts/oracle_pins.txt "
        "with that test's targets. If only #2760's fix has landed, which lowers the 2-D mass drift without closing "
        "it, re-record the 2-D mass levels here."
        if _dim(name) == 2
        else "In 1-D #3074's fix and the removal of #1557's end-node averaging each move the mass. If one has landed, "
        "re-record the 1-D mass levels here (after #3074's, also every level in MEASURED it moves). Once both have, "
        "assert the mass constant in the cell, delete the 1-D cases of this test, and replace the mass `-` parts of "
        "fp_particle/no_flux_1d and periodic_1d in scripts/oracle_pins.txt with that test's targets."
    )
    _band(name, "mass", n, retire=retire)


@pytest.mark.parametrize("n", _gate_levels("uniform_2d"))
@pytest.mark.parametrize("reading", ["wall", "corner"])
def test_a_uniform_start_is_high_at_the_walls_2760(reading: str, n: int):
    """A change detector, not an oracle part: the sampler weights a node by m alone, not by its cell's measure, so a
    uniform m_initial starts above its interior value in the wall and corner cells (#2760)."""
    _band(
        "uniform_2d",
        reading,
        n,
        retire="If #2760's fix has landed, assert the start uniform at the wall and corner cells in the no_flux_2d "
        "cell, re-record MEASURED, delete this test, and replace the start `-` part of fp_particle/no_flux_2d in "
        "scripts/oracle_pins.txt with that test's targets.",
    )


@pytest.mark.parametrize(("name", "n"), [case for case in _detector_cases("no_flux") if _dim(case.values[0]) == 2])
def test_the_2d_wall_error_stays_at_its_record_3074_2760(name: str, n: int):
    """A change detector, not an oracle part: in 2-D, on the faces the drift points into, the no-flux wall error's
    fitted order is 0.03 to 0.23 at the head, none clearing 1/2 - log2(ORDER_BAND) by its seed standard error; with
    #3074's and #2760's fix-like mutants together it is 0.30 to 0.38 on each (#3057 comment 7534306683)."""
    retire = (
        "If #3074's or #2760's fix has landed, re-record the 2-D wall readings in MEASURED. The fix that lands second "
        "fits each face's order on its mean reading with both fixes in, at seeds 0 to 3 up to n = 41 and at n = 81 "
        "with seed 0 if the cost allows. If every face is above 1/2 - log2(ORDER_BAND), assert that rate in the cell, "
        "delete this test, and replace the wall `-` part of fp_particle/no_flux_2d in scripts/oracle_pins.txt with "
        "that test's targets. If a face is not, file an issue for it, which blocks under #3057's triage rule 3."
    )
    for reading in WALLS_2D:
        _band(name, reading, n, retire=retire)


@pytest.mark.parametrize("name", ORACLE)
def test_the_rival_condition_misses_the_record(name: str):
    """At the coarsest level, the fixture under the rival condition gives an L1 error outside the level band around
    the record."""
    n = LEVELS[_dim(name)][0]
    got = level(name, n, RIVAL[_kind(name)])["l1"]
    want = MEASURED[name]["l1"][0]
    assert not want / LEVEL_FACTOR <= got <= want * LEVEL_FACTOR, (
        f"{name}: under {RIVAL[_kind(name)]} the L1 error is {got:.4e}, inside the band around the recorded "
        f"{want:.4e}: the fixture no longer separates the two conditions"
    )


@pytest.mark.parametrize(("d", "route"), ROUTES, ids=[f"{d}d-{route}" for d, route in ROUTES])
def test_a_routed_condition_solves_as_no_flux(d: int, route: str):
    """A shared NEUMANN(0), and REFLECTING, give the no-flux fixture's density bit for bit at its coarsest level."""
    name, n = f"no_flux_{d}d_plus", LEVELS[d][0]
    routed, no_flux = solve(name, n, SEEDS[0], route)["M"], solve(name, n, SEEDS[0])["M"]
    assert np.array_equal(routed, no_flux), f"{d}-D {route}: max diff {np.abs(routed - no_flux).max():.3e}"


@pytest.mark.parametrize("d", [1, 2])
def test_the_fps_own_dirichlet_zero_solves_as_the_shared_exit(d: int):
    """DIRICHLET(0) handed to the solver on a no-flux problem is the shared exit's density, bit for bit."""
    name, n = f"dirichlet_exit_{d}d", LEVELS[d][0]
    own, shared = solve(name, n, SEEDS[0], "own_dirichlet_zero")["M"], solve(name, n, SEEDS[0])["M"]
    assert np.array_equal(own, shared), f"{d}-D: max diff {np.abs(own - shared).max():.3e}"


def _problem_2d(bc: BoundaryConditions) -> MFGProblem:
    return _problem(2, 11, 4, bc)


def test_an_explicit_dirichlet_density_is_refused_2d():
    """m = g != 0 at a wall is a prescribed density, which an absorbing particle wall cannot impose (#2519)."""
    problem = _problem_2d(no_flux_bc(dimension=2))
    with pytest.raises(NotImplementedError, match="#2519"):
        FPParticleSolver(problem, num_particles=100, seed=0, boundary_conditions=dirichlet_bc(dimension=2, value=0.7))
    FPParticleSolver(problem, num_particles=100, seed=0, boundary_conditions=dirichlet_bc(dimension=2, value=0.0))


def test_a_shared_neumann_value_is_refused_naming_both_readings_2d():
    with pytest.raises(NotImplementedError, match=SHARED_REFUSAL) as excinfo:
        FPParticleSolver(_problem_2d(neumann_bc(dimension=2, value=0.7)), num_particles=100, seed=0)
    message = str(excinfo.value)
    assert "du/dn = g" in message
    assert "a mass flux through the wall is not a Neumann condition" in message


def test_a_neumann_of_its_own_is_refused_2d():
    """A NEUMANN handed to the solver means dm/dn = g, which it does not implement: refused, g = 0 included."""
    problem = _problem_2d(no_flux_bc(dimension=2))
    with pytest.raises(NotImplementedError, match=OWN_REFUSAL):
        FPParticleSolver(problem, num_particles=100, seed=0, boundary_conditions=neumann_bc(dimension=2))
    FPParticleSolver(problem, num_particles=100, seed=0, boundary_conditions=no_flux_bc(dimension=2))
