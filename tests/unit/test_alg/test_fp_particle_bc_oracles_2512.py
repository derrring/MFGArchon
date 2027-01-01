"""FPParticleSolver against exact densities, on every boundary condition it declares, in 1-D and 2-D (#2512, #3057).

The solver is in its default configuration, and the drift is alpha = -grad U with U handed as ``potential_field``. The
error is the density's at T, in L1 under the problem's measure, over the exact mass at T.

**The densities** solve d_t m + div(alpha m) - D Lap m = 0, D = sigma^2 / 2, on [0, 1]^d without a source, which the
solver refuses:
- **No flux**, a constant drift a (1-D) or (a, b) (2-D), towards the upper walls ("plus") or the lower ones ("minus"). On
  each axis m = g + c e^{-lam t} phi, with g = e^{2 beta x} the Gibbs density,
  phi = e^{beta x} (cos pi x + (beta / pi) sin pi x), beta = a / (2D) and lam = D (beta^2 + pi^2). The flux a m - D m'
  vanishes at x = 0 and 1 for both terms, and c = 0.25 keeps m positive. In 2-D it is the product of the axes'.
- **Periodic**, U = 0.1 sin 2 pi x (+ 0.05 sin 2 pi y), m0 = prod (1 + 0.4 sin(2 pi x_i + phase_i)). The reference is a
  Fourier-Galerkin solve per axis by the matrix exponential, converged to rounding in its modes.
- **Exit**, the shared ``DIRICHLET(0.7)`` on x_max, which the FP reads as m = 0 (0.7 is the HJB's exit cost), and NO_FLUX
  elsewhere, drift-free: m = cos(pi x / 2) (e^{-D k1 t} + 0.5 cos(pi y) e^{-D k2 t}), k1 = (pi / 2)^2, k2 = k1 + pi^2,
  the first mode alone in 1-D.

**The orders**, along dt ~ h with N ~ h^{-(d+4)/2} at Scott's bandwidth b ~ N^{-1/(d+4)}:
- no flux and periodic, 1: the L1 error is O(N^{-2/(d+4)}) = O(h);
- exit, 1/2: a path that crosses x_max and comes back within a step survives, which costs O(dt^{1/2}) (#2786).

**The accuracy** asked of the method at the finest level is an L1 error of at most 5% of the mass in 1-D and 15% in 2-D.

**Exact at every level:** the mass where no particle leaves, and, on a periodic axis, one value at its two ends. At an
exit the slope of the density along the normal does not vanish, as an estimate that mirrors its kernel there would have it
(#1557); it is read over the cell at the wall, averaged over the face in 2-D.
"""

from __future__ import annotations

import functools

import pytest

import numpy as np
from scipy.linalg import expm

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, neumann_bc, no_flux_bc

SIGMA, T = 0.6, 0.5
D = SIGMA**2 / 2
C_NO_FLUX = 0.25
DRIFT = {"plus": (0.4, 0.3), "minus": (-0.4, -0.3)}
AMPLITUDES, PHASES, MODES = (0.1, 0.05), (0.7, 0.3), 24
EXIT_VALUE = 0.7
LEVELS = {1: (21, 41, 81), 2: (11, 21)}
COARSEST_INTERVALS, COARSEST_NT, COARSEST_N = {1: 20, 2: 10}, {1: 10, 2: 5}, 2000
SEEDS = (0, 1, 2, 3)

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
}
ORDER = {"no_flux": 1.0, "periodic": 1.0, "exit": 0.5}
#: The accuracy asked of the method at the finest level: the L1 error over the mass.
ACCURACY = {1: 0.05, 2: 0.15}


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
    raise ValueError(kind)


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
    """The fixture's own condition, or the one ``route`` names; None, every axis periodic (#3125)."""
    d, kind, _ = FIXTURES[name]
    return {
        "no_flux": lambda: no_flux_bc(dimension=d),
        "periodic": lambda: None,
        "exit": lambda: _exit(d, EXIT_VALUE),
        "neumann_zero": lambda: neumann_bc(dimension=d),
        "reflecting": lambda: BoundaryConditions(dimension=d, segments=[], default_bc=BCType.REFLECTING),
        "own_dirichlet_zero": lambda: no_flux_bc(dimension=d),
    }[kind if route in (None, "gpu") else route]()


def _axes(d: int, n: int) -> list[np.ndarray]:
    return np.meshgrid(*[np.linspace(0.0, 1.0, n)] * d, indexing="ij")


def ladder(d: int, n: int) -> tuple[int, int]:
    """(Nt, N) at n nodes per axis: Nt ~ 1/h, N ~ h^-(d+4)/2."""
    refinement = (n - 1) / COARSEST_INTERVALS[d]
    return round(COARSEST_NT[d] * refinement), round(COARSEST_N * refinement ** ((d + 4) / 2))


@functools.cache
def solve(name: str, n: int, seed: int, route: str | None = None) -> tuple[np.ndarray, float]:
    """The returned density and its relative L1 error at T, for fixture ``name`` at n nodes per axis and one seed."""
    d = FIXTURES[name][0]
    nt, N = ladder(d, n)
    bc = shared_bc(name, route)
    walls = {"periodic_dims": tuple(range(d))} if bc is None else {"boundary_conditions": bc}
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=SIGMA),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, **walls),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
        Nt=nt,
    )
    own = {"boundary_conditions": _exit(d, 0.0)} if route == "own_dirichlet_zero" else {}
    axes = _axes(d, n)
    U = potential(name, axes)
    solver = FPParticleSolver(problem, num_particles=N, seed=seed, **own)
    if route == "gpu":
        from mfgarchon.backends.torch_backend import TorchBackend

        solver.backend = TorchBackend(device="cpu")
    M = np.asarray(
        solver.solve_fp_system(
            exact(name, 0.0, axes), potential_field=np.broadcast_to(U, (nt + 1, *U.shape)).copy(), show_progress=False
        )
    )
    want = exact(name, T, axes)
    error, mass = problem.spatial_measure().l1_norm(np.stack([M[-1] - want, want]))
    return M, float(error / mass)


@pytest.mark.parametrize("name", FIXTURES)
def test_the_density_converges_to_the_exact_one_at_its_order(name: str):
    """The least-squares order of the mean error over the seeds, and the error at the finest level."""
    d, kind, _ = FIXTURES[name]
    levels = LEVELS[d]
    errors = [float(np.mean([solve(name, n, seed)[1] for seed in SEEDS])) for n in levels]
    order = float(np.polyfit(np.log([1.0 / (n - 1) for n in levels]), np.log(errors), 1)[0])
    assert order > ORDER[kind] - 0.3, f"{name}: the order over n = {levels} is {order:.2f}; errors {errors}"
    assert errors[-1] < ACCURACY[d], f"{name}: the error at n = {levels[-1]} is {errors[-1]:.3f} of the mass"

    n = levels[-1]
    at_n = [solve(name, n, seed)[0] for seed in SEEDS]
    if kind == "exit":
        slopes = [
            float(np.mean((m[-1] - m[-2])[1:-1] if d == 2 else m[-1] - m[-2]))
            for m in (np.mean([M[-1] for M in at_n], axis=0), exact(name, T, _axes(d, n)))
        ]
        assert slopes[0] / slopes[1] == pytest.approx(1.0, abs=0.3), f"{name}: the slopes at the exit are {slopes}"
        return
    measure = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, boundary_conditions=no_flux_bc(dimension=d))
    for M in at_n:
        mass = measure.integrate(M)
        np.testing.assert_allclose(mass, mass[0], rtol=1e-12)
        for axis in range(d if kind == "periodic" else 0):
            np.testing.assert_allclose(M.take(0, axis + 1), M.take(-1, axis + 1), rtol=1e-12)


@pytest.mark.parametrize("kde_method", ["reflection", "renormalization"])
def test_the_density_falls_towards_a_door_and_not_towards_the_wall_beside_it(kde_method: str):
    """The exit is 0.4 <= y <= 0.6 on x_max, and the reading is the density on that face over the one two cells inside.
    The level holds the mass of the particles still inside."""
    door = BCSegment(name="door", bc_type=BCType.DIRICHLET, value=0.0, region={"x": (1.0, 1.0), "y": (0.4, 0.6)})
    box = np.array([[0.0, 1.0], [0.0, 1.0]])
    bc = BoundaryConditions(dimension=2, segments=[door], default_bc=BCType.NO_FLUX, domain_bounds=box)
    nt, shape = 6, (13, 15)
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=SIGMA),
        domain=TensorProductGrid(bounds=box.tolist(), Nx_points=list(shape), boundary_conditions=bc),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=nt,
    )
    at_the_end = []
    for seed in SEEDS:
        solver = FPParticleSolver(problem, num_particles=8000, seed=seed, kde_method=kde_method)
        M = solver.solve_fp_system(np.ones(shape), potential_field=np.zeros((nt + 1, *shape)), show_progress=False)
        inside = np.isfinite(solver.M_particles_trajectory[-1]).all(axis=1).sum() / 8000
        assert 0.0 < inside < 1.0
        assert problem.geometry.integrate(M[-1]) == pytest.approx(inside, rel=1e-12)
        at_the_end.append(M[-1])
    last = np.mean(at_the_end, axis=0)
    from_the_door = np.abs(np.linspace(0.0, 1.0, shape[1]) - 0.5)
    ratio = last[-1] / last[-3]
    assert ratio[from_the_door < 0.1].max() < 0.6
    np.testing.assert_allclose(ratio[from_the_door > 0.25], 1.0, atol=0.15)


@pytest.mark.parametrize("name", ["no_flux_1d_plus", "periodic_1d"])
def test_the_gpu_path_gives_the_same_density(name: str):
    """Its step, its walls and its sum of the kernels are code of their own, for these two conditions in 1-D."""
    pytest.importorskip("torch")
    n = LEVELS[1][0]
    np.testing.assert_allclose(solve(name, n, SEEDS[0], "gpu")[0], solve(name, n, SEEDS[0])[0], rtol=1e-9)


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("route", ["neumann_zero", "reflecting"])
def test_a_routed_condition_solves_as_no_flux(d: int, route: str):
    """A shared NEUMANN(0), and REFLECTING, give the no-flux fixture's density bit for bit."""
    name, n = f"no_flux_{d}d_plus", LEVELS[d][0]
    np.testing.assert_array_equal(solve(name, n, SEEDS[0], route)[0], solve(name, n, SEEDS[0])[0])


@pytest.mark.parametrize("d", [1, 2])
def test_the_fps_own_dirichlet_zero_solves_as_the_shared_exit(d: int):
    """DIRICHLET(0) handed to the solver on a no-flux problem is the shared exit's density, bit for bit."""
    name, n = f"dirichlet_exit_{d}d", LEVELS[d][0]
    np.testing.assert_array_equal(solve(name, n, SEEDS[0], "own_dirichlet_zero")[0], solve(name, n, SEEDS[0])[0])
