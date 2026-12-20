"""#1885: the inner HJB stop's invariances, end to end through ``problem.solve``.

#1885 plan v1.3 (approved in 7575160952), section 6, pins 2, 3, 4 and 7; CONVENTIONS.md § *The measure*, *What a
tolerance bounds*, states the stop. Each inner solve's decisions are read as the number of residual norms it evaluates,
one inner solve per call of the bound's owner.

- **The scale** (pin 4): on the exact family ``U_s = s U_1`` (terminal cost, coupling and control cost all times ``s``,
  so the density is unchanged), every inner solve evaluates the same number of norms at ``s = 1`` and ``s = 0.01``, on
  1-D FDM, 2-D FDM and GFDM.
- **The gauge** (pin 2): a constant ``c = 1e4`` in the potential, which enters the HJB as a source does, shifts U by
  ``c (T - t)`` and leaves the density alone; on GFDM every inner solve both runs make evaluates the same number of
  norms at ``c = 0`` and ``c = 1e4``. The outer change is relative to ``||U||`` (``l2_change``, #2555), so the larger U
  can end the coupling sooner. n-D FDM's finite-difference Jacobian perturbs U by an absolute step, so its decisions
  move with ``c`` (#3077); its pin is the density (pin 3).
- **The density under a large constant** (pin 3): on 2-D FDM, M at ``c = 1e4`` and at ``c = 0`` is within ``1e-6`` of the
  ``c = 0`` problem's M at ``newton_tolerance = 1e-11``.
- **A large constant converges** (pin 7): at ``c = 1e4`` the coupled solve converges on 2-D FDM and GFDM, which a stop on a
  fixed absolute bound below the arithmetic's floor does not.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import base_hjb, hjb_gfdm
from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_gfdm import HJBGFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("ignore")]

PATHS = {"fdm_1d": (1, 21), "fdm_2d": (2, 11), "gfdm_2d": (2, 11)}
CENTRE_U, CENTRE_M = (0.7, 0.4), (0.3, 0.6)


def _grid(dim: int, n: int) -> TensorProductGrid:
    return TensorProductGrid(
        bounds=[(0.0, 1.0)] * dim, Nx_points=[n] * dim, boundary_conditions=no_flux_bc(dimension=dim)
    )


def _density(dim: int):
    return lambda x: np.exp(-20 * sum((x[i] - CENTRE_M[i]) ** 2 for i in range(dim)))


def _scaled(dim: int, n: int, s: float) -> MFGProblem:
    """The exact family: H = |p|^2 / (2 s) - s m and the terminal cost times s, so U_s = s U_1 and M is the same."""
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=s),
                coupling=lambda m: s * np.asarray(m),
                coupling_dm=lambda m: s * np.ones_like(np.asarray(m)),
            ),
            volatility=0.3,
        ),
        domain=_grid(dim, n),
        conditions=Conditions(
            u_terminal=lambda x: s * sum((x[i] - CENTRE_U[i]) ** 2 for i in range(dim)), m_initial=_density(dim), T=1.0
        ),
        Nt=20,
    )


def _shifted(dim: int, n: int, c: float) -> MFGProblem:
    """A potential c + sum cos(pi x_i) and a zero terminal cost: c shifts U by c (T - t) and leaves M alone."""

    def potential(t, x):
        return c + sum(np.cos(np.pi * np.asarray(x[i], dtype=float)) for i in range(dim))

    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0),
                coupling=lambda m: np.asarray(m),
                coupling_dm=lambda m: np.ones_like(np.asarray(m)),
                potential=potential,
            ),
            volatility=0.3,
        ),
        domain=_grid(dim, n),
        conditions=Conditions(u_terminal=lambda x: 0.0 * x[0], m_initial=_density(dim), T=1.0),
        Nt=20,
    )


def _solve(path: str, problem: MFGProblem, monkeypatch, **hjb):
    """The coupled solve, and the number of norms each inner solve evaluated, in the order they ran. GFDM reads a step's
    start before it forms the bound, so there the read before each bound is that solve's."""
    events: list[str] = []
    bound, norm = base_hjb.hjb_step_threshold, base_hjb.hjb_residual_norm

    def counted_bound(*args):
        events.append("bound")
        return bound(*args)

    def counted_norm(residual, measure):
        events.append("read")
        return norm(residual, measure)

    for module in (base_hjb, hjb_gfdm):
        monkeypatch.setattr(module, "hjb_step_threshold", counted_bound)
        monkeypatch.setattr(module, "hjb_residual_norm", counted_norm)
    try:
        if path == "gfdm_2d":
            solver = HJBGFDMSolver(problem, collocation_points=problem.geometry.get_collocation_points(), **hjb)
        else:
            solver = HJBFDMSolver(problem, **hjb)
        result = problem.solve(hjb_solver=solver, fp_solver=FPFDMSolver(problem), verbose=False)
    finally:
        monkeypatch.undo()
    if path == "gfdm_2d":
        for i in range(1, len(events)):
            if events[i] == "bound" and events[i - 1] == "read":
                events[i - 1], events[i] = "bound", "read"
    counts: list[int] = []
    for event in events:
        if event == "bound":
            counts.append(0)
        elif counts:
            counts[-1] += 1
    assert counts, f"{path}: no inner solve formed a bound"
    assert all(counts), f"{path}: {counts.count(0)} of {len(counts)} inner solves read no norm"
    return result, counts


@pytest.mark.parametrize("path", list(PATHS))
def test_every_inner_solve_decides_alike_at_every_scale_of_u(path, monkeypatch):
    dim, n = PATHS[path]
    one, at_one = _solve(path, _scaled(dim, n, 1.0), monkeypatch)
    small, at_small = _solve(path, _scaled(dim, n, 0.01), monkeypatch)
    assert one.converged
    assert small.converged
    assert len(at_one) == len(at_small), f"{path}: {len(at_one)} inner solves at s = 1, {len(at_small)} at s = 0.01"
    differ = [i for i, (a, b) in enumerate(zip(at_one, at_small, strict=True)) if a != b]
    assert differ == [], f"{path}: {len(differ)} of {len(at_one)} inner solves decided otherwise at s = 0.01"
    np.testing.assert_allclose(small.M, one.M, rtol=0, atol=1e-9 * np.abs(one.M).max())


def test_every_gfdm_inner_solve_decides_alike_under_a_large_constant(monkeypatch):
    zero, at_zero = _solve("gfdm_2d", _shifted(2, 11, 0.0), monkeypatch)
    large, at_large = _solve("gfdm_2d", _shifted(2, 11, 1e4), monkeypatch)
    assert zero.converged
    assert large.converged
    both = min(len(at_zero), len(at_large))
    assert both >= 20 * 10, f"{len(at_zero)} inner solves at c = 0, {len(at_large)} at c = 1e4"
    differ = [i for i, (a, b) in enumerate(zip(at_zero[:both], at_large[:both], strict=True)) if a != b]
    assert differ == [], f"{len(differ)} of the {both} inner solves both runs make decided otherwise at c = 1e4"


# At most 363.5 s on a normal night, against the suite's 900 s (pytest.ini, and nightly.yml's --timeout=900), and 505 s
# on 12-20, when the integration shard's tests ran a median 2.38 times slower (#3117). 1800 s is above 363.5 s times
# 2.65, the unit shard's upper decile of that night's slowdown test by test (963 s), and inside the nightly job's
# 300 minutes.
@pytest.mark.timeout(1800)
def test_fdm_2d_reaches_the_reference_density_under_a_large_constant(monkeypatch):
    reference, _ = _solve("fdm_2d", _shifted(2, 11, 0.0), monkeypatch, newton_tolerance=1e-11)
    scale = np.abs(reference.M).max()
    for c in (0.0, 1e4):
        result, _ = _solve("fdm_2d", _shifted(2, 11, c), monkeypatch)
        assert result.converged, f"c = {c:g}: the coupled solve did not converge"
        error = np.abs(result.M - reference.M).max() / scale
        assert error <= 1e-6, f"c = {c:g}: M is {error:.3e} from the reference, relative"


@pytest.mark.parametrize("path", ["fdm_2d", "gfdm_2d"])
def test_a_large_constant_in_the_potential_still_converges(path, monkeypatch):
    result, _ = _solve(path, _shifted(2, 11, 1e4), monkeypatch)
    assert result.converged, f"{path}: c = 1e4 did not converge"
