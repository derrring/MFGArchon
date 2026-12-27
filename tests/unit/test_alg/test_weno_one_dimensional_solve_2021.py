"""HJB-WENO takes one step in every dimension (#2021, #3174).

#2021 found the multi-D solve written three times, the 3-D copy raising at its first statement, and left one solve that
split the step by axis. Each axis read the whole Hamiltonian, so a potential or a coupling entered once per axis, and
the step bound's speed was ``|grad u|`` where the scheme's is ``|dH/dp|`` (#3174). One unsplit step replaced it.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers.hjb_weno import HJBWENOSolver
from mfgarchon.core.hamiltonian import HamiltonianBase, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.non_finite_read import NonFiniteReadError


def _solver(dim, n, nt, horizon, control_cost=1.0, sigma=0.3, periodic=False, hamiltonian=None, last=None, **terms):
    axes = {"periodic_dims": tuple(range(dim))} if periodic else {"boundary_conditions": no_flux_bc(dimension=dim)}
    return HJBWENOSolver(
        MFGProblem(
            geometry=TensorProductGrid(bounds=[(0.0, 1.0)] * dim, Nx_points=[n] * (dim - 1) + [last or n], **axes),
            T=horizon,
            Nt=nt,
            volatility=sigma,
            components=MFGComponents(
                m_initial=lambda x: 1.0,
                u_terminal=lambda x: 0.0,
                hamiltonian=hamiltonian
                or SeparableHamiltonian(QuadraticControlCost(control_cost=control_cost), **terms),
            ),
        )
    )


class _CheaperControlLater(HamiltonianBase):
    """H = (1 + t) |p|^2 / 2."""

    def __call__(self, t, x, p, m):
        return 0.5 * (1 + t) * np.sum(p**2, axis=-1)

    def dp(self, t, x, p, m):
        return (1 + t) * p


def _solve(solver, u_terminal):
    m = np.ones((solver.problem.Nt + 1, *u_terminal.shape))
    return np.asarray(solver.solve_hjb_system(M_density=m, U_terminal=u_terminal, U_coupling_prev=np.zeros_like(m)))


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "terms",
    [{"potential": lambda t, x: 1.0}, {"coupling": lambda m: m, "coupling_dm": lambda m: 1.0}],
    ids=["potential", "coupling"],
)
def test_a_constant_term_of_the_hamiltonian_enters_once(dim, terms):
    """u_T = 0 and a constant term 1 give |u(0)| = T exactly. The split gave dim * T."""
    u = _solve(_solver(dim, 7, 4, 0.2, **terms), np.zeros((7,) * dim))
    np.testing.assert_allclose(np.abs(u[0]), 0.2, rtol=1e-12)


@pytest.mark.parametrize(
    ("dim", "cost", "sigma", "seed"),
    [(1, 0.03, 0.3, None), (2, 0.03, 0.3, None), (2, 1.0, 0.01, 1), (2, 1.0, 0.01, 5), (2, 1.0, 0.01, -5)],
)
def test_the_solution_keeps_to_the_range_of_its_terminal_data(dim, cost, sigma, seed):
    """With no potential, the exact u stays between the extremes of u_T (comparison with constants); the scheme, which is
    not monotone, does on these data. At control cost 0.03 the old step bound returned NaN in both dimensions. On the
    random data a Lax-Friedrichs speed read at the mean of the one-sided gradients leaves the range by 0.08 (seed 1), and
    one read at p_minus alone, or at p_plus alone on the reflected data, by 0.003 (seed 5)."""
    n = {1: 41, 2: 9 if seed is None else 17}[dim]
    solver = _solver(dim, n, 2, 0.3, control_cost=cost, sigma=sigma, periodic=True)
    if seed is not None:
        u_terminal = np.random.default_rng(abs(seed)).uniform(-1, 1, (n, n))
        u_terminal[-1], u_terminal[:, -1] = u_terminal[0], u_terminal[:, 0]
        u_terminal[-1, -1] = u_terminal[0, 0]
        u_terminal = u_terminal if seed > 0 else u_terminal[::-1, ::-1]
    else:
        u_terminal = sum(np.meshgrid(*[np.cos(2 * np.pi * np.linspace(0.0, 1.0, n))] * dim, indexing="ij"))
    u = _solve(solver, u_terminal)
    assert u.max() <= u_terminal.max() + 1e-12
    assert u.min() >= u_terminal.min() - 1e-12


def test_a_non_finite_or_misshapen_array_is_refused():
    """A NaN density would enter u through the coupling (#2975). One with its axes swapped solved to another answer, and a
    terminal row was broadcast (#3174 review 1)."""
    solver = _solver(2, 7, 4, 0.2, coupling=lambda m: m, coupling_dm=lambda m: 1.0, last=9)
    u, m = np.zeros((7, 9)), np.ones((5, 7, 9))
    for density, terminal in ((m.transpose(0, 2, 1), u), (m, np.zeros(9)), (m, np.float64(0.0))):
        with pytest.raises(ValueError, match="the grid has"):
            solver.solve_hjb_system(M_density=density, U_terminal=terminal, U_coupling_prev=0 * m)
    with pytest.raises(ValueError, match="m_current has shape"):
        solver.solve_hjb_step(u, m[0].T, 0.01, 0.1)
    m[2, 3, 3] = np.nan  # level 2 is read by step 1, whose first stage is at t_2 = 0.1
    with pytest.raises(NonFiniteReadError, match=r"the Hamiltonian is non-finite.*t=0\.1 "):
        solver.solve_hjb_system(M_density=m, U_terminal=u, U_coupling_prev=np.zeros_like(m))


def test_the_step_bound_adds_the_axes_rates_and_has_no_floor():
    """1/dt = sum_d alpha_d / (C h_d) + sum_d sigma^2 / (F h_d^2). A step raised above it would run unstably."""
    solver = _solver(2, 11, 6, 0.2)
    diffusion = 2 * 0.3**2 / (0.25 * 0.1**2)
    assert solver._stable_step(np.zeros(2)) == pytest.approx(1 / diffusion, rel=1e-12)
    assert solver._stable_step(np.array([2.0, 3.0])) == pytest.approx(1 / (5.0 / (0.3 * 0.1) + diffusion), rel=1e-12)
    assert solver._stable_step(np.array([1e15, 0.0])) < 1e-16
    # Each axis has its own speed: a field that varies along x alone moves along x alone.
    _, alpha = solver._hjb_rhs(np.tile(np.cos(np.pi * np.linspace(0, 1, 11))[:, None], (1, 11)), np.ones((11, 11)), 0.0)
    assert alpha[0] > 1.0
    assert alpha[1] < 1e-12
    capped = HJBWENOSolver(solver.problem, cfl_number=1.0, diffusion_stability_factor=0.5)
    assert (capped.cfl_number, capped.diffusion_stability_factor) == (0.5, 0.25)
    # The gradient a potential a cos(w t + b) sum_d cos(k pi x_d) builds from a flat u_T within one sub-step counts too:
    # the value at a coarse outer step is the one at a fine outer step. A bound read at the first stage alone gave -8.2,
    # 1.0, -745 and -1455 in the first four rows (#3174 review 1). The last three miss by 0.03, 4.9 and 0.04 where the
    # second stage, the end of the sub-step or the third stage is not judged.
    for dim, n, sigma, cost, a, w, b, k, nt, scheme in (
        (1, 41, 0.01, 1.0, 1.0, 0.0, 0.0, 1, 1, "tvd_rk3"),
        (1, 41, 0.01, 1.0, 1.0, 0.0, 0.0, 1, 1, "explicit_euler"),
        (1, 21, 0.05, 0.1, 10.0, 0.0, 0.0, 1, 5, "tvd_rk3"),
        (2, 7, 0.1, 0.1, 10.0, 0.0, 0.0, 1, 5, "tvd_rk3"),
        (1, 21, 0.01, 0.5, 7.0, 63.4, 5.6, 1, 5, "tvd_rk3"),
        (1, 21, 0.005, 1.0, 5.0, np.pi, -np.pi / 2, 1, 1, "tvd_rk3"),
        (1, 21, 0.01, 0.5, 1.0, 56.6896, 1.4901, 2, 1, "tvd_rk3"),
    ):

        def potential(t, x, a=a, w=w, b=b, k=k):
            return a * np.cos(w * t + b) * sum(np.cos(k * np.pi * np.asarray(c)) for c in x)

        coarse, fine = (
            _solve(
                HJBWENOSolver(
                    _solver(dim, n, steps, 1.0, cost, sigma, potential=potential).problem, time_integration=scheme
                ),
                np.zeros((n,) * dim),
            )[0]
            for steps in (nt, 40 if w == 0.0 else 100)
        )
        np.testing.assert_allclose(coarse, fine, atol=1e-2)
    # A redone sub-step counts towards max_substeps: here the first three are all redone, and nothing is covered.
    strong = _solver(1, 21, 1, 1.0, 0.1, 0.05, potential=lambda t, x: 10.0 * np.cos(np.pi * x[0]))
    with pytest.raises(ValueError, match=r"max_substeps=3 with 1\.000e\+00 of dt=1\.000e\+00"):
        _solve(HJBWENOSolver(strong.problem, max_substeps=3), np.zeros(21))
    # The speed is read at the stage's time.
    solver = _solver(2, 11, 6, 0.2, hamiltonian=_CheaperControlLater())
    u = np.tile(np.cos(np.pi * np.linspace(0, 1, 11))[:, None], (1, 11))
    at_0, at_2 = (solver._hjb_rhs(u, np.ones((11, 11)), t)[1][0] for t in (0.0, 2.0))
    assert at_2 == pytest.approx(3 * at_0, rel=1e-12)
