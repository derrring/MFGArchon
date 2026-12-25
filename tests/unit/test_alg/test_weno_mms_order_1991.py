"""MMS order verification for HJBWENOSolver (Issue #1991).

`source_term` is the slot MMS forcing enters through, and most HJB solvers do not accept it
-- so no manufactured solution could reach WENO at all, and its order was not merely
unverified but unmeasurable. This threads it through the 1D path and pins what the
resulting measurement shows.

(A census by parameter name gave 8 of 11 lacking it. At the time that over-counted:
`HJBGFDMSolver` carried the same arithmetic slot under the name `running_cost`, at the opposite
sign and with a different convention -- `f(n) -> (n_points,)` rather than `f(t, x)`. #1999 has
since removed that channel, so GFDM now reaches the slot through `source_term` alone and the
census is no longer an over-count on that solver.

The sign relationship the two slots had is a plain negation, `additive_source = -source_term`,
fixed by two documented primitives: `h_eval.py` returns the residual
`-u_t + H(+additive_source) - D*lap_u`, while the source contract at `base_hjb.py:435` is
`F(u) = (u-u_next)/dt + H - S = 0`; setting both to zero gives the sign. Note the historical
hazard, and note what KIND it was: GFDM's docstring read "Added to Hamiltonian: H_total =
H(x,p,m) + L(t,x)", which is exactly what `h_eval` computes and was correct **for the
`running_cost` slot it documented**. The defect was placement -- a later edit deleted the
disclaimer scoping it to that slot and left the line standing under `source_term`, whose sign is
opposite. A correct relation under the wrong heading reads as a sign error and is worse than one,
because the relation checks out. Measured by running this same manufactured pair through GFDM at
sigma=1: `-r_u` gives 3.1621e-03 -> 7.9413e-04, EOC 2.0; `+r_u` sits flat at 1.4233 -> 1.4241
and never converges. So a port carrying an FDM source into GFDM unchanged would converge on the
wrong solution, and the unified channel #1991 wants can be built on a settled premise.)

The oracle is external in AGENTS.md's sense: an exact solution constructed independently of
the scheme, not a second code path. The manufactured pair is the 1D reduction of the coupled
MMS in the GFDM paper (`chapters/appendix.tex`, eq:mms_reference / eq:mms_system):

    ubar(t,x) = a1(t) cos(c x),   a1(t) = 1 + (T - t)/(2T),   c = 2 pi / L

made exact for  -u_t - (sigma^2/2) u_xx + (1/2) u_x^2 = r_u.

`ubar_x = -a1 c sin(c x)` vanishes at both walls, so the manufactured solution is exactly
compatible with the no-flux boundary the solver imposes -- the boundary is not a separate
error source here.

What the measurement shows:

    sigma = 1.0000   EOC 2.02, 1.98, 2.00           diffusion-dominated
    sigma = 0.0005   EOC 5.41, 5.04, 5.01           advection-dominated, clean
    sigma = 0.0500   EOC 5.70, 5.43, 0.86           advection-dominated, CONTAMINATED

The error has two terms of OPPOSITE sign: the HJ-WENO5 reconstruction at O(h^5) and the
central second-difference diffusion at O(h^2), the latter scaling with sigma^2. They cancel,
and an earlier version of this docstring asserted the same model with both terms positive --
which confines the EOC to [2, 5] and so forbids the 0.86 sitting in its own table. Signed
error at x = 0, sigma = 0.05, Nt = 40 (the EOC ladders above are Nt = 20; the sign change
reproduces at either, but these magnitudes are the Nt = 40 ones):

    Nx= 21  -2.982166e-04
    Nx= 41  -5.751384e-06
    Nx= 81  +1.248895e-07     <- sign change: the two terms cross here
    Nx=161  +7.366815e-08
    Nx=321  +1.964453e-08

So at sigma = 0.05 the 5.43 is inflated by the approaching cancellation and the 0.86 is its
far side -- neither is a clean rate, and neither is "the order crossing back to 2". Pushing
the diffusion out of range at sigma = 0.0005 removes the cancellation and gives 5.41, 5.04,
5.01: HJ-WENO5 delivers its advertised fifth order, and the scheme's overall order is capped
by the second-order diffusion discretisation, which is a design property, not a defect.

WHAT THIS STUDY CANNOT SEE. `a1` is linear in `t`, so the exact trajectory is a straight line
and SSP-RK3 integrates it exactly: the L-infinity error is 5.7514e-06 at Nx=41, sigma=0.05,
for EVERY Nt from 10 to 320, EOC 0.00 throughout. That is deliberate -- it isolates the spatial operator --
but it means no number here establishes third-order-in-time. It cuts the useful way for the
stage-time tests: because the correct assignment drives the temporal error to zero rather than
merely small, a wrong stage time is not buried under it but stands out as a flat O(dt) floor.

The Nt-independence at Nx=161 is 7.3668145e-08 vs 7.3668131e-08 across Nt = 40 to 320 --
identical to seven significant figures, not bit-identical as previously claimed; the sub-step
sequence does change with Nt. The conclusion that the floor is spatial survives; the word did
not.
"""

import pytest

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers import HJBWENOSolver
from mfgarchon.core.hamiltonian import HamiltonianBase, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

L = 20.0
T = 4.0
C = 2.0 * np.pi / L


def _a1(t):
    return 1.0 + (T - t) / (2.0 * T)


def _u_exact(t, x):
    return _a1(t) * np.cos(C * x)


def _source(t, x, sigma):
    x = np.asarray(x, dtype=float)
    u_t = (-1.0 / (2.0 * T)) * np.cos(C * x)
    u_xx = -_a1(t) * C**2 * np.cos(C * x)
    u_x = -_a1(t) * C * np.sin(C * x)
    return -u_t - 0.5 * sigma**2 * u_xx + 0.5 * u_x**2


def _problem(nx, nt, sigma):
    grid = TensorProductGrid(bounds=[(0.0, L)], Nx_points=[nx], boundary_conditions=no_flux_bc(dimension=1))
    comps = MFGComponents(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
        m_initial=lambda x: np.ones_like(np.asarray(x[0], dtype=float)) / L,
        u_terminal=lambda x: _u_exact(T, x[0]),
    )
    return MFGProblem(geometry=grid, components=comps, T=T, Nt=nt, volatility=sigma)


def _linf_error(nx, nt, sigma):
    problem = _problem(nx, nt, sigma)
    solver = HJBWENOSolver(problem)
    x = np.linspace(0.0, L, nx)
    m = np.tile(np.ones(nx) / L, (nt + 1, 1))
    u_T = _u_exact(T, x)
    U = solver.solve_hjb_system(
        M_density=m,
        U_terminal=u_T,
        U_coupling_prev=np.tile(u_T, (nt + 1, 1)),
        source_term=lambda t, x: _source(t, x[0], sigma),
    )
    return np.abs(U[0] - _u_exact(0.0, x)).max()


def _eoc(nx_coarse, nx_fine, nt, sigma):
    e_c = _linf_error(nx_coarse, nt, sigma)
    e_f = _linf_error(nx_fine, nt, sigma)
    h_c = L / (nx_coarse - 1)
    h_f = L / (nx_fine - 1)
    return np.log(e_c / e_f) / np.log(h_c / h_f)


def test_weno_accepts_a_source_term_at_all():
    """The precondition: without this slot no manufactured solution can reach WENO."""
    nx, nt, sigma = 41, 20, 1.0
    problem = _problem(nx, nt, sigma)
    solver = HJBWENOSolver(problem)
    x = np.linspace(0.0, L, nx)
    m = np.tile(np.ones(nx) / L, (nt + 1, 1))
    u_T = _u_exact(T, x)

    forced = solver.solve_hjb_system(
        M_density=m,
        U_terminal=u_T,
        U_coupling_prev=np.tile(u_T, (nt + 1, 1)),
        source_term=lambda t, x: _source(t, x[0], sigma),
    )
    unforced = solver.solve_hjb_system(M_density=m, U_terminal=u_T, U_coupling_prev=np.tile(u_T, (nt + 1, 1)))
    assert np.isfinite(forced).all()
    # Discrimination: the source must actually change the answer, or every order figure
    # below would be measuring an unforced solve that happens to sit near the exact solution.
    assert np.abs(forced - unforced).max() > 1e-6, "source_term reached the solver but changed nothing"


def test_diffusion_dominated_order_is_two():
    """sigma = 1: the central second-difference diffusion sets the rate, not WENO5."""
    order = _eoc(41, 81, nt=20, sigma=1.0)
    assert 1.7 < order < 2.3, f"expected ~2 (diffusion-limited), measured {order:.2f}"


def test_advection_dominated_order_reaches_weno5():
    """sigma tiny: HJ-WENO5 sets the rate, uncontaminated, and must clear fourth order.

    sigma = 0.0005 rather than 0.05, and Nx 41->81 rather than 21->41, both deliberately. At
    sigma = 0.05 the O(h^2) diffusion term and the O(h^5) reconstruction have opposite signs and
    cancel near h ~ 0.3, which inflates the 41->81 slope to 5.43 and collapses the next one to
    0.86; and the 21->41 pair is pre-asymptotic, its EOC of 5.70 sitting ABOVE the design order,
    which is the diagnostic that it is not yet asymptotic. Neither is a sound certificate even
    though both clear the threshold. Here the measured ladder is 5.41, 5.04, 5.01.

    Bounded below rather than pinned two-sided: the assertion should fail when the reconstruction
    degrades, not when the crossover moves.
    """
    order = _eoc(41, 81, nt=20, sigma=0.0005)
    assert order > 4.0, f"HJ-WENO5 should clear 4th order in the advection-dominated regime, got {order:.2f}"


W = np.pi  # no symmetry about the middle of the box, so a node read elsewhere shows


class _WithPotential(HamiltonianBase):
    """H = |p|^2/2 + cross p1 p2 + V(t, x), V left out when it is None. With a cross term H is no sum over the axes."""

    def __init__(self, cross, potential):
        super().__init__()
        self._cross, self._potential = cross, potential

    def __call__(self, t, x, p, m):
        kinetic = 0.5 * np.sum(p**2, axis=-1) + self._cross * p[..., 0] * p[..., 1]
        return kinetic if self._potential is None else kinetic + self._potential(t, x)

    def dp(self, t, x, p, m):
        return p + self._cross * p[..., ::-1]


def _u_2d(t, x, y):
    return 0.1 * (1 + np.sin(9 * t)) * np.cos(W * x) * np.cos(W * y) + 0.1 * np.cos(9 * t) * np.cos(W * x)


def _forcing_2d(t, x, cross, sigma):
    """``-u_t - (sigma^2/2) Lap u + |grad u|^2/2 + cross u_x u_y`` of ``_u_2d``."""
    x, y = (np.asarray(c, dtype=float) for c in x)
    a, b = 0.1 * (1 + np.sin(9 * t)), 0.1 * np.cos(9 * t)
    both, one = np.cos(W * x) * np.cos(W * y), np.cos(W * x)
    u_t = 0.9 * np.cos(9 * t) * both - 0.9 * np.sin(9 * t) * one
    u_x, u_y = -W * np.sin(W * x) * (a * np.cos(W * y) + b), -W * a * np.cos(W * x) * np.sin(W * y)
    lap = -(W**2) * (2 * a * both + b * one)
    return -u_t - 0.5 * sigma**2 * lap + 0.5 * (u_x**2 + u_y**2) + cross * u_x * u_y


@pytest.mark.parametrize("route", ["source", "potential"])
@pytest.mark.parametrize("cross", [0.0, 0.9], ids=["sum over axes", "cross term"])
def test_a_2d_solution_varying_in_both_axes_and_time_is_reproduced(route, cross):
    """#3174, #3022, #3062: the forcing depends on t, x and y and enters as a source or as H's potential, V = -forcing.
    The split added a potential once per axis, read it at another node and at t = 0, and refused a source; its error at
    n = 11 was 0.28. At sigma = 0.01 the reconstruction sets the rate on these grids, as in 1-D."""
    sigma, horizon, nt, errors = 0.01, 0.1, 2, []
    for n in (11, 21):
        potential = None if route == "source" else (lambda t, x: -_forcing_2d(t, x, cross, sigma))
        problem = MFGProblem(
            geometry=TensorProductGrid(
                bounds=[(0.0, 1.0)] * 2, Nx_points=[n, n], boundary_conditions=no_flux_bc(dimension=2)
            ),
            components=MFGComponents(
                hamiltonian=_WithPotential(cross, potential), m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0
            ),
            T=horizon,
            Nt=nt,
            volatility=sigma,
        )
        X = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n), indexing="ij")
        U = HJBWENOSolver(problem).solve_hjb_system(
            M_density=np.ones((nt + 1, n, n)),
            U_terminal=_u_2d(horizon, *X),
            U_coupling_prev=np.zeros((nt + 1, n, n)),
            source_term=(lambda t, x: _forcing_2d(t, x, cross, sigma)) if route == "source" else None,
        )
        errors.append(np.abs(U[0] - _u_2d(0.0, *X)).max())
    assert np.log2(errors[0] / errors[1]) > 4.0, errors
    assert errors[1] < 1e-5, errors
