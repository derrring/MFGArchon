"""#2512 (a) item 1: HJB-GFDM's reflecting cell, the 2-D box with every face no-flux, converges to an exact reflected
solution at its order for four of the five distinct discrete equations the class ships (user ruling 2026-10-22, #2512
comment 6333790265); the fifth, ``positive_qp_fan``, keeps #1689's tolerance pin.

The solution is exp17's, as `test_positive_qp_fan_reflecting_1689` builds it and imported from there:
``u* = phi + C (T - t)``, ``phi = a (q(x) + q(y))``, ``q(s) = s^3 - 1.5 s^2``, so ``d_n phi = 0`` on every edge; ``m*``
is frozen and ``V`` absorbs the residual, so the equation holds exactly, and implicit Euler is exact in time, so the
error is the spatial one. The clouds are exp17's Sobol clouds, refined as N_int 900 -> 1600 -> 2500 with the
neighbourhood radius scaled with the spacing, ``delta = 4.5 h`` with ``h = 1/sqrt(N_int)``, so delta is 0.15 at N_int 900. A fixed
delta is not a refinement: there the error saturates near 6.7e-4 from N_int 900.

The equations, and what was measured at 29cdb9d6 over these two refinements on scrambles 42, 3 and 7 (#2512 comment
6333097202):
- ``stencil=None`` with Newton: EOC 1.88 to 2.08, band [1.7, 2.3].
- ``stencil=None`` with Howard: EOC 0.97 to 1.01. In d >= 2 Howard is handed ``discretisation="upwind_projection"``, a
  one-sided advection stencil, so first order is the equation's own (`HJBGFDMSolver`'s ``inner_solver`` docstring).
  The band [0.7, 1.3] excludes second order, so a switch to the central stencil is red here.
- ``JointSOCP()`` with Newton: EOC 1.90 to 2.03, band [1.7, 2.3], slow.
- ``JointSOCP()`` with Howard: EOC 0.82 to 0.91, still rising (0.71 to 0.72 from N_int 400); band [0.7, 1.3], slow.
  Measured at 29cdb9d6 for the change that added this file.
- ``PositiveQPFan()`` with Howard has its own boundary rows and no rate on these clouds; its reflecting cell is
  1689's tolerance pin.

With the no-flux row read along the face's tangent instead of its normal (`_bc_row_for_point`), every row here is red:
the errors are 0.11 to 4.2e+82 at every N of the ladder, against 2.5e-4 to 8.8e-3 unmutated.

What this cannot see: the fixture is symmetric under x <-> y, so a defect that swaps the axes or the x and y faces
leaves u* unchanged; the sign of the normal, at a zero datum; and a defect in time, since u* is linear in t and its
gradient, m* and V do not depend on it.
"""

from __future__ import annotations

import warnings

import pytest
from test_positive_qp_fan_reflecting_1689 import NT, T_END, _bc, _m_star, _problem, _sobol, _u_star

import numpy as np

from mfgarchon.alg.numerical.gfdm_components import JointSOCP
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver

_LADDER = (900, 1600, 2500)
_SECOND, _FIRST = (1.7, 2.3), (0.7, 1.3)


def _error(n_int: int, scramble: int, stencil: JointSOCP | None, inner: str) -> float:
    """The L2 error at t = 0 over the interior nodes of exp17's cloud with ``n_int`` interior nodes."""
    points, boundary = _sobol(n_int, seed=scramble)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = HJBGFDMSolver(
            _problem(_bc("box")),
            collocation_points=points,
            boundary_indices=boundary,
            delta=4.5 / np.sqrt(n_int),
            stencil=stencil,
            inner_solver=inner,
        )
        U = solver.solve_hjb_system(M_density=np.tile(_m_star(points), (NT + 1, 1)), U_terminal=_u_star(T_END, points))
    interior = np.setdiff1d(np.arange(len(points)), boundary)
    return float(np.sqrt(np.mean((np.asarray(U)[0] - _u_star(0.0, points))[interior] ** 2)))


def _orders(scramble: int, stencil: JointSOCP | None, inner: str) -> tuple[list[float], list[float]]:
    errors = [_error(n_int, scramble, stencil, inner) for n_int in _LADDER]
    orders = [
        np.log(errors[i] / errors[i + 1]) / np.log(np.sqrt(_LADDER[i + 1] / _LADDER[i])) for i in range(len(errors) - 1)
    ]
    return errors, orders


_SCRAMBLES = [42, 3, 7]
_INNER = [pytest.param("newton", _SECOND, id="newton"), pytest.param("howard", _FIRST, id="howard")]


@pytest.mark.parametrize("scramble", _SCRAMBLES)
@pytest.mark.parametrize(("inner", "band"), _INNER)
def test_the_default_stencils_converge_at_their_equations_order_on_reflecting_walls(inner, band, scramble):
    """``stencil=None``: second order with Newton, first with Howard's upwind advection."""
    errors, orders = _orders(scramble, None, inner)
    assert all(band[0] <= order <= band[1] for order in orders), (
        f"none/{inner}, scramble {scramble}: {errors}, {orders}"
    )


@pytest.mark.slow
# At most 477 s a cell on a normal night, against the suite's 900 s (pytest.ini, and nightly.yml's --timeout=900);
# 12-20's unit-shard runner ran its tests a median 2.09 times slower and killed two cells of another oracle (#3117).
# 1800 s is above 477 s times 2.65, the upper decile of that night's slowdown test by test (1264 s), and inside the
# nightly job's 300 minutes, of which that night's unit shard used 8458 s. Cutting the cost is #3106.
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("scramble", _SCRAMBLES)
@pytest.mark.parametrize(("inner", "band"), _INNER)
def test_joint_socp_converges_at_its_equations_order_on_reflecting_walls(inner, band, scramble):
    """``stencil=JointSOCP()``, whose stencils need cvxpy (the ``numerical`` extra)."""
    pytest.importorskip("cvxpy", reason="joint_socp stencils require cvxpy (the `numerical` extra)")
    errors, orders = _orders(scramble, JointSOCP(), inner)
    assert all(band[0] <= order <= band[1] for order in orders), (
        f"joint_socp/{inner}, scramble {scramble}: {errors}, {orders}"
    )
