"""The inner HJB stop's new form moves no solution beyond a bound measured on its own change (#1885).

#1885 changes the inner Newton stop on every HJB path whose inner solve stops on ``newton_tolerance``: an absolute
bound on the residual's norm becomes a bound relative to U's oscillation, and every norm the iteration reads becomes
the problem's measure's ``l2``. The change re-scales the stop. It must not move the solutions it returns beyond what a
stop at that tolerance can move them.

The fixture was captured on main's code, before the change, by running this file as a script. The three HJB paths
solve one problem with ``problem.solve()``'s coupling: [0, 1]^d with no-flux walls, a quadratic control cost,
coupling m, volatility 0.3, T = 1 and Nt = 20, a quadratic terminal cost centred at 0.7 and a Gaussian m0 centred
at 0.3, not normalised (its mass is 0.385 in 1-D; normalised, the 1-D case does not converge). Each records U's
space-time L2 under the problem's measure and U at three nodes per time row.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

FIXTURE = Path(__file__).parent / "fixtures" / "inner_stop_before_1885.json"

#: The largest relative move each recorded quantity may show: at least 5 times the largest move #1885's change makes
#: (U at 1-D's nodes), and orders under the discretisation error.
BOUND = 1e-6

#: The recorded nodes, as indices into U's spatial axes: a wall node, m0's centre and the terminal cost's centre.
NODES = {1: [(0,), (12,), (28,)], 2: [(0, 0), (6, 12), (14, 8)]}

HJB_CASES = {"fdm_1d_n41": (1, 41, "fdm"), "fdm_2d_n21": (2, 21, "fdm"), "gfdm_2d_n21_grid_nodes": (2, 21, "gfdm")}


def _problem(dim: int, n: int) -> MFGProblem:
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * dim, Nx_points=[n] * dim, boundary_conditions=no_flux_bc(dimension=dim)
    )
    centre_u, centre_m = (0.7, 0.4)[:dim], (0.3, 0.6)[:dim]
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0),
                coupling=lambda m: np.asarray(m),
                coupling_dm=lambda m: np.ones_like(np.asarray(m)),
            ),
            volatility=0.3,
        ),
        domain=grid,
        conditions=Conditions(
            u_terminal=lambda x: sum((x[i] - centre_u[i]) ** 2 for i in range(dim)),
            m_initial=lambda x: np.exp(-20 * sum((x[i] - centre_m[i]) ** 2 for i in range(dim))),
            T=1.0,
        ),
        Nt=20,
    )


def _capture_hjb(case: str) -> dict:
    dim, n, path = HJB_CASES[case]
    problem = _problem(dim, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if path == "fdm":
            result = problem.solve(verbose=False)
        else:
            points = problem.geometry.get_collocation_points()
            hjb = HJBGFDMSolver(problem, collocation_points=points)
            result = problem.solve(hjb_solver=hjb, fp_solver=FPFDMSolver(problem), verbose=False)
    assert result.converged, f"{case}: the coupled solve did not converge"
    U = np.asarray(result.U, dtype=float)
    l2 = problem.spatial_measure().l2(U)
    return {
        "U_space_time_l2": float(np.sqrt(problem.dt * np.sum(np.square(l2)))),
        "U_at_nodes": [[float(U[(t, *node)]) for node in NODES[dim]] for t in range(U.shape[0])],
    }


def _relative_move(now, before) -> float:
    now, before = np.asarray(now, dtype=float), np.asarray(before, dtype=float)
    return float(np.max(np.abs(now - before)) / np.max(np.abs(before)))


#: The 2-D FDM case runs about 150 s, so it runs by path and in the nightly suite, not in the gate.
HJB_PARAMS = [pytest.param(c, marks=pytest.mark.slow) if c == "fdm_2d_n21" else c for c in sorted(HJB_CASES)]


@pytest.mark.parametrize("case", HJB_PARAMS)
def test_the_inner_stop_moves_no_hjb_path_beyond_its_bound(case):
    before = json.loads(FIXTURE.read_text())[case]
    now = _capture_hjb(case)
    for key in ("U_space_time_l2", "U_at_nodes"):
        move = _relative_move(now[key], before[key])
        assert move <= BOUND, f"{case}: {key} moved by {move:.3e} relative, above {BOUND:g}"


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: python tests/regression/test_inner_stop_moves_no_solution_1885.py --write")
    record = {case: _capture_hjb(case) for case in sorted(HJB_CASES)}
    FIXTURE.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {FIXTURE}: " + ", ".join(record))
