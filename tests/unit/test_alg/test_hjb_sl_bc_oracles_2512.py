"""HJB-SL against exact solutions, on every boundary condition it declares, in 1-D and 2-D (#3057, #2512 (a)).

The solver is ``HJBSemiLagrangianSolver(problem)`` on its default configuration, SL_LINEAR's HJB half: linear
interpolation, the explicit-Euler foot, and ADI diffusion at Crank-Nicolson theta = 0.5. Its expected order is 1 along
dt ~ h, so the ratio bands are HJB-FDM's and every ladder here refines dt with h.

The exact solutions, the wall and seam readings and the assertions are HJB-FDM's (``test_hjb_fdm_bc_oracles_2512.py``,
imported by basename). This file owns the ladders and the record. A semi-Lagrangian solve has no inner iteration:
``inner_solve_failures()`` returns None, so the converged-inner-solve check in ``assert_cell`` is vacuous here.

**Neumann.** The solver declares NEUMANN and honours only g = 0 (#1686, #1936): a nonzero value is refused when the
solver is built. So its Neumann cells are three things together: the no-flux oracle below, a pin that a Neumann of 0
solves to the same U as ``no_flux_bc``, and a pin that a nonzero value is refused by name.

**Ladders, chosen by regime and cost.** Measured at 7d3260670; every ladder tried is listed.
- 1-D, (41, 81, 161) / Nt (20, 40, 80): no_flux 2.33 -> 2.12, periodic 1.87 -> 2.15; 5.4 and 7.9 s a cell.
- 2-D, (9, 17, 33) / Nt (4, 8, 16): no_flux 2.64 -> 2.32, periodic 2.38 -> 2.23. The coarse pair is pre-asymptotic:
  its ratio falls toward 2 from above.
- 2-D, (13, 25) / Nt (5, 10): no_flux 2.46, periodic 2.36.
- 2-D, chosen: (17, 33) / Nt (8, 16), the asymptotic pair of the three-level ladder; 9.5 to 16 s a cell.

**Rivals.** Each fixture must separate its condition from the rival one: periodic for no-flux, no-flux for periodic.
``RIVALS`` records the rival's errors on the cell's ladder, and a live solve at the coarsest level asserts that the rival
error lies outside the level band around the cell's record. The BC code changing is the cell's own oracle's to catch;
the live rival catches an edit to the fixture that removes the separation while the cell stays green.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from test_hjb_fdm_bc_oracles_2512 import (
    CELLS as FDM_CELLS,
)
from test_hjb_fdm_bc_oracles_2512 import (
    LEVEL_BAND,
    RATIO_BAND,
    _faces,
    assert_cell,
    ladder,
    solve,
    solve_level,
)

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers.hjb_semi_lagrangian import HJBSemiLagrangianSolver
from mfgarchon.geometry.boundary import BCType, neumann_bc, no_flux_bc

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.geometry.boundary import BoundaryConditions

SL = HJBSemiLagrangianSolver
_ALL_FACES = ("x_min", "x_max", "y_min", "y_max")
_1D = {"levels": (41, 81, 161), "nts": (20, 40, 80)}
_2D = {"levels": (17, 33), "nts": (8, 16)}
CELLS = {
    "no_flux_1d": replace(FDM_CELLS["no_flux_1d"], **_1D),
    "periodic_1d": replace(FDM_CELLS["periodic_1d"], **_1D),
    "no_flux_uniform_2d": replace(FDM_CELLS["no_flux_uniform_2d"], **_2D),
    "no_flux_faced_2d": replace(FDM_CELLS["no_flux_faced_2d"], **_2D),
    "periodic_uniform_2d": replace(FDM_CELLS["periodic_uniform_2d"], **_2D),
}

# Errors at t = 0 per level, and each no-flux cell's largest second-order slope miss at the finest level, measured at
# 7d3260670 (#3057). Uniform and per-face constructions give identical digits here, as for HJB-FDM.
MEASURED = {
    "no_flux_1d": (1.0475e-01, 4.4899e-02, 2.1135e-02),
    "periodic_1d": (3.2243e-01, 1.7216e-01, 7.9986e-02),
    "no_flux_uniform_2d": (1.9471e-01, 8.3997e-02),
    "no_flux_faced_2d": (1.9471e-01, 8.3997e-02),
    "periodic_uniform_2d": (2.3239e-01, 1.0399e-01),
}
SLOPE_MEASURED = {"no_flux_1d": 4.03e-06, "no_flux_uniform_2d": 1.79e-03, "no_flux_faced_2d": 1.79e-03}

# The rival condition per cell, and what it gave on the cell's ladder at 7d3260670 (#3057), beside the cell's own record.
# - no_flux_1d under periodic: errors 1.7688e+00, 1.8489e+00 at n = 41, 81. At n = 161 the solve raises: "A
#   semi-Lagrangian step of CFL number 95.98 needs 107 sub-steps at cfl_target=0.9, more than max_substeps=100".
# - periodic_1d under no-flux: errors 8.2907e-01, 8.2391e-01, 8.1894e-01; the seam opens by 0.62, 0.72, 0.78.
# - no_flux_{uniform,faced}_2d under periodic: errors 1.2401e+00, 1.2971e+00.
# - periodic_uniform_2d under no-flux: errors 1.4273e+00, 1.4112e+00; the seam opens by 1.4.
RIVALS: dict[str, tuple[str, Callable[[], BoundaryConditions | None]]] = {
    "no_flux_1d": ("periodic", lambda: None),
    "periodic_1d": ("no-flux", lambda: no_flux_bc(dimension=1)),
    "no_flux_uniform_2d": ("periodic", lambda: None),
    "no_flux_faced_2d": ("periodic", lambda: None),
    "periodic_uniform_2d": ("no-flux", lambda: no_flux_bc(dimension=2)),
}

# A Neumann of 0 and a nonzero Neumann, each against the no-flux cell it is read as, in each construction.
NEUMANN_ZERO = {
    "1d": ("no_flux_1d", lambda: neumann_bc(dimension=1, value=0.0)),
    "2d_uniform": ("no_flux_uniform_2d", lambda: neumann_bc(dimension=2, value=0.0)),
    "2d_faced": ("no_flux_faced_2d", lambda: _faces(2, dict.fromkeys(_ALL_FACES, (BCType.NEUMANN, 0.0)))),
}
NEUMANN_VALUE = {
    "1d": ("no_flux_1d", lambda: neumann_bc(dimension=1, value=-0.5)),
    "2d_uniform": ("no_flux_uniform_2d", lambda: neumann_bc(dimension=2, value=-0.5)),
    "2d_faced": (
        "no_flux_faced_2d",
        lambda: _faces(
            2,
            {
                "x_min": (BCType.NEUMANN, -0.4),
                "x_max": (BCType.NEUMANN, -0.9),
                "y_min": (BCType.NEUMANN, -0.6),
                "y_max": (BCType.NEUMANN, -0.2),
            },
        ),
    ),
}


def _type_of(name: str) -> str:
    return "no_flux" if name.startswith("no_flux") else name.split("_")[0]


def test_every_declared_bc_type_is_covered_in_both_dimensions():
    """No-flux and periodic by an oracle cell, Neumann by the no-flux cell plus the zero-value routing pin and the
    refusal pin, in 1-D and 2-D. A type added to the declaration without one fails here."""
    declared = {t.value for t in SL._SUPPORTED_BC_TYPES} | {
        "periodic"
    }  # and a domain periodic on every axis, which the family accepts and the geometry declares (#3125)
    for dim in (1, 2):
        covered = {_type_of(name) for name in CELLS if name.endswith(f"_{dim}d")}
        if any(k.startswith(f"{dim}d") for k in NEUMANN_ZERO) and any(k.startswith(f"{dim}d") for k in NEUMANN_VALUE):
            covered.add("neumann")
        assert declared == covered, f"{dim}-D: declared {sorted(declared)}, covered {sorted(covered)}"
    assert set(CELLS) == set(MEASURED) == set(RIVALS)


@pytest.mark.parametrize("name", sorted(CELLS))
def test_an_exact_solution_is_reproduced_to_its_order_level_and_wall(name: str):
    cell = CELLS[name]
    assert_cell(name, cell, ladder(cell, SL), MEASURED[name], SLOPE_MEASURED.get(name), RATIO_BAND[cell.dim])


@pytest.mark.parametrize("name", sorted(CELLS))
def test_the_rival_condition_misses_the_record(name: str, monkeypatch):
    """The fixture under the rival condition, at the cell's coarsest level, gives an error outside the level band around
    the cell's own record there."""
    cell = CELLS[name]
    rival_name, rival_bc = RIVALS[name]
    # A periodic rival refuses a terminal value with two values at the seam (#2336): the rival is the solve under that.
    monkeypatch.setattr(SL, "solve_hjb_system", SL.solve_hjb_system.__wrapped__)
    got = solve_level(replace(cell, bc=rival_bc), cell.levels[0], cell.nts[0], SL).error
    want = MEASURED[name][0]
    assert not (want / LEVEL_BAND <= got <= want * LEVEL_BAND), (
        f"{name}: under {rival_name} the error is {got:.4e}, inside the band around the recorded {want:.4e}; the "
        f"fixture no longer separates the two conditions"
    )


@pytest.mark.parametrize("case", sorted(NEUMANN_ZERO))
def test_a_neumann_of_zero_solves_as_no_flux(case: str):
    """NEUMANN with g = 0 is honoured, and it is the no-flux condition: the same U to the bit."""
    name, bc = NEUMANN_ZERO[case]
    cell = CELLS[name]
    _, _, u_neumann, _ = solve(replace(cell, bc=bc), cell.levels[0], cell.nts[0], SL)
    _, _, u_no_flux, _ = solve(cell, cell.levels[0], cell.nts[0], SL)
    assert np.array_equal(u_neumann, u_no_flux), (
        f"{case}: max |U_neumann0 - U_no_flux| = {np.abs(u_neumann - u_no_flux).max():.3e}"
    )


@pytest.mark.parametrize("case", sorted(NEUMANN_VALUE))
def test_a_neumann_value_is_refused_naming_the_solver(case: str):
    """RECORDED DEFECT, not a contract (#1936): a nonzero Neumann value is refused, naming the solver, in 1-D and in
    both 2-D constructions. When HJB-SL carries g on every path it touches a wall, ``honors_inhomogeneous_neumann``
    becomes True and the solve no longer raises; the failure then says to retire this test for Neumann-value cells."""
    name, bc = NEUMANN_VALUE[case]
    cell = CELLS[name]
    refused: NotImplementedError | None = None
    try:
        solve(replace(cell, bc=bc), cell.levels[0], cell.nts[0], SL)
    except NotImplementedError as exc:
        refused = exc
    if refused is None:
        pytest.fail(
            f"{case}: HJB-SL solved a nonzero Neumann value instead of refusing it, so #1936 is fixed: delete this test "
            f"and add Neumann-value cells on an exact solution here, as HJB-FDM's file has"
        )
    refusal = r"HJBSemiLagrangianSolver declares BCType\.NEUMANN but honours only the homogeneous case: .*Issue #1686"
    assert re.search(refusal, str(refused)), f"{case}: the refusal does not name the solver and #1686: {refused}"
