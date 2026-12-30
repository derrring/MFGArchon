"""FP-FVM and FP-SL against exact densities, on every boundary condition they declare, in 1-D and 2-D (#3057, #2512 (a)).

The solvers are each family's default configuration, the FP half ``problem.solve()`` builds: ``FPFVMSolver`` under
``FVM_UPWIND`` (``reconstruction="upwind"``) and ``FVM_MUSCL`` (the class default), and ``FPSLSolver(problem)``, the FP
half of ``SL_LINEAR`` and ``SL_CUBIC`` alike (linear splatting, Crank-Nicolson diffusion at theta = 0.5). Every solve
takes the ``potential_field=U`` arm, as the pair hands it.

The exact densities, drifts and sources, the per-face reading and the level factor are FP-FDM's
(``test_fp_fdm_bc_oracles_2512.py``, imported by basename). Each level's error is the density's at T, in L1 under the
problem's measure, ``problem.spatial_measure().l1_norm`` (#2566).

**Ladders: dt ~ h.** FP-FDM's file holds Nt fixed, because implicit Euler is exact on its fixtures, which are linear in
t. FVM's explicit advection, its Strang splitting and SL's step are not exact on them. At Nt = 10 FVM's L1 error stops
falling with h (ratios 0.92 to 1.01; MUSCL's 2-D periodic solve refuses a negative density), and SL's gives no rate
(ratios 0.92 to 1.74), measured at 501ac0293. So every
ladder refines dt with h:
- 1-D, (21, 41, 81) with Nt (10, 20, 40);
- 2-D, (21, 41, 81) with Nt (20, 40, 80). At (11, 21) the 2-D no-flux pair is pre-asymptotic: FVM upwind's rate there
  is 0.49 (cf7da4adb).

The expected order is 1:
- for FVM, as measured here: the finest pairs' ratios in ``MEASURED`` are 1.84 to 2.00, and on the no-flux cells every
  pair's is 1.73 to 1.94 with the boundary nodes left out (501ac0293), so the rate is not the wall's;
- for SL, CONVENTIONS' *A density converges in a named norm*: the wall bias is first order in h, and the theta = 0.5
  excess weighs O(h) in L1.

**The wall and seam reading.** At each level, the error on every face's interior nodes and on the corners (no flux), or on
the seam (periodic), is FP-FDM's ``_faces``, recorded within ``LEVEL_FACTOR``.
- **SL.** Along dt ~ h its no-flux wall node carries the excess CONVENTIONS documents, about K (1 - theta) |alpha| dt/h,
  which does not refine. Its record is that documented reading.
- **FVM.** Its no-flux wall node carries an excess of about K |alpha| dt/h, with K 0.96 for MUSCL and 0.80 to 0.95 for
  upwind. No document states it (#3069). So the FVM no-flux wall part is not met. Its recorded excess is a change
  detector, ``test_fvm_no_flux_wall_carries_the_excess_3069_records``, whose message is the retirement instruction.
  The no-flux cells' L1 level records carry it too: the boundary nodes hold 0.39 to 0.44 of each L1 level under
  upwind and 0.51 to 0.53 under MUSCL, against FP-FDM's 0.03 to 0.18 on the same fixtures (501ac0293).
  FVM's seam refines, and that part is met.

**Neumann.** Each family declares NEUMANN. A shared NEUMANN(0) is the no-flux wall (#2512 row B3), and a shared nonzero
value is refused naming both readings. A Neumann cell is therefore made of:
- the no-flux oracle;
- a pin that a shared NEUMANN(0) solves to the same density, bit for bit;
- the refusals of a shared value and of a NEUMANN handed to the solver.

``test_fp_reads_shared_neumann_as_zero_flux_2512.py`` pins both refusals in 1-D; this file pins them in 2-D.

**Rivals.** Each fixture separates its condition from the rival one: periodic for no-flux, and no-flux for periodic.
It is a live solve under the rival at the coarsest level, read in ``test_the_rival_condition_misses_the_record``.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from test_fp_fdm_bc_oracles_2512 import CELLS as FDM_CELLS
from test_fp_fdm_bc_oracles_2512 import LEVEL_FACTOR, T, _faces, _problem
from test_fp_reads_shared_neumann_as_zero_flux_2512 import OWN_REFUSAL, SHARED_REFUSAL
from test_hjb_fdm_bc_oracles_2512 import outside_band_message

import numpy as np

from mfgarchon.alg.numerical.fp_solvers.fp_fvm import FPFVMSolver
from mfgarchon.alg.numerical.fp_solvers.fp_semi_lagrangian_adjoint import FPSLSolver
from mfgarchon.geometry.boundary import neumann_bc, no_flux_bc

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.core.mfg_problem import MFGProblem

FAMILIES: dict[str, Callable[[MFGProblem], BaseFPSolver]] = {
    "fvm_upwind": lambda problem: FPFVMSolver(problem, reconstruction="upwind"),
    "fvm_muscl": FPFVMSolver,
    "sl": FPSLSolver,
}
LEVELS = (21, 41, 81)
NTS = {1: (10, 20, 40), 2: (20, 40, 80)}
CELLS = {name: replace(cell, levels=LEVELS) for name, cell in FDM_CELLS.items()}
CASES = [(family, name) for family in FAMILIES for name in sorted(CELLS)]
FVM_NO_FLUX = [(family, name) for family, name in CASES if family != "sl" and name.startswith("no_flux")]
WALL_MET = [case for case in CASES if case not in FVM_NO_FLUX]
NEUMANN_DIMS = (1, 2)
ROUTING = [(family, dim) for family in FAMILIES for dim in NEUMANN_DIMS]

#: Measured at cf7da4adb: per (family, cell), the L1 error at each level and the per-face max error at each level.
MEASURED: dict[tuple[str, str], tuple[tuple[float, ...], tuple[dict[str, float], ...]]] = {
    ("fvm_upwind", "no_flux_1d_minus"): (
        (2.3295e-02, 1.3253e-02, 7.0696e-03),
        (
            {"x_min": 3.7969e-01, "x_max": 2.7634e-02},
            {"x_min": 4.3567e-01, "x_max": 3.0054e-02},
            {"x_min": 4.6669e-01, "x_max": 3.1278e-02},
        ),
    ),
    ("fvm_upwind", "no_flux_1d_plus"): (
        (1.5774e-01, 8.8218e-02, 4.6635e-02),
        (
            {"x_min": 4.1667e-01, "x_max": 2.1007e00},
            {"x_min": 4.5696e-01, "x_max": 2.4190e00},
            {"x_min": 4.7811e-01, "x_max": 2.5895e00},
        ),
    ),
    ("fvm_upwind", "no_flux_2d_minus"): (
        (8.4029e-03, 4.9653e-03, 2.6938e-03),
        (
            {"x_min": 1.4707e-01, "x_max": 1.2649e-02, "y_min": 9.7657e-02, "y_max": 2.1033e-02, "corners": 3.3444e-01},
            {"x_min": 1.9535e-01, "x_max": 1.4554e-02, "y_min": 1.3875e-01, "y_max": 2.1670e-02, "corners": 3.8576e-01},
            {"x_min": 2.2251e-01, "x_max": 1.5461e-02, "y_min": 1.6272e-01, "y_max": 2.1662e-02, "corners": 4.1239e-01},
        ),
    ),
    ("fvm_upwind", "no_flux_2d_plus"): (
        (4.1054e-01, 2.4259e-01, 1.3161e-01),
        (
            {"x_min": 6.1797e-01, "x_max": 7.1852e00, "y_min": 1.0276e00, "y_max": 4.7712e00, "corners": 1.6340e01},
            {"x_min": 7.1105e-01, "x_max": 9.5441e00, "y_min": 1.0587e00, "y_max": 6.7787e00, "corners": 1.8847e01},
            {"x_min": 7.5536e-01, "x_max": 1.0871e01, "y_min": 1.0583e00, "y_max": 7.9499e00, "corners": 2.0148e01},
        ),
    ),
    ("fvm_upwind", "periodic_1d"): (
        (1.5085e-01, 7.6583e-02, 3.8632e-02),
        (
            {"seam": 6.2277e-02},
            {"seam": 3.5054e-02},
            {"seam": 1.8521e-02},
        ),
    ),
    ("fvm_upwind", "periodic_2d"): (
        (7.4414e-02, 3.7546e-02, 1.8868e-02),
        (
            {"seam": 1.2658e-01},
            {"seam": 6.4630e-02},
            {"seam": 3.2653e-02},
        ),
    ),
    ("fvm_muscl", "no_flux_1d_minus"): (
        (2.2484e-02, 1.2020e-02, 6.2298e-03),
        (
            {"x_min": 4.4037e-01, "x_max": 3.0389e-02},
            {"x_min": 4.7091e-01, "x_max": 3.1617e-02},
            {"x_min": 4.8370e-01, "x_max": 2.8554e-02},
        ),
    ),
    ("fvm_muscl", "no_flux_1d_plus"): (
        (1.3619e-01, 7.3391e-02, 3.7895e-02),
        (
            {"x_min": 3.8189e-01, "x_max": 2.3983e00},
            {"x_min": 4.1598e-01, "x_max": 2.5919e00},
            {"x_min": 4.3302e-01, "x_max": 2.6831e00},
        ),
    ),
    ("fvm_muscl", "no_flux_2d_minus"): (
        (7.6644e-03, 4.1891e-03, 2.1810e-03),
        (
            {"x_min": 2.0715e-01, "x_max": 1.5168e-02, "y_min": 1.4731e-01, "y_max": 2.2033e-02, "corners": 4.2023e-01},
            {"x_min": 2.3188e-01, "x_max": 1.6024e-02, "y_min": 1.7016e-01, "y_max": 2.2149e-02, "corners": 4.3357e-01},
            {"x_min": 2.4255e-01, "x_max": 1.6254e-02, "y_min": 1.8030e-01, "y_max": 2.1887e-02, "corners": 4.3752e-01},
        ),
    ),
    ("fvm_muscl", "no_flux_2d_plus"): (
        (3.7446e-01, 2.0466e-01, 1.0655e-01),
        (
            {"x_min": 7.4105e-01, "x_max": 1.0121e01, "y_min": 1.0765e00, "y_max": 7.1971e00, "corners": 2.0531e01},
            {"x_min": 7.8286e-01, "x_max": 1.1329e01, "y_min": 1.0821e00, "y_max": 8.3136e00, "corners": 2.1183e01},
            {"x_min": 7.9413e-01, "x_max": 1.1850e01, "y_min": 1.0693e00, "y_max": 8.8088e00, "corners": 2.1376e01},
        ),
    ),
    ("fvm_muscl", "periodic_1d"): (
        (1.7049e-01, 8.6976e-02, 4.3794e-02),
        (
            {"seam": 8.9961e-02},
            {"seam": 4.6983e-02},
            {"seam": 2.3877e-02},
        ),
    ),
    ("fvm_muscl", "periodic_2d"): (
        (8.5429e-02, 4.2868e-02, 2.1443e-02),
        (
            {"seam": 1.4721e-01},
            {"seam": 7.3883e-02},
            {"seam": 3.7030e-02},
        ),
    ),
    ("sl", "no_flux_1d_minus"): (
        (2.1829e-02, 1.1790e-02, 6.1018e-03),
        (
            {"x_min": 2.6818e-01, "x_max": 2.4527e-02},
            {"x_min": 2.6043e-01, "x_max": 2.2279e-02},
            {"x_min": 2.5556e-01, "x_max": 2.1263e-02},
        ),
    ),
    ("sl", "no_flux_1d_plus"): (
        (1.6091e-01, 7.7442e-02, 3.8276e-02),
        (
            {"x_min": 3.8270e-01, "x_max": 1.8076e00},
            {"x_min": 3.4678e-01, "x_max": 1.5935e00},
            {"x_min": 3.2944e-01, "x_max": 1.4881e00},
        ),
    ),
    ("sl", "no_flux_2d_minus"): (
        (8.6762e-03, 4.4090e-03, 2.1942e-03),
        (
            {"x_min": 1.9372e-01, "x_max": 1.3766e-02, "y_min": 1.6245e-01, "y_max": 1.4860e-02, "corners": 2.8989e-01},
            {"x_min": 1.8425e-01, "x_max": 1.1297e-02, "y_min": 1.6070e-01, "y_max": 1.2798e-02, "corners": 2.5330e-01},
            {"x_min": 1.7679e-01, "x_max": 1.0136e-02, "y_min": 1.5721e-01, "y_max": 1.2034e-02, "corners": 2.3231e-01},
        ),
    ),
    ("sl", "no_flux_2d_plus"): (
        (4.2389e-01, 2.1541e-01, 1.0720e-01),
        (
            {"x_min": 6.7254e-01, "x_max": 9.4644e00, "y_min": 7.2602e-01, "y_max": 7.9369e00, "corners": 1.4163e01},
            {"x_min": 5.5193e-01, "x_max": 9.0016e00, "y_min": 6.2529e-01, "y_max": 7.8514e00, "corners": 1.2375e01},
            {"x_min": 4.9523e-01, "x_max": 8.6374e00, "y_min": 5.8794e-01, "y_max": 7.6806e00, "corners": 1.1350e01},
        ),
    ),
    ("sl", "periodic_1d"): (
        (2.0674e-01, 1.0128e-01, 5.0047e-02),
        (
            {"seam": 2.9692e-02},
            {"seam": 1.1708e-02},
            {"seam": 5.0946e-03},
        ),
    ),
    ("sl", "periodic_2d"): (
        (8.4950e-02, 4.0581e-02, 1.9810e-02),
        (
            {"seam": 1.4380e-01},
            {"seam": 7.4322e-02},
            {"seam": 3.7443e-02},
        ),
    ),
}


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _ids(cases: list[tuple]) -> list[str]:
    return ["-".join(str(part) for part in case) for case in cases]


_CELLS_OWN = object()


def solve(family: str, name: str, level: int, bc: object = _CELLS_OWN) -> tuple[float, dict, np.ndarray]:
    """At ladder level ``level``: the L1 error at T under the problem's measure, the per-face max error, the density.
    ``bc`` replaces the cell's own, None being every axis periodic, as in `_problem`."""
    cell = CELLS[name]
    n, nt = LEVELS[level], NTS[cell.d][level]
    _, problem = _problem(cell.d, n, nt, cell.bc() if bc is _CELLS_OWN else bc)
    shape = (n,) * cell.d
    axes = np.meshgrid(*[np.linspace(0.0, 1.0, n)] * cell.d, indexing="ij")
    u = np.broadcast_to(np.asarray(cell.u(axes, cell.d), dtype=float), shape)

    def source(t: float, x: np.ndarray) -> np.ndarray:
        return np.asarray(cell.source(t, list(x), cell.d), dtype=float)

    m = np.asarray(
        FAMILIES[family](problem).solve_fp_system(
            cell.m(0.0, axes, cell.d),
            potential_field=np.broadcast_to(u, (nt + 1, *shape)).copy(),
            source_term=source,
            show_progress=False,
        )
    )[-1]
    error = m - cell.m(T, axes, cell.d)
    l1 = float(problem.spatial_measure().l1_norm(error[None])[0])
    return l1, _faces(np.abs(error), name.startswith("periodic")), m


def ladder(family: str, name: str) -> tuple[list[float], list[dict[str, float]]]:
    rows = [solve(family, name, level) for level in range(len(LEVELS))]
    return [row[0] for row in rows], [row[1] for row in rows]


def _faces_off(family: str, name: str) -> dict:
    """(level, face): (measured, recorded), for each face outside the level factor of its record."""
    _, faces = ladder(family, name)
    return {
        (n, face): (got[face], want)
        for n, got, recorded in zip(LEVELS, faces, MEASURED[(family, name)][1], strict=True)
        for face, want in recorded.items()
        if not want / LEVEL_FACTOR < got[face] < want * LEVEL_FACTOR
    }


def test_every_declared_bc_type_has_a_cell_in_both_dimensions():
    """No-flux and periodic by an oracle cell, Neumann by the no-flux cell plus the routing and refusal pins, in 1-D and
    2-D. A type added to either declaration without one fails here."""
    for dim in (1, 2):
        covered = {name.split(f"_{dim}d")[0] for name in CELLS if CELLS[name].d == dim}
        if dim in NEUMANN_DIMS:
            covered.add("neumann")
        for cls in (FPFVMSolver, FPSLSolver):
            # and a domain periodic on every axis, which the family accepts and the geometry declares (#3125)
            declared = {t.value for t in cls._SUPPORTED_BC_TYPES} | {"periodic"}
            assert declared == covered, (
                f"{cls.__name__} {dim}-D: declared {sorted(declared)}, covered {sorted(covered)}"
            )
    assert set(CASES) == set(MEASURED)


@pytest.mark.parametrize(("family", "name"), CASES, ids=_ids(CASES))
def test_an_exact_density_is_reproduced_at_its_rate_and_level(family: str, name: str):
    errors, _ = ladder(family, name)
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    lo, hi = CELLS[name].ratio
    assert all(lo < r < hi for r in ratios), (
        f"{family} {name}: L1 ratios {ratios} outside ({lo}, {hi}); errors {errors}"
    )
    for n, got, want in zip(LEVELS, errors, MEASURED[(family, name)][0], strict=True):
        assert want / LEVEL_FACTOR < got < want * LEVEL_FACTOR, (
            f"{family} {name}: the L1 error at n = {n} is {got:.4e}, outside a factor {LEVEL_FACTOR} of the recorded "
            f"{want:.4e}"
        )


@pytest.mark.parametrize(("family", "name"), WALL_MET, ids=_ids(WALL_MET))
def test_the_wall_or_seam_reading_is_at_its_record(family: str, name: str):
    off = _faces_off(family, name)
    assert not off, f"{family} {name}: (level, face): (measured, recorded) outside a factor {LEVEL_FACTOR}: {off}"


@pytest.mark.parametrize(("family", "name"), FVM_NO_FLUX, ids=_ids(FVM_NO_FLUX))
def test_fvm_no_flux_wall_carries_the_excess_3069_records(family: str, name: str):
    """A change detector, not an oracle part: the FVM wall node's excess, which does not refine along dt ~ h (#3069)."""
    _, faces = ladder(family, name)
    for n, got, recorded in zip(LEVELS, faces, MEASURED[(family, name)][1], strict=True):
        for face, want in recorded.items():
            assert want / LEVEL_FACTOR < got[face] < want * LEVEL_FACTOR, outside_band_message(
                f"{family} {name}, the {face} wall excess #3069 records",
                n,
                got[face],
                want,
                LEVEL_FACTOR,
                retire="If #3069's fix has landed, re-record these cases' L1 levels in MEASURED, which carry the excess "
                "too; move them to test_the_wall_or_seam_reading_is_at_its_record with every face re-recorded (this "
                "message names the first outside its band); delete this test; and replace the `-` part of each fp_fvm "
                "no_flux and neumann label in scripts/oracle_pins.txt with that test's targets.",
            )


@pytest.mark.parametrize(("family", "name"), CASES, ids=_ids(CASES))
def test_the_rival_condition_misses_the_record(family: str, name: str, monkeypatch):
    """At the coarsest level, under the rival condition:
    - a no-flux fixture gives an L1 error outside the level band around the record, measured at 4.7 to 18.7 times
      the cell's own;
    - a periodic fixture's sink drives the density negative behind a no-flux wall, and the mass-fabrication gate refuses
      the solve. That separates the two as well, since a solver that read periodic as no-flux would be refused on the
      cell itself."""
    d = CELLS[name].d
    if name.startswith("periodic"):
        with pytest.raises(ValueError, match="Clipping it to zero would fabricate"):
            solve(family, name, 0, bc=no_flux_bc(dimension=d))
        return
    # A periodic problem refuses this fixture's density, which has two values at the seam (#2336): the rival is the solve
    # under that refusal.
    for solver in (FPFVMSolver, FPSLSolver):
        monkeypatch.setattr(solver, "solve_fp_system", solver.solve_fp_system.__wrapped__)
    got = solve(family, name, 0, bc=None)[0]
    want = MEASURED[(family, name)][0][0]
    assert not want / LEVEL_FACTOR <= got <= want * LEVEL_FACTOR, (
        f"{family} {name}: under the rival condition the L1 error is {got:.4e}, inside the band around the recorded "
        f"{want:.4e}: the fixture no longer separates the two conditions"
    )


@pytest.mark.parametrize(("family", "dim"), ROUTING, ids=_ids(ROUTING))
def test_a_shared_neumann_zero_solves_as_no_flux(family: str, dim: int):
    """A shared NEUMANN(0) is the no-flux wall: the same density, bit for bit, at the no-flux fixture's coarsest level,
    whose drift points into x_max."""
    name = f"no_flux_{dim}d_plus"
    m_neumann = solve(family, name, 0, bc=neumann_bc(dimension=dim))[2]
    m_no_flux = solve(family, name, 0)[2]
    assert np.array_equal(m_neumann, m_no_flux), f"{family} {dim}-D: max diff {np.abs(m_neumann - m_no_flux).max():.3e}"


@pytest.mark.parametrize("cls", [FPFVMSolver, FPSLSolver], ids=["fvm", "sl"])
def test_a_shared_neumann_value_is_refused_naming_both_readings_2d(cls: type):
    _, problem = _problem(2, 11, 4, neumann_bc(dimension=2, value=0.7))
    with pytest.raises(NotImplementedError, match=SHARED_REFUSAL) as excinfo:
        cls(problem)
    message = str(excinfo.value)
    assert "du/dn = g" in message
    assert "a mass flux through the wall is not a Neumann condition" in message


@pytest.mark.parametrize("cls", [FPFVMSolver, FPSLSolver], ids=["fvm", "sl"])
def test_a_neumann_of_its_own_is_refused_2d(cls: type):
    """A NEUMANN handed to the solver means dm/dn = g, which it does not implement: refused, g = 0 included."""
    _, problem = _problem(2, 11, 4, no_flux_bc(dimension=2))
    with pytest.raises(NotImplementedError, match=OWN_REFUSAL):
        cls(problem, boundary_conditions=neumann_bc(dimension=2))
    cls(problem, boundary_conditions=no_flux_bc(dimension=2))
