"""`BlockIterator(adjoint_verify=True)` compares two operators, or refuses; it never silently passes (#2338).

At 24246a20 both the per-step check and `_generate_adjoint_report` asked the FP solver for a `_build_advection_matrix`
that no FP solver has ever defined -- the name exists only on `HJBFDMSolver` -- so `getattr` returned None and both
skipped, for every configuration including the default FDM pair. A diagnostic that is present and never runs reads as
"adjoint verified" to whoever enabled it, which is worse than not offering it.

What it compares now (user ruling, 2026-09-16): the FP solver's OWN advection operator against
`build_linearized_operator`, the exact Jacobian, which is the pairing that actually holds. The velocity-mode
`build_advection_matrix` the old code reached for does not: measured at 5d232f62 on the 41-point fixture below, its
relative error against the FP operator is 9.991e-01 under `engquist_osher` and 9.996e-01 under `rouy_tourin`, so no
tolerance separates a defect from the design there and wiring the check as written would have warned on correct code.

Oracle: #2313's own measurement, which this check exists to have caught. Over the interior window, relative error is
1.1e-16 under `engquist_osher` against 3.0e-02 under `rouy_tourin` (absolute max|A_fp - J^T| 2.8e-14 against 18.5),
either side of the 1e-10 tolerance the check already used.
"""

from __future__ import annotations

import logging
import warnings

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.alg.numerical.adjoint import diagnose_adjoint_error
from mfgarchon.alg.numerical.coupling.block_iterators import BlockIterator
from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc

_N = 41


def _bump(dimension: int):
    """Centred Gaussian, written per dimension because the IC signature is resolved by arity."""
    if dimension == 1:
        return lambda x: np.exp(-10 * (np.asarray(x[0]) - 0.5) ** 2)
    return lambda x: np.exp(-10 * ((np.asarray(x[0]) - 0.5) ** 2 + (np.asarray(x[1]) - 0.5) ** 2))


def _ripple(dimension: int):
    """Terminal condition with interior local maxima along every axis, where the two presets separate."""
    if dimension == 1:
        return lambda x: np.cos(4 * np.pi * np.asarray(x[0]))
    return lambda x: np.cos(4 * np.pi * np.asarray(x[0])) * np.cos(4 * np.pi * np.asarray(x[1]))


def _problem(
    n: int = _N, shape: tuple[int, ...] | None = None, periodic: bool = False, grid: TensorProductGrid | None = None
) -> MFGProblem:
    """No-flux fixture whose terminal condition has interior local maxima, where the presets separate. ``periodic``:
    the grid declares every axis periodic instead (#3125). ``grid``: this one, of ``shape``, instead."""
    points = list(shape) if shape is not None else [n]
    dimension = len(points)
    grid = grid or TensorProductGrid(
        bounds=[(0.0, 1.0)] * dimension,
        Nx_points=points,
        boundary_conditions=None if periodic else no_flux_bc(dimension=dimension),
        periodic_dims=tuple(range(dimension)) if periodic else None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(
            geometry=grid,
            Nt=8,
            T=0.4,
            volatility=0.05,
            components=MFGComponents(
                m_initial=_bump(dimension),
                u_terminal=_ripple(dimension),
                hamiltonian=SeparableHamiltonian(
                    control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
                ),
            ),
        )


@pytest.mark.parametrize(
    ("numerical_hamiltonian", "expect_mismatch"), [("engquist_osher", False), ("rouy_tourin", True)]
)
def test_the_check_runs_and_reports_which_pairing_is_adjoint(numerical_hamiltonian, expect_mismatch, caplog):
    """The pin #2338 is about: the comparison happens, and it separates an adjoint pairing from a non-adjoint one.

    `adjoint_rows_compared` is the positive control. Without it a run that skipped every comparison is indistinguishable
    from one that made them all and found nothing -- which is precisely the state this issue reports, and a
    `mismatch_count` of 0 is what it looked like.
    """
    problem = _problem()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iterator = BlockIterator(
            problem,
            HJBFDMSolver(problem, numerical_hamiltonian=numerical_hamiltonian),
            FPFDMSolver(problem),
            adjoint_verify=True,
            adjoint_mode="jacobian_transpose",
        )
        with caplog.at_level(logging.WARNING, logger="mfgarchon.alg.numerical.coupling.block_iterators"):
            result = iterator.solve(max_iterations=2, tolerance=1e-6)

    metadata = result.metadata
    assert metadata["adjoint_rows_compared"] == _N - 2, "the check did not compare the interior rows"
    if expect_mismatch:
        assert metadata["adjoint_mismatch_count"] > 0
        assert metadata["adjoint_max_rel_error"] > 1e-3
        assert any("Adjoint mismatch at step" in message for message in caplog.messages), (
            "the mismatch was counted but never reported, which is the failure mode of #2338 one level in"
        )
    else:
        assert metadata["adjoint_mismatch_count"] == 0
        assert metadata["adjoint_max_rel_error"] < 1e-10


def test_it_refuses_an_fp_solver_that_cannot_supply_an_operator():
    """A solver can satisfy the strict-adjoint protocol and still have no matrix to compare (#2338).

    `WeakFormFPSolver` is the in-tree case: it defines `solve_fp_step_adjoint_mode`, so
    the construction gate's `AdjointCapableFPSolver` admits it, and it assembles no advection operator. The stand-in below is that shape
    with none of its construction cost. Skipping here is what the issue reports; refusing is the user ruling of
    2026-09-16.
    """
    problem = _problem(n=11)

    class OperatorlessFPSolver(FPFDMSolver):
        """Passes the strict-adjoint protocol check, supplies no operator."""

        build_advection_operator = None  # type: ignore[assignment]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iterator = BlockIterator(
            problem,
            HJBFDMSolver(problem),
            OperatorlessFPSolver(problem),
            adjoint_verify=True,
            adjoint_mode="jacobian_transpose",
        )
        with pytest.raises(NotImplementedError, match=r"adjoint_verify=True.*build_advection_operator.*2338"):
            iterator.solve(max_iterations=1, tolerance=1e-6)


def test_it_refuses_verification_in_a_mode_that_builds_no_adjoint_coupling():
    """`adjoint_mode='off'` is the default, so `adjoint_verify=True` alone used to promise a check and run none."""
    problem = _problem(n=11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=r"adjoint_verify=True requires adjoint_mode.*2338"):
            BlockIterator(problem, HJBFDMSolver(problem), FPFDMSolver(problem), adjoint_verify=True)


def test_the_operator_is_the_scheme_the_solver_is_configured_with():
    """`build_advection_operator` must read `self.advection_scheme`, not a hardcoded one.

    Otherwise the check verifies a discretisation the FP solve does not use, and it would pass while the configured
    scheme disagreed -- a green check for the wrong operator.
    """
    problem = _problem()
    x = np.asarray(problem.geometry.coordinates[0])
    u = np.cos(4 * np.pi * x) + 0.1 * x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        upwind = FPFDMSolver(problem, advection_scheme="divergence_upwind").build_advection_operator(u)
        centered = FPFDMSolver(problem, advection_scheme="divergence_centered").build_advection_operator(u)
    separation = float(np.abs((upwind - centered).toarray()).max())
    assert separation > 1.0, f"the two schemes build the same operator ({separation:.3e}); the scheme is not read"


def _verified_run(problem: MFGProblem, numerical_hamiltonian: str, adjoint_mode: str = "jacobian_transpose", sweeps=2):
    """Solve with the check armed and hand back the metadata it filled."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iterator = BlockIterator(
            problem,
            HJBFDMSolver(problem, numerical_hamiltonian=numerical_hamiltonian),
            FPFDMSolver(problem),
            adjoint_verify=True,
            adjoint_mode=adjoint_mode,
        )
        return iterator.solve(max_iterations=sweeps, tolerance=1e-6).metadata


def test_the_report_agrees_with_the_check_it_ships_beside():
    """The report was the check's false alarm (review of #2344, blocker 1).

    `_generate_adjoint_report` had never run before #2338 -- it skipped on the same missing method -- and wiring it
    live without the interior window made its FIRST output on a correct pair `severity=HIGH, source=BOUNDARY,
    total=1.866e-01`, recommending the user go and fix their boundary conditions, while the per-step check beside it
    reported 0 mismatches at 1.28e-16. The whole residual sat at (interior row, wall column), where
    `build_linearized_operator` zeroes by design (#1564) and the FP operator has real outflow.

    Two things are pinned here: that the report exists at all, and that it agrees with the check. Returning None, and
    restoring the transpose that `diagnose_adjoint_error` already applies, each survived the whole suite before this.
    """
    metadata = _verified_run(_problem(), "engquist_osher")
    report = metadata["adjoint_report"]
    assert report is not None, "the report skipped; before #2338 that was its only behaviour"
    assert metadata["adjoint_mismatch_count"] == 0, "fixture no longer adjoint; the rest of this test says nothing"
    assert report.total_error < 1e-10, (
        f"the report says {report.total_error:.3e} on a pair the check calls adjoint to 1e-16 "
        f"(severity {report.severity}, source {report.error_source})"
    )


def test_the_report_still_sees_a_pair_that_is_not_adjoint():
    """The other side of the pin above: a windowed report must not be a silent one."""
    metadata = _verified_run(_problem(), "rouy_tourin")
    report = metadata["adjoint_report"]
    assert report is not None
    assert metadata["adjoint_mismatch_count"] > 0
    assert report.total_error > 1e-3, f"the report is blind to a pair the check rejects ({report.total_error:.3e})"


@pytest.mark.parametrize("mode", ["transpose", "auto"])
def test_the_removed_adjoint_modes_are_refused_with_the_modes_that_remain(mode):
    """`transpose` and `auto` built the FP operator from `build_advection_matrix`, whose transpose is not the HJB
    linearisation's (on `_problem(n=40)` under `engquist_osher`, the first sweep's U, interior window: up to 245
    against 2.8e-14). They are removed: each is refused as an unknown mode, with the modes that remain. The mode
    that transposes is the one `_verified_run` above executes; under `engquist_osher`, the default, it reports no
    mismatch.

    This replaces a pin that the check ran in every adjoint mode, which with one non-`off` mode left has nothing
    to separate."""
    problem = _problem()
    with pytest.raises(ValueError, match=rf"adjoint_mode must be one of \('off', 'jacobian_transpose'\), got '{mode}'"):
        BlockIterator(problem, HJBFDMSolver(problem), FPFDMSolver(problem), adjoint_mode=mode)


def test_the_window_is_the_grid_it_is_given():
    """`adjoint_rows_compared` pinned on one 1-D fixture leaves a hardcoded 39 indistinguishable from the real count."""
    metadata = _verified_run(_problem(shape=(11, 11)), "engquist_osher", sweeps=1)
    assert metadata["adjoint_rows_compared"] == 9 * 9
    assert metadata["adjoint_mismatch_count"] == 0


def test_it_refuses_a_grid_with_no_interior():
    """An empty window would compare nothing and pass, which is the shape of #2338 itself."""
    problem = _problem(n=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iterator = BlockIterator(
            problem,
            HJBFDMSolver(problem),
            FPFDMSolver(problem),
            adjoint_verify=True,
            adjoint_mode="jacobian_transpose",
        )
        with pytest.raises(ValueError, match=r"no\s+interior node|interior node"):
            iterator.solve(max_iterations=1, tolerance=1e-6)


def test_it_refuses_an_hjb_solver_that_builds_no_linearised_operator():
    """`BaseHJBSolver` declares no `build_linearized_operator` and only `HJBFDMSolver` defines one, so every call
    site reached through the base class would have raised `AttributeError` mid-solve (review of #2344 found this
    through the mypy scope ratchet). The refusal comes at construction: the gate asks `LinearizedOperatorCapable`,
    the capability `"jacobian_transpose"` uses, where it used to ask for `build_advection_matrix` and let this solver
    through to fail at the first step (#2594).
    """
    problem = _problem(n=11)

    class OperatorlessHJBSolver(HJBFDMSolver):
        """Satisfies nothing that `LinearizedOperatorCapable` asks for."""

        build_linearized_operator = None  # type: ignore[assignment]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hjb, fp = OperatorlessHJBSolver(problem), FPFDMSolver(problem)
        with pytest.raises(NotImplementedError, match=r"needs the linearised HJB operator.*LinearizedOperatorCapable"):
            BlockIterator(problem, hjb, fp, adjoint_verify=True, adjoint_mode="jacobian_transpose")


def test_an_hjb_solver_without_the_removed_modes_matrix_is_admitted():
    """`build_advection_matrix` was consumed only by the removed `"transpose"` and `"auto"`, so an HJB solver that
    builds the linearisation and not that matrix runs `"jacobian_transpose"` (#2594). The construction gate used to
    refuse it, through the deprecated `validate_adjoint_capability`."""
    problem = _problem(n=11)

    class LinearisationOnlyHJBSolver(HJBFDMSolver):
        """Satisfies `LinearizedOperatorCapable` and not the removed modes' protocol."""

        build_advection_matrix = None  # type: ignore[assignment]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iterator = BlockIterator(
            problem,
            LinearisationOnlyHJBSolver(problem),
            FPFDMSolver(problem),
            adjoint_verify=True,
            adjoint_mode="jacobian_transpose",
        )
        result = iterator.solve(max_iterations=1, tolerance=1e-6)
    assert result.metadata["adjoint_rows_compared"] == 11 - 2


def test_it_refuses_an_fp_solver_with_no_adjoint_step_at_construction():
    """The gate's FP half: `"jacobian_transpose"` steps the FP through `solve_fp_step_adjoint_mode`."""
    problem = _problem(n=11)

    class StepLessFPSolver(FPFDMSolver):
        """Satisfies nothing that `AdjointCapableFPSolver` asks for."""

        solve_fp_step_adjoint_mode = None  # type: ignore[assignment]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hjb, fp = HJBFDMSolver(problem), StepLessFPSolver(problem)
        with pytest.raises(NotImplementedError, match=r"needs the FP's adjoint step.*AdjointCapableFPSolver"):
            BlockIterator(problem, hjb, fp, adjoint_mode="jacobian_transpose")


def test_the_operator_follows_the_solvers_resolved_boundary_conditions():
    """The operator's wall rows must be the ones the solve assembles (#2338).

    A periodic wall dispatches through the interior stencil, so on a grid that declares x periodic (#3125) the
    operator fills its wall rows and they wrap; on a no-flux grid it leaves them to the boundary handlers. Assembled
    as if no-flux, the check would compare the right HJB operator against the wrong FP one and report a defect that
    is its own, silently.
    """
    problem = _problem(n=11)
    x = np.asarray(problem.geometry.coordinates[0])
    u = np.cos(4 * np.pi * x) + 0.1 * x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_configured = FPFDMSolver(_problem(n=11, periodic=True))
        as_default = FPFDMSolver(problem)
        periodic_rows = as_configured.build_advection_operator(u).toarray()
        no_flux_rows = as_default.build_advection_operator(u).toarray()

    filled = lambda matrix: int(np.count_nonzero(np.abs(matrix).sum(axis=1)))  # noqa: E731
    assert filled(periodic_rows) == 11, (
        f"the periodic solver filled {filled(periodic_rows)} of 11 rows; a periodic wall dispatches through the "
        f"interior stencil, so assembling it as a no-flux wall leaves it empty"
    )
    assert filled(no_flux_rows) == 9, "the no-flux default should leave its two wall rows to the boundary handlers"
    # The row COUNT alone is a proxy: the review of #2344 kept it at 11/11 while changing the operator's contents by
    # 70.1, by stripping the #1822 periodic layout. So also require the wall row to WRAP. It takes
    # a state whose faces all flow the same way: under the cosine above, node 0 is a discrete maximum, both faces
    # flow outward, the upwind cell for each is node 0 itself, and the row is correctly diagonal. A ramp makes every
    # face flow one way, so row 0 must reach the far side -- column 9, since the endpoint-inclusive layout (#1822)
    # makes node 10 the seam's duplicate of node 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ramp = as_configured.build_advection_operator(x.copy()).toarray()
    wrapped = list(np.flatnonzero(ramp[0]))
    assert 9 in wrapped, f"wall row 0 touches columns {wrapped} on a ramp; a periodic wall must cross the seam"


def test_the_hjb_matrices_refuse_a_periodic_geometry():
    """`build_linearized_operator` assembles every boundary row as a no-flux wall's (#1564), so on an axis the
    geometry declares periodic its transpose would move the density as if the seam were a wall, with no error. The
    BC of a torus has no segment for the operator's BC gate to refuse, so it is refused from the geometry (#3125).
    `build_advection_matrix` has no entry across the seam either (#2911).
    """
    walls = [BCSegment(name=face, bc_type=BCType.NO_FLUX, boundary=face) for face in ("x_min", "x_max")]
    cylinder = TensorProductGrid(
        bounds=[(0.0, 1.0)] * 2,
        Nx_points=[21, 11],
        boundary_conditions=BoundaryConditions(segments=walls, dimension=2),
        periodic_dims=(1,),
    )
    for grid, axes in ((None, r"\[0, 1\]"), (cylinder, r"\[1\]")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver = HJBFDMSolver(_problem(shape=(21, 11), periodic=True, grid=grid))
        with pytest.raises(NotImplementedError, match="periodic"):
            solver.build_linearized_operator(np.zeros((21, 11)), np.ones((21, 11)))
        with pytest.raises(NotImplementedError, match=f"build_advection_matrix: .* axes {axes} periodic"):
            solver.build_advection_matrix(np.zeros((21, 11)))
    # A difference at a node on the seam alone, column 0 half-way up x: the report has no boundary to blame it on.
    fp, seam = np.zeros((231, 231)), 10 * 11
    fp[seam, seam] = 1.0
    for names in (None, ["y_min", "y_max", "x_min", "x_max"]):
        report = diagnose_adjoint_error(np.zeros((231, 231)), fp, geometry=cylinder, boundary_names=names)
        assert report.boundary_error == 0.0
        assert sorted(face.name for face in report.boundary_details) == ["x_max", "x_min"]
