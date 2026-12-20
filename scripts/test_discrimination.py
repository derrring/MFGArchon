#!/usr/bin/env python3
"""Measure which tests discriminate, by mutating load-bearing conventions.

#1714 measured 47 of 85 tests in one campaign as guard-echo, and #1715 found two
agreement tests that passed under a 2x diffusion error. Both were established by
mutation, not by reading. This generalises that: perturb each convention the library
single-sources, run the suite, and record which tests notice.

A test killed by no mutation is not necessarily worthless -- it may guard a surface
none of these conventions reach. It is a test whose discrimination on the load-bearing
paths is **unmeasured**, which is the population #1701 asks for.

Why not select the population by name. Counting `*_agree` / `*_matches` / `*_equals`
gives 51, 114 or 156 depending on the pattern, and the name has no reliable relation to
whether the test compares two paths. Behaviour under mutation does.

TWO TRAPS, both live in this repo, both handled here:

- **#1677 -- an editable install pins imports to the main checkout.** Mutating a copy
  or a worktree and running pytest there can leave the *original* module imported, so
  every mutation reports zero kills and reads as "nothing discriminates". This script
  mutates the main checkout in place, restores each file from the text it read before
  writing (held in memory, under try/finally), and refuses to start with modified
  tracked files. It also asserts at run time that the imported `mfgarchon` is the tree
  it mutated. SIGINT is safe -- the original text is captured before the write and
  restored by the outer finally. SIGKILL is not: recover with `git checkout --`, which
  the dirty-tree guard forces before a re-run.
- **A mutation that kills nothing is ambiguous.** Either every test is blind to that
  convention, or the mutation never executed. Each mutation therefore carries `verify`:
  an expression run against the mutated tree that is true only if the perturbation is
  observably live. Three outcomes, not two:

      live + kills > 0   the kills are data
      live + kills == 0  UNCOVERED -- no test exercises this convention. A finding.
      not live           INEFFECTIVE -- a harness fault. Its zeros mean nothing.

  The control has to sit on the thing in doubt. An earlier version pinned each mutation
  to "a named test that must die", which conflated a wrong guess about the test's path
  with a genuinely untested convention: four mutations killing 113, 17, 5 and 5 tests
  were all reported INEFFECTIVE because the test *file* had been guessed wrong, while
  the one mutation that genuinely killed nothing looked identical to them.

Usage:
    python scripts/test_discrimination.py                  # all mutations
    python scripts/test_discrimination.py --only diffusion_scalar_2x
    python scripts/test_discrimination.py --paths tests/unit --json out.json
    python scripts/test_discrimination.py --shard 2/5      # the weekly workflow's slices (#2389)

Recording the matrix and the baseline. Re-record them in a PR of their own, monthly (`discrimination.yml`'s header)
and when a mutation is added; admitting a test re-runs nothing. Run the sweep in a detached worktree:

    git worktree add --detach /tmp/wt-discrim <sha> && cd /tmp/wt-discrim
    J=scripts/discrimination_killmatrix.json B=scripts/discrimination_baseline.json
    PYTHONPATH=/tmp/wt-discrim "$MFG_PYTHON" scripts/test_discrimination.py --json $J --write-baseline $B

- Bind PYTHONPATH. `python scripts/...` puts the script's directory on `sys.path`, never the working directory, so
  without it the import falls through to the editable install in the main checkout and every kill reads zero
  (#1677). `_assert_import_is_the_mutated_tree` then confirms the tree rather than you assuming it.
- Its cost is a property of the recorded matrix, in minutes:
      "$MFG_PYTHON" -c "import json; d = json.load(open('scripts/discrimination_killmatrix.json')); print((d['baseline_seconds'] + sum(m['seconds'] for m in d['mutations'].values())) / 60)"
- Before recording, compare the kill lists with the latest `kill-matrix-shard-*` artifacts of `discrimination.yml`
  (kept 90 days), and remove by script any pair the runner cannot fire: `$MFG_PYTHON` holds backends the runner
  does not install.
- Write both files from the one run: `--write-baseline` alone leaves the matrix at the old run.
- Then, from the main checkout, copy both back and remove the worktree, which the written files leave dirty:
      cp /tmp/wt-discrim/$J scripts/ && cp /tmp/wt-discrim/$B scripts/ && git worktree remove --force /tmp/wt-discrim && git worktree prune
  `--force` deletes the only copy of a long measurement, so the `&&` chain keeps a failed `cp` from reaching it.
  `cp` clobbers silently: read `git status` afterwards.
- One writer: the two files are one pair from one run, `git status` shows no sign of another checkout mid-sweep, and
  a second session writing them wins silently.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# The CI marker set. ONE owner, read by scripts/local_ci.sh and by this script, so that a kill
# here means a kill there. It was two byte-identical string literals bound by a comment until
# #1909, and a comment is not a mechanism: diverging them silently measures kill counts against a
# different population than the gate runs, and nothing reports it.
MARKERS = (REPO / "scripts" / "ci_markers.txt").read_text().strip()

# The instrument must not be inside its own population.
#
# `tests/unit/test_discrimination_ratchet.py` asserts that each mutation's literal
# source anchor matches exactly once. Under a mutation it does not -- that is the whole
# point of the anchor test -- so it fails under EVERY mutation and adds exactly +1 to
# every kill count. Measured: 129/34/19/5/5/0 became 130/35/20/6/6/1.
#
# The +1 on the last one is the damage. `bc_default_reads_as_reflect` is UNCOVERED at 0,
# and a self-referential +1 reads as "one test now covers it" -- the instrument erasing
# the finding it exists to produce, while every other count moves just enough to look
# like a real improvement rather than an artifact.
SELF_TESTS = "tests/unit/test_discrimination_ratchet.py"

# The population #1715 asks about, as a regex over pytest node ids. Owned here and
# emitted into the kill matrix, because a claim of the form "193 of 308 are inert" is
# unrecoverable without it -- and hand-adding it to the JSON does not survive the next
# --json, which is how it was lost once already.
AGREEMENT_SHAPED = r"::[^:]*?(_agree|_agrees|_matches|_equals|_single_source|_identical|_consistent)"


@dataclass
class Mutation:
    """A single-site perturbation of a convention the library single-sources."""

    name: str
    path: str
    old: str
    new: str
    owner: str  # what convention this is, and the issue that made it single-source
    verify: str  # expression, true ONLY under the mutation -- the positive control


MUTATIONS: list[Mutation] = [
    Mutation(
        name="diffusion_scalar_2x",
        path="mfgarchon/utils/numerical/volatility.py",
        old="        return 0.5 * float(arr) ** 2  # scalar isotropic: unambiguous, kind not needed",
        new="        return float(arr) ** 2  # MUTATED: 2x diffusion",
        owner="D = sigma^2/2 for scalar sigma (#811)",
        verify="diffusion_from_volatility(2.0) == 4.0",
    ),
    Mutation(
        name="diffusion_field_2x",
        path="mfgarchon/utils/numerical/volatility.py",
        old='    if kind == "field":\n        return 0.5 * arr**2',
        new='    if kind == "field":\n        return arr**2  # MUTATED: 2x diffusion',
        owner="D = sigma^2/2 elementwise for a volatility field (#811)",
        verify="float(diffusion_from_volatility(np.array([2.0]), kind='field')[0]) == 4.0",
    ),
    Mutation(
        name="drift_coefficient_2x",
        path="mfgarchon/utils/pde_coefficients.py",
        old="        return 1.0 / h_class.control_cost.lambda_",
        new="        return 2.0 / h_class.control_cost.lambda_  # MUTATED",
        owner="FP drift c = 1/control_cost (#1420 / G-017)",
        verify="fp_drift_coefficient(_stub_problem(control_cost=2.0)) == 1.0",
    ),
    Mutation(
        name="optimal_control_sign",
        path="mfgarchon/core/hamiltonian.py",
        # The anchor lost its `self.sign` factor when #2373 removed OptimizationSense: the
        # library is minimisation-only, the factor was the constant +1, and `-sign * p` became
        # `-p`. The mutation is the same one -- flip the sign of alpha* -- and its 42 killers are
        # unaffected, because what they detect is the returned control's direction, not the
        # expression that produces it.
        old="        return -p / self._lambda",
        new="        return p / self._lambda  # MUTATED: sign flipped",
        owner="QuadraticControlCost alpha* = -p/lambda (#1649, #2373)",
        verify="float(QuadraticControlCost(control_cost=1.0).optimal_control(np.array([1.0]))[0]) > 0",
    ),
    Mutation(
        name="bc_noflux_reads_as_clamp",
        path="mfgarchon/geometry/boundary/bc_utils.py",
        old='        "neumann": "reflect",  # mirror at the boundary\n        "no_flux": "reflect",\n        "robin": "reflect",',
        new='        "neumann": "clamp",  # MUTATED\n        "no_flux": "clamp",\n        "robin": "clamp",',
        owner="no_flux/neumann/robin -> reflect (#1698)",
        verify="bc_type_to_geometric_operation('no_flux') == 'clamp'",
    ),
    Mutation(
        name="bc_default_reads_as_reflect",
        path="mfgarchon/geometry/boundary/bc_utils.py",
        old='    if bc_type is None:\n        return "clamp"  # Default: absorbing',
        new='    if bc_type is None:\n        return "reflect"  # MUTATED',
        owner="absent BC defaults to clamp/absorbing (#1698)",
        verify="bc_type_to_geometric_operation(None) == 'reflect'",
    ),
    Mutation(
        name="ghost_spacing_ignored",
        path="mfgarchon/geometry/boundary/applicator_fdm.py",
        old="            self._grid_spacing = values",
        new="            self._grid_spacing = None  # MUTATED: explicit spacing dropped",
        owner="the ghost buffer uses the caller's spacing, not dx = 1.0 (#1904)",
        verify="_neumann_ghost_or_refusal() == 'refused'",
    ),
    Mutation(
        name="grid_spacing_uses_point_count",
        path="mfgarchon/geometry/grids/tensor_grid.py",
        old="                (bounds[i][1] - bounds[i][0]) / (self._Nx_points[i] - 1) if self._Nx_points[i] > 1 else 0.0",
        new="                (bounds[i][1] - bounds[i][0]) / self._Nx_points[i] if self._Nx_points[i] > 1 else 0.0  # MUTATED: L/n instead of L/(n-1)",
        owner='uniform grid spacing is L/(node count - 1), not L/(node count) -- the L/n vs L/(n-1) convention. `self.spacing` is the single owner: get_grid_spacing() returns it verbatim, get_spacing() indexes it, legacy_1d_attrs["Dx"] reads it, cell volume ',
        verify="TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1)).get_grid_spacing()[0] == 1.0 / 11",
    ),
    Mutation(
        name="grid_interval_count_reads_as_points",
        path="mfgarchon/geometry/grids/tensor_grid.py",
        old="            self._Nx_points: list[int] = [n + 1 for n in Nx]",
        new="            self._Nx_points: list[int] = [n for n in Nx]  # MUTATED: Nx read as node count, not interval count",
        owner='`Nx` names the INTERVAL count, so node count = Nx + 1 -- the #1889 interval-vs-node ambiguity at the grid\'s own entry point. Stated in the constructor docstring at tensor_grid.py:181-182: "- Nx (intervals): Nx_points = Nx + 1" / "- Nx_points (points): Nx = Nx_points - 1". Line 220-221 normalises a s',
        verify="TensorProductGrid(bounds=[(0.0, 1.0)], Nx=[10], boundary_conditions=no_flux_bc(dimension=1)).Nx_points == [10]",
    ),
    Mutation(
        name="periodic_endpoint_convention_inverted",
        path="mfgarchon/geometry/grids/tensor_grid.py",
        old="        if abs(coords[-1] - hi) > 0.5 * abs(coords[-1] - coords[-2]):\n            return PeriodicGridConvention.ENDPOINT_EXCLUSIVE\n        return PeriodicGridConvention.ENDPOINT_INCLUSIVE",
        new="        if abs(coords[-1] - hi) > 0.5 * abs(coords[-1] - coords[-2]):  # MUTATED: verdicts swapped\n            return PeriodicGridConvention.ENDPOINT_INCLUSIVE\n        return PeriodicGridConvention.ENDPOINT_EXCLUSIVE",
        owner='where the last node sits, MEASURED from the coordinates the grid built (#1822). `_axis_convention` is the single owner: `periodic_convention` calls it (tensor_grid.py:354), and so do `bind_periodic_convention` and `periodic_axis_spans`, the layout owner (#2910). The property docstring states why it is derived rather than asserted: "Derive',
        verify="TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1)).periodic_convention is PeriodicGridConvention.ENDPOINT_EXCLUSIVE",
    ),
    Mutation(
        name="quadrature_wall_node_counting_measure",
        path="mfgarchon/utils/numerical/quadrature.py",
        old="    w[0] = (x[1] - x[0]) / 2.0\n    w[-1] = (x[-1] - x[-2]) / 2.0",
        new="    w[0] = x[1] - x[0]  # MUTATED: wall node owns a full cell (counting measure)\n    w[-1] = x[-1] - x[-2]",
        owner=(
            "The measure on a node-centred grid is the TRAPEZOID: `TensorProductGrid` is "
            "endpoint-inclusive, so the wall lies ON the end node and that node owns half a cell. "
            "Those weights are also the control volumes the conservative FP schemes telescope "
            "against, which is why this is one convention and not two (#2145). Sole owner: "
            "`mfgarchon/utils/numerical/quadrature.py`, reached by `TensorProductGrid.integrate`, "
            "`mass_drift`, the FV advection kernel and the FDM wall rows. "
            "SUPERSEDES `m_initial_1d_counting_measure`, which mutated the constructor's "
            "normalisation dispatch -- #1887 removed that rescale (the library validates the "
            "initial mass and does not change it), so that anchor no longer exists. The convention "
            "it defended survived and moved here; the mutation follows it."
        ),
        verify="abs(quadrature_weights_1d(np.linspace(0.0, 1.0, 5))[0] - 0.25) < 1e-12",
    ),
    Mutation(
        name="mass_drift_reported_as_deviation_from_one",
        path="mfgarchon/alg/numerical/coupling/coupled_result.py",
        old="    return float(np.max(np.abs(mass / float(mass[0]) - 1.0)))",
        new="    return float(np.max(np.abs(mass - 1.0)))  # MUTATED: deviation from 1, not drift from the initial mass",
        owner=(
            "`SolverResult.mass_conservation_error` is DRIFT from the initial mass, "
            "`|mass(t)/mass(0) - 1|`, not deviation from 1 (#1672). Sole owner: `coupled_result`'s "
            "`_drift`, which every coupled route's result reads (#2997 stage 1c). "
            "The convention is not decorative: #1887 stopped the constructor rescaling `m_initial`, "
            "so `mass(0)` is whatever the caller handed in and the two expressions are different "
            "numbers. A target of 1 is not a property of the Fokker-Planck equation -- it conserves "
            "whatever it started with -- so measuring against 1 reports a caller's modelling "
            "decision as a solver defect. "
            "REINSTATED HERE from the hand-off note on `fix/2145-the-mass-is-the-trapezoid`, where "
            "this mutation is INEFFECTIVE by construction: that branch normalises `m_initial`, so "
            "`mass(0) == 1` on every path reaching the iterator and no test can separate the two "
            "expressions. The hand-off named a merge conflict as its forcing function; splitting "
            "#1887 onto its own branch removed the conflict and the re-add dropped silently, which "
            "is the outcome that note predicted by name. Independent review of PR #2174 caught it."
        ),
        verify=(
            "MFGProblem(geometry=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], "
            "boundary_conditions=no_flux_bc(dimension=1)), Nt=4, T=0.2, volatility=0.5, "
            "components=MFGComponents(m_initial=lambda x: np.exp(-50.0 * (x[0] - 0.5) ** 2), "
            "u_terminal=lambda x: 0.0, hamiltonian=SeparableHamiltonian("
            "control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, "
            "coupling_dm=lambda m: 1.0))).solve(scheme=NumericalScheme.FDM_UPWIND, max_iterations=2, "
            "verbose=False).mass_conservation_error > 0.1"
        ),
    ),
    # NOT used as the anchor, because its reachability is unestablished: the constructor's
    # `uniform-cell` / `point-average` fallbacks normalise `sum(m)*dx` (or `sum(m)/N`) to 1 while
    # `fixed_point_iterator` measures through `geometry.integrate`, so a geometry with a spacing but
    # no `integrate` reports a mass that is not the one the constructor validated. That mismatch is
    # tracked separately; it is not part of this mutation's anchor.
    Mutation(
        name="particle_mass_counting_measure",
        path="mfgarchon/alg/numerical/fp_solvers/fp_particle.py",
        old="        mass = float(integrate_on_weights(arr, w))",
        new="        mass = float(arr.sum())  # MUTATED: weights dropped, mass measured with the counting measure",
        owner=(
            "The particle FP step measures a slice's mass on the GEOMETRY'S OWN measure, not the "
            "counting measure and not `sum(m) * dx` -- the rectangle rule is not the mass on an "
            "endpoint-inclusive grid (#2145). Sole owner: `FPParticleSolver._measure`, reached by "
            "`_to_caller_mass`, which is the only thing that decides what a reconstructed slice's "
            "mass is. "
            "RETARGETED from `_compute_total_mass`, which #2181 deleted: that helper measured "
            "`sum(density) * dV` and the KDE normalisation divided by it so the density integrated "
            "to 1. Both halves of that sentence stopped being true -- the measure is now the "
            "geometry's, and the target is the caller's mass rather than 1 -- but the convention it "
            "defended survived and moved here, so the mutation follows it."
        ),
        verify=("abs(_measure_probe() - 21.0) < 1e-9"),
    ),
    Mutation(
        name="picard_criterion_reads_as_or",
        path="mfgarchon/alg/numerical/coupling/fixed_point_utils.py",
        old="    if max_rel_err < tol_picard and absolute_met:",
        new="    if max_rel_err < tol_picard or absolute_met:  # MUTATED: conjunction -> disjunction",
        owner="The outer coupling tolerance bounds the RELATIVE L2 change, and an absolute bound applies only when `absolute_tolerance` is given -- then BOTH must hold (CONVENTIONS.md section 9, #2555). Owner: check_convergence_criteria in fixed_point_utils.py, read by all six coupling iterators. RETARGETED from the unconditional relative-AND-absolute criterion #2555 retired: with no absolute tolerance the disjunction accepts any relative change.",
        verify="check_convergence_criteria(1.0, 1.0, 1e-9, 1e-9, 1e-6)[0]",
    ),
    Mutation(
        name="newton_residual_grid_scaling_dropped",
        path="mfgarchon/alg/numerical/hjb_solvers/base_hjb.py",
        old="    return float(measure.l2(residual))",
        new="    return float(np.linalg.norm(residual))  # MUTATED: the measure's weights dropped",
        owner="The inner HJB stop's residual is the problem's measure's L2 norm, sqrt(sum_i w_i F_i^2), over every row (#1885). Owner: hjb_residual_norm in base_hjb.py, which every inner HJB stop compares with hjb_step_threshold. RETARGETED from ||F||_2 * sqrt(dx), the norm #1885 replaced: without the weights the residual grows with the node count and is compared with a bound in the measure.",
        verify='hjb_residual_norm(np.array([1.0, 0.0]), SpatialMeasure(np.array([0.25, 0.25]), "probe")) == 1.0',
    ),
    Mutation(
        name="rouy_tourin_branch_swap",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        return xp.where(backward_branch, backward_part, forward_part)",
        new="        return xp.where(backward_branch, forward_part, backward_part)  # MUTATED: Rouy-Tourin branches swapped",
        owner="Rouy-Tourin upwind takes the clamped BACKWARD part max(backward, 0) where it dominates the clamped forward part min(forward, 0) in magnitude -- the `rouy_tourin` preset of `upwind_momentum`, the one owner of the HJB upwind momentum (#2308, #2313), consumed by the HJB residual and Jacobian when that preset is selected, by GradientOperator(scheme='upwind') and by PDE reinitialisation (of phi or -phi by sign(phi0), #2310); transport upwinds by the velocity instead since #2309",
        verify="float(gradient_upwind(np.array([0.0, 1.0, 3.0]), axis=0, h=1.0)[1]) == 0.0",
    ),
    Mutation(
        name="constructed_preset_is_accepted_and_ignored",
        path="mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py",
        old="        self.numerical_hamiltonian: NumericalHamiltonian = numerical_hamiltonian",
        new='        self.numerical_hamiltonian: NumericalHamiltonian = "engquist_osher"  # MUTATED: argument ignored',
        owner="the numerical Hamiltonian a solver is CONSTRUCTED with is the one every one of its paths evaluates -- `numerical_hamiltonian` is validated and stored in `HJBFDMSolver.__init__` and read at eight further sites: the refusal check, `solve_hjb_system`, `_compute_gradients_nd`, `_build_advection_matrix_1d`, and twice each in `_build_linearized_operator_1d` and `_build_linearized_operator_nd`, which read the momentum and its derivatives separately (#2313, user ruling of 2026-09-16); the presets differ only at a discrete local maximum along an axis, so an argument accepted and dropped is invisible on any smooth fixture, and the strict-adjoint FP coupling consumes the linearisation as A_fp = J^T (#707, #2338). It drops a threaded ARGUMENT rather than altering arithmetic, and the validation still raises on a bad preset, so the constructor looks like it honoured the request. Not the first of that shape in this matrix: `ghost_spacing_ignored` (#1904) has a constructor accept `spacing`, validate its length, and store `None` -- the precedent is the reason the class is worth a row. What is new here is that the replacement is another VALID value rather than a sentinel: an `engquist_osher` solver works, it is simply not the one asked for. It drops the preset at all eight sites at once -- the union over single-site mutations is 4 distinct tests, so six of the ten killers fire only on a total drop",
        verify='float(np.abs(_linearised_1d("rouy_tourin") - _linearised_1d("engquist_osher")).max()) == 0.0',
    ),
    Mutation(
        name="upwind_minimum_takes_a_one_sided_difference",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        return xp.where(backward_branch, backward_part, forward_part)",
        new="        return xp.where((forward + backward) / 2.0 >= 0, backward, forward)  # MUTATED: the #2308 sign-of-central rule",
        owner="at a discrete local minimum (backward < 0 < forward) the upwind momentum is 0, the value of the min/max numerical Hamiltonian for an H even in each momentum component and nondecreasing in its magnitude; selecting on sign(central) returned the one-sided difference of smaller magnitude there, a non-monotone numerical Hamiltonian that Newton still converges on (#2308)",
        verify="float(gradient_upwind(np.array([0.0, -1.0, 1.0]), axis=0, h=1.0)[1]) == -1.0",
    ),
    Mutation(
        name="engquist_osher_magnitude_is_the_larger_branch",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        magnitude = xp.sqrt(backward_part * backward_part + forward_part * forward_part)\n        return xp.where(backward_branch, magnitude, -magnitude)",
        new="        magnitude = xp.maximum(backward_part, -forward_part)  # MUTATED: Engquist-Osher reads as Rouy-Tourin\n        return xp.where(backward_branch, magnitude, -magnitude)",
        owner="the default `engquist_osher` preset of `upwind_momentum` evaluates H at sqrt(a+^2 + b-^2) per axis (ACD's Example 1), which at a discrete local maximum sums both one-sided differences; that sum is what makes its linearisation the transpose of the FDM FP divergence_upwind operator (#2313). Taking the larger branch instead is Rouy-Tourin, which leaves the transpose defect at maxima",
        verify='float(upwind_momentum(np.array([1.0]), np.array([-1.0]), "engquist_osher")[0]) == 1.0',
    ),
    Mutation(
        name="engquist_osher_derivative_drops_the_forward_branch",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        d_forward = xp.where(magnitude > 0, sign * forward_part / safe, zero)",
        new="        d_forward = zero  # MUTATED: Engquist-Osher Jacobian drops the forward branch",
        owner="`upwind_momentum_derivatives` is the one owner of d(p)/d(backward) and d(p)/d(forward); for `engquist_osher` both are nonzero at a local maximum, and the analytic HJB Jacobian, the nD linearised operator and the strict-adjoint operator all read them, so the Jacobian is the residual's own derivative (#2313)",
        verify='float(upwind_momentum_derivatives(np.array([1.0]), np.array([-1.0]), "engquist_osher")[1][0]) == 0.0',
    ),
    Mutation(
        name="fv_upwind_donor_cell_swapped",
        path="mfgarchon/operators/differential/advection.py",
        old="            flux = np.where(v_face >= 0.0, v_face * md[..., :-1], v_face * md[..., 1:])",
        new="            flux = np.where(v_face >= 0.0, v_face * md[..., 1:], v_face * md[..., :-1])  # MUTATED: donor cell swapped",
        owner="the conservative FV upwind flux takes the UPSTREAM cell: F_{i+1/2} = v_{i+1/2} m_i when v_{i+1/2} >= 0, else v_{i+1/2} m_{i+1} (#1184 / #1428)",
        verify="float(AdvectionOperator(velocity_field=np.ones((1, 3)), spacings=[1.0], field_shape=(3,), scheme='upwind', form='divergence', bc=no_flux_bc(dimension=1), mass_conservative=True)(np.array([1.0, 2.0, 3.0]))[0]) == 4.0",  # 2.0 until #2145: index 0 is the WALL cell, whose divisor went from h to the control volume h/2, so the clean value moved 1.0 -> 2.0 and the mutated one 2.0 -> 4.0. The control was reading TRUE on the clean tree and the sweep called the mutation ineffective.,
    ),
    Mutation(
        name="periodic_wrap_endpoint_inverted",
        path="mfgarchon/geometry/boundary/types.py",
        old="    return 1 if convention is PeriodicGridConvention.ENDPOINT_INCLUSIVE else 0",
        new="    return 0 if convention is PeriodicGridConvention.ENDPOINT_INCLUSIVE else 1  # MUTATED: wrap convention swapped",
        owner='how many trailing nodes of a periodic axis repeat a node the array already holds -- the ONE number both the ghost skip and the modular span derive from (#1822). types.py:126-130 states the ownership verbatim: "Every periodic wrap in the package is one of two expressions of this single number, which ',
        verify="pad_array_with_ghosts(np.array([1.0, 2.0, 3.0]), periodic_bc(dimension=1), ghost_depth=1, spacing=1.0)[0] == 2.0",
    ),
    Mutation(
        name="bc_uniform_dispatch_reads_as_mixed",
        path="mfgarchon/geometry/boundary/applicator_fdm.py",
        # The anchor is the owner read and the dispatch on it: since #2512 row B1 the uniform branch takes
        # `bc.uniform_segment` rather than `segments[0]` under `if bc.is_uniform:`. It carries both lines
        # because the dispatch alone need not stay unique -- `if bc.is_uniform:` stopped being unique on
        # 2026-08-22, when #2042 added a second branch on that predicate at the same indentation. The
        # harness refuses a non-unique anchor rather than mutating an arbitrary one, and the right fix is
        # a more specific anchor, not product code changed to dodge a string match.
        old="        seg = bc.uniform_segment\n        if seg is not None:",
        new=(
            "        seg = bc.uniform_segment\n"
            "        if False:  # MUTATED: uniform BC reads as mixed -- every BC takes the per-face path"
        ),
        owner="PreallocatedGhostBuffer.update_ghosts routes a uniform BC to the single-segment path and a mixed BC to the per-face path (#577 Phase 3 for the mixed rewrite, #1255 (C) for the alpha/beta forwarding the uniform branch carries). The two paths are NOT equivalent: the uniform branch applies the inhomoge",
        # Re-pointed twice on 2026-08-21. The original probe used a STATIC SCALAR Neumann value
        # and went blind -- [1.1 1. 2. 3. 3.1] under mutant and clean alike -- so the row scored
        # INEFFECTIVE, and a dead instrument reads exactly like a dead convention.
        #
        # The cause is NOT that "the Neumann paths converged". `_update_ghosts_mixed` finds no
        # segment for a uniform BC, so it synthesizes `__default__` from `bc_type` and
        # `bc.default_value` ONLY, dropping alpha, beta and callable values. Static scalar Neumann
        # is invisible to that because its ghost formula reads none of them. Two order-2 witnesses
        # to the drop do survive: a CALLABLE Neumann value (clean 1.1, mutant 1.0 -- the original
        # probe was one lambda from working) and Robin (clean 1.097561, mutant 5.0, which is
        # bit-identical to a clean Dirichlet(3.0), the beta=0 degenerate case, not Robin
        # arithmetic).
        #
        # Neither is used, because both die the moment the drop is fixed: measured against a
        # `__default__` that forwards alpha/beta/value, Robin returns to 1.097561 with the mutation
        # STILL APPLIED. A probe whose witness is a latent defect is one bugfix from blind.
        #
        # order > 2 is the durable witness. `_update_ghosts_uniform` dispatches to
        # `_apply_poly_extrapolation`; the per-face path has no order dispatch at all, so the
        # separation is structural rather than a consequence of the drop. So the probe states the structure,
        # not a value: under the mutation the order-3 ghost is the order-2 one. A constant went stale here once
        # already -- the expected 1.1 held until the order-2 Neumann ghost itself moved to 2.2, and the row then
        # read INEFFECTIVE at f7aeead2 with the mutation applying perfectly (#1715). Measured at 27bc4a9d: clean
        # order 3 gives 3.490909 against 2.2 at order 2; the mutant gives 2.2 at both.
        verify=(
            "abs(_ghost0(neumann_bc(dimension=1, value=2.0), 3) - _ghost0(neumann_bc(dimension=1, value=2.0), 2))"
            " < 1e-12"
        ),
    ),
    Mutation(
        name="neumann_low_wall_flux_sign",
        path="mfgarchon/geometry/boundary/applicator_fdm.py",
        old="                    _write_wall_ghosts(buf, axis, side, g, dx, flux)",
        new="                    _write_wall_ghosts(buf, axis, side, g, dx, -flux if side == 'min' else flux)  # MUTATED: low wall reads du/dx instead of du/dn",
        owner="inhomogeneous Neumann is prescribed on the OUTWARD normal, so at the low wall (outward normal -x) du/dx = -v and the offset is ADDED, the same sign as the high wall (#1262). Since #1967 the magnitude is (2k-1)*dx*v rather than dx*v -- ghost layer k sits that far from its mirror -- so the k=1 case is the historical dx*v and the deeper layers scale.",
        verify="pad_array_with_ghosts(np.array([1.0, 2.0, 3.0]), neumann_bc(dimension=1, value=2.0), ghost_depth=1, spacing=0.05)[0] == 1.8",
    ),
    Mutation(
        name="terminal_condition_pinned_at_initial_index",
        path="mfgarchon/alg/numerical/coupling/fixed_point_utils.py",
        old="    U[-1] = U_terminal",
        new="    U[0] = U_terminal  # MUTATED: terminal condition re-imposed at t=0 instead of t=T",
        owner="u is boundary-data at the TERMINAL time and m at the INITIAL one: preserve_terminal_condition re-imposes u(T)=g on the LAST time row after damping/Anderson. Single owner, two callers: IterationState.write_back after every sweep of the routes it owns (#2997), and diverged_value_function's restore. No issue ",
        verify="preserve_terminal_condition(np.zeros((3, 4)), np.full(4, 7.0))[0, 0] == 7.0",
    ),
    Mutation(
        name="hjb_marches_forward_in_time",
        path="mfgarchon/alg/numerical/hjb_solvers/base_hjb.py",
        old="    for n_idx_hjb in range(Nt - 2, -1, -1):  # Solves for U_solution_this_picard_iter at t_idx_n = n_idx_hjb",
        new="    for n_idx_hjb in range(0, Nt - 1):  # MUTATED: HJB marched forward from t=0, not backward from T",
        owner='The HJB marches BACKWARD in time, from the terminal row down to t=0, while the FP marches forward -- the adjoint pairing. Single site: base_hjb.py:1780, the only time loop in solve_hjb_system_backward. The M-indexing that rides on it is documented in the same loop body at base_hjb.py:1790: "# BUG #7',
        verify="float(solve_hjb_system_backward(np.ones((3, 6)), np.full(6, 3.0), np.zeros((3, 6)), MFGProblem(model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: 0.0 * m, coupling_dm=lambda m: 0.0), volatility=0.3), domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[6], boundary_conditions=no_flux_bc(dimension=1)), conditions=Conditions(u_terminal=lambda x: 3.0 + 0.0 * x[0], m_initial=lambda x: 1.0 + 0.0 * x[0], T=0.1), Nt=2))[0, 0]) < 1.0",
    ),
    Mutation(
        name="fp_initial_condition_written_at_final_index",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="    M_solution[0] = initial_density_as_held(m_initial_condition)",
        new="    M_solution[-1] = initial_density_as_held(m_initial_condition)  # MUTATED: forward march anchored at t=T, not t=0",
        owner='The FP marches FORWARD from t=0 with m_0 written at time row 0 -- the initial-condition half of the HJB/FP boundary-data pair. Single site in the live FDM FP time loop, `solve_fp_nd_full_system` in fp_fdm_time_stepping.py, whose own docstring states the convention: "- Forward time evolution: k=0 -> Nt-1". No issue n',
        verify="float(np.sum(solve_fp_nd_full_system(np.ones(6), np.zeros((3, 6)), MFGProblem(model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: 0.0 * m, coupling_dm=lambda m: 0.0), volatility=0.3), domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[6], boundary_conditions=no_flux_bc(dimension=1)), conditions=Conditions(u_terminal=lambda x: 3.0 + 0.0 * x[0], m_initial=lambda x: 1.0 + 0.0 * x[0], T=0.1), Nt=2))[0])) == 0.0",
    ),
    Mutation(
        name="non_finite_read_owner_passes_a_nan",
        path="mfgarchon/utils/non_finite_read.py",
        old="        if bool(np.all(finite)):\n            continue\n        bad = int(array.size - np.count_nonzero(finite))",
        new="        if True:  # MUTATED: the owner passes every value\n            continue\n        bad = int(array.size - np.count_nonzero(finite))",
        owner="A non-finite value a solver reads is refused, by name, through one owner, refuse_a_non_finite_read (#2975)",
        verify='_owner_on_nan() == "returns"',
    ),
    Mutation(
        name="fp_failure_path_names_nothing",
        path="mfgarchon/utils/non_finite_read.py",
        old="    arrays = {name: np.array(value, dtype=float) for name, value in reads.items() if value is not None}\n",
        new="    return  # MUTATED: the failure path names nothing\n    arrays = {name: np.array(value, dtype=float) for name, value in reads.items() if value is not None}\n",
        owner="A step whose result is non-finite names the first read whose NaN entered it, refuse_the_first_read_that_entered (#2975)",
        verify='_failure_path_on_nan() == "returns"',
    ),
    Mutation(
        name="hjb_fdm_start_state_naming_off",
        path="mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py",
        old='            refuse_a_non_finite_read(solver, f"the iterate it starts from, at t={time:g}", {"U_coupling_prev": U_guess})\n',
        new="            return  # MUTATED: the start-state naming is off\n",
        owner="HJB-FDM's n-D step names a non-finite value it read at its start state, at the decision it enters (#2975)",
        verify='_nd_start_on_a_nan_iterate() != "NonFiniteReadError"',
    ),
    Mutation(
        name="fp_fdm_door_reads_nothing",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm.py",
        old='            {"M_initial": None if M_initial is None else initial_density_as_held(M_initial)},',
        new='            {"M_initial": None if True else initial_density_as_held(M_initial)},  # MUTATED: the door reads nothing',
        owner="A solver's door reads the solution's row it is handed, as it will hold it, before any work (#2975, ruling 3 as amended)",
        verify='"its door" not in _fdm_door_on_nan()',
    ),
    # F1 and (a') share one line of `volatility_varies`, and each is reverted alone (#2981's review 4, F2): reverting
    # both at once, as at 4ca7c9e0, left one of them with no mutation of its own.
    Mutation(
        name="fp_fdm_branch_choice_reads_every_node",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="    return not float(np.ptp(arr.reshape(-1)[read])) <= 1e-12\n",
        new="    return not float(np.ptp(arr)) <= 1e-12  # MUTATED: (a') reverted, every node read; a NaN still varies\n",
        owner="FP-FDM's diffusion branch reads the volatility only where the step's matrix reads it (#2975, F1 (a'))",
        verify="bool(volatility_varies(np.array([0.2, 0.2, 0.9]), np.array([0, 1])))",
    ),
    Mutation(
        name="fp_fdm_branch_choice_takes_a_nan_as_uniform",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="    return not float(np.ptp(arr.reshape(-1)[read])) <= 1e-12\n",
        new="    return float(np.ptp(arr.reshape(-1)[read])) > 1e-12  # MUTATED: F1 reverted, a NaN reads as uniform\n",
        owner="FP-FDM's diffusion branch takes a non-finite volatility entry as varying, so the entry enters its own column and the step names it (#2975, F1)",
        verify="not volatility_varies(np.array([0.2, np.nan, 0.2]), np.array([0, 1, 2]))",
    ),
    Mutation(
        name="a_naming_read_lets_every_exception_out",
        path="mfgarchon/utils/non_finite_read.py",
        old="    except NonFiniteReadError:\n        raise\n    except (ValueError, RuntimeError, ArithmeticError):\n        return None\n",
        new="    except NonFiniteReadError:\n        raise\n    except ZeroDivisionError:  # MUTATED: every other exception leaves the naming\n        return None\n",
        owner="Only a NonFiniteReadError leaves a failure-path naming: a read it makes that fails with a computation's error is not named, and the order goes on (run_a_naming_read; #2981's reviews 3 and 4)",
        verify='_nd_naming_that_raises() == "ValueError"',
    ),
    Mutation(
        name="fp_fdm_rerun_judges_its_solution",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="                lambda read: step(read, None, judge=False),\n",
        new="                lambda read: step(read, None),  # MUTATED: the re-run runs the admissibility checks\n",
        owner="A failure-path re-run asks only whether a non-finite read reaches the result, and skips the admissibility checks (#2981's review 3, class (i))",
        verify='_tensor_naming() == "ValueError"',
    ),
]

# Node IDs, not the first whitespace-delimited token. A parametrisation label may contain
# spaces -- `test_x[a-V+f(m), lambda=2]` -- and `\S+?` cut it at the comma, so two committed
# killer IDs were already truncated. Harmless while both sides truncated identically; not
# harmless once these strings are compared as identities, because three params sharing a
# prefix collapse into one set member. Found by review (#1903); the two affected entries were
# repaired mechanically (each truncation resolved to exactly one collected node ID).
# And a node ID, or a collection error's path, starts with `tests/`: a failing test's captured log
# (pytest's "Captured log call" section) writes a record at ERROR level as "ERROR    mfgarchon.module:
# file.py:1174 message", which also starts with "ERROR ", and two such lines entered a kill set as
# killed tests on #2981's sweep.
_FAILED = re.compile(r"^(?:FAILED|ERROR) (tests/.+?)(?: - |$)", re.MULTILINE)
# The ERROR half alone: a node ID is a test that errored outside its body (setup or teardown), a bare path a module that
# failed to collect. `classify` reads the two apart (#2973).
_ERRORED = re.compile(r"^ERROR (tests/.+?)(?: - |$)", re.MULTILINE)
# One header per setup error in pytest's ERRORS section ("____ ERROR at setup of test_x[p] ____"); a teardown error's
# reads "ERROR at teardown of". A test that has an outcome and then errors at teardown is also an ERROR node ID, so
# `classify` counts these headers to know how many errored tests have no outcome (#2973). They are printed at
# `--tb=short`, which `_pytest` passes. At `--tb=no` there are none: a run with any errored node ID then has no account,
# while an account of modules alone needs no header.
_SETUP_ERROR = re.compile(r"^_+ ERROR at setup of ", re.MULTILINE)


@dataclass
class Run:
    failed: set[str] = field(default_factory=set)
    returncode: int = 0
    collected: int = 0
    seconds: float = 0.0
    output: str = ""
    errored: set[str] = field(default_factory=set)
    setup_errors: int = 0


# The per-run limit holds the costliest suite run a runner has shown with a margin, derived beside
# discrimination.yml's `timeout-minutes` in #2990's class line. The per-test limit is pytest.ini's `timeout`,
# which the gate reads too.
def _pytest(paths: list[str], timeout: int = 4500) -> Run:
    import time

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            *paths,
            "-n",
            "auto",
            "-q",
            "--color=no",
            "-p",
            "no:cacheprovider",
            "-m",
            MARKERS,
            f"--ignore={SELF_TESTS}",
            "--tb=short",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**_env()},
    )
    return Run(
        failed=set(_FAILED.findall(proc.stdout)),
        returncode=proc.returncode,
        collected=_collected(proc.stdout),
        seconds=round(time.perf_counter() - t0, 1),
        output=proc.stdout,
        errored=set(_ERRORED.findall(proc.stdout)),
        setup_errors=len(_SETUP_ERROR.findall(proc.stdout)),
    )


def _baseline_node_ids(paths: list[str]) -> dict[str, list[str]]:
    """The baseline's node IDs per test module, from one collection over the sweep's own paths and markers (#2973).

    `--verbosity=-1` and not `-q -q`: pytest prints node IDs at -1 and per-file counts at -2, and `-q` only subtracts
    from pytest.ini's `--verbose`, so `-q -q` reads node IDs only while that line is there.
    """
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            *paths,
            "--collect-only",
            "--verbosity=-1",
            "-p",
            "no:cacheprovider",
            "-m",
            MARKERS,
            f"--ignore={SELF_TESTS}",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**_env()},
    )
    by_module: dict[str, list[str]] = {}
    for line in proc.stdout.splitlines():
        if line.startswith("tests/") and "::" in line:
            by_module.setdefault(line.split("::")[0], []).append(line.strip())
    return by_module


def classify(
    live: bool, run: Run, base_collected: int, baseline_ids: dict[str, list[str]]
) -> tuple[str, set[str], str]:
    """A mutated run's status, the tests it killed, and a note for the log.

    A run short of the baseline lost tests, so a survivor would have "survived" a run it was never in: a run short by
    more than 1% is INEFFECTIVE. Except where the shortfall is accounted for exactly (#2973). A baseline test has no
    outcome in a mutated run when its module failed to collect, which enters the run as a bare path, or when it
    errored at setup, which enters as its node ID. A test that has an outcome and then errors at teardown also enters
    as its node ID, and is not missing from the run. So the account holds only when the setup-error headers
    (`_SETUP_ERROR`) number the errored node IDs, and the errored modules' baseline node IDs with those tests number
    exactly the tests the run is short of. The headers count the setup errors, so together the two counts leave no
    test missing beyond the modules' baseline tests and the setup errors; the mutation is what stopped them, and the
    modules' IDs are its kills in place of the paths. The check compares counts, not tests. A module with no
    baseline test (every one deselected) adds none, and its path leaves the kills. A run short by 1% or less and not
    accounted for keeps the old reading, a module's bare path among its kills.

    #2901's consistency check refuses `optimal_control_sign` while a problem is built. Under it, at d8af309a, one
    module that builds problems at import fails to collect (80 tests) and 111 tests in 11 modules error at setup:
    short by 191. A module that stops building at import moves its tests from the first kind to the second, so both
    are read here.
    """
    if not live:
        return "INEFFECTIVE", set(), "  <-- mutation not observable; its zeros mean nothing"
    killed = set(run.failed)
    shortfall = base_collected - run.collected
    modules = sorted(e for e in run.errored if "::" not in e)
    note = ""
    if run.returncode in (0, 1) and shortfall > 0:
        stopped = {nid for module in modules for nid in baseline_ids.get(module, ())}
        errored_tests = {e for e in run.errored if "::" in e} - stopped
        if shortfall == len(stopped) + len(errored_tests) and run.setup_errors == len(errored_tests):
            killed = (killed - set(modules)) | stopped
            parts = []
            if stopped:
                parts.append(
                    f"{len(stopped)} baseline tests of {len(modules)} module(s) that failed to collect, counted as killed"
                )
            elif modules:
                parts.append(f"{len(modules)} module(s) that failed to collect, with no baseline test")
            if errored_tests:
                parts.append(f"{len(errored_tests)} test(s) that errored at setup")
            note = f"  (short by {shortfall}: {', and '.join(parts)})"
    if run.returncode not in (0, 1) or (run.collected < base_collected * 0.99 and not note):
        return (
            "INEFFECTIVE",
            killed,
            f"  <-- pytest exited {run.returncode} having run {run.collected} (baseline {base_collected})",
        )
    if killed:
        return "ok", killed, note
    return "UNCOVERED", killed, "  <-- mutation IS live and no test noticed"


def _failure_excerpt(output: str, limit: int = 120) -> str:
    """The part of a pytest run that says WHY it failed, bounded.

    Both refusal paths below must print this. A weekly red often does not reproduce
    locally, and then the runner's own output is the only evidence there is.
    """
    banner = re.search(r"^=+ FAILURES =+$", output, re.MULTILINE)
    excerpt = output[banner.start() :] if banner else output
    lines = excerpt.splitlines()
    if len(lines) <= limit:
        return "\n".join(lines)
    # Keep the tail: with -q the short summary lands last, and it names every failure
    # even when a single traceback is long enough to push the others out.
    return "\n".join([f"... {len(lines) - limit} earlier lines omitted ...", *lines[-limit:]])


_COLLECTED = re.compile(r"(\d+) (?:passed|failed|error)")


def _collected(stdout: str) -> int:
    """Tests that actually ran. Zero means the run did not happen, not that it passed."""
    counts = re.findall(r"(\d+) (?:passed|failed|xfailed|xpassed|skipped)", stdout)
    return sum(int(c) for c in counts)


def _env() -> dict:
    import os

    return {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def _assert_mutations_restored(selected: list[Mutation]) -> None:
    """The end-of-run guarantee: every file this run mutated is back as it was.

    NOT a whole-tree check. That is right at startup -- the run must begin from a state
    it can prove it restored -- but wrong at the end, where the script has by then
    written its own `--json` output into the repo. Implemented as a tree check, it
    refused to write the baseline in the same invocation that produced the matrix, and
    the refusal message blamed the operator for a file the script itself had created.
    """
    paths = sorted({m.path for m in selected})
    out = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths], cwd=REPO, capture_output=True, text=True
    ).stdout
    dirty = [ln for ln in out.splitlines() if not ln.startswith("??")]
    if dirty:
        sys.exit(
            "MUTATION NOT RESTORED -- the tree still carries a perturbation. Recover with "
            "`git checkout --` on the paths below before doing anything else.\n" + "\n".join(dirty)
        )


def _assert_clean_tree() -> None:
    """No MODIFIED tracked files.

    Untracked files are ignored on purpose: the restore only rewrites the tracked files
    it mutated, so an untracked file cannot be clobbered by it and its presence says
    nothing about whether the restore worked. Blocking on `??` would only train the
    operator to reach for --force.
    """
    out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout
    modified = [ln for ln in out.splitlines() if not ln.startswith("??")]
    if modified:
        sys.exit(
            "Refusing to run: tracked files are modified. This script edits the checkout in "
            "place (see the #1677 note in the module docstring) and restores what it wrote, "
            "so it must start from a state it can prove it restored.\n" + "\n".join(modified)
        )


def _assert_import_is_the_mutated_tree() -> None:
    """#1677's control: prove the process under measurement imports what we mutate."""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", "import mfgarchon, pathlib; print(pathlib.Path(mfgarchon.__file__).resolve())"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=_env(),
    )
    imported = Path(proc.stdout.strip()) if proc.stdout.strip() else None
    expected = REPO / "mfgarchon" / "__init__.py"
    if imported != expected:
        sys.exit(
            f"Refusing to run: `import mfgarchon` resolves to {imported}, not {expected}. "
            f"Mutations applied here would not reach the code under test -- every mutation "
            f"would report zero kills and read as 'nothing discriminates' (Issue #1677)."
        )


_VERIFY_PRELUDE = """
import numpy as np
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient
from mfgarchon.geometry.boundary.bc_utils import bc_type_to_geometric_operation
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry.boundary import neumann_bc
from mfgarchon.geometry.boundary.applicator_fdm import pad_array_with_ghosts
from mfgarchon.geometry.boundary.applicator_fdm import PreallocatedGhostBuffer


def _neumann_ghost_or_refusal():
    # Low-wall ghost of [1,2,3] under a Neumann value 2 at spacing 0.05: 2.2 when the spacing arrives, and a
    # refusal when it is lost, since #1936 refuses a non-zero flux without a spacing rather than using 1.0.
    try:
        return float(pad_array_with_ghosts(np.array([1.0, 2.0, 3.0]), neumann_bc(dimension=1, value=2.0), ghost_depth=1, spacing=0.05)[0])
    except ValueError:
        return "refused"


def _ghost0(bc, order):
    # Low-wall ghost value of [1,2,3] at a given reconstruction order.
    # pad_array_with_ghosts does not expose `order`, and order is the one thing the
    # per-face ghost path has no dispatch for -- which is what makes it a durable witness.
    b = PreallocatedGhostBuffer(
        interior_shape=(3,), boundary_conditions=bc, ghost_depth=1, order=order, spacing=0.05
    )
    b.interior[:] = np.array([1.0, 2.0, 3.0])
    b.update_ghosts(time=0.0)
    return float(b.padded.copy()[0])
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon import MFGProblem
from mfgarchon.alg.numerical.coupling.fixed_point_utils import check_convergence_criteria
from mfgarchon.alg.numerical.coupling.fixed_point_utils import preserve_terminal_condition
from mfgarchon.alg.numerical.fp_solvers.fp_fdm_time_stepping import solve_fp_nd_full_system
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import hjb_residual_norm
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import solve_hjb_system_backward
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import SpatialMeasure
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, periodic_bc, robin_bc
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.boundary import periodic_bc   # _VERIFY_PRELUDE line 301 currently imports only `neumann_bc` from this module; it must become `from mfgarchon.geometry.boundary import neumann_bc, periodic_bc`
from mfgarchon.geometry.boundary.types import PeriodicGridConvention
from mfgarchon.operators.differential.advection import AdvectionOperator
from mfgarchon.utils.numerical.quadrature import quadrature_weights_1d
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver


def _linearised_1d(preset):
    # The 1-D linearised HJB operator at a state with an interior local maximum, under one preset (#2342).
    # A maximum is the only place the two presets differ, so a fixture without one cannot witness the threading.
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[9], boundary_conditions=neumann_bc(dimension=1))
    problem = MFGProblem(
        geometry=grid, Nt=4, T=1.0, volatility=0.0,
        components=MFGComponents(
            m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0,
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(lambda_=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
            ),
        ),
    )
    u = np.cos(4 * np.pi * np.asarray(grid.coordinates[0]))
    operator = HJBFDMSolver(problem, numerical_hamiltonian=preset).build_linearized_operator(u, np.ones(9))
    return np.asarray(operator.todense())
from mfgarchon.operators.stencils.finite_difference import gradient_upwind, upwind_momentum, upwind_momentum_derivatives
from mfgarchon.types import NumericalScheme

def _measure_probe():
    # `_measure` needs the weights the solve would have set, so set them the way `solve_fp_system`
    # does. Returns 1.0 on the geometry's measure and 21.0 under the counting measure.
    g = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    p = MFGProblem(geometry=g, Nt=4, T=0.2, volatility=1.0, components=MFGComponents(
        m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2),
        u_terminal=lambda x: 0.0,
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))))
    s = FPParticleSolver(p, num_particles=10)
    s._mass_weights = p.spatial_measure().weights
    return s._measure(np.ones(21))


def _stub_problem(control_cost):
    class P:
        hamiltonian_class = SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=control_cost),
            coupling=lambda m: m, coupling_dm=lambda m: 1.0)
    return P()


# #2975's mutations (#2981's review 3): each control reads the outcome the mutation changes.
import warnings
from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
from mfgarchon.alg.numerical.fp_solvers.fp_fdm_time_stepping import volatility_varies
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read, refuse_the_first_read_that_entered


def _outcome(run):
    # What `run` raised, by type, or "returns": the outcome #2975's mutations change (#2981's review 3).
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            run()
    except Exception as e:
        return type(e).__name__
    return "returns"


def _nan_problem(hamiltonian=None, dimension=1):
    H = hamiltonian if hamiltonian is not None else SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(
            model=Model(hamiltonian=H, volatility=0.2),
            domain=TensorProductGrid(bounds=[(0.0, 1.0)] * dimension, Nx_points=[11] if dimension == 1 else [6, 6], boundary_conditions=no_flux_bc(dimension=dimension)),
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.5),
            Nt=5,
        )


class _RaisesWhereSteepAt04(SeparableHamiltonian):
    # An own value that raises a plain ValueError at t = 0.4 where |p| > 2. The step's start state there already has
    # |p| > 2, so the step's own first evaluation raises and Newton's handler takes it as a failed step; the start-state
    # naming's re-evaluation then raises the same error, which `run_a_naming_read` must not let out.
    def __call__(self, t, x, p, m):
        if abs(float(np.ravel(t)[0]) - 0.4) < 1e-9 and np.max(np.abs(np.asarray(p, dtype=float))) > 2.0:
            raise ValueError("|p| > 2 is outside this Hamiltonian's domain")
        return super().__call__(t=t, x=x, p=p, m=m)


def _owner_on_nan():
    return _outcome(lambda: refuse_a_non_finite_read("S", "here", {"v": np.array([np.nan])}))


def _failure_path_on_nan():
    return _outcome(lambda: refuse_the_first_read_that_entered("S", {"v": np.array([np.nan])}, lambda read: np.asarray(read["v"]) * 1.0, lambda name, i: "here"))


def _nd_start_on_a_nan_iterate():
    x = np.linspace(0.0, 1.0, 6)
    terminal = np.outer(np.sin(np.pi * x), np.sin(np.pi * x))
    start = np.tile(terminal, (6, 1, 1))
    start[:, 2, 2] = np.nan
    return _outcome(lambda: HJBFDMSolver(_nan_problem(dimension=2)).solve_hjb_system(np.ones((6, 6, 6)), terminal, start))


def _fdm_door_on_nan():
    m0 = np.ones(11)
    m0[5] = np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            FPFDMSolver(_nan_problem()).solve_fp_system(m0, show_progress=False)
    except Exception as e:
        return str(e)
    return "returns"


def _nd_naming_that_raises():
    x = np.linspace(0.0, 1.0, 6)
    terminal = np.outer(np.sin(np.pi * x), np.sin(np.pi * x))
    problem = _nan_problem(_RaisesWhereSteepAt04(control_cost=QuadraticControlCost(control_cost=1.0)), dimension=2)
    return _outcome(lambda: HJBFDMSolver(problem).solve_hjb_system(np.ones((6, 6, 6)), terminal, np.tile(terminal, (6, 1, 1))))


def _tensor_naming():
    def tensor(t, x, m):
        return np.array([[0.2, np.nan], [0.05, 0.25]]) if np.allclose(x, (0.4, 0.4)) else np.array([[0.2, 0.05], [0.05, 0.25]])

    x = np.linspace(0.0, 1.0, 6)
    U = np.tile((0.1 * np.add.outer(x, x))[None], (6, 1, 1))
    return _outcome(lambda: FPFDMSolver(_nan_problem(dimension=2)).solve_fp_system(np.ones((6, 6)), potential_field=U, volatility=tensor, volatility_kind="tensor", show_progress=False))
"""


def _eval_verify(mut: Mutation) -> tuple[bool, str]:
    """Evaluate `mut.verify` against whatever tree is on disk, in a fresh interpreter."""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", f"{_VERIFY_PRELUDE}\nassert ({mut.verify}), {mut.verify!r}"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=_env(),
    )
    tail = (proc.stderr.strip().splitlines() or ["(no stderr)"])[-1]
    return proc.returncode == 0, tail


def _mutation_is_live(mut: Mutation) -> bool:
    """Is the perturbation observable from outside? The control, on the thing in doubt.

    Only when this is true does a kill count of zero mean "no test covers this
    convention" rather than "the mutation never ran".

    **Two-sided since #2038.** It was evaluated against the MUTATED tree alone, which
    proves the expression is true there and nothing else -- an expression true under
    both trees would pass this and prove nothing, and one true under NEITHER is the
    failure that actually happened: `bc_uniform_dispatch_reads_as_mixed`'s probe used a
    static scalar Neumann value, the per-face path returns the same array for that input,
    and the row scored INEFFECTIVE with the mutation applying perfectly. That direction
    was caught only because a false-under-both probe fails the one-sided check by luck of
    direction; a true-under-both probe would have sailed through.

    So the clean side is asserted too: `verify` must be FALSE before the mutation and
    TRUE after. A probe that cannot tell the two trees apart is not a control.

    Call ONLY with the mutation applied. The clean evaluation temporarily restores the
    file and re-applies afterwards, so the caller's `backups` stay authoritative.
    """
    live, tail = _eval_verify(mut)
    if not live:
        print(f"  verify FAILED on the mutated tree: {mut.verify}\n    {tail}", flush=True)
        return False

    target = REPO / mut.path
    mutated_text = target.read_text()
    target.write_text(mutated_text.replace(mut.new, mut.old))
    try:
        held_on_clean, _ = _eval_verify(mut)
    finally:
        target.write_text(mutated_text)

    if held_on_clean:
        print(
            f"  verify is TRUE ON CLEAN CODE too, so it is not a control: {mut.verify}\n"
            f"    it must be false before the mutation and true after; as written it "
            f"cannot distinguish the two trees",
            flush=True,
        )
        return False
    return True


def apply_mutation(mut: Mutation, backups: dict[str, str]) -> None:
    target = REPO / mut.path
    text = target.read_text()
    occurrences = text.count(mut.old)
    if occurrences != 1:
        raise SystemExit(
            f"mutation {mut.name!r}: expected its anchor exactly once in {mut.path}, found "
            f"{occurrences}. The source moved; fix the mutation rather than skipping it -- a "
            f"silently unapplied mutation reports zero kills."
        )
    backups.setdefault(mut.path, text)
    target.write_text(text.replace(mut.old, mut.new))


def restore(backups: dict[str, str]) -> None:
    for rel, text in backups.items():
        (REPO / rel).write_text(text)
    backups.clear()


def _head_sha() -> str:
    """Stamped by the same call that produces the counts, not looked up later."""
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def _provenance(artifact: str) -> dict[str, str]:
    """The `_measured_at` provenance keys, for the artifact that is about to be written.

    `commit` is the PRE-MERGE branch sha and this repo squash-merges, so it is unreachable the moment
    the PR lands. Measured 2026-09-18: main's baseline cites `76f2d9e8` and `git branch -a --contains
    76f2d9e8` is empty; the stamp before it, `a70d9a06`, is equally orphaned. It is kept for
    provenance with the recovery procedure beside it, because a broken anchor is worse than none --
    a reader tries the sha, fails, and has nothing else (#2349).

    `artifact` is threaded rather than hardcoded because the two call sites write DIFFERENT files
    with different histories, and the string was duplicated: the kill matrix shipped an instruction
    to follow `discrimination_baseline.json`. That is worse than a dangling sha, because the reader
    who follows it SUCCEEDS and lands on the wrong commit -- `b67d86cd` (#1903) touched the kill
    matrix and not the baseline, so the two are genuinely different histories.
    """
    return {
        "commit": _head_sha(),
        # The monthly re-baseline is due from this date. A commit date cannot stand in for it: PRs
        # hand-edit counts in the baseline, so its last commit is not its last sweep.
        "swept_on": datetime.date.today().isoformat(),
        "reproduce": (
            f"the `commit` key above is a pre-merge branch sha and does not survive the squash merge "
            f"that ships this file. `git log --oneline --follow {artifact}` and check out its FIRST "
            f"entry -- squash merges here are single-parent, so there is no merge commit to find. "
            f"That yields the tree this artifact SHIPPED in, which is not necessarily the tree the "
            f"sweep ran on; compare with `git diff --stat` against `commit` if the difference matters"
        ),
    }


def _write_baseline(path: Path, results: dict, *, paths: list[str], collected: int) -> None:
    artifact = path.as_posix()
    payload = {
        "_comment": (
            "Kill counts per mutated convention. --check-baseline fails when a count DROPS "
            "(discrimination lost) or a test stops killing a mutation; a count that RISES and a new "
            "killer are listed, not failed, and the monthly re-baseline records them. "
            "Counts, not test names: this population cannot be selected by name -- the "
            "agreement-shaped patterns give 51, 114 or 156 depending on the regex."
        ),
        "_measured_at": {
            **_provenance(artifact),
            "paths": paths,
            "markers": MARKERS,
            "collected": collected,
            "excluded": SELF_TESTS,
        },
        "mutations": {
            name: {
                "owner": res["owner"],
                "status": res["status"],
                "kill_count": res["kill_count"],
            }
            for name, res in sorted(results.items())
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def parse_shard(text: str) -> tuple[int, int]:
    """`K/N`, 1-based: the K-th of N slices. An `argparse` type, so a bad value fails at parsing."""
    import argparse

    try:
        k, n = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard takes K/N, e.g. 2/5; got {text!r}") from None
    if n < 1 or not 1 <= k <= n:
        raise argparse.ArgumentTypeError(f"--shard K/N needs 1 <= K <= N; got {text!r}")
    return k, n


def select_shard(mutations: list[Mutation], k: int, n: int) -> list[Mutation]:
    """The K-th of N slices by position. The N slices partition the list for every N, so a mutation
    added later lands in exactly one shard without anyone assigning it (#2389)."""
    return [m for i, m in enumerate(mutations) if i % n == k - 1]


def restrict_to_selection(baseline: dict, selected: set[str], declared: set[str]) -> dict:
    """The baseline as seen by a run over a subset: its own mutations, plus any the code no longer
    declares. Those belong to no shard, so every shard must still report them as DISAPPEARED."""
    return {
        **baseline,
        "mutations": {n: v for n, v in baseline["mutations"].items() if n in selected or n not in declared},
    }


def compare_to_baseline(results: dict, baseline: dict, matrix: dict | None = None) -> tuple[list[str], list[str]]:
    """Every way discrimination can degrade, and every gain, as `(regressions, gains)`.

    An empty first list means it did not degrade; `--check-baseline` fails on that list alone.

    Two ratchets, both unforgeable by renaming -- which matters, because the
    population this measures cannot be selected by name at all:

    - **Per-mutation kill counts must not drop.** A convention that 129 tests noticed
      and 120 notice now has lost coverage, whatever the test names are. Deleting a
      discriminating test trips this, which is correct: it is a real loss.
    - **The UNCOVERED set must not grow.** A convention going from watched to
      unwatched is the defect this tool exists to find.
    - **No killer may silently leave**, which a count cannot see. `drift_coefficient_2x`
      held 19 -> 19 across a one-for-one swap of killers: one test stopped noticing the
      convention and a different one started, and the gate reported no change. Measured
      2026-08-12 (#1901), where it ranked as the reason a kill *count* is a weaker
      instrument than it reads. The killer sets live in the sibling kill matrix, which
      until now was committed as evidence that nothing read.

    A gain -- a count that rises, a new killer, a new mutation -- is listed and does not fail
    (user ruling, 2026-10-15). Failing on gains too left the weekly run red on gains nobody had
    recorded, where a real loss reads as one more line among them (#1715).
    What a gain leaves open is a new killer that departs before anything records it, which no
    run sees. Re-recording the baseline monthly in its own PR bounds that window to a month and
    does not close it (`.github/workflows/discrimination.yml`).
    Losing a mutation is a regression: DISAPPEARED and INEFFECTIVE both leave a convention
    the baseline measured with no count to compare.
    """
    problems: list[str] = []
    gains: list[str] = []
    base_muts = baseline["mutations"]
    for name, was in sorted(base_muts.items()):
        now = results.get(name)
        if now is None:
            problems.append(f"  {name}: mutation DISAPPEARED (baseline killed {was['kill_count']})")
            continue
        if now["status"] == "INEFFECTIVE":
            problems.append(f"  {name}: became INEFFECTIVE -- the mutation no longer applies; fix it")
            continue
        if now["kill_count"] < was["kill_count"]:
            problems.append(f"  {name}: {was['kill_count']} -> {now['kill_count']} killed  [DISCRIMINATION LOST]")
        elif now["kill_count"] > was["kill_count"]:
            gains.append(f"  {name}: {was['kill_count']} -> {now['kill_count']} killed  [IMPROVED]")
    if matrix is not None:
        lost, gained = _compare_killers(results, matrix, set(base_muts))
        problems.extend(lost)
        gains.extend(gained)
    for name in sorted(set(results) - set(base_muts)):
        gains.append(f"  {name}: NEW mutation, not in baseline")
    return problems, gains


def _compare_killers(results: dict, matrix: dict, recorded: set[str]) -> tuple[list[str], list[str]]:
    """Which tests kill each mutation, not how many -- the half a count cannot express.

    A departure is a regression even when the count holds: that test stopped noticing the
    convention, and whatever replaced it is a different assertion about a different thing.
    Renames land here too, and that is the intended cost: the fix is to regenerate the
    baseline in the same commit, as a count drop requires. Silence would be the
    alternative, and silence is what this whole tool exists to remove.

    Two details are deliberately unpinned because they change no verdict, only how it reads:
    the held/moved word and the "+N more" truncation.

    ~~Everything that decides pass or fail is mutation-covered~~ [CORRECTED 2026-08-13] --
    that sentence was written from inside this function and was false about the one thing
    outside it: whether `main()` hands the matrix over at all. Dropping that argument left
    all 41 tests green while `--check-baseline` printed "counts and killer sets" over a
    comparison that never saw a killer set. Found by independent review (#1903), now pinned
    by `test_without_a_matrix_the_comparison_itself_is_silent`. The claim is a statement
    about the test file, so read it there: `tests/unit/test_discrimination_ratchet.py`.
    """
    problems: list[str] = []
    gains: list[str] = []
    base = matrix.get("mutations", {})
    compared = 0
    for name, was in sorted(base.items()):
        now = results.get(name)
        if now is None or now.get("status") == "INEFFECTIVE":
            continue  # already reported by the count ratchet, and its zeros mean nothing
        before = set(was.get("killed", ()))
        # `main()` writes this under "killed" (see the results dict it builds). Reading
        # "failed" here made `after` empty on every real run, so all 220 baseline killers
        # reported as departed on an unchanged tree -- and the new tests could not see it,
        # because their fixture fabricated "failed" too. Found by review (#1903).
        after = set(now["killed"])
        compared += 1
        departed = sorted(before - after)
        if departed:
            shown = ", ".join(t.rsplit("::", 1)[-1] for t in departed[:3])
            more = f" (+{len(departed) - 3} more)" if len(departed) > 3 else ""
            problems.append(
                f"  {name}: {len(departed)} test(s) STOPPED killing it while the count "
                f"{'held' if len(before) == len(after) else 'moved'}  [DISCRIMINATION LOST]: {shown}{more}"
            )
        arrived = sorted(after - before)
        if arrived:
            shown = ", ".join(t.rsplit("::", 1)[-1] for t in arrived[:3])
            more = f" (+{len(arrived) - 3} more)" if len(arrived) > 3 else ""
            # Beside a departure the arrival is evidence about it -- probably a rename -- so it
            # is reported with the regression rather than as a gain.
            (problems if departed else gains).append(
                f"  {name}: {len(arrived)} new killer(s)  "
                f"[{'a rename? regenerate' if departed else 'IMPROVED'}]: {shown}{more}"
            )
    # A mutation the baseline counts but the matrix lacks is one whose departures cannot be seen.
    # One in neither is NEW, and `compare_to_baseline` lists it as a gain.
    unchecked = sorted((set(results) - set(base)) & recorded)
    if unchecked:
        problems.append(
            f"  killer sets compared for {compared} of {len(results)} mutation(s); "
            f"NO matrix entry for: {', '.join(unchecked)} -- regenerate the matrix alongside the baseline"
        )
    return problems, gains


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", action="append", help="Run only these mutations (repeatable)")
    parser.add_argument("--paths", default="tests", help="Test paths to run (default: tests)")
    parser.add_argument("--json", metavar="FILE", help="Write the full kill matrix to FILE")
    parser.add_argument("--write-baseline", metavar="FILE", help="Write the ratchet baseline to FILE")
    parser.add_argument("--check-baseline", metavar="FILE", help="Fail if discrimination degraded vs FILE")
    parser.add_argument(
        "--shard", metavar="K/N", type=parse_shard, help="Run only the K-th of N slices of the mutation list (1-based)"
    )
    args = parser.parse_args()
    if args.shard and args.only:
        parser.error("--shard and --only both select mutations; pass one")
    if args.shard and args.write_baseline:
        parser.error("--write-baseline records every mutation, and a shard runs 1/N of them")
    # An unknown name used to drop silently, and with a subset now checked on its own that made
    # `--only real --only typo` a green run over one mutation.
    if unknown := sorted(set(args.only or ()) - {m.name for m in MUTATIONS}):
        parser.error(f"--only names no mutation called {unknown}")

    _assert_clean_tree()
    _assert_import_is_the_mutated_tree()

    # The reference is read BEFORE the sweep, for two reasons. The weekly workflow passes `--json` the
    # same path read here, so the uploaded artifact's `reproduce` names the committed file (#2349).
    # Read after that write, the reference was this run's own output, and no killer set could ever
    # differ from it (#2389). And a missing matrix is known now, not after hours of mutations.
    if args.check_baseline and not args.write_baseline:  # --write-baseline exits before the check
        baseline_path = Path(args.check_baseline)
        baseline = json.loads(baseline_path.read_text())
        # The killer sets are the half a count cannot express, and they live beside the
        # baseline rather than inside it -- the matrix is the richer artifact and a test
        # already pins the two to the same run. Absent, the gate degrades to counts and
        # SAYS so, because a silently weaker gate is the failure mode this tool is for.
        matrix_path = baseline_path.parent / "discrimination_killmatrix.json"
        matrix = json.loads(matrix_path.read_text()) if matrix_path.exists() else None
        if matrix is None:
            print(
                f"CANNOT MEASURE: {matrix_path.name} is absent, so killer sets cannot be compared "
                f"and this gate would silently degrade to counts. Exit 2 is 'could not measure', "
                f"distinct from 0 (matches) and 1 (degraded) -- a green run with half the gate off "
                f"is invisible in a three-hour log."
            )
            sys.exit(2)

    if args.shard:
        selected = select_shard(MUTATIONS, *args.shard)
    else:
        selected = [m for m in MUTATIONS if not args.only or m.name in args.only]
    if args.shard and not selected:  # `--only` names are validated above, so only a shard can select nothing
        sys.exit(f"--shard {args.shard[0]}/{args.shard[1]} selects nothing: there are {len(MUTATIONS)} mutations")

    paths = args.paths.split()
    print(f"Baseline: pytest {' '.join(paths)} (excluding {SELF_TESTS}) ...", flush=True)
    base = _pytest(paths)
    if base.failed:
        sys.exit(
            f"Refusing to run: {len(base.failed)} tests already fail before any mutation, so a "
            f"kill could not be attributed.\n  "
            + "\n  ".join(sorted(base.failed)[:10])
            + f"\n\n--- baseline pytest output ---\n{_failure_excerpt(base.output)}"
        )
    # pytest exits 5 on "no tests collected" and 2/3/4 on usage or internal errors, and in
    # every one of those the FAILED set is empty. Without this, a --paths typo produces a
    # clean baseline and then six UNCOVERED "findings" -- the exact ambiguity the
    # three-way verdict removes, entering through the door `verify` does not watch:
    # `verify` proves the MUTATION took effect, nothing proved that PYTEST RAN.
    if base.returncode != 0 or base.collected == 0:
        sys.exit(
            f"Refusing to run: the baseline pytest exited {base.returncode} having run "
            f"{base.collected} tests. Nothing below would be a measurement."
            f"\n\n--- baseline pytest output ---\n{_failure_excerpt(base.output)}"
        )
    print(f"  clean, {base.collected} ran, {base.seconds}s\n", flush=True)
    # The baseline's node IDs per module, to read a mutation that stops a module collecting (#2973). A collection that
    # does not number the baseline's tests reads no module: a mutation that stops one collecting is then INEFFECTIVE
    # when it leaves the run short by more than 1%. A module skipped at collection (a module-level `importorskip`) is one
    # outcome and no node ID, so an environment that lacks such a module's dependency (cvxpy is an optional extra;
    # skfem and igraph are core) lands here.
    baseline_ids = _baseline_node_ids(paths)
    if sum(len(v) for v in baseline_ids.values()) != base.collected:
        print(
            f"  baseline collection numbers {sum(len(v) for v in baseline_ids.values())} tests, not {base.collected}: "
            "a module that fails to collect under a mutation will not be read",
            flush=True,
        )
        baseline_ids = {}

    results: dict[str, dict] = {}
    backups: dict[str, str] = {}
    try:
        for mut in selected:
            print(f"[{mut.name}] {mut.owner}", flush=True)
            apply_mutation(mut, backups)
            try:
                live = _mutation_is_live(mut)
                run = _pytest(paths) if live else Run()
            finally:
                restore(backups)

            status, killed, note = classify(live, run, base.collected, baseline_ids)
            results[mut.name] = {
                "owner": mut.owner,
                "status": status,
                "killed": sorted(killed),
                "kill_count": len(killed),
                "seconds": run.seconds,
                "verify": mut.verify,
            }
            print(f"  killed {len(killed):4d}  [{status}]  {run.seconds}s{note}\n", flush=True)
    finally:
        restore(backups)

    effective = {k: v for k, v in results.items() if v["status"] == "ok"}
    uncovered = sorted(k for k, v in results.items() if v["status"] == "UNCOVERED")
    ineffective = sorted(k for k, v in results.items() if v["status"] == "INEFFECTIVE")

    killed_by: dict[str, list[str]] = {}
    for name, res in effective.items():
        for test in res["killed"]:
            killed_by.setdefault(test, []).append(name)

    print("=" * 78)
    print(f"{len(effective)} of {len(results)} mutations were live and killed at least one test.")
    if uncovered:
        print(f"\nUNCOVERED -- live, and no test noticed: {', '.join(uncovered)}")
        for name in uncovered:
            print(f"  {name}: {results[name]['owner']}")
        print("  These are findings, not harness faults: the convention is single-sourced")
        print("  and nothing in the selected paths asserts anything about it.")
    if ineffective:
        print(f"\nINEFFECTIVE, excluded from the verdict: {', '.join(ineffective)}")
        print("  The mutation was not observable, so its zeros prove nothing. Fix the")
        print("  mutation or its verify expression before reading them.")
    print(f"\n{len(killed_by)} distinct tests were killed by at least one effective mutation.")
    for name, res in sorted(effective.items()):
        print(f"  {name:<30} {res['kill_count']:>4} killed")

    artifact = Path(args.json).as_posix() if args.json else "scripts/discrimination_killmatrix.json"
    payload = {
        "_measured_at": {
            **_provenance(artifact),
            "paths": paths,
            "markers": MARKERS,
            "collected": base.collected,
            "excluded": SELF_TESTS,
            **({"shard": "{}/{}".format(*args.shard)} if args.shard else {}),
        },
        "_selection_regex_for_agreement_shaped": AGREEMENT_SHAPED,
        "uncovered": uncovered,
        "markers": MARKERS,
        "paths": paths,
        "baseline_seconds": base.seconds,
        "mutations": results,
        "killed_by": killed_by,
    }
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"\nKill matrix written to {args.json}")

    _assert_mutations_restored(selected)
    print("\nEvery mutated file verified restored.")

    if args.write_baseline:
        _write_baseline(Path(args.write_baseline), results, paths=paths, collected=base.collected)
        print(f"Baseline written to {args.write_baseline}")
        sys.exit(0)

    if args.check_baseline:
        recorded = len(baseline["mutations"])
        if args.shard or args.only:
            baseline = restrict_to_selection(baseline, {m.name for m in selected}, {m.name for m in MUTATIONS})
        problems, gains = compare_to_baseline(results, baseline, matrix)
        if gains:
            # Listed, never failed (user ruling, 2026-10-15); the monthly re-baseline records them.
            print("\nGains over the baseline, recorded by the monthly re-baseline -- not a failure:")
            print("\n".join(gains))
            print(f"::warning title=Discrimination gains::{len(gains)} gain(s) over the baseline, listed in the log")
        if problems:
            print("\nDiscrimination baseline mismatch:")
            print("\n".join(problems))
            print(
                "\nIf intended, regenerate BOTH in one sweep and commit them together:\n"
                "  python scripts/test_discrimination.py --json scripts/discrimination_killmatrix.json "
                "--write-baseline scripts/discrimination_baseline.json\n"
                "--write-baseline alone leaves the matrix at the old run, which reddens "
                "test_the_kill_matrix_is_committed_beside_the_baseline and costs a second sweep."
            )
            sys.exit(1)
        print(
            f"Discrimination holds against the baseline ({len(baseline['mutations'])} of {recorded} mutations, "
            f"counts and killer sets)."
        )
        sys.exit(0)

    sys.exit(0 if effective else 1)


if __name__ == "__main__":
    main()
