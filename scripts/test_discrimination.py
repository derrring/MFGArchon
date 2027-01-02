#!/usr/bin/env python3
"""Apply one known wrong change to a copy of the library, and run the tests you name against it.

It answers one question by hand: would these tests notice if this fact were wrong?

    python scripts/test_discrimination.py --help                     # the names of the mutations
    python scripts/test_discrimination.py diffusion_scalar_2x tests/unit/test_alg/test_fp_fdm_exact_solutions.py

The test paths are relative to the repository root. The tests run twice in a scratch copy of the working tree, which is
deleted at the end: first unchanged, where they must pass, then with the mutation, up to the first failure. Nothing is
written to this checkout. The copy is not a git checkout, so a test that calls git fails in the first run.

Exit codes: 0 a test failed under the mutation; 3 they all passed; any other, nothing was measured. A failure counts
only if the test's own assertion failed, so read it: a mutation that the library refuses while a problem is built fails
every test that builds one.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Mutation:
    """One wrong change: `old`, which stands once in `path`, becomes `new`."""

    name: str
    fact: str  # what is true, and the issue that settled it
    path: str
    old: str
    new: str


MUTATIONS: list[Mutation] = [
    Mutation(
        name="diffusion_scalar_2x",
        fact="D = sigma^2/2 for a scalar sigma (#811)",
        path="mfgarchon/utils/numerical/volatility.py",
        old="        return 0.5 * float(arr) ** 2  # scalar isotropic: unambiguous, kind not needed",
        new="        return float(arr) ** 2  # MUTATED: 2x diffusion",
    ),
    Mutation(
        name="diffusion_field_2x",
        fact="D = sigma^2/2 at every node of a volatility field (#811)",
        path="mfgarchon/utils/numerical/volatility.py",
        old='    if kind == "field":\n        return 0.5 * arr**2',
        new='    if kind == "field":\n        return arr**2  # MUTATED: 2x diffusion',
    ),
    Mutation(
        name="drift_coefficient_2x",
        fact="the FP drift's coefficient is 1/control_cost (#1420)",
        path="mfgarchon/utils/pde_coefficients.py",
        old="        return 1.0 / h_class.control_cost.lambda_",
        new="        return 2.0 / h_class.control_cost.lambda_  # MUTATED",
    ),
    Mutation(
        name="optimal_control_sign",
        fact="a quadratic control cost's optimal control is -p/lambda (#1649)",
        path="mfgarchon/core/hamiltonian.py",
        old="        return -p / self._lambda",
        new="        return p / self._lambda  # MUTATED: sign flipped",
    ),
    Mutation(
        name="bc_noflux_reads_as_clamp",
        fact="NO_FLUX, NEUMANN and ROBIN reflect at a wall (#1698)",
        path="mfgarchon/geometry/boundary/bc_utils.py",
        old='        "neumann": "reflect",  # mirror at the boundary\n        "no_flux": "reflect",\n        "robin": "reflect",',
        new='        "neumann": "clamp",  # MUTATED\n        "no_flux": "clamp",\n        "robin": "clamp",',
    ),
    Mutation(
        name="bc_default_reads_as_reflect",
        fact="with no boundary condition given, a point outside is clamped to the wall (#1698)",
        path="mfgarchon/geometry/boundary/bc_utils.py",
        old='    if bc_type is None:\n        return "clamp"  # Default: absorbing',
        new='    if bc_type is None:\n        return "reflect"  # MUTATED',
    ),
    Mutation(
        name="ghost_spacing_ignored",
        fact="the ghost buffer uses the spacing its caller gives (#1904)",
        path="mfgarchon/geometry/boundary/applicator_fdm.py",
        old="            self._grid_spacing = values",
        new="            self._grid_spacing = None  # MUTATED: explicit spacing dropped",
    ),
    Mutation(
        name="grid_spacing_uses_point_count",
        fact="a uniform grid's spacing is L/(n - 1) for n nodes",
        path="mfgarchon/geometry/grids/tensor_grid.py",
        old="                (bounds[i][1] - bounds[i][0]) / (self._Nx_points[i] - 1) if self._Nx_points[i] > 1 else 0.0",
        new="                (bounds[i][1] - bounds[i][0]) / self._Nx_points[i] if self._Nx_points[i] > 1 else 0.0  # MUTATED: L/n instead of L/(n-1)",
    ),
    Mutation(
        name="grid_interval_count_reads_as_points",
        fact="Nx counts intervals, so an axis has Nx + 1 nodes (#1889)",
        path="mfgarchon/geometry/grids/tensor_grid.py",
        old="            self._Nx_points: list[int] = [n + 1 for n in Nx]",
        new="            self._Nx_points: list[int] = [n for n in Nx]  # MUTATED: Nx read as node count, not interval count",
    ),
    Mutation(
        name="periodic_endpoint_convention_inverted",
        fact="on a periodic axis L/h = n - 1 means that the last node repeats the first, and L/h = n that it does not (#3125)",
        path="mfgarchon/geometry/boundary/periodic.py",
        old="        return PeriodicGridConvention.ENDPOINT_INCLUSIVE\n    if abs(ratio - n) <= _LAYOUT_TOLERANCE:\n        return PeriodicGridConvention.ENDPOINT_EXCLUSIVE",
        new="        return PeriodicGridConvention.ENDPOINT_EXCLUSIVE  # MUTATED: verdicts swapped\n    if abs(ratio - n) <= _LAYOUT_TOLERANCE:\n        return PeriodicGridConvention.ENDPOINT_INCLUSIVE",
    ),
    Mutation(
        name="quadrature_wall_node_counting_measure",
        fact="a grid's wall node owns half a cell (#2145)",
        path="mfgarchon/utils/numerical/quadrature.py",
        old="    w[0] = (x[1] - x[0]) / 2.0\n    w[-1] = (x[-1] - x[-2]) / 2.0",
        new="    w[0] = x[1] - x[0]  # MUTATED: wall node owns a full cell (counting measure)\n    w[-1] = x[-1] - x[-2]",
    ),
    Mutation(
        name="mass_drift_reported_as_deviation_from_one",
        fact="the reported mass error is |mass(t)/mass(0) - 1|, not |mass(t) - 1| (#1672)",
        path="mfgarchon/alg/numerical/coupling/coupled_result.py",
        old="    return float(np.max(np.abs(mass / float(mass[0]) - 1.0)))",
        new="    return float(np.max(np.abs(mass - 1.0)))  # MUTATED: deviation from 1, not drift from the initial mass",
    ),
    Mutation(
        name="particle_mass_counting_measure",
        fact="the particle FP measures a density's mass with the geometry's weights (#2145)",
        path="mfgarchon/alg/numerical/fp_solvers/fp_particle.py",
        old="        mass = float(integrate_on_weights(density, w))",
        new="        mass = float(density.sum())  # MUTATED: weights dropped, mass measured with the counting measure",
    ),
    Mutation(
        name="picard_criterion_reads_as_or",
        fact="with an absolute tolerance given, the coupling stops only when both bounds hold (#2555)",
        path="mfgarchon/alg/numerical/coupling/fixed_point_utils.py",
        old="    if max_rel_err < tol_picard and absolute_met:",
        new="    if max_rel_err < tol_picard or absolute_met:  # MUTATED: conjunction -> disjunction",
    ),
    Mutation(
        name="newton_residual_grid_scaling_dropped",
        fact="the inner HJB residual is measured in the L2 norm of the problem's measure (#1885)",
        path="mfgarchon/alg/numerical/hjb_solvers/base_hjb.py",
        old="    return float(measure.l2_norm(residual))",
        new="    return float(np.linalg.norm(residual))  # MUTATED: the measure's weights dropped",
    ),
    Mutation(
        name="rouy_tourin_branch_swap",
        fact="Rouy-Tourin takes the backward part where it is the larger of the two (#2308)",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        return xp.where(backward_branch, backward_part, forward_part)",
        new="        return xp.where(backward_branch, forward_part, backward_part)  # MUTATED: Rouy-Tourin branches swapped",
    ),
    Mutation(
        name="constructed_preset_is_accepted_and_ignored",
        fact="HJB-FDM evaluates the numerical Hamiltonian it was constructed with (#2313)",
        path="mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py",
        old="            self._g = checked_numerical_hamiltonian(numerical_hamiltonian, problem)",
        new='            self._g = checked_numerical_hamiltonian("engquist_osher", problem)  # MUTATED: argument ignored',
    ),
    Mutation(
        name="upwind_minimum_takes_a_one_sided_difference",
        fact="at a discrete local minimum the upwind momentum is 0 (#2308)",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        return xp.where(backward_branch, backward_part, forward_part)",
        new="        return xp.where((forward + backward) / 2.0 >= 0, backward, forward)  # MUTATED: the #2308 sign-of-central rule",
    ),
    Mutation(
        name="engquist_osher_magnitude_is_the_larger_branch",
        fact="at a discrete local maximum Engquist-Osher adds the squares of both one-sided differences (#2313)",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        magnitude = xp.sqrt(backward_part * backward_part + forward_part * forward_part)\n        return xp.where(backward_branch, magnitude, -magnitude)",
        new="        magnitude = xp.maximum(backward_part, -forward_part)  # MUTATED: Engquist-Osher reads as Rouy-Tourin\n        return xp.where(backward_branch, magnitude, -magnitude)",
    ),
    Mutation(
        name="engquist_osher_derivative_drops_the_forward_branch",
        fact="at a discrete local maximum Engquist-Osher's derivative has both one-sided parts (#2313)",
        path="mfgarchon/operators/stencils/finite_difference.py",
        old="        d_forward = xp.where(magnitude > 0, sign * forward_part / safe, zero)",
        new="        d_forward = zero  # MUTATED: Engquist-Osher Jacobian drops the forward branch",
    ),
    Mutation(
        name="fv_upwind_donor_cell_swapped",
        fact="the upwind flux through a face carries the density of the upstream cell (#1428)",
        path="mfgarchon/operators/differential/advection.py",
        old="            flux = np.where(v_face >= 0.0, v_face * md[..., :-1], v_face * md[..., 1:])",
        new="            flux = np.where(v_face >= 0.0, v_face * md[..., 1:], v_face * md[..., :-1])  # MUTATED: donor cell swapped",
    ),
    Mutation(
        name="periodic_wrap_endpoint_inverted",
        fact="a periodic axis whose last node repeats the first has one such node, and any other axis none (#1822)",
        path="mfgarchon/geometry/boundary/types.py",
        old="    return 1 if convention is PeriodicGridConvention.ENDPOINT_INCLUSIVE else 0",
        new="    return 0 if convention is PeriodicGridConvention.ENDPOINT_INCLUSIVE else 1  # MUTATED: wrap convention swapped",
    ),
    Mutation(
        name="bc_uniform_dispatch_reads_as_mixed",
        fact="a uniform boundary condition takes the ghost buffer's uniform path, not the per-face one (#577)",
        path="mfgarchon/geometry/boundary/applicator_fdm.py",
        old="        seg = bc.uniform_segment\n        if seg is not None:",
        new="        seg = bc.uniform_segment\n        if False:  # MUTATED: uniform BC reads as mixed -- every BC takes the per-face path",
    ),
    Mutation(
        name="neumann_low_wall_flux_sign",
        fact="a Neumann datum is du/dn on the outward normal, at the low wall too (#1262)",
        path="mfgarchon/geometry/boundary/applicator_fdm.py",
        old="                    _write_wall_ghosts(buf, axis, side, g, dx, flux)",
        new="                    _write_wall_ghosts(buf, axis, side, g, dx, -flux if side == 'min' else flux)  # MUTATED: low wall reads du/dx instead of du/dn",
    ),
    Mutation(
        name="terminal_condition_pinned_at_initial_index",
        fact="u(T) is written on the last time row",
        path="mfgarchon/alg/numerical/coupling/fixed_point_utils.py",
        old="    U[-1] = U_terminal",
        new="    U[0] = U_terminal  # MUTATED: terminal condition re-imposed at t=0 instead of t=T",
    ),
    Mutation(
        name="hjb_marches_forward_in_time",
        fact="the HJB marches from t = T down to t = 0",
        path="mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py",
        old="            range(n_time_points - 2, -1, -1),",
        new="            range(0, n_time_points - 1),  # MUTATED: HJB marched forward from t=0, not backward from T",
    ),
    Mutation(
        name="fp_initial_condition_written_at_final_index",
        fact="the FP writes m_0 on the first time row",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="    M_solution[0] = initial_density_as_held(m_initial_condition)",
        new="    M_solution[-1] = initial_density_as_held(m_initial_condition)  # MUTATED: forward march anchored at t=T, not t=0",
    ),
    Mutation(
        name="non_finite_read_owner_passes_a_nan",
        fact="a non-finite value that a solver reads is refused by name (#2975)",
        path="mfgarchon/utils/non_finite_read.py",
        old="        if bool(np.all(finite)):\n            continue\n        bad = int(array.size - np.count_nonzero(finite))",
        new="        if True:  # MUTATED: the owner passes every value\n            continue\n        bad = int(array.size - np.count_nonzero(finite))",
    ),
    Mutation(
        name="fp_failure_path_names_nothing",
        fact="a step with a non-finite result names the first non-finite read that reached it (#2975)",
        path="mfgarchon/utils/non_finite_read.py",
        old="    arrays = {name: np.array(value, dtype=float) for name, value in reads.items() if value is not None}\n",
        new="    return  # MUTATED: the failure path names nothing\n    arrays = {name: np.array(value, dtype=float) for name, value in reads.items() if value is not None}\n",
    ),
    Mutation(
        name="hjb_fdm_start_state_naming_off",
        fact="HJB-FDM's n-D step names a non-finite value of the iterate it starts from (#2975)",
        path="mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py",
        old='            refuse_a_non_finite_read(solver, f"the iterate it starts from, at t={time:g}", {"U_coupling_prev": start})\n',
        new="            return  # MUTATED: the start-state naming is off\n",
    ),
    Mutation(
        name="fp_fdm_door_reads_nothing",
        fact="FP-FDM checks the initial density before its first step (#2975)",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm.py",
        old='            {"M_initial": None if M_initial is None else initial_density_as_held(M_initial)},',
        new='            {"M_initial": None if True else initial_density_as_held(M_initial)},  # MUTATED: the door reads nothing',
    ),
    Mutation(
        name="fp_fdm_branch_choice_reads_every_node",
        fact="FP-FDM chooses its diffusion branch from the volatility at the nodes its matrix reads (#2975)",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="    return not float(np.ptp(arr.reshape(-1)[read])) <= 1e-12\n",
        new="    return not float(np.ptp(arr)) <= 1e-12  # MUTATED: (a') reverted, every node read; a NaN still varies\n",
    ),
    Mutation(
        name="fp_fdm_branch_choice_takes_a_nan_as_uniform",
        fact="a non-finite volatility entry counts as varying, so that the step names it (#2975)",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="    return not float(np.ptp(arr.reshape(-1)[read])) <= 1e-12\n",
        new="    return float(np.ptp(arr.reshape(-1)[read])) > 1e-12  # MUTATED: F1 reverted, a NaN reads as uniform\n",
    ),
    Mutation(
        name="a_naming_read_lets_every_exception_out",
        fact="while a failed step looks for the read to name, only NonFiniteReadError leaves the search (#2975)",
        path="mfgarchon/utils/non_finite_read.py",
        old="    except NonFiniteReadError:\n        raise\n    except (ValueError, RuntimeError, ArithmeticError):\n        return None\n",
        new="    except NonFiniteReadError:\n        raise\n    except ZeroDivisionError:  # MUTATED: every other exception leaves the naming\n        return None\n",
    ),
    Mutation(
        name="fp_fdm_rerun_judges_its_solution",
        fact="a re-run that looks for the read to name skips the admissibility checks (#2975)",
        path="mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py",
        old="                lambda read: step(read, None, judge=False),\n",
        new="                lambda read: step(read, None),  # MUTATED: the re-run runs the admissibility checks\n",
    ),
]


def copy_of_the_tree(scratch: Path) -> Path:
    """Every tracked or new file of the working tree, as it stands, ignored files left out."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        check=True,
    ).stdout
    tree = scratch.resolve() / "tree"
    for name in filter(None, listed.decode().split("\0")):
        if (REPO / name).is_file():  # a file deleted and not yet committed is still listed
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, tree / name, follow_symlinks=False)
    return tree


def run(tree: Path, *args: str, capture: bool = False) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, *args], cwd=tree, env=env, text=True, capture_output=capture)


def run_the_tests(tree: Path, paths: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    markers = (tree / "scripts" / "ci_markers.txt").read_text().strip()
    options = ["-x", "-q", "--tb=short", "-p", "no:cacheprovider", "-m", markers]
    return run(tree, "-m", "pytest", *paths, *options, capture=capture)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mutation", choices=[m.name for m in MUTATIONS], help="what is made wrong in the copy")
    parser.add_argument("paths", nargs="+", help="pytest paths or node IDs, relative to the repository root")
    args = parser.parse_args()
    mutation = next(m for m in MUTATIONS if m.name == args.mutation)

    with tempfile.TemporaryDirectory(prefix="mfgarchon-mutation-") as scratch:
        tree = copy_of_the_tree(Path(scratch))
        # A path outside the copy, given as itself or in pytest's `@file`, runs that checkout's tests, which import that
        # checkout's library.
        files = {p: (tree / p.split("::")[0]).resolve() for p in args.paths}
        if refused := [p for p, file in files.items() if not (file.is_relative_to(tree) and file.exists())]:
            print(f"NOTHING MEASURED: not a path of the copy, relative to the repository root: {refused}")
            return 2
        # An editable install resolves `mfgarchon` to its own checkout, and every mutation would then go unnoticed (#1677).
        imported = run(tree, "-c", "import mfgarchon; print(mfgarchon.__file__)", capture=True).stdout.strip()
        if imported != str(tree / "mfgarchon" / "__init__.py"):
            print(f"NOTHING MEASURED: the tests would import mfgarchon from {imported or 'nowhere'}, not from the copy")
            return 2
        target = tree / mutation.path
        source = target.read_text()
        if source.count(mutation.old) != 1:
            print(
                f"NOTHING MEASURED: the text that {mutation.name} replaces stands {source.count(mutation.old)} times in {mutation.path}"
            )
            return 2
        before = run_the_tests(tree, args.paths, capture=True)
        print(before.stdout + before.stderr, end="")
        if before.returncode or " passed" not in before.stdout.splitlines()[-1]:  # a run that only skips exits 0
            print(f"NOTHING MEASURED: without the mutation pytest exits {before.returncode}, or no test passed")
            return 2
        target.write_text(source.replace(mutation.old, mutation.new))
        code = run_the_tests(tree, args.paths).returncode

    print(f"mutation : {mutation.name} in {mutation.path}")
    print(f"the fact : {mutation.fact}")
    if code not in (0, 1):
        print(f"NOTHING MEASURED: with the mutation pytest exits {code}")
        return 2
    print("NOTICED: a test failed, above" if code else "NOT NOTICED: no test failed")
    return 0 if code else 3


if __name__ == "__main__":
    sys.exit(main())
