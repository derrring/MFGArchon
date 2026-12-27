"""#3052: a refusal the library makes of a callable it was handed reaches the caller as that refusal. Its owner is
`CallableRefusedError` (plan v2, #3052 comment 7465964744, approved in 7466797380; plan v3, 7479394045, approved in
7479504178): a refusal is one by deriving from it. One clause this stage writes takes a subtype: the construction
check's ``read``, for a `NoEntryPerPointError` on its probe's own batch, a batch the solve does not hand, where a door
with a field may return an array for the solve's batch. The solve's read of its own batch decides there.

This is stage 1 of #3052's four. What it leaves is listed below as allowances, and an allowance that covers nothing
fails. The clauses that still hold a refusal name their stage by plan v3's rule (its approval's amendment 4, 7479504178):
a clause taking ``Exception``, ``BaseException`` or bare is stage 3's whatever it takes; any other clause taking a
stage-1 member is stage 1's. Stage 2's members are a fixture written by script from plan v3's member list (ruling
7483162144); the clauses that take them, by their builtin types, are plan v3's listing 1 (7479389511). Stage 4's clauses
are the three #3052's body names under *Stages*, item 4.

The structural check reads ``mfgarchon/`` by AST for an ``except`` clause that names the base or a class deriving from
it, through the module's imports and to a fixed point over the package's classes. It cannot follow a tuple bound to a
name (``except _EVALUATION_ERRORS``: the non-membership tests hold the two the guards use), ``except Exception`` (stage
3's allowance lists the handlers the plan's draw found), or a ``getattr`` by string.

The pins are the plan's: each row its table changes, by value and by shape, at the stage the plan's "after" names, with
its honest body as control (version 1's numbering, #3052 comment 7459451411); section 2's rows; and a source that reads
its field whole. A held return at each source door, skipped at the probe and accepted by the solve, is pinned by #2875's
`test_a_field_door_reads_the_entries_of_a_return_with_the_grids_shape`; the Hamiltonian check's largest wall node by
`test_a_hamiltonian_that_drops_the_composed_wall_is_refused` and
`test_the_potential_a_state_penalty_is_composed_with_is_compared_at_the_new_points`.
"""

from __future__ import annotations

import ast
import json
import pickle
import re
import warnings
from pathlib import Path

import pytest

import numpy as np

import mfgarchon
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver
from mfgarchon.core import hamiltonian as hm
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.types import callable_protocols as cp
from mfgarchon.types.callable_protocols import CallableRefusedError, NoEntryPerPointError, ReadsDisagreeError
from mfgarchon.utils.non_finite_read import NonFiniteReadError
from mfgarchon.utils.validation.functions import _EVALUATION_ERRORS, SourceShapeError

PACKAGE = Path(mfgarchon.__file__).resolve().parent
BASE = "CallableRefusedError"
pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

# ------------------------------------------------------------------------------------------------------------ the types


def test_the_members_derive_from_the_base():
    assert ReadsDisagreeError.__mro__[1:] == (CallableRefusedError, Exception, BaseException, object)
    assert NoEntryPerPointError.__mro__[1:3] == (ReadsDisagreeError, CallableRefusedError)
    assert issubclass(SourceShapeError, CallableRefusedError)


@pytest.mark.parametrize("member", [CallableRefusedError, ReadsDisagreeError, NoEntryPerPointError, SourceShapeError])
def test_no_guard_for_a_value_that_could_not_be_computed_takes_a_member(member):
    """The base's two non-memberships, ``ValueError`` and the guards' tuples: `_EVALUATION_ERRORS`, which the
    construction and consistency checks take, and `_UNREADABLE`, which the comparison wraps as a body's own raise."""
    assert not issubclass(member, ValueError)
    assert not issubclass(member, _EVALUATION_ERRORS)
    assert not issubclass(member, cp._UNREADABLE)


@pytest.mark.parametrize("member", [ReadsDisagreeError, NoEntryPerPointError])
def test_a_refusal_pickles_as_itself(member):
    """A process pool hands a worker's exception back pickled, as `CommonNoiseMFGSolver` reads its workers'. The round
    trip here is in-process: no worker runs."""
    refused = member("potential 'V', on a batch of 5 points, reads differently")
    again = pickle.loads(pickle.dumps(refused))
    assert type(again) is member
    assert str(again) == str(refused)


# ------------------------------------------------------------------------------------------------------- structural


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Each name a module binds by ``from ... import X as Y``, mapped to ``X``."""
    return {a.asname or a.name: a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}


def _named(node: ast.AST, aliases: dict[str, str]) -> set[str]:
    """The names an expression uses, through the module's imports: a name's, and an attribute's last part."""
    found = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            found.add(aliases.get(n.id, n.id))
        elif isinstance(n, ast.Attribute):
            found.add(n.attr)
    return found


def _members(trees: dict[str, ast.AST]) -> set[str]:
    """The base and every class in ``trees`` deriving from a member, by its bases' names, to a fixed point."""
    classes = []
    for tree in trees.values():
        aliases = _aliases(tree)
        classes += [
            (c.name, _named(ast.Tuple(elts=c.bases), aliases)) for c in ast.walk(tree) if isinstance(c, ast.ClassDef)
        ]
    members = {BASE}
    while True:
        more = {name for name, bases in classes if bases & members} - members
        if not more:
            return members
        members |= more


def _clauses(tree: ast.AST, path: str, names: set[str]) -> list[tuple[str, str, tuple[str, ...]]]:
    """Each ``except`` clause in ``tree`` that names one of ``names``: its path, its function's qualified name, and the
    names."""
    aliases, found = _aliases(tree), []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ExceptHandler) and child.type is not None:
                hit = _named(child.type, aliases) & names
                if hit:
                    found.append((path, ".".join(scope), tuple(sorted(hit))))
            inner = isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            visit(child, (*scope, child.name) if inner else scope)

    visit(tree, ())
    return found


_TREES = {str(p.relative_to(PACKAGE)): ast.parse(p.read_text()) for p in sorted(PACKAGE.rglob("*.py"))}
_MEMBERS = _members(_TREES)

#: The one clause the rule allows.
_ALLOWED = {("utils/validation/functions.py", "_refuse_a_non_finite_source.read", ("NoEntryPerPointError",))}

#: Stage 1's by plan v3's rule, left by this PR: the clauses that take `SourceShapeError`, which `_read_source` raises
#: (stage 1's members), and retype it. The Hamiltonian check raises a ``ValueError`` holding it, or at its largest wall
#: node leaves it to `validate_composed_wall`; the consistency check and the wall's record it in a `ValidationResult`,
#: which the accumulator raises as a ``ValidationError`` (#3052 plan v3, 7479394045, *The classes*). They are in the
#: v0.22 part (v3's approval, 7479504178, amendment 1, as corrected in 7481570452), and stage 2a's PR takes them.
_STAGE_1_LEFT = {
    ("core/hamiltonian.py", "refuse_a_hamiltonian_whose_reads_disagree"): 4,
    ("utils/validation/functions.py", "validate_hamiltonian_consistency"): 6,
    ("utils/validation/functions.py", "validate_composed_wall"): 2,
}

#: Stage 2 (#3052): plan v3's 474 members of stage 2 (its member list at 0bc02ab3f), one row per function and type:
#: ``members`` of the function's ``raises`` raises of ``type`` are members. A row fails when that number of raises
#: changes, so a member retyped or gone fails it, and so does a raise of the type added beside them. Two members
#: have moved since: `HJBFDMSolver.__init__`'s refusal of its ``newton_tolerance`` is
#: `base_hjb.checked_inner_tolerance`'s, still a ``ValueError`` (#1885, ruling 7575160952), and the refusal of a drift's
#: shape in `fp_fdm_advection` is `_velocity_field`'s (#3209). And one has been added: `HJBFDMSolver.__init__`'s refusal of an
#: unnamed ``solver_type``, a member as its refusal of ``relaxation`` is (#1885; ruling 7594630314). Two have been
#: deleted with `load_config_file` (#3025). Five left with the periodic boundary condition (#3125): `wrapping_axes`'s,
#: `bind_periodic_convention`'s two, `get_topology_per_dimension`'s ``TypeError`` (it reads the geometry) and one of
#: `MeshfreeApplicator.apply`'s; its new raises beside members in five functions are none of them members, and the raise
#: it removed from `HJBGFDMSolver._bc_row_for_point`, of a PERIODIC type, was not one. The ``ValueError`` it adds to
#: `ConditionsMixin.get_boundary_conditions`, the refusal of a components BC bound to a grid whose periodic axes differ
#: from the problem's geometry, refuses a BC and not a callable, so it is no member; nor is the
#: ``NotImplementedError`` it adds to `HJBFDMSolver.build_linearized_operator`, which refuses a periodic geometry.
#: One left with `HJBFDMSolver.__init__`'s refusal of an nD geometry that is no grid, now `require_uniform_grid`'s
#: ``TypeError`` (#3133); the same refusal in `HJBSemiLagrangianSolver.__init__`, gone with it, was not one. Two left
#: with `LaplacianOperator`'s ``coefficient_field`` (#2924), and two with HJB-FDM's per-point path, whose place
#: `HJBFDMSolver.__init__`'s refusal of a ``jacobian`` beside the fixed point takes as a member (#1749). One left with
#: `CoefficientField._extract_from_array`'s shape check of a time-varying array, now `validate_field_shape`'s (#3211).
_STAGE_2 = json.loads((Path(__file__).resolve().parent / "fixtures" / "stage_2_members_3052.json").read_text())

#: Stage 3 (#3052): the clauses taking ``Exception`` that plan v3's census 2 finds between a member's raise and the caller
#: and that hold the refusal (listing 1, 7479389511), each named by the first call its ``try`` body makes: 21 clauses in
#: 20 functions, of which `load_config_file`'s has been deleted with it (#3025). Stage 3's by its rule, whatever member
#: they take. Census 2 finds 7 more that log the refusal and raise it again as itself, as the owner's rule allows:
#: Sinkhorn's and Wasserstein's ``solve``, four of ``MeshPipeline``'s stages, and ``run_solver_from_cli``.
_STAGE_3 = {
    ("alg/numerical/coupling/block_iterators.py", "BlockIterator._generate_adjoint_report"): {"_fp_advection_operator"},
    ("alg/numerical/fp_solvers/fp_particle.py", "FPParticleSolver._estimate_density_from_particles"): {
        "_apply_kde_method_1d"
    },
    ("alg/numerical/fp_solvers/fp_particle.py", "FPParticleSolver._estimate_density_from_particles_nd"): {"meshgrid"},
    ("alg/numerical/hjb_solvers/hjb_semi_lagrangian.py", "HJBSemiLagrangianSolver._advect_pointwise"): {
        "_trace_characteristic_backward"
    },
    ("alg/numerical/hjb_solvers/hjb_semi_lagrangian.py", "HJBSemiLagrangianSolver._interpolate_value"): {
        "interpolate_value_nd"
    },
    ("alg/optimization/variational_solvers/primal_dual_solver.py", "PrimalDualMFGSolver._solve_primal_subproblem"): {
        "minimize"
    },
    ("alg/optimization/variational_solvers/variational_mfg_solver.py", "VariationalMFGSolver.solve"): {"minimize"},
    ("factory/backend_factory.py", "BackendFactory.benchmark_backends"): {"create_backend"},
    ("geometry/meshes/mesh_manager.py", "MeshManager.batch_generate_meshes"): {"execute_pipeline"},
    ("utils/convergence/convergence_monitors.py", "ConvergenceWrapper._particle_aware_solve"): {"_original_solve"},
    ("utils/data/validation.py", "safe_solution_return"): {"validate_mfg_solution"},
    ("utils/experiment_manager.py", "save_experiment_data"): {"savez_compressed"},
    ("utils/numerical/nonlinear_solvers.py", "NewtonRun.step"): {"compute_jacobian"},
    ("utils/performance/monitoring.py", "benchmark_solver"): {"solver_class"},
    ("utils/validation/components.py", "_evaluate_callable_on_grid"): {"get_collocation_points"},
    ("utils/validation/components.py", "_validate_callable_ic"): {"_get_validation_points", "bound"},
    ("utils/validation/components.py", "validate_mass_normalization"): {"callable"},
    ("utils/validation/functions.py", "validate_hamiltonian"): {"_call_h"},
    ("utils/validation/functions.py", "validate_hamiltonian_derivative"): {"_call_h"},
}

#: Stage 4 (#3052): the clauses that exempt `NonFiniteReadError`, a ``ValueError``, from the guard after them, each
#: raising it again. #3052's body names them under *Stages*, item 4 ("its three clauses go"); rule (ii), which assigns
#: the clauses that hold a refusal, is not their source.
_STAGE_4 = {
    ("utils/non_finite_read.py", "run_a_naming_read"),
    ("alg/numerical/hjb_solvers/hjb_fdm.py", "HJBFDMSolver._solve_single_timestep"),
    ("alg/numerical/coupling/block_iterators.py", "BlockIterator._generate_adjoint_report"),
}


@pytest.mark.parametrize(
    "planted",
    [
        "try:\n    pass\nexcept ReadsDisagreeError:\n    pass",
        "from mfgarchon.types.callable_protocols import CallableRefusedError as _Refused\n"
        "try:\n    pass\nexcept (ValueError, _Refused):\n    pass",
        "try:\n    pass\nexcept cp.NoEntryPerPointError as e:\n    pass",
        "class _Mine(SourceShapeError):\n    pass\n\ntry:\n    pass\nexcept _Mine:\n    pass",
    ],
    ids=["a subtype", "the base, imported under another name", "an attribute", "a class deriving from a member"],
)
def test_the_scan_flags_a_planted_clause(planted):
    tree = ast.parse(planted)
    found = _clauses(tree, "a/door.py", _members({**_TREES, "a/door.py": tree}))
    assert len(found) == 1, found


def test_the_members_the_scan_derives_are_the_types():
    assert {"ReadsDisagreeError", "NoEntryPerPointError", "SourceShapeError"} <= _MEMBERS
    assert "NonFiniteReadError" not in _MEMBERS, "stage 4 moves it under the base; _STAGE_4 then covers nothing"


def test_no_clause_takes_a_refusal_of_a_callable_but_the_rules_one_and_the_ones_left():
    found = [c for path, tree in _TREES.items() for c in _clauses(tree, path, _MEMBERS)]
    assert set(found) >= _ALLOWED, "control: the scan finds the rule's own clause"
    counted: dict[tuple[str, str], int] = {}
    for path, scope, names in found:
        if (path, scope, names) in _ALLOWED:
            continue
        assert names == ("SourceShapeError",), (path, scope, names)
        counted[path, scope] = counted.get((path, scope), 0) + 1
    assert counted == _STAGE_1_LEFT


def _defined_in(node: ast.AST) -> list[ast.AST]:
    """The classes and functions ``node`` defines, through its statements (an ``if``, a ``try``), not inside another
    definition."""
    found, stack = [], list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append(child)
        else:
            stack.extend(ast.iter_child_nodes(child))
    return found


def _function(path: str, scope: str) -> ast.AST:
    node = _TREES[path]
    for part in scope.split("."):
        named = [c for c in _defined_in(node) if c.name == part]
        assert len(named) == 1, (path, scope, part, len(named))
        node = named[0]
    return node


def _raised(function: ast.AST) -> dict[str, int]:
    """The type each raise in ``function`` names, as plan v3's census names it: a bare ``raise`` is "re-raise", an
    ``assert`` is ``AssertionError``, and a raised expression that is not a name is its source. Nested functions and
    classes are not read."""
    raised: dict[str, int] = {}
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assert):
            name = "AssertionError"
        elif isinstance(node, ast.Raise) and node.exc is None:
            name = "re-raise"
        elif isinstance(node, ast.Raise):
            e = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = e.attr if isinstance(e, ast.Attribute) else e.id if isinstance(e, ast.Name) else ast.unparse(e)
        else:
            name = None
        if name is not None:
            raised[name] = raised.get(name, 0) + 1
        stack.extend(ast.iter_child_nodes(node))
    return raised


def test_stage_2s_members_are_still_raised_outside_the_base():
    changed = [
        (
            row["path"],
            row["qualname"],
            row["type"],
            row["raises"],
            _raised(_function(row["path"], row["qualname"])).get(row["type"], 0),
        )
        for row in _STAGE_2
    ]
    assert [c for c in changed if c[3] != c[4]] == []
    assert not {row["type"] for row in _STAGE_2} & _MEMBERS


def test_stage_2s_frozen_slot_error_is_still_a_type_error_outside_the_base():
    assert issubclass(cp.FrozenSlotError, TypeError)
    assert "FrozenSlotError" not in _MEMBERS


def _first_call(body: list[ast.stmt]) -> str | None:
    """The name of the first call a ``try`` body makes, statement by statement: the key `_STAGE_3` names a clause by."""
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Call):
                f = node.func
                return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ast.unparse(f)
    return None


@pytest.mark.parametrize(("path", "scope"), sorted(_STAGE_3))
def test_stage_3s_handlers_still_take_exception_with_no_clause_for_the_base(path, scope):
    function = _function(path, scope)
    for key in sorted(_STAGE_3[path, scope]):
        tries = [t for t in ast.walk(function) if isinstance(t, ast.Try) and _first_call(t.body) == key]
        assert len(tries) == 1, (key, len(tries))
        assert any(h.type is None or _named(h.type, {}) & {"Exception", "BaseException"} for h in tries[0].handlers), (
            key
        )
    assert not _clauses(function, path, _MEMBERS)


def test_stage_4s_clauses_are_the_three_for_non_finite_read_error():
    found = {
        (where, scope)
        for path, tree in _TREES.items()
        for where, scope, _ in _clauses(tree, path, {"NonFiniteReadError"})
    }
    assert found == _STAGE_4
    assert issubclass(NonFiniteReadError, ValueError)


# ----------------------------------------------------------------------------------------------------- the table's rows


def _at(x, axis=0):
    return np.asarray(x[axis], dtype=float)


class _Misreading:
    """Reads each point as computed. On a batch of more than one point, once ``on``, it reverses the batch's rows
    ("reversed") or returns one row more than it was handed ("one row more"); with ``how`` None it is the honest body."""

    def __init__(self, how, on):
        self.how, self.on, self.fired = how, on, 0

    def __call__(self, out, *batch):
        shape = np.broadcast_shapes(*(np.shape(b) for b in batch))
        count = int(np.prod(shape)) if shape else 1
        values = np.array(out, dtype=float)
        if self.how is None or not self.on or count <= 1 or values.shape[: len(shape)] != shape:
            return out
        self.fired += 1
        rows = values.reshape(count, *values.shape[len(shape) :])
        return (
            np.concatenate([rows, rows[:1]]) if self.how == "one row more" else rows[::-1].reshape(values.shape).copy()
        )


def _bodies(misreading):
    def potential(t, x):
        return misreading(0.1 + 0.2 * _at(x) + (0.3 * _at(x, 1) if len(x) > 1 else 0.0), *x)

    def coupling(m):
        m = np.asarray(m, dtype=float)
        return misreading(0.5 * m + 0.01 * m**2, m)

    def state_penalty(x):
        return misreading(0.01 * _at(x), *x)

    def source_term_hjb(t, x, v, m):
        return misreading(0.01 * _at(x), *x)

    def volatility(x, m):
        return misreading(0.3 + 0.05 * _at(x), *x)

    return {
        "potential": potential,
        "coupling": coupling,
        "state_penalty": state_penalty,
        "source_term_hjb": source_term_hjb,
        "volatility": volatility,
    }


def _grid(dimension):
    n = 21 if dimension == 1 else 9
    return TensorProductGrid(
        bounds=[(0.0, 1.0)] * dimension, Nx_points=[n] * dimension, boundary_conditions=no_flux_bc(dimension=dimension)
    )


def _problem(dimension, door, body, **sources):
    held = {door: body} if door in ("potential", "coupling") else {}
    sources = {"source_term_hjb": body if door == "source_term_hjb" else None, **sources}
    return MFGProblem(
        model=Model(
            hamiltonian=hm.SeparableHamiltonian(hm.QuadraticControlCost(control_cost=1.0), **held),
            volatility=body if door == "volatility" else 0.3,
        ),
        domain=_grid(dimension),
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.5 * _at(x), u_terminal=lambda x: 0.5 * _at(x), T=0.2),
        Nt=4,
        state_penalty=body if door == "state_penalty" else None,
        **sources,
    )


def _drift(t, x, m):
    return np.stack(np.broadcast_arrays(-0.5 + 0.1 * _at(x), 0.0 * _at(x)), axis=-1)


def _route(problem, route):
    """The call that solves ``problem`` on ``route``, its solvers built."""
    if route == "auto":
        return lambda: problem.solve(max_iterations=2, verbose=False)
    if route in ("raise", "record", "fallback"):
        hjb, fp = HJBFDMSolver(problem, on_inner_failure=route), FPFDMSolver(problem)
        return lambda: problem.solve(hjb_solver=hjb, fp_solver=fp, max_iterations=2, verbose=False)
    assert route == "particle drift", route
    fp = FPParticleSolver(problem, num_particles=400, seed=1)
    starts = np.random.default_rng(3).uniform(0.1, 0.9, (400, 2))
    return lambda: fp.solve_fp_system(
        initial_particles=starts, drift_field=_drift, drift_needs_density=False, show_progress=False
    )


# row (version 1's), door, misreading, from the solve on, dimension, route, refused as, where
_ROWS = [
    (8, "potential", "one row more", False, 1, "auto", NoEntryPerPointError, "construction"),
    (9, "potential", "reversed", False, 1, "auto", ReadsDisagreeError, "construction"),
    (10, "coupling", "one row more", False, 1, "auto", CallableRefusedError, "construction"),
    (11, "state_penalty", "reversed", False, 1, "auto", ReadsDisagreeError, "construction"),
    (12, "state_penalty", "one row more", False, 1, "auto", NoEntryPerPointError, "construction"),
    (13, "source_term_hjb", "reversed", False, 1, "auto", ReadsDisagreeError, "construction"),
    (14, "source_term_hjb", "one row more", False, 1, "auto", NoEntryPerPointError, "solve"),
    (15, "potential", "reversed", True, 2, "raise", ReadsDisagreeError, "solve"),
    (15, "potential", "reversed", True, 2, "record", ReadsDisagreeError, "solve"),
    (17, "volatility", "reversed", False, 1, "auto", ReadsDisagreeError, "construction"),
    (18, "volatility", "one row more", False, 1, "auto", NoEntryPerPointError, "solve"),
    (20, "potential", "one row more", True, 2, "raise", NoEntryPerPointError, "solve"),
    (20, "potential", "one row more", True, 2, "record", NoEntryPerPointError, "solve"),
    (21, "coupling", "one row more", True, 2, "auto", CallableRefusedError, "solve"),
    (25, "potential", "reversed", True, 2, "fallback", ReadsDisagreeError, "solve"),
    (26, "potential", "one row more", True, 2, "fallback", NoEntryPerPointError, "solve"),
    (29, "volatility", "reversed", False, 2, "particle drift", ReadsDisagreeError, "construction"),
    (30, "volatility", "one row more", False, 2, "particle drift", NoEntryPerPointError, "solve"),
    (31, "source_term_hjb", "reversed", False, 2, "particle drift", ReadsDisagreeError, "construction"),
    (32, "source_term_hjb", "one row more", False, 2, "particle drift", None, "returned"),
]


@pytest.mark.parametrize(
    ("row", "door", "how", "in_the_solve", "dimension", "route", "refused_as", "where"),
    _ROWS,
    ids=[f"row {r[0]}, {r[1]}, {r[2]}{', from the solve on' if r[3] else ''}, {r[4]}-D, {r[5]}" for r in _ROWS],
)
def test_a_row_the_table_changes_reaches_the_caller_as_the_refusal_itself(
    row, door, how, in_the_solve, dimension, route, refused_as, where
):
    """Each row the plan's table changes, at the stage its "after" names: a refusal by value is raised wherever it is
    made, a construction probe included; a return with no entry per point is skipped on the probe's own batch and
    refused by the solve's read of its batch (rows 14, 18, 30). Row 32 is the cost the rule accepts: the particle drift
    route reads no batch of the HJB's source, so nothing refuses it, and the solve returns. Footnote 10's refusal, a
    density term returning another count, is a `CallableRefusedError` (rows 10 and 21); on 2-D no `ConvergenceError`
    holds it. Under `fallback` a potential's refusal reaches the caller as its own type, `ReadsDisagreeError` or
    `NoEntryPerPointError` (rows 25 and 26)."""
    misreading = _Misreading(how, on=not in_the_solve)
    body = _bodies(misreading)[door]
    if where == "construction":
        with pytest.raises(refused_as) as refused:
            _problem(dimension, door, body)
        assert type(refused.value) is refused_as
        return
    solve = _route(_problem(dimension, door, body), route)
    misreading.on = True
    if refused_as is None:
        solve()
        assert misreading.fired > 0, "control: the body misread a batch"
        return
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with pytest.raises(refused_as) as refused:
            solve()
    assert type(refused.value) is refused_as


_CONTROLS = sorted({(r[1], r[4], r[5]) for r in _ROWS})


@pytest.mark.parametrize(("door", "dimension", "route"), _CONTROLS)
def test_the_honest_body_at_each_rows_door_and_route_solves(door, dimension, route):
    _route(_problem(dimension, door, _bodies(_Misreading(None, on=True))[door]), route)()


# ------------------------------------------------------------------------------------------------- section 2's rows


def test_a_batch_whose_rows_and_a_points_differ_in_width_is_refused_before_numpy_broadcasts_them():
    """Plan v2, section 2, row 1: at a door with a field, a batch read whose rows hold 2 values, and a point read whose
    entry, read with the batch's shape leading, holds 3."""

    def drift(t, x, m):
        a = _at(x)
        return np.zeros((a.size, 2)) if a.ndim >= 1 and a.size > 1 else np.zeros((np.size(m), 3))

    bound = cp.bind_user_callable(drift, cp.COEFFICIENT_SLOTS, role="drift")
    with pytest.raises(ReadsDisagreeError, match=r"\bdrift\b.*\[2, 3\]") as e:
        bound(t=0.0, x=(np.linspace(0.0, 1.0, 5),), m=np.ones(5))
    assert type(e.value) is ReadsDisagreeError


def _flipped_after(on):
    """A density read that reverses a batch's values once ``on[0]`` is set."""

    def read(m):
        m = np.asarray(m, dtype=float)
        return m[::-1].copy() if on[0] and m.ndim >= 1 and m.size > 1 else m

    return read


def test_frozen_noise_dp_and_dm_do_not_fall_back_to_a_loop_past_a_refusal():
    """Plan v2, section 2, row 2: `HamiltonianBase.dp` and ``dm`` fall back from a batch ``self(...)`` to a loop over the
    points when it raises. `_FrozenNoiseHamiltonian`, a common-noise problem's conditional Hamiltonian, takes both from
    the base and reads the conditional Hamiltonian through a binding, so a batch read is compared, and its refusal
    leaves both."""
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.stochastic import OrnsteinUhlenbeckProcess, StochasticMFGProblem

    on = [False]
    read = _flipped_after(on)

    def conditional_hamiltonian(x, p, m, theta):
        return 0.5 * np.sum(np.asarray(p, dtype=float) ** 2, axis=-1) + theta * read(m)

    components = MFGComponents(
        m_initial=lambda x: np.exp(-10 * (np.asarray(x[0]) - 0.5) ** 2).squeeze(),
        u_terminal=lambda x: 0.0,
        hamiltonian=hm.SeparableHamiltonian(
            control_cost=hm.QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
        ),
    )
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[22], boundary_conditions=no_flux_bc(dimension=1))
    problem = StochasticMFGProblem(
        geometry=grid,
        T=0.5,
        Nt=11,
        noise_process=OrnsteinUhlenbeckProcess(kappa=1.0, mu=0.0, sigma=0.5),
        conditional_hamiltonian=conditional_hamiltonian,
        components=components,
    )
    frozen = problem.create_conditional_problem(np.linspace(0.0, 1.0, problem.Nt + 1)).hamiltonian_class
    assert type(frozen).__name__ == "_FrozenNoiseHamiltonian"
    on[0] = True
    batch = {
        "x": (np.linspace(0.1, 0.9, 5),),
        "m": np.linspace(0.5, 1.5, 5),
        "p": np.linspace(-1, 1, 5)[:, None],
        "t": 0.25,
    }
    for name in ("dp", "dm"):
        with pytest.raises(ReadsDisagreeError, match=re.escape("conditional_hamiltonian")):
            getattr(frozen, name)(**batch)


def _potential_problem(potential, n=11):
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1))
    return MFGProblem(
        model=Model(
            hamiltonian=hm.SeparableHamiltonian(hm.QuadraticControlCost(control_cost=1.0), potential=potential),
            volatility=0.3,
        ),
        domain=grid,
        conditions=Conditions(
            m_initial=lambda x: 0.2 + 0.0 * _at(x), u_terminal=lambda x: 2.0 * (_at(x) - 0.8) ** 2, T=0.5
        ),
        Nt=5,
    )


def test_gfdms_howard_probe_does_not_hold_a_refusal_in_a_not_implemented_error():
    """Plan v2, section 2, row 3: HJB-GFDM with ``inner_solver="howard"`` on 13 collocation points, which the problem's
    construction did not read, with the potential misreading from after the construction."""
    on = [False]
    flip = _flipped_after(on)
    problem = _potential_problem(lambda x: flip(0.3 * _at(x)))
    x = np.linspace(0.0, 1.0, 13)
    on[0] = True
    m = np.tile(0.5 + x, (6, 1))
    with pytest.raises(ReadsDisagreeError, match=re.escape("potential")) as refused:
        HJBGFDMSolver(problem, collocation_points=x[:, None], delta=0.3, inner_solver="howard").solve_hjb_system(
            m, (x - 0.5) ** 2, np.zeros_like(m)
        )
    assert type(refused.value) is ReadsDisagreeError


@pytest.mark.parametrize("reads_a_batch", [False, True])
def test_the_hamiltonian_checks_batch_clause_raises_a_refusal_whatever_the_declaration(reads_a_batch):
    """Plan v2, section 2, row 6: a user's Hamiltonian over a `SeparableHamiltonian` whose potential misreads. Under
    ``reads_a_batch`` False a batch read that raised is skipped; a refusal of the potential it holds is raised."""
    on = [True]
    flip = _flipped_after(on)

    class _Checked(hm.HamiltonianBase):
        def __init__(self):
            super().__init__()
            self.inner = hm.SeparableHamiltonian(
                hm.QuadraticControlCost(control_cost=1.0), potential=lambda x: flip(0.3 * _at(x))
            )

        def __call__(self, t, x, p, m):
            return self.inner(t=t, x=x, p=p, m=m)

        def dp(self, t, x, p, m):
            return self.inner.dp(t=t, x=x, p=p, m=m)

        def dm(self, t, x, p, m):
            return self.inner.dm(t=t, x=x, p=p, m=m)

    _Checked.reads_a_batch = reads_a_batch
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
    with pytest.raises(ReadsDisagreeError, match=re.escape("potential")) as refused:
        hm.refuse_a_hamiltonian_whose_reads_disagree(_Checked(), grid.get_spatial_grid(), (0.0,))
    assert type(refused.value) is ReadsDisagreeError


# ------------------------------------------------------------------------------ the two raises review 1 found unpinned


def test_a_potential_whose_batch_return_moves_with_the_other_points_is_refused_at_construction():
    """`_compare_with_others_moved`'s shape raise (#3054's review 1): a potential whose batch return has one column per
    distinct point, so the comparison's batch with other points moved returns another shape. The problem's construction
    reads it, and the refusal reaches the caller as a `ReadsDisagreeError`, not a `NoEntryPerPointError`, which the
    construction check's ``read`` would skip. The same potential returning one value per point constructs."""

    def body(t, x):
        a = _at(x)
        return np.ones((a.size, np.unique(a).size)) if a.ndim and a.size > 1 else 1.0

    def honest(t, x):
        a = _at(x)
        return np.ones(a.shape) if a.ndim and a.size > 1 else 1.0

    _potential_problem(honest)
    with pytest.raises(ReadsDisagreeError, match=r"\bpotential\b.*\(\d+, \d+\)") as refused:
        _potential_problem(body)
    assert type(refused.value) is ReadsDisagreeError


def test_reads_of_two_sizes_are_refused_as_reads_disagree():
    """`_refuse_unless_equal`'s size raise (#3054's review 1), called as review 1's probe called it: a batch read of 3
    values against point reads of 2."""
    with pytest.raises(ReadsDisagreeError, match=r"\b3\b.*\b2\b") as e:
        cp._refuse_unless_equal(np.zeros(3), np.zeros((2, 1)), "d", "g", margin=cp.MARGIN_ON_A_BATCH)
    assert type(e.value) is ReadsDisagreeError


# ------------------------------------------------------------------------------------ a source that reads its field whole


@pytest.mark.parametrize("door", ["source_term_hjb", "source_term_fp"])
def test_a_source_that_reads_its_field_whole_constructs_and_solves(door):
    """The honest body nearest to the raise the probe makes: ``m - mean(m)`` on a density that varies, which a point read,
    handed the field whole, returns in the batch's shape. It constructs, solves, and the source moves the solution."""

    def whole(t, x, m):
        m = np.asarray(m, dtype=float)
        return 0.5 * (m - np.mean(m))

    solved = _problem(1, "none", None, **{door: whole}).solve(max_iterations=2, verbose=False)
    control = _problem(1, "none", None).solve(max_iterations=2, verbose=False)
    assert np.all(np.isfinite(solved.U))
    assert np.all(np.isfinite(solved.M))
    field = "U" if door == "source_term_hjb" else "M"
    assert not np.allclose(getattr(solved, field), getattr(control, field)), "control: the source moves the solution"
