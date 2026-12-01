"""#2922: which value one solve reads when a config and an explicit argument both state it. The owner is
`mfgarchon.config.core.setting_given_once`, by the user's ruling of 2026-12-01 (#2922, 7308943457): an argument is given
when it is not None, a config field when the caller set it; a set field decides, an unset one yields to the argument
or else to the route's default; a setting given twice is refused by name, equal or not; no place writes into the
caller's config. Plan v3 is #2922 comment 7309861395, approved in 7310079375.

**Structural**, each shown to fail on a planted case:
- over every module under ``mfgarchon/``, no assignment writes a setting into a config (an attribute chain through
  ``picard``, ``hjb``, ``fp`` or ``newton``), and no function reads a ``picard`` field by attribute: the owner reads
  the sections it is handed;
- over the modules that hold a coupled solve's settings (``SOLVE_MODULES``), no setting is read with ``or``
  (``tolerance or 1e-6``, ``config or self.config``, ``damping_argument(...) or ...``, ``given or DampingPolicy...``). Outside them the same shape
  reads another object's own config (the optimal-transport solvers', the mesh manager's, the recorder's, MCMC's, the
  parameter sweep's), or the result record's ``tolerance or 0.0``, which #2922 plan v1 § 2 counts as no solve's read;
- ``damping_for_the_solve`` is gone, and the two moved validation owners are imported from their new modules.

**Known blind spots:** a setting written or read through a computed ``getattr`` or ``setattr``, a holder named
otherwise (``p = c.picard; p.tolerance = 1``), and an ``or`` over settings under other names whose fallback is not a
``DampingPolicy`` built in place.

**Pins**, which run each route up to its first sweep: a spy on `CoupledDriver` records what the route hands it and
stops the solve there, so no pin solves (bar the budget of 0, which runs none).
"""

from __future__ import annotations

import ast
import contextlib
import logging
import math
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import (
    BlockGaussSeidelIterator,
    FictitiousPlayIterator,
    FixedPointIterator,
    coupled_driver,
    damping_run,
)
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.newton_mfg_solver import NewtonMFGSolver
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config import DampingPolicy, MFGSolverConfig, PicardConfig
from mfgarchon.config.io import load_solver_config
from mfgarchon.config.mfg_methods import HJBConfig, NewtonConfig
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.factory import SolverFactory
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.convergence.convergence_monitors import wrap_solver_with_adaptive_convergence
from mfgarchon.utils.progress import should_show_progress
from tests.structural_guard import REPO

SETTINGS = frozenset({"max_iterations", "tolerance", "absolute_tolerance", "verbose", "damping"})
SECTIONS = frozenset({"picard", "hjb", "fp", "newton"})


# --------------------------------------------------------------------------------------------------------------------
# Structural
# --------------------------------------------------------------------------------------------------------------------


def _chain(node: ast.expr) -> list[str]:
    """The names along an attribute chain's value, innermost last: ``a.b.c`` -> ["b", "a"] for the target ``.c``."""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        names.append(node.id)
    return names


def _writes(tree: ast.AST) -> list[int]:
    targets = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets.extend(node.targets if isinstance(node, ast.Assign) else [node.target])
    return [t.lineno for t in targets if isinstance(t, ast.Attribute) and SECTIONS & set(_chain(t.value))]


def _ors(tree: ast.AST) -> list[int]:
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)):
            continue
        left = node.values[0]
        name = left.attr if isinstance(left, ast.Attribute) else left.id if isinstance(left, ast.Name) else None
        called = left.func if isinstance(left, ast.Call) else None
        called_name = (
            called.attr if isinstance(called, ast.Attribute) else called.id if isinstance(called, ast.Name) else None
        )
        # Any operand building a damping policy is a damping's default chosen by `or`, whatever the left side is named
        builds_a_policy = any(
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Attribute)
            and isinstance(v.func.value, ast.Name)
            and v.func.value.id == "DampingPolicy"
            for v in node.values
        )
        if name in SETTINGS | {"config"} or called_name == "damping_argument" or builds_a_policy:
            found.append(node.lineno)
    return found


def _picard_reads(tree: ast.AST) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Load)
        and node.attr in SETTINGS
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "picard"
    ]


#: The modules that hold a coupled solve's settings: the routes, their owner, and the readers #2922 plan v3 names
SOLVE_MODULES = (
    "mfgarchon/alg/numerical/coupling/",
    "mfgarchon/config/",
    "mfgarchon/core/mfg_problem.py",
    "mfgarchon/factory/",
    "mfgarchon/utils/cli.py",
    "mfgarchon/utils/convergence/convergence_monitors.py",
    "mfgarchon/utils/solver_decorators.py",
)


def _library(scope: tuple[str, ...] = ("mfgarchon/",)) -> dict[str, ast.AST]:
    return {
        rel: ast.parse(path.read_text())
        for path in sorted((REPO / "mfgarchon").rglob("*.py"))
        if (rel := str(path.relative_to(REPO))).startswith(scope)
    }


PLANTED = {
    _writes: "def f(c):\n    c.picard.tolerance = 1e-3\n",
    _ors: "def f(tolerance, given):\n    return tolerance or 1e-6, given or DampingPolicy.constant(0.5)\n",
    _picard_reads: "def f(c):\n    return c.picard.max_iterations\n",
}


@pytest.mark.parametrize("finder", [_writes, _ors, _picard_reads], ids=lambda f: f.__name__)
def test_no_module_decides_a_setting_outside_the_owner(finder):
    """No function writes a setting into a config, reads one with ``or``, or reads a ``picard`` field by attribute:
    the owner, `setting_given_once`, reads the sections it is handed with ``getattr``. Each finder fails on its planted
    case; the control is the plant."""
    assert finder(ast.parse(PLANTED[finder])), "the finder does not see its planted case"
    library = _library(SOLVE_MODULES if finder is _ors else ("mfgarchon/",))
    assert "mfgarchon/config/core.py" in library
    assert "mfgarchon/core/mfg_problem.py" in library
    found = {path: lines for path, tree in library.items() if (lines := finder(tree))}
    assert not found, f"{finder.__name__}: {found}"


def test_the_damping_owner_is_gone_and_the_moved_owners_are_imported_from_their_place():
    """`damping_for_the_solve` is deleted: the owner decides the damping. `validate_budget` moved to
    `mfgarchon.config.core` and `damping_argument` to `mfgarchon.config.damping`, and every import of either, in the
    library and the tests, names its new module (#2922 plan v3, § 2.2). The control is the count of imports found."""
    places = {"validate_budget": "mfgarchon.config.core", "damping_argument": "mfgarchon.config.damping"}
    imports, stale, deleted = 0, [], []
    for path in sorted((REPO / "mfgarchon").rglob("*.py")) + sorted((REPO / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                package = ".".join(path.relative_to(REPO).with_suffix("").parts[: -node.level]) if node.level else ""
                module = ".".join(part for part in (package, node.module) if part)
                for alias in node.names:
                    if alias.name in places:
                        imports += 1
                        if module != places[alias.name]:
                            stale.append(f"{path.relative_to(REPO)}:{node.lineno} from {module}")
            name = node.id if isinstance(node, ast.Name) else node.name if isinstance(node, ast.FunctionDef) else None
            if name == "damping_for_the_solve":
                deleted.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert imports >= 7, f"only {imports} imports of the moved owners found"
    assert not stale, stale
    assert not deleted, deleted


# --------------------------------------------------------------------------------------------------------------------
# The fixture and the spy
# --------------------------------------------------------------------------------------------------------------------


def _density(x):
    return np.exp(-40 * (np.asarray(x[0], dtype=float) - 0.3) ** 2) + 0.1


#: m(0) of unit mass on the fixture's grid, so the construction states no mass of its own
_MASS = np.trapezoid(_density((np.linspace(0.0, 1.0, 11),)), np.linspace(0.0, 1.0, 11))


def _problem() -> MFGProblem:
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
            volatility=0.3,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(
            m_initial=lambda x: _density(x) / _MASS,
            u_terminal=lambda x: 0.5 * np.asarray(x[0], dtype=float),
            T=0.3,
        ),
        Nt=5,
    )


def _pair(problem):
    return HJBFDMSolver(problem), FPFDMSolver(problem)


class _Stop(BaseException):
    """Raised by the spy once the route has handed the driver its settings. A BaseException, so that no route's own
    ``except Exception`` (the convergence wrapper's) swallows it."""


@pytest.fixture
def driver(monkeypatch):
    """What the route hands `CoupledDriver`, and the damping policy it runs, recorded; the driver's own checks run, and
    the solve stops before its first sweep."""
    seen: dict = {}
    original = coupled_driver.CoupledDriver.__init__

    def record(self, route, state, hjb_solver, *args, **kwargs):
        seen.update(kwargs, hjb_solver=hjb_solver)
        original(self, route, state, hjb_solver, *args, **kwargs)
        raise _Stop

    original_run = damping_run.DampingRun.__init__

    def record_run(self, policy, *args, **kwargs):
        seen["damping"] = policy
        original_run(self, policy, *args, **kwargs)

    monkeypatch.setattr(coupled_driver.CoupledDriver, "__init__", record)
    monkeypatch.setattr(damping_run.DampingRun, "__init__", record_run)
    return seen


def _run(solve):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_Stop):
            solve()


def _config(**fields) -> MFGSolverConfig:
    return MFGSolverConfig(picard=PicardConfig(**fields))


# Each route: (solve with a config and arguments, its default budget). The factory's iterator holds the config.
ROUTES = {
    "problem.solve": lambda config, **kw: _problem().solve(config=config, **kw),
    "FixedPointIterator, passed": lambda config, **kw: FixedPointIterator(_problem(), *_pair(_problem())).solve(
        config=config, **kw
    ),
    "FixedPointIterator, held": lambda config, **kw: FixedPointIterator(
        (p := _problem()), *_pair(p), config=config
    ).solve(**kw),
    "FictitiousPlayIterator, passed": lambda config, **kw: FictitiousPlayIterator((p := _problem()), *_pair(p)).solve(
        config=config, **kw
    ),
    "SolverFactory, held": lambda config, **kw: SolverFactory.create_solver(
        (p := _problem()), hjb_solver=HJBFDMSolver(p), fp_solver=FPFDMSolver(p), config=config
    ).solve(**kw),
}


@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize(
    ("config_budget", "given", "read"),
    [(None, None, 100), (7, None, 7), (None, 2, 2), (7, 7, "refused"), (7, 2, "refused")],
    ids=["neither", "config", "argument", "both, equal", "both, different"],
)
def test_each_route_reads_a_setting_from_its_one_statement(driver, route, config_budget, given, read):
    """The rule's set-ness cases on each route that takes a config, for the budget: neither stated gives the route's
    default, a set field or an argument alone decides, and both are refused by name, equal or not. At ba5186a8
    `problem.solve` let the argument win, FixedPoint and FictitiousPlay let the config win and drop the argument, and
    the factory's iterator read its own default config's 19 sweeps (#2922 plan v2's matrix)."""
    config = None if config_budget is None else _config(max_iterations=config_budget)
    solve = ROUTES[route]
    if read == "refused":
        with pytest.raises(ValueError, match=r"max_iterations is given more than once, as .*max_iterations="):
            solve(config, max_iterations=given, verbose=False)
        return
    _run(lambda: solve(config, max_iterations=given, verbose=False))
    assert driver["budget"] == read


@pytest.mark.parametrize("name", ["tolerance", "absolute_tolerance", "verbose"])
@pytest.mark.parametrize("route", ["problem.solve", "FixedPointIterator, passed", "FictitiousPlayIterator, passed"])
def test_every_setting_given_twice_is_refused(route, name):
    """Each setting, not the budget alone, goes through the owner: given in the config and as an argument, refused."""
    value = {"tolerance": 1e-3, "absolute_tolerance": 1e-8, "verbose": False}[name]
    with pytest.raises(ValueError, match=rf"{name} is given more than once"):
        ROUTES[route](_config(**{name: value}), **{name: value})


def test_a_field_set_to_its_default_value_is_a_statement():
    """Set-ness decides, not the value (the user's rule): `PicardConfig(max_iterations=100)` sets the field though it
    equals the default, so an argument beside it is refused."""
    with pytest.raises(ValueError, match=r"max_iterations is given more than once"):
        _problem().solve(config=_config(max_iterations=100), max_iterations=2)


@pytest.mark.parametrize("route", ["problem.solve", "FixedPointIterator, passed", "FictitiousPlayIterator, passed"])
def test_a_field_set_to_none_states_nothing_only_where_its_type_admits_none(driver, route):
    """None states nothing in a field whose type admits None, where it is the field's own "none given": a config that
    sets ``absolute_tolerance=None`` beside the argument reads the argument, and one that sets it to a value is refused
    beside it, both ways. In a field whose type does not admit None, an assigned None is a statement, refused by its
    validation owner: ``max_iterations`` as at ba5186a8, ``tolerance``, which de43300e solved at 1e-6, and ``verbose``,
    which ba5186a8 read as False (review 1's B2; the user's ruling of 2026-12-01, 7313451735)."""
    _run(lambda: ROUTES[route](_config(absolute_tolerance=None), absolute_tolerance=1e-8, verbose=False))
    assert driver["absolute_tolerance"] == 1e-8
    with pytest.raises(ValueError, match=r"absolute_tolerance is given more than once"):
        ROUTES[route](_config(absolute_tolerance=1e-9), absolute_tolerance=1e-8)
    config = MFGSolverConfig()
    config.picard.max_iterations = None
    with pytest.raises(ValueError, match=r"max_iterations is a count of sweeps, an int >= 0, not None"):
        ROUTES[route](config)
    # The user's ruling of 2026-12-01 (7313451735): validation refuses None in max_iterations, tolerance and verbose.
    # At de43300e an assigned tolerance None solved at 1e-6 (review 2's R2)
    config = MFGSolverConfig()
    config.picard.tolerance = None
    with pytest.raises(ValueError, match=r"tolerance is a bound on the change one sweep makes, .* not None"):
        ROUTES[route](config)
    config = MFGSolverConfig()
    config.picard.verbose = None
    with pytest.raises(ValueError, match=r"verbose is whether the solve shows its progress, True or False, not None"):
        ROUTES[route](config)


def test_picardconfig_takes_the_spellings_its_loader_and_guide_promise(tmp_path):
    """`PicardConfig` validates after pydantic's coercion, so the YAML spellings `docs/user/configuration_system.md`
    promises load: PyYAML reads ``1e-8`` as a string and ``1.0e+3`` as a float. Review 1's B1: validated before the
    coercion, both were refused."""
    path = tmp_path / "solver.yaml"
    path.write_text("picard:\n  tolerance: 1e-8\n  max_iterations: 1.0e+3\n  absolute_tolerance: 1e-10\n")
    picard = load_solver_config(path).picard
    assert (picard.tolerance, picard.max_iterations, picard.absolute_tolerance) == (1e-8, 1000, 1e-10)


@pytest.mark.parametrize("budget", [False, True])
def test_a_bool_is_not_a_budget_on_any_route(tmp_path, budget):
    """A bool is not a count of sweeps: `PicardConfig` refuses it before pydantic would convert it to 0 or 1, and so a
    YAML ``off`` or ``on``; and the factory's config of its own refuses one assigned after the config was built, which its
    constructor would convert, as every other route refuses it (review 2's M-a). At 50c54240 each was accepted, as a
    budget of 0 or 1. numpy's bool is refused as Python's."""
    with pytest.raises(ValueError, match=r"max_iterations is a count of sweeps, an int >= 0, not (False|True)"):
        PicardConfig(max_iterations=budget)
    with pytest.raises(ValueError, match=r"max_iterations is a count of sweeps, an int >= 0, not np\.(False|True)_"):
        PicardConfig(max_iterations=np.bool_(budget))
    path = tmp_path / "solver.yaml"
    path.write_text(f"picard:\n  max_iterations: {'on' if budget else 'off'}\n")
    with pytest.raises(ValueError, match=r"max_iterations is a count of sweeps, an int >= 0, not (False|True)"):
        load_solver_config(path)
    assigned = MFGSolverConfig()
    assigned.picard.max_iterations = budget
    problem = _problem()
    with pytest.raises(ValueError, match=r"create_solver: config\.picard\.max_iterations is a count of sweeps"):
        SolverFactory.create_solver(
            problem,
            hjb_solver=HJBFDMSolver(problem),
            fp_solver=FPFDMSolver(problem),
            config=assigned,
            picard_tolerance=1e-3,
        )


def test_a_config_that_sets_no_field_yields_to_the_arguments_and_is_not_written(driver):
    """`MFGSolverConfig()` sets no field, so the arguments apply; and the caller's config is not written into (#3032).
    At ba5186a8 `problem.solve` wrote the caller's config from (7, 1e-14) to (2, 1e-3)."""
    config = _config(tolerance=1e-14)
    before = (config.model_dump(), set(config.picard.model_fields_set))
    _run(lambda: _problem().solve(config=config, max_iterations=2, verbose=False))
    assert (driver["budget"], driver["tolerance"]) == (2, 1e-14)
    assert (config.model_dump(), set(config.picard.model_fields_set)) == before
    _run(lambda: FixedPointIterator((p := _problem()), *_pair(p), config=MFGSolverConfig()).solve(max_iterations=2))
    assert driver["budget"] == 2


def test_two_configs_in_one_solve(driver):
    """The plan approver's application of the rule (#2922 plan v3, § 1): a field set in the held config and in a
    different config passed to `solve` is refused by name; a field set in one decides; the same object held and passed
    states it once. At ba5186a8 the passed config replaced the held one whole: 3 and 1e-06, the held 1e-14 dropped."""
    problem = _problem()
    with pytest.raises(ValueError, match=r"the constructor's config\.picard\.max_iterations and solve\(config=\)"):
        FixedPointIterator(problem, *_pair(problem), config=_config(max_iterations=7)).solve(
            config=_config(max_iterations=3)
        )
    _run(
        lambda: FixedPointIterator(problem, *_pair(problem), config=_config(tolerance=1e-14)).solve(
            config=_config(max_iterations=3), verbose=False
        )
    )
    assert (driver["budget"], driver["tolerance"]) == (3, 1e-14)
    same = _config(max_iterations=7, verbose=False)
    _run(lambda: FictitiousPlayIterator(problem, *_pair(problem), config=same).solve(config=same))
    assert driver["budget"] == 7


def test_problem_solve_with_nothing_given_reads_what_it_read_at_the_base(driver):
    """`problem.solve()` reads 100 sweeps, 1e-06, no absolute tolerance, verbose True and constant(0.5), as at
    ba5186a8 (#2922 plan v3, § 2.3; the approver's condition)."""
    _run(lambda: _problem().solve())
    assert (driver["budget"], driver["tolerance"], driver["absolute_tolerance"], driver["verbose"]) == (
        100,
        1e-6,
        None,
        True,
    )
    assert driver["damping"] == DampingPolicy.constant(0.5)


def test_a_route_whose_unset_config_yields_reads_the_routes_own_default(driver):
    """The two routes whose no-argument `verbose` changes (#2922 plan v3, § 2.3): FixedPoint holding `MFGSolverConfig()`
    and the factory's iterator read FixedPoint's own default, the terminal's, where at ba5186a8 they read
    `PicardConfig.verbose`'s True from a config nobody set."""
    _run(lambda: ROUTES["FixedPointIterator, held"](MFGSolverConfig()))
    assert driver["verbose"] is should_show_progress(None)
    _run(lambda: ROUTES["SolverFactory, held"](None))
    assert driver["verbose"] is should_show_progress(None)
    # FictitiousPlay's own default is True, with no config or one that sets nothing, as at ba5186a8
    _run(lambda: ROUTES["FictitiousPlayIterator, passed"](MFGSolverConfig()))
    assert driver["verbose"] is True


@pytest.mark.parametrize("verbose", [True, False])
def test_problem_solves_mode_log_reads_the_resolved_verbose(driver, mfg_caplog, verbose):
    """A config's `verbose`, set, governs `problem.solve`'s mode log too: at ba5186a8 the log read the raw argument, so
    a config's verbose=True with no argument logged nothing at ba5186a8 (its Auto Mode branch)."""
    with mfg_caplog.at_level(logging.INFO, logger="mfgarchon.core.mfg_problem"):
        _run(lambda: _problem().solve(config=_config(verbose=verbose)))
    assert any("Auto Mode" in message for message in mfg_caplog.messages) is verbose


@pytest.mark.parametrize("route", ["problem.solve", "FixedPointIterator, passed"])
def test_a_bad_value_assigned_into_a_config_is_refused_where_it_is_read(route):
    """The config models do not validate assignment: `c.picard.tolerance = -5.0` is accepted and marked set. The owner
    validates the value it returns, whichever source it came from (#2922 plan v3, § 2.2). At ba5186a8 -5.0 reached the
    verdict."""
    config = MFGSolverConfig()
    config.picard.tolerance = -5.0
    with pytest.raises(ValueError, match=r"config(=\))?\.picard\.tolerance is a bound on the change one sweep makes"):
        ROUTES[route](config)


def test_a_budget_of_zero_is_one_rule_and_runs_none():
    """`PicardConfig` reads `validate_budget`, #3002's owner, so 0 is accepted there as on every route, and runs none.
    At ba5186a8 `PicardConfig`'s `ge=1` refused it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _problem().solve(config=_config(max_iterations=0), verbose=False)
    assert result.iterations == 0


def _graph(tol):
    problems = [_problem(), _problem()]
    pairs = [_pair(p) for p in problems]
    return GraphMFGSolver(
        problems,
        AdjacencyCoupling(np.array([[0.0, 1.0], [1.0, 0.0]])),
        [h for h, _ in pairs],
        [f for _, f in pairs],
        max_iterations=1,
        tolerance=tol,
    )


def _regime(tol):
    problems = [_problem(), _problem()]
    pairs = [_pair(p) for p in problems]
    config = RegimeSwitchingConfig(transition_matrix=np.array([[-0.5, 0.5], [0.5, -0.5]]))
    return RegimeSwitchingIterator(
        problems, config, [h for h, _ in pairs], [f for _, f in pairs], max_iterations=1, tolerance=tol
    )


def _multi(tol):
    problems = [_problem(), _problem()]
    pairs = [_pair(p) for p in problems]
    multi = MultiPopulationProblem(populations=problems, population_names=["a", "b"])
    return MultiPopulationIterator(multi, [h for h, _ in pairs], [f for _, f in pairs]).solve(
        max_iterations=1, tolerance=tol
    )


# Each route given a tolerance: a callable that raises the refusal, or runs (to the spy's stop, or one sweep)
TOLERANCE_ROUTES = {
    "problem.solve": lambda tol: _problem().solve(tolerance=tol, verbose=False),
    "FixedPointIterator": lambda tol: FixedPointIterator((p := _problem()), *_pair(p)).solve(tolerance=tol),
    "FictitiousPlayIterator": lambda tol: FictitiousPlayIterator((p := _problem()), *_pair(p)).solve(
        tolerance=tol, verbose=False
    ),
    "NewtonMFGSolver": lambda tol: NewtonMFGSolver((p := _problem()), *_pair(p)).solve(tolerance=tol, verbose=False),
    "BlockGaussSeidelIterator": lambda tol: BlockGaussSeidelIterator((p := _problem()), *_pair(p)).solve(
        tolerance=tol, verbose=False
    ),
    "GraphMFGSolver": _graph,
    "RegimeSwitchingIterator": _regime,
    "MultiPopulationIterator": _multi,
}


@pytest.mark.parametrize("route", list(TOLERANCE_ROUTES))
@pytest.mark.parametrize("tol", [0.0, -1e-6, math.nan, math.inf, 1e-6], ids=["0", "negative", "nan", "inf", "control"])
def test_the_tolerance_has_one_rule_on_every_route(driver, route, tol):
    """0, a negative bound, NaN and inf are refused by `validate_tolerance` on every coupled route; a finite positive
    bound is accepted (the control). At ba5186a8 all three of 0.0, -1e-6 and NaN were accepted, and FixedPoint and
    FictitiousPlay turned 0.0 into 1e-6."""
    run = TOLERANCE_ROUTES[route]
    if tol == 1e-6:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.suppress(_Stop):
                run(tol)
        return
    with pytest.raises(ValueError, match=r"tolerance(=\))? is a bound on the change one sweep makes"):
        run(tol)


def test_the_expert_route_refuses_a_set_hjb_field_and_the_auto_route_reads_it(driver):
    """A hand-built solver states every setting of its side, so a field the caller set in `config.hjb` beside it is
    refused by name (the user's ruling of 2026-12-01). The same config on the Auto route builds its HJB solver at the
    set value, the control. At ba5186a8 the Expert route dropped the field with no error."""
    config = MFGSolverConfig(hjb=HJBConfig(newton=NewtonConfig(tolerance=1e-3)))
    problem = _problem()
    # The set sub-model `newton` is met first, then its set `tolerance`
    with pytest.raises(ValueError, match=r"newton is given more than once, as problem\.solve\(hjb_solver=\)"):
        problem.solve(config=config, hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem))
    # A sub-model the caller set is a statement too, and so is an assigned None, which NewtonConfig's tolerance does not
    # admit (review 1's M3 and B3)
    with pytest.raises(ValueError, match=r"newton is given more than once, as problem\.solve\(hjb_solver=\)"):
        problem.solve(
            config=MFGSolverConfig(hjb=HJBConfig(newton=NewtonConfig())),
            hjb_solver=HJBFDMSolver(problem),
            fp_solver=FPFDMSolver(problem),
        )
    assigned = MFGSolverConfig()
    assigned.hjb.newton.tolerance = None
    with pytest.raises(ValueError, match=r"tolerance is given more than once, as problem\.solve\(hjb_solver=\)"):
        problem.solve(config=assigned, hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem))
    # None in a field typed Any, whose own "none given" it is, states nothing; at 787cf8f6 it was refused as a second
    # statement (review 2's R1)
    assigned = MFGSolverConfig()
    assigned.fp.particle.external_particles = None
    _run(
        lambda: problem.solve(
            config=assigned, hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem), verbose=False
        )
    )
    _run(lambda: _problem().solve(config=config, verbose=False))
    assert driver["hjb_solver"].newton_tolerance == 1e-3


def test_the_convergence_wrapper_forwards_the_callers_settings_as_given(driver):
    """The wrapper decides no setting of the solve it wraps (#2922 plan v3, M9). At ba5186a8 its particle path forwarded
    its own 20 and `classical_tol` positionally, landing 20 in `config`: AttributeError, after a warning."""
    problem = _problem()
    solver = FixedPointIterator(problem, HJBFDMSolver(problem), FPParticleSolver(problem, num_particles=100))
    wrapped = wrap_solver_with_adaptive_convergence(solver, verbose=False, force_particle_mode=True)
    _run(lambda: wrapped.solve(max_iterations=3, tolerance=1e-3, verbose=False))
    assert (driver["budget"], driver["tolerance"]) == (3, 1e-3)


def test_the_factorys_keywords_are_statements_of_the_picard_fields(driver):
    """`max_picard_iterations=` states `config.picard.max_iterations`: beside a set field it is refused, and with no
    config the factory holds a config of its own. The caller's config is not written into. At ba5186a8 the keyword
    overwrote a set field, in a copy."""
    problem = _problem()
    with pytest.raises(ValueError, match=r"create_solver\(max_picard_iterations=\)"):
        SolverFactory.create_solver(
            problem,
            hjb_solver=HJBFDMSolver(problem),
            fp_solver=FPFDMSolver(problem),
            config=_config(max_iterations=7),
            max_picard_iterations=3,
        )
    caller = _config(tolerance=1e-14)
    before = caller.model_dump()
    iterator = SolverFactory.create_solver(
        problem,
        hjb_solver=HJBFDMSolver(problem),
        fp_solver=FPFDMSolver(problem),
        config=caller,
        max_picard_iterations=3,
    )
    assert caller.model_dump() == before
    _run(lambda: iterator.solve(verbose=False))
    assert (driver["budget"], driver["tolerance"]) == (3, 1e-14)
