"""#3018: which route reads a problem's inputs has one owner, the problem's declaration.

`MFGProblem._inputs_read_by_one_route` maps each input a problem holds that only one route reads, or none, to that
route or to None, with the advice a route that does not read it gives, from the problem's state when a route is built.
`refuse_what_this_route_does_not_read` reads it at every route's entry and compares the reader with the route's class
and its bases. Before, an input a `StochasticMFGProblem` or a `MultiPopulationMFGProblem` accepts and no solver on the
route reads was dropped with no error: common noise, a conditional input given without noise, a second population.

Admission (AGENTS.md § Admission): class 1, the mutants in #3018's PR body. The structural test is item 4's check: it
fails on a planted class that takes a problem and does not refuse it.
"""

from __future__ import annotations

import ast
import pickle
import re
import warnings
from pathlib import Path

import pytest

import numpy as np

import mfgarchon

PACKAGE = Path(mfgarchon.__file__).resolve().parent
REFUSAL = "refuse_what_this_route_does_not_read"


# ---- the structural check -------------------------------------------------------------------------------------------

ENTRIES = ("__init__", "solve")
# The classes under the roots that take a problem and are no route, each with where its problem has been refused
NOT_ROUTES = {
    "IterationState": "the iteration state a route builds for the problem it has refused",
    "ComposedHJBSource": "the HJB source compose_hjb_source builds inside a route, for the problem that route refused",
    "_DeferredProblemSolve": "it defers problem.solve(), which refuses, for each conditional problem CommonNoiseMFGSolver builds",
}


def _sources() -> dict[str, str]:
    roots = [PACKAGE / "alg", PACKAGE / "backends" / "strategies"]
    return {str(p.relative_to(PACKAGE)): p.read_text() for root in roots for p in sorted(root.rglob("*.py"))}


def _called(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def _problem_parameters(fn: ast.FunctionDef) -> list[tuple[str, bool]]:
    """Each parameter of ``fn`` that is a problem, by its name or its annotation, and whether it holds several."""
    a = fn.args
    found = []
    for arg in a.posonlyargs + a.args + a.kwonlyargs:
        annotation = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        if re.search(r"(^|_)problems?$", arg.arg) or "Problem" in annotation:
            several = arg.arg.endswith("problems") or "list[" in annotation or "MultiPopulationProblem" in annotation
            found.append((arg.arg, several))
    return found


def _refuses(fn: ast.FunctionDef, name: str, several: bool) -> bool:
    """Whether ``fn`` calls the refusal on the problem ``name``, or on each problem it holds inside a loop over it."""
    if not several:
        return any(
            isinstance(c, ast.Call) and _called(c) == REFUSAL and c.args and ast.unparse(c.args[0]) == name
            for c in ast.walk(fn)
        )
    for loop in (n for n in ast.walk(fn) if isinstance(n, ast.For)):
        over = {n.id for n in ast.walk(loop.iter) if isinstance(n, ast.Name)}
        target = ast.unparse(loop.target)
        if name in over and any(
            isinstance(c, ast.Call) and _called(c) == REFUSAL and c.args and ast.unparse(c.args[0]) == target
            for c in ast.walk(loop)
        ):
            return True
    return False


def classes_that_skip_the_refusal(sources: dict[str, str]) -> list[str]:
    """Each class in ``sources`` whose constructor or ``solve`` takes a problem, by a parameter named ``problem``,
    ``problems`` or ``*_problem`` or annotated with a problem class, and does not refuse it: by calling the refusal on it
    (on each, in a loop over it, where it holds several), or by handing it to a parent's same method that does. A class
    named twice is checked under each name; `NOT_ROUTES` holds the classes that take a problem and are no route."""
    classes: dict[str, list[tuple[str, ast.ClassDef]]] = {}
    for path, src in sources.items():
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ClassDef):
                classes.setdefault(node.name, []).append((path, node))

    def method(node: ast.ClassDef, name: str) -> ast.FunctionDef | None:
        return next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == name), None)

    def bases(path: str, node: ast.ClassDef) -> list[tuple[str, ast.ClassDef]]:
        found = []
        for base in node.bases:
            candidates = classes.get(ast.unparse(base).split(".")[-1], [])
            found += [c for c in candidates if c[0] == path] or candidates
        return found

    def own_or_inherited(path: str, node: ast.ClassDef, entry: str, seen: frozenset) -> ast.FunctionDef | None:
        fn = method(node, entry)
        if fn is not None:
            return fn
        for b_path, b in bases(path, node):
            if (b_path, b.name) not in seen:
                found = own_or_inherited(b_path, b, entry, seen | {(path, node.name)})
                if found is not None:
                    return found
        return None

    def refuses_each(path: str, node: ast.ClassDef, entry: str, seen: frozenset) -> bool:
        fn = method(node, entry)
        parents = [b for b in bases(path, node) if (b[0], b[1].name) not in seen]
        seen = seen | {(path, node.name)}
        if fn is None:  # inherited: the parent's decides
            return any(refuses_each(b_path, b, entry, seen) for b_path, b in parents)
        for parameter, several in _problem_parameters(fn):
            if _refuses(fn, parameter, several):
                continue
            handed = any(
                isinstance(c, ast.Call)
                and _called(c) == entry
                and any(isinstance(v, ast.Name) and v.id == parameter for v in c.args + [k.value for k in c.keywords])
                for c in ast.walk(fn)
            )
            # a parent's refuses the one problem it is handed, so several are refused here, in a loop
            if several or not handed or not any(refuses_each(b_path, b, entry, seen) for b_path, b in parents):
                return False
        return True

    skipped = set()
    for name, defs in classes.items():
        for path, node in defs:
            if name in NOT_ROUTES or any(ast.unparse(b) in ("Protocol", "ABC") for b in node.bases):
                continue
            for entry in ENTRIES:
                fn = own_or_inherited(path, node, entry, frozenset())
                if fn is not None and _problem_parameters(fn) and not refuses_each(path, node, entry, frozenset()):
                    skipped.add(name)
    return sorted(skipped)


def test_every_route_that_takes_a_problem_reaches_the_refusal():
    assert classes_that_skip_the_refusal(_sources()) == []
    sources = _sources()
    assert all(any(f"class {name}" in src for src in sources.values()) for name in NOT_ROUTES)


@pytest.mark.parametrize(
    "planted",
    [
        "class PlantedIterator(BaseCouplingIterator):\n    def __init__(self, problem):\n        self.problem = problem\n",
        "class PlantedSolver:\n    def __init__(self, problem, grid):\n        self.problem = problem\n",
        "class PlantedStrategy(ParticleStrategy):\n    def solve(self, m_initial, U_drift, problem):\n        return m_initial\n",
        "class PlantedScheme:\n    def __init__(self, problem):\n        self.problem = problem\n",
        "class PlantedSolver2:\n    def __init__(self, mfg_problem):\n        self.problem = mfg_problem\n",
        "class PlantedAnnotated:\n    def __init__(self, p: MFGProblem):\n        self.p = p\n",
        "class FixedPointIterator:\n    def __init__(self, problem):\n        self.problem = problem\n",
        "class PlantedSolver4:\n    def __init__(self, problem, other):\n        refuse_what_this_route_does_not_read(other, type(self))\n",
        "class PlantedCoupler(BaseCouplingIterator):\n    def __init__(self, problems):\n        super().__init__(problems[0])\n",
    ],
    ids=[
        "a subclass whose constructor reaches no parent's",
        "a class with no base",
        "a particle strategy",
        "a class named as no route is",
        "a problem parameter named mfg_problem",
        "a parameter annotated with a problem class",
        "a second class of an existing name",
        "the refusal called on another argument",
        "several problems, refused through the parent alone",
    ],
)
def test_the_structural_check_flags_a_planted_route(planted):
    """Rec S2 of review 1 of #3020 adds the last six plants, which the check's first predicate did not flag."""
    sources = _sources()
    sources["planted.py"] = planted
    assert classes_that_skip_the_refusal(sources) == [planted.split()[1].split("(")[0].rstrip(":")]


# ---- the pins -------------------------------------------------------------------------------------------------------

NT = 4


def _grid():
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import no_flux_bc

    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))


def _uniform(x):
    return 1.0


def _zero(x):
    return 0.0


def _components():
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents

    # module-level conditions, so a problem can be pickled
    return MFGComponents(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), m_initial=_uniform, u_terminal=_zero
    )


def _noise():
    from mfgarchon.core.stochastic.noise_processes import OrnsteinUhlenbeckProcess

    return OrnsteinUhlenbeckProcess(kappa=1.0, mu=0.0, sigma=0.5)


def _conditional_hamiltonian(x, p, m, theta):
    return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + theta * m


def _stochastic(cls=None, **kw):
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    return (cls or StochasticMFGProblem)(geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3, **kw)


def _with_noise(cls=None):
    return _stochastic(cls=cls, noise_process=_noise(), conditional_hamiltonian=_conditional_hamiltonian)


def _plain():
    from mfgarchon import MFGProblem

    return MFGProblem(geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)


def _multi():
    from mfgarchon.extensions.multi_population import MultiPopulationMFGProblem

    return MultiPopulationMFGProblem(
        num_populations=2, volatility=0.3, geometry=_grid(), components=_components(), T=0.3, Nt=NT
    )


def _on_a_network(**kw):
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    components = MFGComponents(hamiltonian=NetworkHamiltonian(), m_initial=lambda x: 1 / 9, u_terminal=_zero)
    return StochasticMFGProblem(
        geometry=GridNetwork(width=3, height=3), components=components, T=0.3, Nt=NT, volatility=0.3, **kw
    )


def _solve(problem):
    # the Picard tolerance equal to the HJB's Newton default, 1e-6, which a tighter one warns about (#1081)
    return problem.solve(max_iterations=2, tolerance=1e-6, verbose=False)


def _common_noise(problem, cls=None):
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver

    return (cls or CommonNoiseMFGSolver)(problem, num_noise_samples=2, parallel=False, seed=1)


def test_problem_solve_refuses_common_noise_by_name_naming_the_route_that_reads_it():
    """Q1 (the user's ruling of 2026-11-29): `problem.solve()` refuses a common-noise problem by name and names
    `CommonNoiseMFGSolver`, which solves it, the advice followed. Mutants: the refusal removed from `solve()`; the
    declaration empty; the reader renamed."""
    problem = _with_noise()
    with pytest.raises(
        NotImplementedError,
        match=r"problem\.solve\(\) does not read noise_process= \(read by CommonNoiseMFGSolver\), conditional_hamiltonian= "
        r"\(read by CommonNoiseMFGSolver\).*Solve it with CommonNoiseMFGSolver \(#3018\)",
    ):
        _solve(problem)
    assert np.all(np.isfinite(_common_noise(problem).solve().u_mean))


def test_a_subclass_of_the_reading_route_and_the_class_meta_builds_from_it_read_what_it_reads():
    """B-1 of review 1 of #3020: the reader is compared with the route's class and its bases, so a subclass of
    `CommonNoiseMFGSolver` solves the problem it solves, and `meta.create_optimized_solver` builds its class from it; a
    subclass of a route that does not read the noise still refuses it, and so does one whose base only shares the
    reader's name (S-1 of review 2), since the classes are compared by module and qualified name. Mutants: the route
    compared by its own name alone, as at 5685b53f; its bases compared by name alone, as at 888a49a1."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver
    from mfgarchon.meta import create_optimized_solver

    class OwnCommonNoise(CommonNoiseMFGSolver):
        pass

    class OwnFDM(HJBFDMSolver):
        pass

    assert np.all(np.isfinite(_common_noise(_with_noise(), cls=OwnCommonNoise).solve().u_mean))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        built = create_optimized_solver(CommonNoiseMFGSolver, _with_noise())
    assert type(built).__name__ == "OptimizedCommonNoiseMFGSolver"
    with pytest.raises(
        NotImplementedError, match=r"OwnFDM does not read noise_process= \(read by CommonNoiseMFGSolver\)"
    ):
        OwnFDM(_with_noise())

    class NamedLikeIt(type("CommonNoiseMFGSolver", (), {}), HJBFDMSolver):
        pass

    with pytest.raises(
        NotImplementedError, match=r"NamedLikeIt does not read noise_process= \(read by CommonNoiseMFGSolver\)"
    ):
        NamedLikeIt(_with_noise())


@pytest.mark.parametrize(
    ("given", "named"),
    [
        ({"conditional_hamiltonian": _conditional_hamiltonian}, "conditional_hamiltonian="),
        ({"conditional_terminal_cost": lambda x, theta: 5.0 + theta}, "conditional_terminal_cost="),
        ({"theta_initial": 3.0}, "theta_initial="),
    ],
)
def test_a_conditional_input_without_noise_is_refused_on_every_route_as_read_by_none(given, named):
    """B-1 of review 2 of #3017: a conditional input given without noise is read by no route, so `problem.solve()`, a
    grid solver and `CommonNoiseMFGSolver` each refuse it by name. Both remedies the advice gives are followed (S-4 of
    review 1 of #3020): built with a noise process, `CommonNoiseMFGSolver` solves it; built without it, the problem
    solves. Mutants: the declaration empty; `CommonNoiseMFGSolver`'s refusal removed (it then refuses for want of
    noise)."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    pattern = (
        rf"{named} \(no route #3018 ran reads it\), which this StochasticMFGProblem holds.*Build it with noise_process= "
        r"and conditional_hamiltonian= and solve it with CommonNoiseMFGSolver, or build it without them \(#3018\)"
    )
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) does not read " + pattern):
        _solve(_stochastic(**given))
    with pytest.raises(NotImplementedError, match=r"HJBFDMSolver does not read " + pattern):
        HJBFDMSolver(_stochastic(**given))
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver does not read " + pattern):
        _common_noise(_stochastic(**given))
    with_noise = _stochastic(
        **{"noise_process": _noise(), "conditional_hamiltonian": _conditional_hamiltonian, **given}
    )
    assert np.all(np.isfinite(_common_noise(with_noise).solve().u_mean))
    assert np.all(np.isfinite(np.asarray(_solve(_stochastic()).U)))


def test_the_declaration_is_read_when_the_route_is_built():
    """Items 11-12 of #3018's census amendment: the refusal reads the problem's state when a route is built. Noise set
    after construction is refused; a problem built with noise and then cleared solves; a pickled problem keeps its noise
    and is refused. Mutant: the declaration read from the constructor's arguments."""
    later = _stochastic()
    later.noise_process, later.conditional_hamiltonian = _noise(), _conditional_hamiltonian
    with pytest.raises(NotImplementedError, match=r"noise_process= \(read by CommonNoiseMFGSolver\)"):
        _solve(later)
    cleared = _with_noise()
    cleared.noise_process = cleared.conditional_hamiltonian = None
    assert np.all(np.isfinite(np.asarray(_solve(cleared).U)))
    with pytest.raises(NotImplementedError, match=r"noise_process= \(read by CommonNoiseMFGSolver\)"):
        _solve(pickle.loads(pickle.dumps(_with_noise())))


def test_the_declaration_is_read_again_by_each_route_built_on_one_problem():
    """Rec S3 of review 1 of #3020: two routes built on one problem, its state changed between them, each read the
    state at its own build. Mutant: the declaration kept from the first route built."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    problem = _stochastic()
    HJBFDMSolver(problem)
    problem.noise_process, problem.conditional_hamiltonian = _noise(), _conditional_hamiltonian
    with pytest.raises(NotImplementedError, match=r"HJBFDMSolver does not read noise_process="):
        HJBFDMSolver(problem)
    problem.noise_process = problem.conditional_hamiltonian = None
    HJBFDMSolver(problem)


def test_a_stochastic_problems_own_terminal_method_is_read_by_the_common_noise_route_alone():
    """Item 8 of #3018's census amendment, with M-3 and M-6 of review 1 of #3020: a `terminal_cost` or `g` of the
    problem's own, held alone, a method of its class or one set on it after construction, is read when a route is
    built, by `CommonNoiseMFGSolver` alone. With noise, that solver solves to the method's terminal value, and every
    other route refuses the method naming it; without noise, every route refuses it. Mutants: the method read at
    construction; its entry declared read by no route where the problem has noise."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    class OwnTerminal(StochasticMFGProblem):
        def terminal_cost(self, x):
            return 7.0

    late, late_without_noise = _with_noise(), _stochastic()
    late.g = late_without_noise.g = lambda x: 7.0
    for problem, held in ((_with_noise(cls=OwnTerminal), "a terminal_cost"), (late, "a g")):
        with pytest.raises(
            NotImplementedError,
            match=rf"HJBFDMSolver does not read .*{held} of its own \(read by CommonNoiseMFGSolver\)",
        ):
            HJBFDMSolver(problem)
        assert np.allclose(_common_noise(problem).solve().u_mean[-1], 7.0)
    for problem, held in ((_stochastic(cls=OwnTerminal), "a terminal_cost"), (late_without_noise, "a g")):
        with pytest.raises(
            NotImplementedError,
            match=rf"problem\.solve\(\) does not read {held} of its own \(no route #3018 ran reads it\)",
        ):
            _solve(problem)


def _terminal_cost_method(self, x):
    return 7.0


def _g_method(self, x):
    return 3.0


def _conditional_terminal_cost(x, theta):
    return 5.0 + theta


# Each terminal source, in the order `g_conditional` reads the first held, with its value at theta = 0
TERMINAL = {"conditional_terminal_cost=": 5.0, "a terminal_cost of its own": 7.0, "a g of its own": 3.0}
METHOD = {"a terminal_cost of its own": ("terminal_cost", _terminal_cost_method), "a g of its own": ("g", _g_method)}


def _holding(sources, of_class=(), noise=True):
    """A problem holding each terminal source in ``sources``: ``conditional_terminal_cost=`` given when it is built, a
    method of its class where named in ``of_class``, and otherwise set on it after it is built."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    methods = dict(METHOD[held] for held in sources if held in of_class)
    cls = type("OwnTerminals", (StochasticMFGProblem,), methods) if methods else None
    given = {"conditional_terminal_cost": _conditional_terminal_cost} if "conditional_terminal_cost=" in sources else {}
    if noise:
        given.update(noise_process=_noise(), conditional_hamiltonian=_conditional_hamiltonian)
    problem = _stochastic(cls=cls, **given)
    for held in sources:
        if held in METHOD and held not in of_class:
            name, method = METHOD[held]
            setattr(problem, name, method.__get__(problem))
    return problem


@pytest.mark.parametrize(
    ("sources", "of_class"),
    [
        (("conditional_terminal_cost=", "a terminal_cost of its own"), ()),
        (("conditional_terminal_cost=", "a g of its own"), ("a g of its own",)),
        (("a terminal_cost of its own", "a g of its own"), ("a terminal_cost of its own",)),
        (("a terminal_cost of its own", "a g of its own"), ("a g of its own",)),
        (("conditional_terminal_cost=", "a terminal_cost of its own", "a g of its own"), ()),
    ],
    ids=[
        "conditional, late terminal_cost",
        "conditional, class g",
        "class terminal_cost, late g",
        "late terminal_cost, class g",
        "all three, late",
    ],
)
def test_common_noise_reads_one_terminal_source_and_the_declaration_names_that_one(sources, of_class):
    """R2-B1 of review 2 of #3020: `g_conditional` reads the first terminal source the problem holds of
    `conditional_terminal_cost=`, a `terminal_cost` of its own and a `g` of its own, and the declaration names
    `CommonNoiseMFGSolver` the reader of that one and no route the reader of each other, from the one owner,
    `_terminal_sources_held`. So every route refuses the others by name, `CommonNoiseMFGSolver` included, and without
    noise every route refuses them all. The advice, run as worded: the problem given one terminal source, either one,
    and a noise process, `CommonNoiseMFGSolver` solves it, to that source's value where it is a method. Mutants: the
    declaration names every terminal source read by `CommonNoiseMFGSolver`; `g_conditional` reads `g` before
    `terminal_cost`; it reads a method of the problem's own before `conditional_terminal_cost=`."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    first, others = sources[0], sources[1:]
    problem = _holding(sources, of_class)
    read = [held for held, by in problem._inputs_read_by_one_route().items() if held in TERMINAL and by.route]
    assert read == [first]
    assert float(problem.g_conditional((0.5,), 0.0)) == TERMINAL[first]
    unread = ", ".join(rf"{re.escape(held)} \(no route #3018 ran reads it\)" for held in others)
    advice = re.escape(
        f"Give it one terminal source: with a noise process, CommonNoiseMFGSolver reads {first} and not "
        f"{' or '.join(others)} (#3018)."
    )
    with pytest.raises(NotImplementedError, match=rf"CommonNoiseMFGSolver does not read {unread}, which .*{advice}"):
        _common_noise(problem)
    with pytest.raises(
        NotImplementedError,
        match=rf"HJBFDMSolver does not read .*{re.escape(first)} \(read by CommonNoiseMFGSolver\).*{unread}.*{advice}",
    ):
        HJBFDMSolver(problem)
    with pytest.raises(NotImplementedError, match=rf"problem\.solve\(\) does not read .*{unread}.*{advice}"):
        _solve(_holding(sources, of_class, noise=False))
    for kept in (first, sources[-1]):
        solved = _common_noise(_holding((kept,), of_class)).solve().u_mean[-1]
        assert np.allclose(solved, TERMINAL[kept]) if kept in METHOD else np.all(np.isfinite(solved))


def test_the_components_terminal_condition_is_read_as_the_problem_was_built():
    """R2-M1 of review 2 of #3020: where the problem holds no other terminal source, `CommonNoiseMFGSolver` reads the
    components' terminal condition as the problem was built, as `problem.solve()` reads the terminal values built from
    it then, so one put on the components afterwards is read by neither. Mutant: `g_conditional` reads the components'
    terminal condition at the call, as at 888a49a1."""
    with_noise, without = _with_noise(), _stochastic()
    for problem in (with_noise, without):
        problem.components.u_terminal = lambda x: 7.0
    assert np.allclose(_common_noise(with_noise).solve().u_mean[-1], 0.0)
    assert np.allclose(np.asarray(_solve(without).U)[-1], 0.0)


def test_a_multi_population_problem_is_refused_on_every_route():
    """Q2 (the user's ruling of 2026-11-29): no route reads a `MultiPopulationMFGProblem`'s populations, so each refuses
    it by name, advising an `MFGProblem` for the population to solve, which solves (M-1 of review 1 of #3020). Mutant:
    its declaration empty."""
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver

    pattern = (
        r"does not read num_populations=2, with its coupling_matrix, population_labels and per-population methods "
        r"\(no route #3018 ran reads it\).*Build an MFGProblem for the population to solve \(#3018\)"
    )
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) " + pattern):
        _solve(_multi())
    with pytest.raises(NotImplementedError, match=r"FPFDMSolver " + pattern):
        FPFDMSolver(_multi())
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver " + pattern):
        _common_noise(_multi())
    assert np.all(np.isfinite(np.asarray(_solve(_plain()).U)))


def test_on_a_network_no_route_reads_the_noise_inputs():
    """M-2 of review 1 of #3020: on a network, the network solvers refuse the Hamiltonian of each conditional problem
    `CommonNoiseMFGSolver` builds, so the declaration names no reader there. Every route refuses the noise inputs,
    `CommonNoiseMFGSolver` included, and the problem built without them, as the advice says, is built. Mutant: the
    network's branch removed, so the declaration names `CommonNoiseMFGSolver` there."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    pattern = (
        r"does not read noise_process= \(no route #3018 ran reads it\), conditional_hamiltonian= \(no route #3018 ran "
        r"reads it\).*Build it without them: on a network, the conditional problems CommonNoiseMFGSolver builds are "
        r"refused, since their Hamiltonian is not a NetworkHamiltonian \(#3018\)"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for route in (NetworkHJBSolver, _common_noise):
            name = "NetworkHJBSolver" if route is NetworkHJBSolver else "CommonNoiseMFGSolver"
            with pytest.raises(NotImplementedError, match=rf"{name} " + pattern):
                route(_on_a_network(noise_process=_noise(), conditional_hamiltonian=_conditional_hamiltonian))
        NetworkHJBSolver(_on_a_network())


ROUTES = [
    "HJBHowardSolver",
    "MultiPopulationIterator",
    "MFGResidual",
    "CPUParticleStrategy",
    "GraphMFGSolver, its second problem",
    "RegimeSwitchingIterator, its second problem",
    "FixedPointIterator over pairs on another problem",
]


def _build(route: str, problem):
    """``route`` built over ``problem`` as the problem it is handed, its other solvers on a plain problem."""
    from mfgarchon.alg.numerical.coupling import FixedPointIterator
    from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
    from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
    from mfgarchon.alg.numerical.coupling.mfg_residual import MFGResidual
    from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
    from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_gfdm import HJBGFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_howard import HJBHowardSolver
    from mfgarchon.backends.strategies.particle_strategies import CPUParticleStrategy
    from mfgarchon.core.multi_population import MultiPopulationProblem
    from mfgarchon.core.regime_switching import RegimeSwitchingConfig

    plain = _plain()
    hjb, fp = HJBFDMSolver(plain), FPFDMSolver(plain)
    if route == "HJBHowardSolver":
        # a build that solves on a plain problem (Rec S1 of review 1 of #3020), its stencils from a solver on another
        points = np.linspace(0.0, 1.0, 11)[:, None]
        stencils = HJBGFDMSolver(plain, collocation_points=points, boundary_indices=np.array([0, 10]), delta=0.25)
        return HJBHowardSolver(problem, stencil_provider=stencils, alpha_star=lambda t_idx, x, p, m: -p, max_iter=5)
    if route == "MultiPopulationIterator":
        return MultiPopulationIterator(MultiPopulationProblem(populations=[plain, problem]), [hjb, hjb], [fp, fp])
    if route == "MFGResidual":
        return MFGResidual(problem, hjb, fp)
    if route == "CPUParticleStrategy":
        return CPUParticleStrategy().solve(np.ones(11), np.zeros((NT + 1, 11)), problem, 100, 0.1, False, None, None)
    if route.startswith("GraphMFGSolver"):
        coupling = AdjacencyCoupling(np.array([[0.0, 1.0], [1.0, 0.0]]))
        return GraphMFGSolver([plain, problem], coupling, [hjb, hjb], [fp, fp])
    if route.startswith("RegimeSwitchingIterator"):
        config = RegimeSwitchingConfig(transition_matrix=np.array([[-0.5, 0.5], [0.5, -0.5]]))
        return RegimeSwitchingIterator([plain, problem], config, [hjb, hjb], [fp, fp])
    return FixedPointIterator(problem, hjb, fp)


@pytest.mark.parametrize("route", ROUTES)
def test_each_route_reaching_no_base_reads_the_declaration_of_the_problem_it_is_handed(route):
    """Items 1, 2, 4 and 5 of #3018's census amendment: a route whose constructor reaches no base, a particle strategy,
    the problems past the first that a multi-problem coupler holds, and a coupler handed solvers built on another
    problem, each refuse the problem they are handed. Each build but the particle strategy's is built on a plain problem
    first; that strategy's `solve` raises on every call before reading its problem (#1919), and its refusal sits in
    front of it. Mutants: each route's call removed."""
    pattern = rf"{route.split(',')[0].split(' over')[0]} does not read noise_process= \(read by CommonNoiseMFGSolver\)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if route != "CPUParticleStrategy":
            _build(route, _plain())
        with pytest.raises(NotImplementedError, match=pattern):
            _build(route, _with_noise())


def test_a_coupler_on_one_problem_is_handed_no_solver_built_on_a_problem_it_refuses():
    """The reverse pairing of item 5 of #3018's census amendment (Rec S6 of review 1 of #3020): each solver refuses the
    problem it is built on, so a coupler on a plain problem is never handed one built on a common-noise problem. Mutant:
    `BaseMFGSolver`'s call removed."""
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    with pytest.raises(NotImplementedError, match=r"HJBFDMSolver does not read noise_process="):
        HJBFDMSolver(_with_noise())
    with pytest.raises(NotImplementedError, match=r"FPFDMSolver does not read noise_process="):
        FPFDMSolver(_with_noise())


def test_a_stochastic_problem_refuses_its_grid_parameters_beside_a_geometry():
    """Item 7 of #3018's census amendment: `xmin=`, `xmax=` and `Nx=` set the domain only where no geometry is given, so
    beside `geometry=` they are refused; alone, each given or left out, they build the grid, [0, 1] with 51 intervals
    where none is given (Rec S4 of review 1 of #3020). Mutant: the refusal removed; each default changed."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    refused = r"given xmin=, Nx= beside geometry=, and with geometry= given they are not read"
    with pytest.raises(ValueError, match=refused):
        _stochastic(xmin=5.0, Nx=99)
    with pytest.raises(ValueError, match=refused):  # S-3 of review 2 of #3020
        StochasticMFGProblem(geometry=None, xmin=5.0, Nx=99, components=_components(), T=0.3, Nt=NT, volatility=0.3)

    def grid(**given):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the uniform density's mass is the domain's length, here not 1
            geometry = StochasticMFGProblem(components=_components(), T=0.3, Nt=NT, volatility=0.3, **given).geometry
        (lo,), (hi,) = geometry.get_bounds()
        return float(lo), float(hi), geometry.get_grid_shape()[0]

    assert grid() == (0.0, 1.0, 52)
    assert grid(Nx=10) == (0.0, 1.0, 11)
    assert grid(xmin=0.5) == (0.5, 1.0, 52)
    assert grid(xmax=3.0) == (0.0, 3.0, 52)
    assert grid(xmin=2.0, xmax=3.0, Nx=10) == (2.0, 3.0, 11)
