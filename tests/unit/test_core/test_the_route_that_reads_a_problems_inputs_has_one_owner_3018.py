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


def _components(cost=1.0, u_terminal=_zero):
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents

    # module-level conditions, so a problem can be pickled
    return MFGComponents(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=cost)),
        m_initial=_uniform,
        u_terminal=u_terminal,
    )


def _noise():
    from mfgarchon.core.stochastic.noise_processes import OrnsteinUhlenbeckProcess

    return OrnsteinUhlenbeckProcess(kappa=1.0, mu=0.0, sigma=0.5)


def _conditional_hamiltonian(x, p, m, theta):
    return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + theta * m


def _stochastic(cls=None, components=None, **kw):
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    kw = {"geometry": _grid(), "T": 0.3, "Nt": NT, "volatility": 0.3, **kw}
    return (cls or StochasticMFGProblem)(components=components or _components(), **kw)


def _with_noise(cls=None, **kw):
    return _stochastic(
        cls=cls, **{"noise_process": _noise(), "conditional_hamiltonian": _conditional_hamiltonian, **kw}
    )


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


def _half_square(x):
    return 0.5 * np.asarray(x[0], dtype=float) ** 2


def _linear(x):
    return np.asarray(x[0], dtype=float)


def _two(x):
    return 2.0


def _seven(x):
    return 7.0


def _conditional_terminal_cost(x, theta):
    return 5.0 + theta


class _ZeroPath:
    """A noise process whose sample_path draws the path 0 at every time, so a terminal cost reading theta_T reads 0."""

    def sample_path(self, T, Nt, theta0=None, seed=None):
        return np.zeros(Nt + 1)


def test_with_noise_the_conditional_inputs_replace_the_components_hamiltonian_and_terminal_condition():
    """Ruling (A) of 2026-11-30 (#3018, line 34): with a noise process, `CommonNoiseMFGSolver` solves each conditional
    problem with `conditional_hamiltonian=` in place of the components' Hamiltonian, and with
    `conditional_terminal_cost=` in place of their `u_terminal`, or, where that is not given, with that `u_terminal`. So
    the components' Hamiltonian (control cost 5 against 1) moves `problem.solve()` without noise and not
    `CommonNoiseMFGSolver`, and their `u_terminal` (x^2/2 against x) moves `CommonNoiseMFGSolver` where
    `conditional_terminal_cost=` is not given and not where it is. Mutants: the conditional problem keeps the components'
    Hamiltonian; `g_conditional` reads the components' `u_terminal` before `conditional_terminal_cost=`; it reads none
    where `conditional_terminal_cost=` is not given."""

    def u_mean(cost=1.0, u_terminal=_zero, **kw):
        return _common_noise(_with_noise(components=_components(cost, u_terminal), **kw)).solve().u_mean

    def plain_u(cost):
        return np.asarray(_solve(_stochastic(components=_components(cost, _half_square))).U)

    # u_T = x^2/2, so that the gradient the control cost scales is not zero
    assert not np.array_equal(plain_u(5.0), plain_u(1.0))
    np.testing.assert_array_equal(u_mean(5.0, _half_square), u_mean(1.0, _half_square))
    assert not np.array_equal(u_mean(u_terminal=_half_square), u_mean(u_terminal=_linear))
    conditional = {"conditional_terminal_cost": _conditional_terminal_cost}
    np.testing.assert_array_equal(
        u_mean(u_terminal=_half_square, **conditional), u_mean(u_terminal=_linear, **conditional)
    )


def _own_terminal_cost(self, x):
    return 7.0


def _own_g(self, x):
    return 3.0


def _own_method(self, *args, **kwargs):
    raise AssertionError("a retired hook was called")


# Each retired hook (#3018, line 35), with a definition of it the problem's class or the problem itself can hold
RETIRED = {
    "terminal_cost": _own_terminal_cost,
    "g": _own_g,
    **dict.fromkeys(
        ("H_conditional", "g_conditional", "sample_noise_path", "create_conditional_problem", "has_common_noise"),
        _own_method,
    ),
}


@pytest.mark.parametrize("how", ["of its class", "set on it", "set on it, pickled"])
@pytest.mark.parametrize("name", list(RETIRED))
def test_each_retired_hook_is_refused_by_name_on_every_route(name, how):
    """The user's ruling of 2026-11-30 (#3018, line 35): a `terminal_cost` or `g` of the problem's own, and its own
    `H_conditional`, `g_conditional`, `sample_noise_path`, `create_conditional_problem` or `has_common_noise`, a method
    of its class or one set on it, kept through pickling, are refused by name by `problem.solve()`, `HJBFDMSolver` and
    `CommonNoiseMFGSolver`, with and without noise, each with the input that gives it as advice. Mutants: the terminal
    sources not declared; the overrides not declared; an override looked up on the class alone."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.core.stochastic.stochastic_problem import (
        _RETIRED_OVERRIDES,
        _RETIRED_TERMINAL_ADVICE,
        StochasticMFGProblem,
    )

    advice = re.escape(_RETIRED_OVERRIDES.get(name, _RETIRED_TERMINAL_ADVICE))
    cls = type("OwnHook", (StochasticMFGProblem,), {name: RETIRED[name]}) if how == "of its class" else None
    for problem in (_with_noise(cls=cls), _stochastic(cls=cls)):
        if how != "of its class":
            setattr(problem, name, RETIRED[name])
        if how == "set on it, pickled":
            problem = pickle.loads(pickle.dumps(problem))
        held = rf"its own {name} \(no route #3018 ran reads it\)"
        with pytest.raises(NotImplementedError, match=rf"problem\.solve\(\) does not read .*{held}.*{advice}"):
            _solve(problem)
        with pytest.raises(NotImplementedError, match=rf"HJBFDMSolver does not read .*{held}.*{advice}"):
            HJBFDMSolver(problem)
        with pytest.raises(NotImplementedError, match=rf"CommonNoiseMFGSolver does not read .*{held}.*{advice}"):
            _common_noise(problem)


def test_a_retired_hook_is_refused_on_a_network():
    """The user's ruling of 2026-11-30 (#3018, line 35): on a network too, a `g` of the problem's own is refused by
    name. Mutant: the retired terminal sources not declared."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    problem = _on_a_network()
    problem.g = _own_g
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError, match=r"NetworkHJBSolver does not read its own g \(no route #3018"):
            NetworkHJBSolver(problem)


@pytest.mark.parametrize("value", [0.0, np.poly1d([7.0])], ids=["0.0", "poly1d"])
def test_a_terminal_source_of_its_own_is_held_where_it_is_not_none(value):
    """MF-2 of review 3 of #3020: held means not None. A `terminal_cost` set to 0.0, which is falsy, or to
    `np.poly1d([7.0])`, callable and of length 0, is refused by name; `conditional_terminal_cost=` given and then set to
    None is not held, and `CommonNoiseMFGSolver` then reads the components' `u_terminal`, 2 here. Mutant: held read as
    truthy."""
    problem = _with_noise()
    problem.terminal_cost = value
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver does not read its own terminal_cost \(no"):
        _common_noise(problem)
    cleared = _with_noise(components=_components(u_terminal=_two), conditional_terminal_cost=_conditional_terminal_cost)
    cleared.conditional_terminal_cost = None
    assert np.allclose(_common_noise(cleared).solve().u_mean[-1], 2.0)


class _SolveOnce:
    """A conditional solver factory: the conditional problem's own solve, in two iterations."""

    def __init__(self, problem):
        self.problem = problem

    def solve(self):
        return _solve(self.problem)


def test_the_advice_for_each_retired_hook_run_as_worded():
    """The advice, run (#3018, line 35). Each retired hook's advice, followed, builds a problem a route solves: a
    terminal cost that reads no noise given as the components' `u_terminal` solves to it, 7; one that reads the noise
    given as `conditional_terminal_cost=` solves to 5 + theta_T, 5 on a path of zeros; `H_conditional` given as
    `conditional_hamiltonian=`, and `create_conditional_problem`'s inputs given to the constructor, solve; a path given as
    `noise_process=`, an object whose `sample_path(T, Nt, theta0, seed)` draws it, solves; and for `has_common_noise`, the
    problem built without a noise process solves with `problem.solve()`."""
    seven = _with_noise(components=_components(u_terminal=_seven))
    assert np.allclose(_common_noise(seven).solve().u_mean[-1], 7.0)
    on_zeros = _with_noise(noise_process=_ZeroPath(), conditional_terminal_cost=_conditional_terminal_cost)
    assert np.allclose(_common_noise(on_zeros).solve().u_mean[-1], 5.0)
    assert np.all(np.isfinite(_common_noise(_with_noise()).solve().u_mean))
    assert np.all(np.isfinite(_common_noise(_with_noise(noise_process=_ZeroPath())).solve().u_mean))
    assert np.all(np.isfinite(np.asarray(_solve(_stochastic()).U)))


def _overriding(name):
    """A StochasticMFGProblem subclass with its own ``name``: a method or property that defers to the class's, or, for a
    name no class on its MRO defines, a value."""
    import inspect

    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    static = inspect.getattr_static(StochasticMFGProblem, name, None)
    if static is None:
        own = 0.1
    elif isinstance(static, property):
        own = property(static.fget, static.fset)
    else:

        def own(self, *args, **kwargs):
            return static(self, *args, **kwargs)

    return type(f"Own_{name}", (StochasticMFGProblem,), {name: own})


def _read_off_a_problem():
    from mfgarchon.core.route_inputs import READ_OFF_A_PROBLEM

    return READ_OFF_A_PROBLEM


@pytest.mark.parametrize("name", sorted(_read_off_a_problem()))
def test_with_noise_an_override_of_what_a_route_reads_is_refused_by_name(name):
    """Items 24 and 30 (#3018, line 36): with a noise process, `CommonNoiseMFGSolver` solves each conditional problem as
    an MFGProblem built from the problem's inputs and reaches none of the names `READ_OFF_A_PROBLEM` lists on it, so a
    subclass's own of each is refused by name, with the input that gives what it gives as advice. Without a noise process
    the declaration lists none of them: an MFGProblem's, stage 2's (#3019). Mutants: the overrides not declared with
    noise; declared without it."""
    from mfgarchon.core.stochastic.stochastic_problem import _UNDER_NOISE_GIVE

    gives = _read_off_a_problem()[name]
    cls = _overriding(name)
    advice = re.escape(f"reads no override of what gives {gives}: {_UNDER_NOISE_GIVE[gives]}")
    with pytest.raises(
        NotImplementedError,
        match=rf"CommonNoiseMFGSolver does not read its own {name} \(no route #3018 ran reads it\).*{advice}",
    ):
        _common_noise(_with_noise(cls=cls))
    assert list(_stochastic(cls=cls)._inputs_read_by_one_route()) == []


def _supplying(name):
    """A StochasticMFGProblem subclass whose ``__getattr__`` supplies ``name``, which no class on its MRO defines."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    def supplies(self, attribute):
        if attribute == name:
            return 0.1
        raise AttributeError(attribute)

    return type(f"Supplies_{name}", (StochasticMFGProblem,), {"__getattr__": supplies})


@pytest.mark.parametrize("name", ["Dx", "nu"])
def test_with_noise_a_name_the_class_does_not_define_is_refused_wherever_the_problem_has_it(name):
    """Item 36 (#3018, line 36): `StochasticMFGProblem` defines no `Dx` or `nu`, so a problem's own is held wherever
    the problem has the name at all, as a route that reads it by getattr finds it: through a ``__getattr__`` as well as
    on the instance or its class. Without noise the declaration lists it not. Mutant: the comparison through
    `inspect.getattr_static` alone, as at 662c5d8a, which does not see a ``__getattr__``."""
    cls = _supplying(name)
    with pytest.raises(
        NotImplementedError, match=rf"CommonNoiseMFGSolver does not read its own {name} \(no route #3018 ran reads it\)"
    ):
        _common_noise(_with_noise(cls=cls))
    assert list(_stochastic(cls=cls)._inputs_read_by_one_route()) == []


def test_each_public_method_of_a_stochastic_problem_is_a_retired_hook():
    """Line 35 (#3018): each public method `StochasticMFGProblem` defines is one `CommonNoiseMFGSolver` called on the
    problem before #3018 (7266038817, part H) and the declaration now retires, so a method added to the class is
    classified here: retired with its advice, or read by a route and declared. The class's inputs are attributes the
    constructor sets, not methods. Mutant: a public method planted on the class."""
    from mfgarchon.core.stochastic.stochastic_problem import _RETIRED_OVERRIDES, StochasticMFGProblem

    assert {name for name in vars(StochasticMFGProblem) if not name.startswith("_")} == set(_RETIRED_OVERRIDES)


def test_the_advice_for_each_kind_of_override_run_as_worded():
    """The advice, run (#3018, line 36): for each kind of name `READ_OFF_A_PROBLEM` lists, the input the advice names,
    given, builds a problem `CommonNoiseMFGSolver` solves: `conditional_hamiltonian=`; the components' `m_initial`;
    `conditional_terminal_cost=`, or the components' `u_terminal`; `geometry=`; `volatility=` with `volatility_kind=`;
    and `conditional_solver_factory=`."""
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver

    given = [
        _with_noise(components=_components(u_terminal=_two)),
        _with_noise(conditional_terminal_cost=_conditional_terminal_cost),
        _with_noise(volatility=np.full(11, 0.3), volatility_kind="field"),
    ]
    for problem in given:
        assert np.all(np.isfinite(_common_noise(problem).solve().u_mean))
    factory = CommonNoiseMFGSolver(
        _with_noise(), num_noise_samples=2, parallel=False, seed=1, conditional_solver_factory=_SolveOnce
    )
    assert np.all(np.isfinite(factory.solve(verbose=False).u_mean))


def _package_sources() -> dict[str, str]:
    return {str(p.relative_to(PACKAGE)): p.read_text() for p in sorted(PACKAGE.rglob("*.py"))}


# Stage 2's (#3019): each name on MFGProblem's MRO, or read by getattr off a problem, that no route #3018's census ran
# reaches (7266038817, parts H2 and H3). Which routes read each, and what a route does with an override of one, is
# stage 2's to decide, for every MFGProblem.
NO_ROUTE_RAN_READS = frozenset(
    {
        "Nt_points", "coupling_energy", "dH_dm", "dH_dp", "declared_terminal_coupling", "diffusion",
        "get_computational_cost_estimate", "get_final_u", "get_hjb_hamiltonian_jacobian_contrib",
        "get_hjb_residual_m_coupling_term", "get_initial_m", "get_m_init", "get_problem_info", "get_solver_info",
        "has_state_dependent_coefficients", "is_cartesian", "is_implicit", "terminal_energy", "with_conditions",
        "with_domain", "with_model", "hamiltonian", "running_cost", "initial_density", "Nx", "periodic", "x_max",
        "x_min", "xmax", "xmin", "y_max", "y_min", "z_max", "z_min",
    }
)  # fmt: skip


def _names_a_route_could_read() -> set[str]:
    """Each public name a class of MFGProblem's MRO defines, and each name read by getattr off a variable whose name
    holds "prob" under mfgarchon/, less what a built MFGProblem holds as its own attributes, whose assignment after
    construction is stage 2's (#3019), and StochasticMFGProblem's own methods, which line 35 retires."""
    from mfgarchon import MFGProblem
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    on_mro = {n for c in MFGProblem.__mro__ if c is not object for n in vars(c) if not n.startswith("_")}
    read = re.compile(r'getattr\(\s*(?:self\.)?_?[a-z_]*prob[a-z_]*,\s*"([A-Za-z_0-9]+)"')
    by_getattr = {name for source in _package_sources().values() for name in read.findall(source)}
    own = set(vars(StochasticMFGProblem)) - set(vars(MFGProblem))
    return (on_mro | by_getattr) - set(vars(_plain())) - own


def test_each_name_a_route_could_read_off_a_problem_is_classified():
    """Item 4's check for line 36's owner (#3018): each name a route could read off a problem is in `READ_OFF_A_PROBLEM`,
    in stage 2's allowances, or `solve`, the route itself; the two sets are disjoint, and each allowance is a name still
    found. Known pin gap: an allowance a route starts reading is not seen (stage 2's)."""
    from mfgarchon.core.route_inputs import READ_OFF_A_PROBLEM

    assert _names_a_route_could_read() == set(READ_OFF_A_PROBLEM) | NO_ROUTE_RAN_READS | {"solve"}
    assert not set(READ_OFF_A_PROBLEM) & NO_ROUTE_RAN_READS


def test_the_classification_flags_a_planted_name(monkeypatch):
    """The check above fails on a name nothing classifies: a public method planted on MFGProblem."""
    from mfgarchon import MFGProblem
    from mfgarchon.core.route_inputs import READ_OFF_A_PROBLEM

    monkeypatch.setattr(MFGProblem, "planted_reader", lambda self: None, raising=False)
    assert _names_a_route_could_read() - set(READ_OFF_A_PROBLEM) - NO_ROUTE_RAN_READS - {"solve"} == {"planted_reader"}


def _source_hjb(t, x, m):
    return np.full(np.shape(m), 1.0)


def _source_fp(t, x, m):
    return np.full(np.shape(m), 0.1)


def _ones(v):
    return np.full(np.shape(v), 1.0)


@pytest.mark.parametrize("name", ["source_term_hjb", "source_term_fp", "nonlocal_operator"])
def test_common_noise_reads_a_source_or_operator_set_after_construction(name):
    """Line 37 (#3018): `CommonNoiseMFGSolver` reads `source_term_hjb`, `source_term_fp` and `nonlocal_operator` where the
    problem holds them when it builds each conditional problem, as `problem.solve()` reads them at the solve, so one set
    after construction solves as one given at it, and moves the solve. Mutant: the conditional problem built from them
    as given at construction, as at e2409a65."""
    from scipy.sparse.linalg import LinearOperator

    value = {"source_term_hjb": _source_hjb, "source_term_fp": _source_fp}.get(name) or LinearOperator(
        (11, 11), matvec=_ones, dtype=float
    )
    late = _with_noise()
    setattr(late, name, value)
    given = _common_noise(_with_noise(**{name: value})).solve().u_mean
    np.testing.assert_array_equal(_common_noise(late).solve().u_mean, given)
    assert not np.array_equal(given, _common_noise(_with_noise()).solve().u_mean)


def test_common_noise_reads_a_conditional_terminal_cost_set_after_construction():
    """MF-1 of review 3 of #3020: `conditional_terminal_cost=` set after construction is read, by the declaration and by
    `g_conditional`, so `CommonNoiseMFGSolver` solves to it: 5 + theta_T, 5 on a path of zeros. Mutant: `g_conditional`
    reads a copy taken at construction."""
    problem = _with_noise(noise_process=_ZeroPath())
    problem.conditional_terminal_cost = _conditional_terminal_cost
    assert np.allclose(_common_noise(problem).solve().u_mean[-1], 5.0)


def test_the_components_terminal_condition_is_read_as_the_problem_was_built():
    """R2-M1 of review 2 of #3020, built nonzero by SF-4 of review 3: where `conditional_terminal_cost=` is not given,
    `CommonNoiseMFGSolver` reads the components' terminal condition as the problem was built, 2 here, as
    `problem.solve()` reads the terminal values built from it then, so one put on the components afterwards, 7, is read
    by neither. Mutant: `g_conditional` reads the components' terminal condition at the call, as at 888a49a1."""
    with_noise, without = (
        _with_noise(components=_components(u_terminal=_two)),
        _stochastic(components=_components(u_terminal=_two)),
    )
    for problem in (with_noise, without):
        problem.components.u_terminal = _seven
    assert np.allclose(_common_noise(with_noise).solve().u_mean[-1], 2.0)
    assert np.allclose(np.asarray(_solve(without).U)[-1], 2.0)


def _in_the_model_form(noise=True, cost=1.0, cls=None, **kw):
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.model import Conditions, Model
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    model = Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=cost)), volatility=0.3)
    conditions = Conditions(m_initial=_uniform, u_terminal=_zero, T=0.3)
    given = {"noise_process": _noise(), "conditional_hamiltonian": _conditional_hamiltonian} if noise else {}
    # the subclass's own defaults for geometry, volatility and T set aside, as the form needs (#2573, 7263244963)
    return (cls or StochasticMFGProblem)(
        model=model, domain=_grid(), conditions=conditions, Nt=NT, geometry=None, volatility=None, T=None, **given, **kw
    )


def test_in_the_model_form_no_route_reads_the_noise_inputs():
    """Line 38 (#3018): `CommonNoiseMFGSolver` builds its conditional problems from the components, not from a model,
    domain and conditions, so in that form the declaration names no route for the noise inputs and every route refuses
    them, `CommonNoiseMFGSolver` included, with the advice to build the problem in the components= form or without them.
    The advice, run: built in the components= form, `CommonNoiseMFGSolver` solves it; built without them, the problem
    solves. Mutant: the form's branch removed, so the declaration names `CommonNoiseMFGSolver`, which then fails to build
    a conditional problem."""
    pattern = (
        r"does not read noise_process= \(no route #3018 ran reads it\), conditional_hamiltonian= \(no route #3018 ran "
        r"reads it\).*Build it in the components= form with noise_process= and conditional_hamiltonian=, and solve it "
        r"with CommonNoiseMFGSolver, which builds its conditional problems from the components and not from a model, "
        r"domain and conditions; or build it without them \(#3018\)"
    )
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) " + pattern):
        _solve(_in_the_model_form())
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver " + pattern):
        _common_noise(_in_the_model_form())
    assert np.all(np.isfinite(_common_noise(_with_noise()).solve().u_mean))
    assert np.all(np.isfinite(np.asarray(_solve(_in_the_model_form(noise=False)).U)))


def _new_components():
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.model import Conditions, Model

    return {
        "model": Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=2.0)), volatility=0.3),
        "conditions": Conditions(m_initial=_uniform, u_terminal=_two, T=0.3),
        "domain": _grid(),
    }


def _own_g_in_the_model_form():
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    return _in_the_model_form(noise=False, cls=type("OwnG", (StochasticMFGProblem,), {"g": _own_g}))


# The advice the declaration gives in the model/domain/conditions form for the noise inputs and theta_initial=, and for a
# terminal source of the problem's own (#3018)
_IN_THE_COMPONENTS_FORM = (
    "Build it in the components= form with noise_process= and conditional_hamiltonian=, and solve it with "
    "CommonNoiseMFGSolver, which builds its conditional problems from the components and not from a model, domain and "
    "conditions; or build it without them"
)
_AS_U_TERMINAL = (
    "Give it as the components' u_terminal, or as conditional_terminal_cost= where it reads the noise's final value"
)


@pytest.mark.parametrize(
    ("build", "held", "advice"),
    [
        (_in_the_model_form, "noise_process=, conditional_hamiltonian=", _IN_THE_COMPONENTS_FORM),
        (lambda: _in_the_model_form(noise=False, theta_initial=0.2), "theta_initial=", _IN_THE_COMPONENTS_FORM),
        (_own_g_in_the_model_form, "its own g", _AS_U_TERMINAL),
    ],
    ids=["noise", "theta_initial", "its own g"],
)
def test_with_model_conditions_and_domain_refuse_what_the_declaration_lists(build, held, advice):
    """Line 38 (#3018): `with_model`, `with_conditions` and `with_domain` build an MFGProblem, so on a problem whose
    declaration lists an input each refuses by name what the problem it returns would drop, with each input's own
    advice, as a route's refusal gives it: the noise inputs, `theta_initial=` without noise, and a `g` of the problem's
    class, each in the model/domain/conditions form, which these methods need. Mutants: the refusal removed, as at
    e2409a65; its advice as at 662c5d8a, "Build the StochasticMFGProblem again with the new model", which a problem
    built again that way does not follow, since it still holds them."""
    problem = build()
    for changed, value in _new_components().items():
        with pytest.raises(NotImplementedError) as refused:
            getattr(problem, f"with_{changed}")(value)
        assert str(refused.value) == (
            f"with_{changed}() builds an MFGProblem, which does not hold {held}, held by this "
            f"{type(problem).__name__}: each would be dropped. {advice} (#3018)."
        )


def test_the_advice_with_model_conditions_and_domain_give_run_as_worded():
    """The advice, run (#3018, line 38), as the test above words it. For the noise inputs and `theta_initial=`: built
    in the components= form with `noise_process=` and `conditional_hamiltonian=`, `theta_initial=` kept, the problem
    `CommonNoiseMFGSolver` solves; built without them, `with_model` returns an MFGProblem, which solves. For a `g` of
    the problem's own: given as the components' `u_terminal`, `problem.solve()` solves to it, 7; given as
    `conditional_terminal_cost=`, which reads the noise's final value, `CommonNoiseMFGSolver` solves to 5 + theta_T, 5
    on a path of zeros."""
    for kw in ({}, {"theta_initial": 0.2}):
        assert np.all(np.isfinite(_common_noise(_with_noise(**kw)).solve().u_mean))
    without = _in_the_model_form(noise=False).with_model(_new_components()["model"])
    assert type(without).__name__ == "MFGProblem"
    assert np.all(np.isfinite(np.asarray(_solve(without).U)))
    as_u_terminal = _stochastic(components=_components(u_terminal=_seven))
    assert np.allclose(np.asarray(_solve(as_u_terminal).U)[-1], 7.0)
    on_zeros = _with_noise(noise_process=_ZeroPath(), conditional_terminal_cost=_conditional_terminal_cost)
    assert np.allclose(_common_noise(on_zeros).solve().u_mean[-1], 5.0)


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
