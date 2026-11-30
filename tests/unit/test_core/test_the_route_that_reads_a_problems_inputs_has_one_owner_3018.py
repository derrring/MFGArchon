"""#3018: which route reads a problem's inputs has one owner, the problem's declaration.

`MFGProblem._inputs_read_by_one_route` maps each input a problem holds that only one route reads, or none, to that
route or to None, with the advice a route that does not read it gives, from the problem's state when a route is built.
`refuse_what_this_route_does_not_read` reads it at every route's entry and compares the reader with the route's class
and its bases. Stage 1 (#3020) declared what a `StochasticMFGProblem` or a `MultiPopulationMFGProblem` accepts and no
solver on the route read: common noise, a conditional input given without noise, a second population.

Stage 2 (#3019) declares, for every problem, what its constructor was not given: an override of its own of each input
`route_inputs.INPUTS` lists (the user's rulings Q-1 and Q-2 of 2026-11-30), and each public attribute, or public field of
its components, that is not what it held when the outermost constructor returned, or that it did not hold then (Q-3,
and the user's ruling on line 51). Every route refuses each by name.

Allowances (item 4): a `components.boundary_conditions` set after construction is read by the routes that read the
problem's boundary conditions, and refused by the network solvers, `with_*` and `solve(Nt=)` (the approver's ruling of
2026-11-30 on line 51). On a domain that holds none, in the model/domain/conditions form, it is the one way to give them
(#2684); #2684 and the "BC data in Conditions" plan retire the allowance.

Admission (AGENTS.md § Admission): class 1, the mutants in the PR body. The structural tests are item 4's check: one
fails on a planted class that takes a problem and does not refuse it, and one on a planted public name of a problem that
neither table classifies.
"""

from __future__ import annotations

import ast
import dataclasses
import pickle
import re
import warnings
from pathlib import Path

import pytest

import numpy as np

import mfgarchon
from mfgarchon import MFGProblem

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
# A problem on a mesh or a point cloud, or with a density of mass 2, warns of the density's mass, which is not these pins'
# subject
MASS_IS_NOT_THE_SUBJECT = pytest.mark.filterwarnings("ignore:initial density mass:UserWarning")


def _grid():
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import no_flux_bc

    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))


def _uniform(x):
    return 1.0


def _zero(x):
    return 0.0


def _components(cost=1.0, u_terminal=_zero, **kw):
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents

    # module-level conditions, so a problem can be pickled
    return MFGComponents(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=cost)),
        m_initial=_uniform,
        u_terminal=u_terminal,
        **kw,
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


def _plain(cls=None, components=None, **kw):
    from mfgarchon import MFGProblem

    kw = {"geometry": _grid(), "T": 0.3, "Nt": NT, "volatility": 0.3, **kw}
    return (cls or MFGProblem)(components=components or _components(), **kw)


def _model(cost=1.0, **kw):
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.model import Model

    return Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=cost)), **{"volatility": 0.3, **kw})


def _conditions(**kw):
    from mfgarchon.core.model import Conditions

    return Conditions(**{"m_initial": _uniform, "u_terminal": _zero, "T": 0.3, **kw})


def _in_the_model_form_plain(cls=None, model=None, domain=None, conditions=None):
    from mfgarchon import MFGProblem

    return (cls or MFGProblem)(
        model=model or _model(), domain=domain or _grid(), conditions=conditions or _conditions(), Nt=NT
    )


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


def _solve(problem, **kw):
    # the Picard tolerance equal to the HJB's Newton default, 1e-6, which a tighter one warns about (#1081)
    return problem.solve(max_iterations=2, tolerance=1e-6, verbose=False, **kw)


def _common_noise(problem, cls=None):
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver

    return (cls or CommonNoiseMFGSolver)(problem, num_noise_samples=2, parallel=False, seed=1)


def _finite(result):
    return bool(np.all(np.isfinite(np.asarray(result.U))))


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
    assert _finite(_solve(_stochastic()))


def test_the_declaration_is_read_when_the_route_is_built():
    """Items 11-12 of #3018's census amendment, with stage 2's construction record: the refusal reads the problem's
    state when a route is built. Noise set after construction is refused by every route, `CommonNoiseMFGSolver`
    included, as set after construction; so is noise cleared after construction; a pickled problem keeps its noise and
    its record, so `problem.solve()` refuses its noise and `CommonNoiseMFGSolver` solves it. Mutants: the declaration
    read from the constructor's arguments; the record not carried through pickling."""
    later = _stochastic()
    later.noise_process, later.conditional_hamiltonian = _noise(), _conditional_hamiltonian
    with pytest.raises(NotImplementedError, match=r"noise_process= \(read by CommonNoiseMFGSolver\)"):
        _solve(later)
    set_late = r"CommonNoiseMFGSolver refuses conditional_hamiltonian set after construction, noise_process set after"
    with pytest.raises(NotImplementedError, match=set_late):
        _common_noise(later)
    cleared = _with_noise()
    cleared.noise_process = cleared.conditional_hamiltonian = None
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) refuses conditional_hamiltonian set after"):
        _solve(cleared)
    pickled = pickle.loads(pickle.dumps(_with_noise()))
    with pytest.raises(NotImplementedError, match=r"noise_process= \(read by CommonNoiseMFGSolver\)"):
        _solve(pickled)
    assert np.all(np.isfinite(_common_noise(pickled).solve().u_mean))


def test_the_declaration_is_read_again_by_each_route_built_on_one_problem():
    """Rec S3 of review 1 of #3020: two routes built on one problem, its state changed between them, each read the
    state at its own build; the state put back to what the constructor gave builds again. Mutant: the declaration kept
    from the first route built."""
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

# What a route says of an input its problem was not given by the constructor (#3018 stage 2)
GIVEN_OUTSIDE = r", which this {holder} holds: a problem's inputs are given to its constructor\."


@pytest.mark.parametrize("how", ["of its class", "set on it", "set on it, pickled"])
@pytest.mark.parametrize("name", list(RETIRED))
def test_each_retired_hook_is_refused_by_name_on_every_route(name, how):
    """The user's ruling of 2026-11-30 (#3018, line 35): a `terminal_cost` or `g` of the problem's own, and its own
    `H_conditional`, `g_conditional`, `sample_noise_path`, `create_conditional_problem` or `has_common_noise`, a method
    of its class or one set on it, kept through pickling, are refused by name by `problem.solve()`, `HJBFDMSolver` and
    `CommonNoiseMFGSolver`, with and without noise, each with the input that gives it as advice, and named once, not
    again as set after construction. Mutants: the terminal sources not declared; the overrides not declared; an
    override looked up on the class alone."""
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
        held = rf"its own {name}" + GIVEN_OUTSIDE.format(holder=type(problem).__name__)
        for route, build in (("problem\\.solve\\(\\)", _solve), ("HJBFDMSolver", HJBFDMSolver)):
            with pytest.raises(NotImplementedError, match=rf"{route} .*refuses {held} {advice}") as refused:
                build(problem)
            assert f"{name} set after construction" not in str(refused.value)
        with pytest.raises(NotImplementedError, match=rf"CommonNoiseMFGSolver .*refuses {held} {advice}"):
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
        with pytest.raises(NotImplementedError, match=r"NetworkHJBSolver refuses its own g, which this"):
            NetworkHJBSolver(problem)


@pytest.mark.parametrize("value", [0.0, np.poly1d([7.0])], ids=["0.0", "poly1d"])
def test_a_terminal_source_of_its_own_is_held_where_it_is_not_none(value):
    """MF-2 of review 3 of #3020: held means not None. A `terminal_cost` set to 0.0, which is falsy, or to
    `np.poly1d([7.0])`, callable and of length 0, is refused by name as the problem's own; a class whose `terminal_cost`
    is None holds none, and `CommonNoiseMFGSolver` then reads the components' `u_terminal`, 2 here. Mutant: held read as
    truthy (the refusal then names it as set after construction instead)."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    problem = _with_noise()
    problem.terminal_cost = value
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver refuses its own terminal_cost, which"):
        _common_noise(problem)
    none = type("NoTerminalCost", (StochasticMFGProblem,), {"terminal_cost": None})
    assert np.allclose(
        _common_noise(_with_noise(cls=none, components=_components(u_terminal=_two))).solve().u_mean[-1], 2.0
    )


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
    assert _finite(_solve(_stochastic()))


# ---- stage 2: an override of an input (Q-1, Q-2) ----------------------------------------------------------------------


def _overriding(name, base=None):
    """A subclass of ``base`` (StochasticMFGProblem by default) with its own ``name``: a method or property that defers
    to the class's, or, for a name no class on its MRO defines, a value."""
    import inspect

    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    base = base or StochasticMFGProblem
    static = inspect.getattr_static(base, name, None)
    if static is None:
        own = 0.1
    elif isinstance(static, property):
        own = property(static.fget, static.fset)
    else:

        def own(self, *args, **kwargs):
            return static(self, *args, **kwargs)

    return type(f"Own_{name}", (base,), {name: own})


def _inputs():
    from mfgarchon.core.route_inputs import INPUTS

    return INPUTS


def _input_advice(name):
    from mfgarchon.core.route_inputs import ADVICE_BY_NAME, INPUT_ADVICE

    advice = ADVICE_BY_NAME.get(name, INPUT_ADVICE[_inputs()[name]])
    return advice[0].upper() + advice[1:]


@pytest.mark.parametrize("name", sorted(_inputs()))
def test_an_override_of_each_input_is_refused_by_name_on_every_route(name):
    """Q-1 (the user's ruling of 2026-11-30): a subclass's own of each name `INPUTS` lists is refused by name, on a
    plain MFGProblem, by a route of each family: `problem.solve()`, `HJBFDMSolver`, `FPFDMSolver` and
    `FixedPointIterator` over solvers built on another problem, with the advice of the input that gives what it gives.
    Mutants: an override not declared; the advice of another kind."""
    from mfgarchon import MFGProblem
    from mfgarchon.alg.numerical.coupling import FixedPointIterator
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    cls = _overriding(name, MFGProblem)
    pattern = (
        rf"refuses its own {name}" + GIVEN_OUTSIDE.format(holder=cls.__name__) + " " + re.escape(_input_advice(name))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _plain(cls=cls)
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) " + pattern):
        _solve(problem)
    with pytest.raises(NotImplementedError, match=r"HJBFDMSolver " + pattern):
        HJBFDMSolver(problem)
    with pytest.raises(NotImplementedError, match=r"FPFDMSolver " + pattern):
        FPFDMSolver(problem)
    plain = _plain()
    with pytest.raises(NotImplementedError, match=r"FixedPointIterator " + pattern):
        FixedPointIterator(problem, HJBFDMSolver(plain), FPFDMSolver(plain))


@MASS_IS_NOT_THE_SUBJECT
def test_an_override_is_refused_on_a_mesh_and_on_a_network():
    """Line 49: an override of an input is refused on a mesh and on a network as on a grid: an instance's own `H` by
    `problem.solve()` on a Mesh1D, and by `NetworkHJBSolver` on a network. Mutant: an override not declared."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    on_a_mesh = _on_a_domain_that_holds_none(_mesh())
    on_a_mesh.H = _own_method
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) refuses its own H, which this MFGProblem"):
        _solve(on_a_mesh)
    on_a_network = _on_a_network()
    on_a_network.H = _own_method
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError, match=r"NetworkHJBSolver refuses its own H, which this"):
            NetworkHJBSolver(on_a_network)


@pytest.mark.parametrize("name", ["H", "get_m_initial", "Dx"])
def test_an_input_set_on_the_problem_is_its_own(name):
    """Q-1: an input set on the problem, not on its class, is the problem's own as well, and named once, not again as set
    after construction. Mutant: an override looked up on the class alone."""
    problem = _plain()
    setattr(problem, name, 0.1 if name == "Dx" else _own_method)
    with pytest.raises(NotImplementedError, match=rf"problem\.solve\(\) refuses its own {name}, which") as refused:
        _solve(problem)
    assert f"{name} set after construction" not in str(refused.value)


@pytest.mark.parametrize(
    "name", sorted(set(_inputs()) - {"sample_noise_path", "create_conditional_problem", "has_common_noise"})
)
def test_with_noise_an_override_of_an_input_is_refused_naming_the_input_common_noise_reads(name):
    """Items 24 and 30 (#3018, line 36): with a noise process, `CommonNoiseMFGSolver` solves each conditional problem as
    an MFGProblem built from the problem's inputs and reaches none of the names `INPUTS` lists on it, so a subclass's own
    of each is refused by name, with the input `CommonNoiseMFGSolver` reads as advice. Without a noise process it is
    refused with an MFGProblem's advice (Q-1). The three hooks `CommonNoiseMFGSolver` called on the problem are retired
    hooks, pinned above. A terminal coupling's names are refused saying that no input takes one with a noise process
    (review 1's B3). Mutants: the overrides not declared with noise; the noise advice given without noise; the terminal
    coupling advised into conditional_hamiltonian=."""
    from mfgarchon.core.stochastic.stochastic_problem import (
        _NO_TERMINAL_COUPLING_UNDER_NOISE,
        _TERMINAL_COUPLING,
        _UNDER_NOISE_GIVE,
    )

    gives = _inputs()[name]
    cls = _overriding(name)
    if name in _TERMINAL_COUPLING:
        advice = re.escape(_NO_TERMINAL_COUPLING_UNDER_NOISE)
    else:
        advice = re.escape(f"reads no override of what gives {gives}: {_UNDER_NOISE_GIVE[gives]}")
    with pytest.raises(NotImplementedError, match=rf"CommonNoiseMFGSolver refuses its own {name}, which.*{advice}"):
        _common_noise(_with_noise(cls=cls))
    with pytest.raises(NotImplementedError, match=rf"refuses its own {name}, which.*{re.escape(_input_advice(name))}"):
        _solve(_stochastic(cls=cls))


def _supplying(name, base=None):
    """A subclass of ``base`` whose ``__getattr__`` supplies ``name``, which no class on its MRO defines."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    def supplies(self, attribute):
        if attribute == name:
            return 0.1
        raise AttributeError(attribute)

    return type(f"Supplies_{name}", (base or StochasticMFGProblem,), {"__getattr__": supplies})


@pytest.mark.parametrize("name", ["Dx", "nu"])
def test_a_name_no_library_class_defines_is_refused_wherever_the_problem_has_it(name):
    """Item 36 (#3018, line 36), and line 49 for every problem: no library class defines `Dx` or `nu`, so a problem's
    own is held wherever the problem has the name at all, as a route that reads it by getattr finds it: through a
    ``__getattr__`` as well as on the instance or its class, with noise and without. Mutant: the comparison through
    `inspect.getattr_static` alone, as at 662c5d8a, which does not see a ``__getattr__``."""
    from mfgarchon import MFGProblem

    with pytest.raises(NotImplementedError, match=rf"CommonNoiseMFGSolver refuses its own {name}, which"):
        _common_noise(_with_noise(cls=_supplying(name)))
    with pytest.raises(NotImplementedError, match=rf"problem\.solve\(\) refuses its own {name}, which"):
        _solve(_plain(cls=_supplying(name, MFGProblem)))


def test_each_public_method_of_a_stochastic_problem_is_a_retired_hook():
    """Line 35 (#3018): each public method `StochasticMFGProblem` defines is one `CommonNoiseMFGSolver` called on the
    problem before #3018 (7266038817, part H) and the declaration now retires, so a method added to the class is
    classified here: retired with its advice, or read by a route and declared. The class's inputs are attributes the
    constructor sets, not methods. Mutant: a public method planted on the class."""
    from mfgarchon.core.stochastic.stochastic_problem import _RETIRED_OVERRIDES, StochasticMFGProblem

    assert {name for name in vars(StochasticMFGProblem) if not name.startswith("_")} == set(_RETIRED_OVERRIDES)


def test_the_advice_for_each_kind_of_override_with_noise_run_as_worded():
    """The advice, run (#3018, line 36): for each kind of name `INPUTS` lists, the input the noise advice names, given,
    builds a problem `CommonNoiseMFGSolver` solves: `conditional_hamiltonian=`; the components' `m_initial`;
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


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_kind_of_input_run_as_worded():
    """The advice, run (Q-1): for each kind `INPUT_ADVICE` holds, the input it names, given as it words it, builds an
    MFGProblem that solves. The Hamiltonian: in Model(hamiltonian=), and in the components' hamiltonian or lagrangian.
    The coupling costs: Model(coupling_cost=) and Model(terminal_coupling=). The initial density and the terminal
    condition: in Conditions and in the components. The domain: domain= and geometry=, with boundary conditions. The
    volatility: Model(volatility=, volatility_kind=), and volatility= with volatility_kind=. The choice of solver:
    solve(scheme=), and solve(hjb_solver=, fp_solver=). The common noise: a StochasticMFGProblem with noise_process= and
    conditional_hamiltonian=, which CommonNoiseMFGSolver solves."""
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.core.coupling_costs import PotentialCost
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableLagrangian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.types import NumericalScheme

    lagrangian = MFGComponents(
        lagrangian=SeparableLagrangian(QuadraticControlCost(control_cost=1.0)), m_initial=_uniform, u_terminal=_zero
    )
    field = np.full(11, 0.3)
    built = [
        _in_the_model_form_plain(),
        _plain(),
        _plain(components=lagrangian),
        _in_the_model_form_plain(model=_model(coupling_cost=PotentialCost(_linear))),
        _in_the_model_form_plain(model=_model(terminal_coupling=PotentialCost(_half_square))),
        _in_the_model_form_plain(conditions=_conditions(m_initial=_two, u_terminal=_half_square)),
        _plain(components=_components(u_terminal=_half_square)),
        _in_the_model_form_plain(model=_model(volatility=field, volatility_kind="field")),
        _plain(volatility=field, volatility_kind="field"),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the density's mass is not this pin's subject
        for problem in built:
            assert _finite(_solve(problem))
        problem = _plain()
        assert _finite(_solve(problem, scheme=NumericalScheme.FDM_UPWIND))
        assert _finite(_solve(problem, hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem)))
    assert np.all(np.isfinite(_common_noise(_with_noise()).solve().u_mean))


def _package_sources() -> dict[str, str]:
    return {str(p.relative_to(PACKAGE)): p.read_text() for p in sorted(PACKAGE.rglob("*.py"))}


def _names_a_route_could_read() -> set[str]:
    """Each public name a class of MFGProblem's MRO defines, each name read by getattr off a variable whose name holds
    "prob" under mfgarchon/, and each method `CommonNoiseMFGSolver` calls on its problem, less what a built MFGProblem
    holds as its own attributes, which its construction record holds (Q-3)."""
    from mfgarchon import MFGProblem

    on_mro = {n for c in MFGProblem.__mro__ if c is not object for n in vars(c) if not n.startswith("_")}
    read = re.compile(r'getattr\(\s*(?:self\.)?_?[a-z_]*prob[a-z_]*,\s*"([A-Za-z_0-9]+)"')
    sources = _package_sources()
    by_getattr = {name for source in sources.values() for name in read.findall(source)}
    called = set(
        re.findall(r"self\.problem\.([A-Za-z_]\w*)\(", sources["alg/numerical/stochastic/common_noise_solver.py"])
    )
    return (on_mro | by_getattr | called) - set(vars(_plain()))


def test_each_public_name_a_route_could_read_off_a_problem_is_an_input_or_an_accessor():
    """Item 4's check for Q-2 (#3018 stage 2): each name a route could read off a problem is an input, in `INPUTS`, or
    an accessor, in `ACCESSORS`, and not both; and each retired name, in `RETIRED_NAMES` (amendment line 55), is
    neither, since no class of the library defines one and no route reads one. The population holds a known input of
    each source: `H` on the MRO, `volatility` by getattr, `sample_noise_path` called by `CommonNoiseMFGSolver`. Known
    pin gap: whether an accessor is read by a route is classified by reading, not run here."""
    from mfgarchon.core.route_inputs import ACCESSORS, INPUTS, RETIRED_NAMES

    population = _names_a_route_could_read()
    assert {"H", "volatility", "sample_noise_path", "solve"} <= population
    assert population == set(INPUTS) | ACCESSORS
    assert not set(INPUTS) & ACCESSORS
    assert not set(RETIRED_NAMES) & population


# Each input's kind as design line 50 rules it, and each retired name's as line 55 does (#3018 7271460870, line 55's
# record): what the refusal of a problem's own advises
RULED_KINDS = {
    "the Hamiltonian": (
        "H", "hamiltonian_class", "lagrangian_class", "dH_dp", "dH_dm", "get_hjb_residual_m_coupling_term",
        "get_hjb_hamiltonian_jacobian_contrib", "hamiltonian", "running_cost",
    ),
    "the coupling costs": ("declared_coupling_cost", "coupling_energy", "declared_terminal_coupling", "terminal_energy"),
    "the initial density": ("get_m_initial",),
    "the terminal condition": ("get_u_terminal", "terminal_value"),
    "the domain": ("get_boundary_conditions", "spatial_measure", "domain_type", "is_network", "Dx"),
    "the volatility": ("get_diffusion_coefficient_field", "volatility", "volatility_kind", "nu", "diffusion"),
    "the choice of solver": ("validate_solver_type",),
    "the common noise": ("has_common_noise", "sample_noise_path", "create_conditional_problem"),
}  # fmt: skip
RULED_RETIRED = {
    "terminal_cost": "the terminal condition", "g": "the terminal condition", "rho0": "the initial density",
    "initial_density": "the initial density", "f": "the running cost", "sigma": "the volatility",
    "setup_components": "the components",
}  # fmt: skip
# The input each kind's advice must name
ADVICE_NAMES = {
    "the Hamiltonian": "Model(hamiltonian=)", "the coupling costs": "Model(coupling_cost=)",
    "the initial density": "m_initial", "the terminal condition": "u_terminal", "the domain": "domain=",
    "the volatility": "volatility=", "the choice of solver": "scheme=", "the common noise": "noise_process=",
    "the running cost": "potential=", "the components": "components=",
}  # fmt: skip


def test_each_input_and_retired_name_has_its_ruled_kind():
    """Each name `INPUTS` and `RETIRED_NAMES` list has the kind design lines 50 and 55 rule, so its refusal advises the
    input that gives it, and each kind's advice names that input. Mutants: a name given another kind; two kinds' advice
    exchanged."""
    from mfgarchon.core.route_inputs import ADVICE_BY_NAME, INPUT_ADVICE, INPUTS, RETIRED_NAMES

    assert {name: kind for kind, names in RULED_KINDS.items() for name in names} == INPUTS
    assert set(ADVICE_BY_NAME) == {"get_boundary_conditions"}
    assert "the components' boundary_conditions" in ADVICE_BY_NAME["get_boundary_conditions"]
    assert RETIRED_NAMES == RULED_RETIRED
    assert set(INPUT_ADVICE) == set(ADVICE_NAMES)
    for kind, named in ADVICE_NAMES.items():
        assert named in INPUT_ADVICE[kind], (kind, INPUT_ADVICE[kind])


def test_the_classification_flags_a_planted_name(monkeypatch):
    """The check above fails on a name neither table holds: a public method planted on MFGProblem."""
    from mfgarchon import MFGProblem
    from mfgarchon.core.route_inputs import ACCESSORS, INPUTS

    monkeypatch.setattr(MFGProblem, "planted_reader", lambda self: None, raising=False)
    assert _names_a_route_could_read() - set(INPUTS) - ACCESSORS == {"planted_reader"}


def test_the_classification_flags_a_retired_name_the_library_defines_again(monkeypatch):
    """The check above fails on a retired name a class of the library defines again: `terminal_cost` planted on
    MFGProblem, which would make the library's own read as the problem's."""
    from mfgarchon import MFGProblem
    from mfgarchon.core.route_inputs import RETIRED_NAMES

    monkeypatch.setattr(MFGProblem, "terminal_cost", lambda self, x: 0.0, raising=False)
    assert set(RETIRED_NAMES) & _names_a_route_could_read() == {"terminal_cost"}


# ---- stage 2: a retired name (amendment line 55) ----------------------------------------------------------------------


def _retired(name):
    from mfgarchon.core.route_inputs import RETIRED_NAMES

    return RETIRED_NAMES[name]


def _retired_names():
    from mfgarchon.core.route_inputs import RETIRED_NAMES

    return sorted(RETIRED_NAMES)


def _retired_advice(name):
    from mfgarchon.core.route_inputs import INPUT_ADVICE

    advice = INPUT_ADVICE[_retired(name)]
    return advice[0].upper() + advice[1:]


@pytest.mark.parametrize("name", _retired_names())
def test_a_retired_name_is_refused_by_name_on_every_route(name):
    """Amendment line 55 (the approver's ruling of 2026-11-30): a subclass's own of each name `RETIRED_NAMES` lists,
    which no route reads, was dropped with no error; it is refused by name, on a plain MFGProblem and on a
    StochasticMFGProblem without noise, by a route of each family, `problem.solve()`, `HJBFDMSolver`, `FPFDMSolver` and
    `FixedPointIterator` over solvers built on another problem, with its kind's advice; set on the problem, it is
    refused too. Mutant: the retired names not declared."""
    from mfgarchon import MFGProblem
    from mfgarchon.alg.numerical.coupling import FixedPointIterator
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    cls = type(f"Own_{name}", (MFGProblem,), {name: _own_method})
    advice = re.escape(_retired_advice(name))
    pattern = rf"refuses its own {name}" + GIVEN_OUTSIDE.format(holder=cls.__name__) + f" {advice}"
    problem, plain = _plain(cls=cls), _plain()
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) " + pattern):
        _solve(problem)
    for route, build in (
        ("HJBFDMSolver", HJBFDMSolver),
        ("FPFDMSolver", FPFDMSolver),
        ("FixedPointIterator", lambda q: FixedPointIterator(q, HJBFDMSolver(plain), FPFDMSolver(plain))),
    ):
        with pytest.raises(NotImplementedError, match=rf"{route} " + pattern):
            build(problem)
    if name not in ("terminal_cost", "g"):  # a StochasticMFGProblem's own of those two is stage 1's, advising its own
        from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

        with pytest.raises(NotImplementedError, match=rf"refuses its own {name}, which.*{advice}"):
            _solve(_stochastic(cls=type(f"Own_{name}", (StochasticMFGProblem,), {name: _own_method})))
    on_it = _plain()
    setattr(on_it, name, _own_method)
    with pytest.raises(NotImplementedError, match=rf"problem\.solve\(\) refuses its own {name}, which") as refused:
        _solve(on_it)
    assert f"{name} set after construction" not in str(refused.value)


def _with_a_running_cost(x, p, m, theta):
    return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + theta * m + x[0]  # x, a tuple of coordinates (#2875)


def test_with_noise_a_retired_running_cost_is_advised_into_the_conditional_hamiltonian():
    """Review 1's B2: with a noise process, `CommonNoiseMFGSolver` solves each conditional problem with
    `conditional_hamiltonian=` in place of the components' Hamiltonian, so a retired `f` of the problem's own is refused
    advising `conditional_hamiltonian=`, not the Hamiltonian's potential=. The advice, run: a running cost given in
    `conditional_hamiltonian=` moves the solve. Mutant: the noise advice covering `INPUTS` alone."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    own_f = type("Own_f", (StochasticMFGProblem,), {"f": _own_method})
    with pytest.raises(
        NotImplementedError,
        match=r"CommonNoiseMFGSolver refuses its own f, which.*reads no override of what gives the running cost: give "
        r"it in conditional_hamiltonian=",
    ):
        _common_noise(_with_noise(cls=own_f))
    given = _common_noise(_with_noise(conditional_hamiltonian=_with_a_running_cost)).solve().u_mean
    assert np.all(np.isfinite(given))
    assert not np.array_equal(given, _common_noise(_with_noise()).solve().u_mean)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_review_1_corrects_run_as_worded():
    """The advice, run, of review 1's corrections. M1, the boundary conditions: on a domain that takes them, a mesh's
    boundary_conditions set before the problem is built solves; on a point cloud, the components' boundary_conditions
    in the components= form solve (the model form's allowance is pinned below). B3, a terminal coupling with a noise
    process: the problem built without the noise, with Model(terminal_coupling=), solves; a terminal cost in (x, theta)
    through conditional_terminal_cost= solves, to 5 + theta_T, 5 on a path of zeros."""
    from mfgarchon.core.coupling_costs import PotentialCost
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem
    from mfgarchon.geometry.boundary import no_flux_bc

    mesh = _mesh()
    mesh.boundary_conditions = no_flux_bc(dimension=1)
    assert _finite(_solve(_on_a_domain_that_holds_none(mesh)))
    components = MFGComponents(
        hamiltonian=_components().hamiltonian,
        m_initial=_bump,
        u_terminal=_away,
        boundary_conditions=no_flux_bc(dimension=1),
    )
    on_a_cloud = _plain(geometry=_cloud(), components=components)
    assert np.all(np.isfinite(_fp_meshless(on_a_cloud)))
    without_noise = StochasticMFGProblem(
        model=_model(terminal_coupling=PotentialCost(_half_square)), domain=_grid(), conditions=_conditions(), Nt=NT,
        geometry=None, volatility=None, T=None,
    )  # fmt: skip
    assert _finite(_solve(without_noise))
    on_zeros = _with_noise(noise_process=_ZeroPath(), conditional_terminal_cost=_conditional_terminal_cost)
    assert np.allclose(_common_noise(on_zeros).solve().u_mean[-1], 5.0)


def test_a_retired_name_is_held_where_it_is_not_none():
    """Line 55 holds a retired name as stage 1 holds a terminal source (MF-2 of review 3 of #3020): a class whose
    `terminal_cost` and `setup_components` are None holds neither, and solves. Mutant: held read as present."""
    from mfgarchon import MFGProblem

    assert _finite(
        _solve(_plain(cls=type("NoneOfThem", (MFGProblem,), {"terminal_cost": None, "setup_components": None})))
    )


def test_a_method_of_another_name_stays_the_users_own():
    """Line 55's list is closed: a subclass's helper method of another name, here one its constructor calls to build
    its components, is the user's own and solves. Mutant: every public method a subclass defines declared."""
    from mfgarchon import MFGProblem

    class WithAHelper(MFGProblem):
        def __init__(self, **kwargs):
            super().__init__(components=self.my_components(), **kwargs)

        def my_components(self):
            return _components(u_terminal=_half_square)

        def describe(self):
            return "mine"

    assert _finite(_solve(WithAHelper(geometry=_grid(), T=0.3, Nt=NT, volatility=0.3)))


def test_the_advice_for_each_retired_name_run_as_worded():
    """The advice, run (line 55), for the two kinds only the retired names have; the terminal condition, the initial
    density and the volatility are run above. The running cost, given in the Hamiltonian as its potential= for a cost in
    (t, x) and its coupling= for one in m, in Model(hamiltonian=) and in the components' hamiltonian, solves. The
    components, given to the constructor as components= and as model=, domain= and conditions=, solve."""
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.model import Model

    def with_a_running_cost():
        return SeparableHamiltonian(
            QuadraticControlCost(control_cost=1.0), potential=lambda t, x: x[0], coupling=lambda m: 0.1 * m,
            coupling_dm=lambda m: 0.1,
        )  # fmt: skip

    in_the_components = MFGComponents(hamiltonian=with_a_running_cost(), m_initial=_uniform, u_terminal=_zero)
    for problem in (
        _in_the_model_form_plain(model=Model(hamiltonian=with_a_running_cost(), volatility=0.3)),
        _plain(components=in_the_components),
        _plain(),
        _in_the_model_form_plain(),
    ):
        assert _finite(_solve(problem))


# ---- stage 2: a value set after construction (Q-3, line 51) -----------------------------------------------------------


def _source_hjb(t, x, m):
    return np.full(np.shape(m), 1.0)


def _source_fp(t, x, m):
    return np.full(np.shape(m), 0.1)


def _ones(v):
    return np.full(np.shape(v), 1.0)


def _operator():
    from scipy.sparse.linalg import LinearOperator

    return LinearOperator((11, 11), matvec=_ones, dtype=float)


def _set(problem, path, value):
    held = problem
    *on, name = path.split(".")
    for part in on:
        held = getattr(held, part)
    setattr(held, name, value)


# Each value set after construction a pin sets, beside where it sits on the problem
LATE = {
    "T": lambda: 0.6,
    "source_term_hjb": lambda: _source_hjb,
    "source_term_fp": lambda: _source_fp,
    "nonlocal_operator": _operator,
    "components.u_terminal": lambda: _seven,
    "components.m_initial": lambda: _two,
    "components.parameters": lambda: {"mine": 3},
    "data_of_my_own": lambda: 3,
}


def _set_late():
    from mfgarchon.core.mfg_problem import _SET_AFTER_CONSTRUCTION

    return re.escape(_SET_AFTER_CONSTRUCTION)


@pytest.mark.parametrize("path", list(LATE))
def test_a_value_set_after_construction_is_refused_by_name_on_every_route(path):
    """Q-3 and the user's ruling on line 51 (2026-11-30): a public attribute, or a public field of the components, set
    after construction to what the problem did not hold when its constructor returned, or one it did not hold then, is
    refused by name by `problem.solve()`, `HJBFDMSolver` and, with noise, `CommonNoiseMFGSolver`, advising the
    constructor and, for data of your own, the components' parameters. Stage 1's line 37, under which
    `CommonNoiseMFGSolver` read a source, an operator or `conditional_terminal_cost=` set after construction, is
    replaced. Mutants: the record not compared; the components' fields not recorded; an attribute the record does not
    hold not declared."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    for problem, routes in (
        (_plain(), (("problem\\.solve\\(\\)", _solve), ("HJBFDMSolver", HJBFDMSolver))),
        (_with_noise(), (("CommonNoiseMFGSolver", _common_noise),)),
    ):
        _set(problem, path, LATE[path]())
        held = rf"{re.escape(path)} set after construction" + GIVEN_OUTSIDE.format(holder=type(problem).__name__)
        for route, build in routes:
            with pytest.raises(NotImplementedError, match=rf"{route} .*refuses {held} {_set_late()} \(#3018\)\."):
                build(problem)


def test_a_conditional_terminal_cost_set_after_construction_is_refused():
    """MF-1 of review 3 of #3020 read `conditional_terminal_cost=` set after construction; under Q-3 it is refused by
    name, and given to the constructor it solves to 5 + theta_T, 5 on a path of zeros. Mutant: the record not
    compared."""
    problem = _with_noise(noise_process=_ZeroPath())
    problem.conditional_terminal_cost = _conditional_terminal_cost
    with pytest.raises(NotImplementedError, match=r"refuses conditional_terminal_cost set after construction"):
        _common_noise(problem)
    given = _with_noise(noise_process=_ZeroPath(), conditional_terminal_cost=_conditional_terminal_cost)
    assert np.allclose(_common_noise(given).solve().u_mean[-1], 5.0)


@pytest.mark.parametrize(
    ("built", "equal"),
    [
        (lambda: 0.3, lambda: float("0.3")),
        (lambda: "fdm", lambda: "".join(["f", "dm"])),
        (lambda: True, lambda: bool(1)),
        (lambda: (0.0, (1, "a")), lambda: (float("0"), (int("1"), "a"))),
        (lambda: None, lambda: None),
    ],
    ids=["float", "str", "bool", "nested tuple", "None"],
)
def test_a_value_equal_to_the_recorded_one_is_not_refused(built, equal):
    """The record compares a number, a string, a bool, None or a tuple of them by value, since a pickle carries those by
    value, and anything else by identity: an attribute a subclass set in its own `__init__`, set after construction to
    an equal value held in another object, is not refused, and set to another value is. Mutant: every value compared by
    identity."""
    from mfgarchon import MFGProblem

    class HoldsData(MFGProblem):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.data_of_my_own = built()

    problem = _plain(cls=HoldsData)
    problem.data_of_my_own = equal()
    assert _finite(_solve(problem))
    problem.data_of_my_own = "another"
    with pytest.raises(NotImplementedError, match=r"refuses data_of_my_own set after construction"):
        _solve(problem)


def test_the_advice_for_a_value_set_after_construction_run_as_worded():
    """The advice, run (line 51, and review 1's S1): the problem built again with its constructor, the value given
    there, a new horizon in the model/domain/conditions form, solves with it, T 0.6 over the same Nt; given to the
    constructor, a source solves; and data of your own, kept in the components' parameters, is given with them and read
    back, and a key added to that dict afterwards is not refused, since the dict is the one the constructor was given
    (an object changed in place is not seen)."""
    late = _in_the_model_form_plain()
    late.T = 0.6
    with pytest.raises(
        NotImplementedError, match=r"refuses T set after construction.*Build the problem again with its"
    ):
        _solve(late)
    problem = _in_the_model_form_plain(conditions=_conditions(T=0.6))
    assert pytest.approx(0.6) == problem.T
    assert problem.dt == pytest.approx(0.6 / NT)
    assert _finite(_solve(problem))
    assert _finite(_solve(_plain(source_term_hjb=_source_hjb)))
    mine = _plain(components=_components(parameters={"mine": 3}))
    assert mine.components.parameters["mine"] == 3
    mine.components.parameters["more"] = 4
    assert _finite(_solve(mine))


def test_with_conditions_and_solve_nt_refuse_a_value_set_after_construction():
    """Line 51: `with_model`, `with_domain` and `with_conditions` build an MFGProblem from the inputs the constructor
    was given, so each refuses by name a value set after construction, which it would drop; `solve(Nt=)` refuses it at
    `solve()`'s entry, before its rebuild. On a problem without one, each builds and solves. Mutant: the rebuild's
    refusal removed (`solve(Nt=)`'s own, reached by a value `solve()` reads, is pinned with the allowance below)."""
    problem = _in_the_model_form_plain()
    assert _finite(_solve(problem.with_conditions(_conditions())))
    assert _finite(_solve(problem.with_model(_model())))
    assert _finite(_solve(problem.with_domain(_grid())))
    assert _finite(_solve(problem, Nt=2 * NT))
    problem.T = 0.6
    for method, call in (
        ("with_conditions()", lambda: problem.with_conditions(_conditions())),
        ("with_model()", lambda: problem.with_model(_model())),
        ("with_domain()", lambda: problem.with_domain(_grid())),
    ):
        with pytest.raises(
            NotImplementedError, match=rf"{re.escape(method)} builds an MFGProblem, which does not hold T set"
        ):
            call()
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) refuses T set after construction"):
        _solve(problem, Nt=2 * NT)


# The record is taken when the outermost constructor returns (the approver's notes on line 51), each beside its base case


def test_a_subclass_that_sets_an_attribute_in_its_own_init_holds_it_as_built():
    """A subclass that sets an attribute after `super().__init__()`, in its own `__init__`, holds it as built: the record
    is taken when the outermost constructor returns, so the problem solves. Base case: the same attribute set on a plain
    MFGProblem after construction is refused. Mutant: the record taken when `MFGProblem.__init__` returns."""
    from mfgarchon import MFGProblem

    class SetsItsOwn(MFGProblem):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.data_of_my_own = 3
            self.T = 0.3

    assert _finite(_solve(_plain(cls=SetsItsOwn)))
    plain = _plain()
    plain.data_of_my_own = 3
    with pytest.raises(NotImplementedError, match=r"refuses data_of_my_own set after construction"):
        _solve(plain)


class _LabelsIt:
    """A mixin whose constructor sets an attribute of its own after super().__init__()."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = "mine"


class _ChangesT:
    """A mixin whose constructor changes T after super().__init__(), which MFGProblem.__init__ has built the time grid
    from by then."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


@dataclasses.dataclass(eq=False)
class _DataclassProblem(MFGProblem):
    """A dataclass problem whose __post_init__ builds the base and then sets an attribute of its own."""

    label: str = "mine"

    def __post_init__(self):
        MFGProblem.__init__(self, geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)
        self.extra = 1


@dataclasses.dataclass(eq=False)
class _DataclassChangesT(MFGProblem):
    """A dataclass problem whose __post_init__ builds the base and then changes T."""

    def __post_init__(self):
        MFGProblem.__init__(self, geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)
        self.T = 0.6


class _SubclassChangesT(MFGProblem):
    """A subclass whose own __init__ changes T after super().__init__() (review 1's H1)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


class _SubclassPassesT(MFGProblem):
    """The base case of the subclass above: T passed to super().__init__()."""

    def __init__(self, **kwargs):
        super().__init__(**{**kwargs, "T": 0.6})


_CHANGED_T = r"refuses T changed after MFGProblem\.__init__ returned, which this {holder} holds"


@MASS_IS_NOT_THE_SUBJECT
def test_the_record_is_taken_when_the_outermost_constructor_returns_whatever_the_mro():
    """Review 1's B1: the record is taken when the outermost constructor returns, the __init__ a class resolves to, its
    own or a mixin's, and a dataclass's __post_init__ each wrapped, so an attribute a mixin's constructor or a
    dataclass's __post_init__ sets after the base is built is the problem's as built, and it solves, as one a
    subclass's own __init__ sets does. Mutants: a mixin's __init__ not wrapped; a __post_init__ not wrapped."""

    class OwnLabel(MFGProblem):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.label = "mine"

    assert _finite(_solve(_plain(cls=OwnLabel)))
    assert _finite(_solve(_plain(cls=type("WithALabel", (_LabelsIt, MFGProblem), {}))))
    assert _finite(_solve(_DataclassProblem()))


def test_a_class_listing_a_protocol_beside_mfgproblem_is_still_created():
    """The record is taken by a wrapper on the constructors a class runs, not by a metaclass, so a class that lists a
    protocol beside MFGProblem, `MFGProblemProtocol` among them, or an ABC, is created and solves, as at 6d7ac116.
    Mutant: MFGProblem given a metaclass of its own (a metaclass conflict then refuses the protocol's class)."""
    import abc

    from mfgarchon.core.base_problem import MFGProblemProtocol

    class AnABC(abc.ABC):  # noqa: B024
        pass

    for bases in ((MFGProblem, MFGProblemProtocol), (AnABC, MFGProblem)):
        assert _finite(_solve(_plain(cls=type("Listed", bases, {}))))


def test_an_input_the_base_was_built_from_changed_before_the_outermost_return_is_refused():
    """Review 1's H1, #3026's first missed member: a subclass's, a mixin's or a dataclass's constructor that changes T
    after MFGProblem.__init__ has built the time grid from it was solved at the T it passed, with no error, at
    6d7ac116; every route refuses it by name, advising passing it to super().__init__(). Base case, the advice run as
    worded: T passed to super().__init__() solves at T 0.6. Mutant: the record compared with what MFGProblem.__init__
    consumed removed."""
    from mfgarchon.core.mfg_problem import _CHANGED_BEFORE_THE_BUILD_RETURNED

    advice = re.escape(_CHANGED_BEFORE_THE_BUILD_RETURNED)
    for problem in (
        _plain(cls=_SubclassChangesT),
        _plain(cls=type("WithANewT", (_ChangesT, MFGProblem), {})),
        _DataclassChangesT(),
    ):
        holder = type(problem).__name__
        with pytest.raises(NotImplementedError, match=_CHANGED_T.format(holder=holder) + rf".*{advice}"):
            _solve(problem)
    passed = _plain(cls=_SubclassPassesT)
    assert pytest.approx(0.6) == passed.T
    assert passed.dt == pytest.approx(0.6 / NT)
    assert _finite(_solve(passed))


def test_a_rebuilt_problem_records_what_it_was_built_with():
    """`_rebuilt`, which `with_*` and `solve(Nt=)` call, builds an MFGProblem whose record is its own: the rebuild solves,
    and a value then set on it is refused. Base case: the problem it was rebuilt from solves. Mutant: the record not
    taken on a rebuild (a rebuild then holds no record, and nothing set on it is refused)."""
    problem = _in_the_model_form_plain()
    rebuilt = problem.with_conditions(_conditions(u_terminal=_half_square))
    assert _finite(_solve(problem))
    assert _finite(_solve(rebuilt))
    rebuilt.data_of_my_own = 3
    with pytest.raises(NotImplementedError, match=r"refuses data_of_my_own set after construction"):
        _solve(rebuilt)


def test_a_pickle_written_before_stage_2_records_its_problem_as_it_loads():
    """A pickle written before #3018's stage 2 carries no record: the problem records what it holds as it loads, so a
    value set after construction before the pickle was written loads and solves. Base case: the same problem pickled
    with its record is refused as it loads. Mutant: no record taken on load (nothing is then refused); the record not
    carried through pickling."""
    from mfgarchon.core.mfg_problem import _RECORD

    problem = _plain()
    problem.data_of_my_own = 3
    with_record = pickle.loads(pickle.dumps(problem))
    with pytest.raises(NotImplementedError, match=r"refuses data_of_my_own set after construction"):
        _solve(with_record)
    del problem.__dict__[_RECORD]
    before = pickle.loads(pickle.dumps(problem))
    assert _finite(_solve(before))
    before.T = 0.6
    with pytest.raises(NotImplementedError, match=r"refuses T set after construction"):
        _solve(before)


def test_a_user_subclass_of_a_library_problem_is_compared_with_that_library_class():
    """Line 49 (the approver's notes): a problem's own of an input is decided against the nearest class of its MRO
    whose module is the library's. A user subclass of StochasticMFGProblem that defines nothing holds nothing of its
    own, so `CommonNoiseMFGSolver` solves it, as it solves StochasticMFGProblem itself; one that defines its own `H` is
    refused. Mutant: the comparison against MFGProblem, under which StochasticMFGProblem's own `sample_noise_path`
    and `create_conditional_problem` read as the user's."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    class UserNoise(StochasticMFGProblem):
        pass

    class UserNoiseWithH(StochasticMFGProblem):
        def H(self, *args, **kwargs):
            return StochasticMFGProblem.H(self, *args, **kwargs)

    assert np.all(np.isfinite(_common_noise(_with_noise()).solve().u_mean))
    assert np.all(np.isfinite(_common_noise(_with_noise(cls=UserNoise)).solve().u_mean))
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver refuses its own H, which this UserNoiseWithH"):
        _common_noise(_with_noise(cls=UserNoiseWithH))


class _Describes:
    """A mixin that defines no input."""

    def describe(self):
        return "mine"


class _GivesH:
    """A mixin that defines an input."""

    def H(self, *args, **kwargs):
        return 0.0


def test_a_mixin_is_compared_with_the_library_class_behind_it():
    """Line 49: a mixin's module is not the library's, so the nearest library class of a problem built with one is
    MFGProblem: a mixin that defines no input leaves the problem solving, and one that defines `H` makes it the
    problem's own, refused. Base case: MFGProblem itself solves. Mutant: the comparison against the next class of the
    MRO, the mixin, under which the mixin's `H` reads as the library's."""
    from mfgarchon import MFGProblem

    assert _finite(_solve(_plain()))
    assert _finite(_solve(_plain(cls=type("WithDescribes", (_Describes, MFGProblem), {}))))
    with pytest.raises(NotImplementedError, match=r"refuses its own H, which this WithGivesH holds"):
        _solve(_plain(cls=type("WithGivesH", (_GivesH, MFGProblem), {})))


# ---- the allowance: a late components.boundary_conditions (the approver's ruling of 2026-11-30 on line 51) -------------


def _mesh():
    from mfgarchon.geometry.meshes import Mesh1D

    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=10)
    mesh.generate_mesh()
    return mesh


_CLOUD = np.linspace(0.0, 1.0, 21)[:, None]


def _on_a_domain_that_holds_none(domain):
    """The model/domain/conditions form on a domain built without boundary conditions, which #2684 gives no input."""
    return _in_the_model_form_plain(domain=domain, conditions=_conditions(m_initial=_bump, u_terminal=_away))


def _bump(x):
    return np.exp(-10 * (np.asarray(x[0]) - 0.3) ** 2)


def _away(x):
    return (np.asarray(x[0]) - 0.7) ** 2


def _fem_pair(problem):
    from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver
    from mfgarchon.alg.numerical.fem.hjb_fem_solver import HJBFEMSolver

    return HJBFEMSolver(problem), FPFEMSolver(problem)


def _nodes(problem):
    return np.asarray(problem.geometry.mesh_data.vertices)[:, 0]


def _hjb_fem(problem):
    x = _nodes(problem)
    terminal = (x - 0.7) ** 2
    return _fem_pair(problem)[0].solve_hjb_system(
        M_density=np.ones((NT + 1, x.size)), U_terminal=terminal, U_coupling_prev=np.tile(terminal, (NT + 1, 1))
    )


def _fp_fem(problem):
    x = _nodes(problem)
    return _fem_pair(problem)[1].solve_fp_system(np.exp(-10 * (x - 0.3) ** 2), np.zeros((NT + 1, x.size)))


def _coupler(problem):
    from mfgarchon.alg.numerical.coupling import BlockGaussSeidelIterator

    return BlockGaussSeidelIterator(problem, *_fem_pair(problem)).solve(max_iterations=2, verbose=False).U


def _fp_meshless(problem):
    from mfgarchon.alg.numerical.meshless_galerkin.fp_solver import MeshlessGalerkinFPSolver

    return MeshlessGalerkinFPSolver(problem, _CLOUD, delta=0.3).solve_fp_system(
        np.exp(-10 * (_CLOUD[:, 0] - 0.3) ** 2), np.zeros((NT + 1, 21))
    )


def _cloud():
    from mfgarchon.geometry import PointCloudGeometry

    return PointCloudGeometry(_CLOUD.copy())


# One route of each family that reads the problem's boundary conditions, on a domain that holds none
READING_A_LATE_BOUNDARY_CONDITION = {
    "problem.solve()": (_mesh, lambda q: _solve(q).U),
    "BlockGaussSeidelIterator(HJBFEMSolver, FPFEMSolver)": (_mesh, _coupler),
    "HJBFEMSolver.solve_hjb_system": (_mesh, _hjb_fem),
    "FPFEMSolver.solve_fp_system": (_mesh, _fp_fem),
    "MeshlessGalerkinFPSolver.solve_fp_system, on a point cloud": (_cloud, _fp_meshless),
}


@MASS_IS_NOT_THE_SUBJECT
@pytest.mark.parametrize("route", list(READING_A_LATE_BOUNDARY_CONDITION))
def test_a_late_boundary_condition_is_read_by_one_route_of_each_family(route):
    """The allowance's reading half: on a domain that holds no boundary conditions, a `components.boundary_conditions`
    set after construction is not refused by a route that reads it, and moves its solve, so it is read: a Dirichlet value
    of 0.5 against no flux. Mutant: the allowance removed, so each route refuses it."""
    from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc

    domain, run = READING_A_LATE_BOUNDARY_CONDITION[route]
    solved = {}
    for name, bc in (("no flux", no_flux_bc(dimension=1)), ("dirichlet", dirichlet_bc(dimension=1, value=0.5))):
        problem = _on_a_domain_that_holds_none(domain())
        problem.components.boundary_conditions = bc
        solved[name] = np.asarray(run(problem))
    assert np.all(np.isfinite(solved["no flux"]))
    assert np.all(np.isfinite(solved["dirichlet"]))
    assert not np.allclose(solved["no flux"], solved["dirichlet"])


@MASS_IS_NOT_THE_SUBJECT
def test_common_noise_builds_its_conditional_problem_with_a_late_boundary_condition():
    """The allowance's reading half for `CommonNoiseMFGSolver`: the conditional problem it builds for a path holds a
    `components.boundary_conditions` set after construction, and returns it as its boundary conditions. Known pin gap:
    on a domain that holds none, the solve itself raises at the base sha and here, for a reason outside #3018 (its FP
    solver refuses the conditional Hamiltonian's drift), so its use is not measured. Mutant: the allowance removed, so
    the solver refuses it."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem
    from mfgarchon.geometry.boundary import dirichlet_bc

    problem = StochasticMFGProblem(
        geometry=_mesh(), components=_components(), T=0.3, Nt=NT, volatility=0.3, noise_process=_noise(),
        conditional_hamiltonian=_conditional_hamiltonian,
    )  # fmt: skip
    late = dirichlet_bc(dimension=1, value=0.5)
    problem.components.boundary_conditions = late
    _common_noise(problem)
    assert problem.create_conditional_problem(np.zeros(NT + 1)).get_boundary_conditions() is late


# The routes #3018's census found do not read a problem's components.boundary_conditions (7270339907, part C)
NETWORK_SOLVERS = (
    "mfgarchon.alg.numerical.network_solvers.fp_network.FPNetworkSolver",
    "mfgarchon.alg.numerical.network_solvers.hjb_network.NetworkHJBSolver",
    "mfgarchon.alg.numerical.network_solvers.hjb_network.NetworkPolicyIterationHJBSolver",
)


def test_the_routes_that_refuse_a_late_boundary_condition_are_the_census_s():
    """The allowance's refusing set is the census's part C, the three network solvers, each a class that resolves, so an
    allowance that covers nothing, or a solver dropped from it, fails here. Mutant: a network solver dropped from
    `NOT_READING_A_LATE_BOUNDARY_CONDITION`."""
    import importlib

    from mfgarchon.core.route_inputs import NOT_READING_A_LATE_BOUNDARY_CONDITION

    assert frozenset(NETWORK_SOLVERS) == NOT_READING_A_LATE_BOUNDARY_CONDITION
    for path in NETWORK_SOLVERS:
        module, _, name = path.rpartition(".")
        assert isinstance(getattr(importlib.import_module(module), name), type)


@pytest.mark.parametrize("path", NETWORK_SOLVERS)
def test_a_late_boundary_condition_is_refused_by_each_route_that_does_not_read_it(path):
    """The allowance's refusing half, each of its routes run: a network solver refuses a `components.boundary_conditions`
    set after construction by name, naming the routes that do not read it and the advice that names #2684 and the plan
    that retires the allowance. Mutant: a network solver dropped from `NOT_READING_A_LATE_BOUNDARY_CONDITION`."""
    import importlib

    pytest.importorskip("igraph")
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.route_inputs import LATE_BOUNDARY_CONDITION_ADVICE
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.boundary import no_flux_bc
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    module, _, name = path.rpartition(".")
    solver = getattr(importlib.import_module(module), name)
    components = MFGComponents(hamiltonian=NetworkHamiltonian(), m_initial=lambda x: 1 / 9, u_terminal=_zero)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _plain(geometry=GridNetwork(width=3, height=3), components=components)
        problem.components.boundary_conditions = no_flux_bc(dimension=1)
        named = ", ".join(sorted(p.rpartition(".")[2] for p in NETWORK_SOLVERS))
        with pytest.raises(
            NotImplementedError,
            match=rf"{name} does not read components\.boundary_conditions set after construction \(read by the routes "
            rf"#3018 ran but {named}\).*{re.escape(LATE_BOUNDARY_CONDITION_ADVICE)} \(#3018\)",
        ):
            solver(problem)
    assert "#2684" in LATE_BOUNDARY_CONDITION_ADVICE
    assert "BC data in Conditions" in LATE_BOUNDARY_CONDITION_ADVICE


@MASS_IS_NOT_THE_SUBJECT
def test_a_late_boundary_condition_is_refused_by_a_rebuild():
    """The allowance's refusing half for a rebuild: `with_model`, `with_domain`, `with_conditions` and `solve(Nt=)`
    build an MFGProblem from what the constructor was given, which drops it, so each refuses it by name. Mutant: the
    late boundary conditions left out of what a rebuild refuses."""
    from mfgarchon.geometry.boundary import no_flux_bc

    problem = _on_a_domain_that_holds_none(_mesh())
    problem.components.boundary_conditions = no_flux_bc(dimension=1)
    held = r"does not hold components\.boundary_conditions set after construction"
    for method, call in (
        ("with_conditions()", lambda: problem.with_conditions(_conditions())),
        ("with_model()", lambda: problem.with_model(_model())),
        ("with_domain()", lambda: problem.with_domain(problem.geometry)),
        ("solve(Nt=)", lambda: _solve(problem, Nt=2 * NT)),
    ):
        with pytest.raises(NotImplementedError, match=rf"{re.escape(method)} builds an MFGProblem, which {held}"):
            call()
