"""#3018: which route reads a problem's inputs has one owner, the problem's declaration.

`MFGProblem._inputs_read_by_one_route` maps each input a problem holds that only one route reads, or none, to that
route or to None, with the advice a route that does not read it gives, from the problem's state when a route is built.
`refuse_what_this_route_does_not_read` reads it at every route's entry and compares the reader with the route's class
and its bases. Stage 1 (#3020) declared what a `StochasticMFGProblem` or a `MultiPopulationMFGProblem` accepts and no
solver on the route read: common noise, a conditional input given without noise, a second population.

Stage 2 (#3019) declares, for every problem, an override of its own of each input `route_inputs.INPUTS` lists (the
user's rulings Q-1 and Q-2 of 2026-11-30), and refuses at its own line an assignment the problem's constructor did not
make (the user's revised Q-3 of 2026-11-30, plan lines 65 to 75): a name a constructor writes, at any time; any other
public name once MFGProblem.__init__ has returned; and a field of the problem's own components once it has returned.
`Model` and `Conditions` are frozen (#2745).

Allowances (item 4): a `components.boundary_conditions` set after construction is read by the routes that read the
problem's boundary conditions, and refused by the network solvers, `with_*` and `solve(Nt=)` (the approver's ruling of
2026-11-30 on line 51). On a domain that holds none, in the model/domain/conditions form, it is the one way to give them
(#2684); #2684 and the "BC data in Conditions" plan retire the allowance.

Admission (AGENTS.md § Admission): class 1, the mutants in the PR body. The structural tests are item 4's check: one
fails on a planted class that takes a problem and does not refuse it, one on a planted public name of a problem that
neither table classifies, and one on a planted name the constructor assigns that the assignment tables do not hold.
"""

from __future__ import annotations

import abc
import ast
import copy
import dataclasses
import functools
import importlib
import inspect
import pickle
import re
import textwrap
import typing
import warnings
from pathlib import Path

import pytest

import numpy as np

import mfgarchon
from mfgarchon import MFGProblem
from mfgarchon.core.mfg_components import _FIELD_ADVICE, _OWN_DATA_ADVICE
from mfgarchon.core.mfg_problem import (
    _ABSENT,
    _DERIVED_ADVICE,
    _NEW_NAME_ADVICE,
    _PARAMETER_ADVICE,
    _PRIVATE_ADVICE,
    _READ_ONLY_ADVICE,
)
from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem
from mfgarchon.extensions.multi_population import MultiPopulationMFGProblem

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


def _in_the_model_form_plain(cls=None, model=None, domain=None, conditions=None, **kw):
    from mfgarchon import MFGProblem

    return (cls or MFGProblem)(
        model=model or _model(), domain=domain or _grid(), conditions=conditions or _conditions(), Nt=NT, **kw
    )


class _OwnFirst(StochasticMFGProblem):
    """A StochasticMFGProblem that sets names of its own before MFGProblem.__init__ runs, which line 57 allows; defined
    here, so a problem of it can be pickled."""

    def __init__(self, own, **kwargs):
        for name, value in own.items():
            setattr(self, name, value)
        super().__init__(**kwargs)


class _PlainOwnFirst(MFGProblem):
    """An MFGProblem that sets names of its own before MFGProblem.__init__ runs."""

    def __init__(self, own, **kwargs):
        for name, value in own.items():
            setattr(self, name, value)
        super().__init__(**kwargs)


def _multi():
    from mfgarchon.extensions.multi_population import MultiPopulationMFGProblem

    return MultiPopulationMFGProblem(
        num_populations=2, volatility=0.3, geometry=_grid(), components=_components(), T=0.3, Nt=NT
    )


def _on_a_network(cls=None, **kw):
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    components = MFGComponents(hamiltonian=NetworkHamiltonian(), m_initial=lambda x: 1 / 9, u_terminal=_zero)
    return (cls or StochasticMFGProblem)(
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


def test_a_subclass_of_the_reading_route_reads_what_it_reads():
    """B-1 of review 1 of #3020: the reader is compared with the route's class and its bases, so a subclass of
    `CommonNoiseMFGSolver` solves the problem it solves; a subclass of a route that does not read the noise still refuses
    it, and so does one whose base only shares the reader's name (S-1 of review 2), since the classes are compared by
    module and qualified name. Mutants: the route compared by its own name alone, as at 5685b53f; its bases compared by
    name alone, as at 888a49a1."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver

    class OwnCommonNoise(CommonNoiseMFGSolver):
        pass

    class OwnFDM(HJBFDMSolver):
        pass

    assert np.all(np.isfinite(_common_noise(_with_noise(), cls=OwnCommonNoise).solve().u_mean))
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
    """Items 11-12 of #3018's census amendment, under stage 2's line 57: noise set or cleared on a built problem is
    refused at its own line, so the two cases of #3021 that set noise after a route is built cannot arise; a pickled
    problem keeps its noise, so `problem.solve()` refuses it and `CommonNoiseMFGSolver` solves it. Mutants: the
    assignment's refusal removed; the noise not carried through pickling."""
    later = _stochastic()
    with pytest.raises(
        NotImplementedError, match=r"StochasticMFGProblem\.noise_process assigned: StochasticMFGProblem"
    ):
        later.noise_process = _noise()
    cleared = _with_noise()
    with pytest.raises(
        NotImplementedError, match=r"StochasticMFGProblem\.conditional_hamiltonian assigned: Stochastic"
    ):
        cleared.conditional_hamiltonian = None
    pickled = pickle.loads(pickle.dumps(_with_noise()))
    with pytest.raises(NotImplementedError, match=r"noise_process= \(read by CommonNoiseMFGSolver\)"):
        _solve(pickled)
    assert np.all(np.isfinite(_common_noise(pickled).solve().u_mean))


def test_the_declaration_is_read_again_by_each_route_built_on_one_problem():
    """Rec S3 of review 1 of #3020: two routes built on one problem, its state changed between them, each read the
    state at its own build. Under line 57 the one change a built problem takes is line 51's allowance: a network solver
    built before its components' boundary_conditions are set builds, and one built after refuses them. Mutant: the
    declaration kept from the first route built."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver
    from mfgarchon.geometry.boundary import no_flux_bc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _on_a_network()
        NetworkHJBSolver(problem)
        problem.components.boundary_conditions = no_flux_bc(dimension=1)
        with pytest.raises(
            NotImplementedError, match=r"NetworkHJBSolver does not read components\.boundary_conditions"
        ):
            NetworkHJBSolver(problem)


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


@pytest.mark.parametrize("how", ["of its class", "set before MFGProblem.__init__", "set before it, pickled"])
@pytest.mark.parametrize("name", list(RETIRED))
def test_each_retired_hook_is_refused_by_name_on_every_route(name, how):
    """The user's ruling of 2026-11-30 (#3018, line 35): a `terminal_cost` or `g` of the problem's own, and its own
    `H_conditional`, `g_conditional`, `sample_noise_path`, `create_conditional_problem` or `has_common_noise`, a method
    of its class or one set on it before MFGProblem.__init__ runs, kept through pickling, are refused by name by
    `problem.solve()`, `HJBFDMSolver` and `CommonNoiseMFGSolver`, with and without noise, each with the input that gives
    it as advice. Set on a built problem, each is refused at its own line (line 57). Mutants: the terminal sources not
    declared; the overrides not declared; an override looked up on the class alone."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.core.stochastic.stochastic_problem import _RETIRED_OVERRIDES, _RETIRED_TERMINAL_ADVICE

    advice = re.escape(_RETIRED_OVERRIDES.get(name, _RETIRED_TERMINAL_ADVICE))
    if how == "of its class":
        cls, own = type("OwnHook", (StochasticMFGProblem,), {name: RETIRED[name]}), {}
    else:
        cls, own = _OwnFirst, {"own": {name: RETIRED[name]}}
    for problem in (_with_noise(cls=cls, **own), _stochastic(cls=cls, **own)):
        if how == "set before it, pickled":
            problem = pickle.loads(pickle.dumps(problem))
        held = rf"its own {name}" + GIVEN_OUTSIDE.format(holder=type(problem).__name__)
        for route, build in (("problem\\.solve\\(\\)", _solve), ("HJBFDMSolver", HJBFDMSolver)):
            with pytest.raises(NotImplementedError, match=rf"{route} .*refuses {held} {advice}"):
                build(problem)
        with pytest.raises(NotImplementedError, match=rf"CommonNoiseMFGSolver .*refuses {held} {advice}"):
            _common_noise(problem)
    built = _with_noise()
    with pytest.raises(NotImplementedError, match=rf"StochasticMFGProblem\.{name} assigned after MFGProblem"):
        setattr(built, name, RETIRED[name])


def test_a_retired_hook_is_refused_on_a_network():
    """The user's ruling of 2026-11-30 (#3018, line 35): on a network too, a `g` of the problem's own is refused by
    name. Mutant: the retired terminal sources not declared."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _on_a_network(cls=_OwnFirst, own={"g": _own_g})
        with pytest.raises(NotImplementedError, match=r"NetworkHJBSolver refuses its own g, which this"):
            NetworkHJBSolver(problem)


@pytest.mark.parametrize("value", [0.0, np.poly1d([7.0])], ids=["0.0", "poly1d"])
def test_a_terminal_source_of_its_own_is_held_where_it_is_not_none(value):
    """MF-2 of review 3 of #3020: held means not None. A `terminal_cost` set to 0.0, which is falsy, or to
    `np.poly1d([7.0])`, callable and of length 0, before MFGProblem.__init__ runs, is refused by name as the problem's
    own; a class whose `terminal_cost` is None holds none, and `CommonNoiseMFGSolver` then reads the components'
    `u_terminal`, 2 here. Mutant: held read as truthy."""
    problem = _with_noise(cls=_OwnFirst, own={"terminal_cost": value})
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
    """Line 49: an override of an input is refused on a mesh and on a network as on a grid: a subclass's own `H` by
    `problem.solve()` on a Mesh1D, and by `NetworkHJBSolver` on a network. Mutant: an override not declared."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    on_a_mesh = _on_a_domain_that_holds_none(_mesh(), cls=_overriding("H", MFGProblem))
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) refuses its own H, which this Own_H"):
        _solve(on_a_mesh)
    on_a_network = _on_a_network(cls=_overriding("H"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError, match=r"NetworkHJBSolver refuses its own H, which this"):
            NetworkHJBSolver(on_a_network)


@pytest.mark.parametrize("name", ["H", "get_u_terminal", "Dx"])
def test_an_input_set_on_the_problem_is_its_own(name):
    """Q-1: an input set on the problem before MFGProblem.__init__ runs, not on its class, is the problem's own as well,
    refused by name by a route. Set on a built problem, it is refused at its own line (line 57). Mutant: an override
    looked up on the class alone."""
    value = 0.1 if name == "Dx" else _own_method
    problem = _plain(cls=_PlainOwnFirst, own={name: value})
    with pytest.raises(NotImplementedError, match=rf"problem\.solve\(\) refuses its own {name}, which"):
        _solve(problem)
    with pytest.raises(NotImplementedError, match=rf"MFGProblem\.{name} assigned after MFGProblem\.__init__ returned"):
        setattr(_plain(), name, value)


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
# record; `hamiltonian` joined the retired names by #1919 7346783248): what the refusal of a problem's own advises
RULED_KINDS = {
    "the Hamiltonian": (
        "H", "hamiltonian_class", "lagrangian_class", "dH_dp", "dH_dm", "get_hjb_residual_m_coupling_term",
        "get_hjb_hamiltonian_jacobian_contrib", "running_cost",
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
    "terminal_cost": "the terminal condition", "hamiltonian": "the Hamiltonian", "g": "the terminal condition",
    "rho0": "the initial density",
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
    `FixedPointIterator` over solvers built on another problem, with its kind's advice; set on the problem before
    MFGProblem.__init__ runs, it is refused too, and set on a built problem, it is refused at its own line (line 57).
    Mutant: the retired names not declared."""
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
    first = _plain(cls=_PlainOwnFirst, own={name: _own_method})
    with pytest.raises(NotImplementedError, match=rf"problem\.solve\(\) refuses its own {name}, which"):
        _solve(first)
    with pytest.raises(NotImplementedError, match=rf"MFGProblem\.{name} assigned after MFGProblem\.__init__ returned"):
        setattr(_plain(), name, _own_method)


def _with_a_running_cost(x, p, m, theta):
    return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + theta * m + x[0]  # x, a tuple of coordinates (#2875)


def test_with_noise_a_retired_running_cost_is_advised_into_the_conditional_hamiltonian():
    """Review 1's B2: with a noise process, `CommonNoiseMFGSolver` solves each conditional problem with
    `conditional_hamiltonian=` in place of the components' Hamiltonian, so a retired `f` or `hamiltonian` of the problem's
    own is refused advising `conditional_hamiltonian=`, not the components' Hamiltonian. The advice, run: a running cost
    given in `conditional_hamiltonian=` moves the solve. Mutants: the noise advice covering `INPUTS` alone; covering all
    but `hamiltonian`."""
    from mfgarchon.core.stochastic.stochastic_problem import _UNDER_NOISE_GIVE, StochasticMFGProblem

    for name, gives in (("f", "the running cost"), ("hamiltonian", "the Hamiltonian")):
        assert "conditional_hamiltonian=" in _UNDER_NOISE_GIVE[gives]
        advice = re.escape(f"reads no override of what gives {gives}: {_UNDER_NOISE_GIVE[gives]}")
        with pytest.raises(NotImplementedError, match=rf"CommonNoiseMFGSolver refuses its own {name}, which.*{advice}"):
            _common_noise(_with_noise(cls=type(f"Own_{name}", (StochasticMFGProblem,), {name: _own_method})))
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
    """Line 55 holds a retired name as stage 1 holds a terminal source (MF-2 of review 3 of #3020): a class whose own of
    each is None holds none of them, and solves as the plain problem. Mutants: held read as present; `hamiltonian` listed
    in `INPUTS`, as before `mfgarchon.meta` was deleted (#1919)."""
    from mfgarchon import MFGProblem

    assert "hamiltonian" in _retired_names()
    none_of_them = type("NoneOfThem", (MFGProblem,), dict.fromkeys(_retired_names()))
    np.testing.assert_array_equal(_solve(_plain(cls=none_of_them)).U, _solve(_plain()).U)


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


# ---- stage 2: an assignment, refused at its own line (lines 65 to 68; 7280183547) ------------------------------------


def _drawn(cls, start="__init__"):
    """The names ``cls.<start>``, and each method it calls on the instance and each function given the instance, in
    turn, assign on the instance, drawn from their AST: by ``<p>.<name> = ...`` (annotated or augmented), by
    ``setattr``/``object.__setattr__(<p>, "<name>", ...)``, and by the writer, ``<p>._hold(<name>, ...)``, with a literal
    name or a module constant; a name the AST cannot read is ``<dynamic>``. Also the functions visited. It cannot follow
    a method reached by ``getattr`` or through another object."""
    seen, assigned, todo = set(), set(), [(getattr(cls, start), "self")]
    while todo:
        fn, holder = todo.pop()
        fn = inspect.unwrap(fn)
        key = (getattr(fn, "__module__", ""), getattr(fn, "__qualname__", ""), holder)
        if key in seen or not inspect.isfunction(fn):
            continue
        seen.add(key)
        try:
            node = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        except (OSError, TypeError):
            continue
        glob = fn.__globals__

        def literal(arg, glob=glob):
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                return arg.value
            value = glob.get(arg.id) if isinstance(arg, ast.Name) else None
            return value if isinstance(value, str) else "<dynamic>"

        for n in ast.walk(node):
            targets = []
            if isinstance(n, ast.Assign):
                targets = n.targets
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and n.value is not None:
                targets = [n.target]
            for t in targets:
                for el in t.elts if isinstance(t, ast.Tuple) else [t]:
                    if isinstance(el, ast.Attribute) and isinstance(el.value, ast.Name) and el.value.id == holder:
                        assigned.add(el.attr)
            if not isinstance(n, ast.Call):
                continue
            f, args = n.func, n.args
            on_holder = args and isinstance(args[0], ast.Name) and args[0].id == holder
            if isinstance(f, ast.Name) and f.id == "setattr" and on_holder:
                assigned.add(literal(args[1]))
            if isinstance(f, ast.Attribute) and f.attr == "__setattr__" and getattr(f.value, "id", "") == "object":
                if on_holder:
                    assigned.add(literal(args[1]))
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == holder:
                if f.attr == "_hold":
                    assigned.add(literal(args[0]))
                target = inspect.getattr_static(cls, f.attr, None)
                target = getattr(target, "fget", None) or getattr(target, "__func__", None) or target
                if inspect.isfunction(target):
                    todo.append((target, "self"))
            if (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Call)
                and getattr(f.value.func, "id", "") == "super"
            ):
                for base in cls.__mro__[1:]:
                    if f.attr in vars(base):
                        todo.append((vars(base)[f.attr], "self"))
                        break
            for i, a in enumerate(list(args) + [k.value for k in n.keywords]):
                if isinstance(a, ast.Name) and a.id == holder and isinstance(f, ast.Name):
                    callee = glob.get(f.id)
                    if callee is None:
                        for imp in (m for m in ast.walk(node) if isinstance(m, ast.ImportFrom) and m.module):
                            for alias in imp.names:
                                if (alias.asname or alias.name) == f.id:
                                    callee = getattr(importlib.import_module(imp.module), alias.name, None)
                    if inspect.isfunction(callee):
                        params = list(inspect.signature(callee).parameters)
                        name = params[i] if i < len(args) else n.keywords[i - len(args)].arg
                        if name in params:
                            todo.append((callee, name))
    return assigned, {k[1] for k in seen}


def _own_table(cls):
    return set(vars(cls).get("_assigned_by_the_constructor", {}))


def _caches(names):
    """The declared caches among ``names``: the `_<name>_binding` family `bound_attribute` writes (line 66)."""
    return {name for name in names if re.fullmatch(r"_\w+_binding", name)}


def test_the_constructor_tables_hold_what_each_constructor_assigns():
    """Line 66, and the approver's rulings 8 and 6 (7280183547) and 1 and 2 (7282101610): MFGProblem's table holds the
    parameters of MFGProblem.__init__ and every other name MFGProblem.__init__, and what it calls, assigns on the
    instance, public and private, drawn from their AST, less the `_<name>_binding` caches; each library subclass's table
    holds its own constructor's parameters and what that constructor assigns, beyond MFGProblem's. Mutants: a derived
    name dropped from its table; a private name dropped from it; a subclass's name dropped from its."""
    parameters = set(inspect.signature(MFGProblem.__init__).parameters) - {"self"}
    drawn, _ = _drawn(MFGProblem)
    assert set(_PARAMETER_ADVICE) == parameters
    assert drawn - {"<dynamic>"} - parameters - _caches(drawn) == set(_DERIVED_ADVICE) | set(_PRIVATE_ADVICE)
    assert _own_table(MFGProblem) == parameters | set(_DERIVED_ADVICE) | set(_PRIVATE_ADVICE)
    for cls in (StochasticMFGProblem, MultiPopulationMFGProblem):
        own, _ = _drawn(cls)
        given = set(inspect.signature(cls.__init__).parameters) - {"self", "kwargs"} - parameters
        assert (own - drawn - {"<dynamic>"} - _caches(own)) | given == _own_table(cls), cls.__name__


def test_the_draw_flags_a_planted_name_the_constructor_assigns():
    """The check above fails on a name the constructor assigns that no table holds: a public and a private one, which an
    override of a method MFGProblem.__init__ calls assigns."""

    class Planted(MFGProblem):
        def _detect_solver_compatibility(self):
            self._hold("_planted_private", 1)
            self.planted_public = 2

    drawn, _ = _drawn(Planted)
    assert drawn - _own_table(MFGProblem) - {"<dynamic>"} - _caches(drawn) == {"_planted_private", "planted_public"}


def _cache_writers(sources):
    """Each function in ``sources`` that writes a name of the `_<name>_binding` family on any receiver, other than
    `bound_attribute`, its one writer, as (path, qualified name): by assignment to an attribute of that name, a tuple's
    element included, by ``setattr``/``object.__setattr__`` with a literal name, or by ``__dict__[...] =`` or
    ``vars(...)[...] =``. It cannot read a name computed at run time (review 3's MF-2)."""
    pattern = re.compile(r"_\w+_binding")

    def literal(arg):
        return arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else ""

    found = set()
    for path, src in sources.items():
        tree = ast.parse(src)
        for cls in [None, *[n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]]:
            body = tree.body if cls is None else cls.body
            for fn in (n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
                if fn.name == "bound_attribute":
                    continue
                for n in ast.walk(fn):
                    writes = False
                    if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                        for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                            for el in t.elts if isinstance(t, ast.Tuple) else [t]:
                                writes |= isinstance(el, ast.Attribute) and bool(pattern.fullmatch(el.attr))
                                writes |= isinstance(el, ast.Subscript) and bool(pattern.fullmatch(literal(el.slice)))
                    if isinstance(n, ast.Call) and len(n.args) > 1:
                        writes |= bool(pattern.fullmatch(literal(n.args[1])))
                    if writes:
                        found.add((path, fn.name if cls is None else f"{cls.name}.{fn.name}"))
    return found


# The functions that write a name of the family on an object that is no problem, each with its reason: the family is
# the problems' caches, and these objects hold their own bindings under the same pattern of name
NOT_ON_A_PROBLEM = {
    ("alg/numerical/coupling/base_mfg.py", "BaseCouplingIterator.__init__"): "the iterator's own bindings",
    ("alg/numerical/coupling/base_mfg.py", "BaseCouplingIterator._init_solver_signatures"): "the iterator's own",
    ("alg/numerical/weak_form_hjb_solver.py", "WeakFormHJBSolver.__init__"): "the solver's own bindings",
    ("geometry/boundary/types.py", "BCSegment.value_binding"): "a boundary segment's own binding of its value",
}


def test_the_caches_have_one_writer():
    """Line 66, the approver's ruling 2 (7282101610) and review 3's MF-2: the `_<name>_binding` caches are the family
    their one writer, `types.callable_protocols.bound_attribute`, defines. No other function under mfgarchon/ writes a
    name of the family on any receiver, but the objects that are no problem `NOT_ON_A_PROBLEM` names, each of which
    still writes one. Mutant: a cache written by hand in MFGProblem.__init__ (the `_volatility_binding` write at
    6d7ac116)."""
    found = _cache_writers(_package_sources())
    assert found - set(NOT_ON_A_PROBLEM) == set()
    assert set(NOT_ON_A_PROBLEM) - found == set()


def test_the_cache_check_flags_a_planted_writer():
    """The check above fails on a cache written other than by `bound_attribute`, on any receiver: by assignment on self
    in a problem class, through a solver's problem, by setattr on it, through an alias of it, and by its ``__dict__``
    (review 3's three planted writers among them)."""
    planted = {
        "planted.py": "class MFGProblem:\n    def __init__(self):\n        self._volatility_binding = None\n\n"
        "class Solver:\n    def a(self, solver):\n        solver.problem._volatility_binding = None\n\n"
        "    def b(self):\n        setattr(self.problem, '_source_term_fp_binding', None)\n\n"
        "    def c(self):\n        p = self.problem\n        p._x_binding, p.other = None, None\n\n"
        "def other(problem):\n    vars(problem)['_x_binding'] = None\n"
    }
    assert {fn for _, fn in _cache_writers(planted)} == {
        "MFGProblem.__init__",
        "Solver.a",
        "Solver.b",
        "Solver.c",
        "other",
    }


# What each name's advice must name, written here and not drawn from the tables (lines 66 and 68): a parameter its
# keyword, a derived or private name an input it derives from, a library subclass's name that class's keyword
ADVICE_MUST_NAME = {
    "model": "model=", "domain": "domain=", "conditions": "conditions=", "constraints": "constraints=",
    "spatial_bounds": "spatial_bounds=", "spatial_discretization": "spatial_discretization=", "geometry": "geometry=",
    "hjb_geometry": "hjb_geometry=", "fp_geometry": "fp_geometry=", "T": "T=", "Nt": "Nt=",
    "time_domain": "time_domain=", "diffusion": "diffusion=", "volatility": "volatility=",
    "volatility_kind": "volatility_kind=", "drift": "drift=", "components": "components=",
    "suppress_warnings": "suppress_warnings=", "source_term_hjb": "source_term_hjb=", "source_term_fp": "source_term_fp=",
    "nonlocal_operator": "nonlocal_operator=", "state_penalty": "state_penalty=",
    "state_penalty_scale": "state_penalty_scale=",
    "dt": "T=", "tSpace": "T=", "m_initial": "m_initial", "initial_mass": "m_initial", "initial_mass_measure": "geometry=",
    "u_terminal": "u_terminal", "dimension": "geometry=", "spatial_shape": "geometry=", "num_spatial_points": "geometry=",
    "mesh_data": "geometry=", "collocation_points": "geometry=", "graph_data": "geometry=",
    "geometry_projector": "hjb_geometry=", "is_custom": "components=", "solver_compatible": "constructor",
    "solver_recommendations": "constructor",
    "_components_inputs": "constructor", "_v1_inputs": "constructor", "_v1_model": "model=",
    "_v1_conditions": "conditions=", "_volatility": "volatility=", "_volatility_kind": "volatility_kind=",
    "_given_diffusion": "diffusion=", "_declared_coupling_cost": "coupling_cost=", "_coupling_energy": "coupling_cost=",
    "_declared_terminal_coupling": "terminal_coupling=", "_terminal_energy": "terminal_coupling=",
    "_hamiltonian": "constructor", "_lagrangian": "constructor",
    "_boundary_conditions_as_built": "constructor",
    "xmin": "xmin=", "xmax": "xmax=", "Nx": "Nx=", "noise_process": "noise_process=",
    "conditional_hamiltonian": "conditional_hamiltonian=", "conditional_terminal_cost": "conditional_terminal_cost=",
    "theta_initial": "theta_initial=", "problem_type": "'stochastic_mfg'", "_terminal_cost_normalized": "u_terminal",
    "num_populations": "num_populations=", "population_labels": "population_labels=",
    "coupling_matrix": "coupling_matrix=", "volatility_vec": "volatility=",
}  # fmt: skip


def test_each_name_s_advice_names_what_gives_it():
    """Line 68: each name a constructor writes has advice naming what gives it, against a literal written here, not
    drawn from the tables: every name of the three tables is covered, and each advice holds its literal. Mutants: one
    name's advice exchanged for another's; a name left out of the literal."""
    tables = {
        name: advice
        for cls in (MFGProblem, StochasticMFGProblem, MultiPopulationMFGProblem)
        for name, advice in vars(cls)["_assigned_by_the_constructor"].items()
    }
    assert set(tables) == set(ADVICE_MUST_NAME)
    for name, named in ADVICE_MUST_NAME.items():
        assert named in tables[name], (name, tables[name])


# The functions that may call the writer: MFGProblem.__init__ and what it calls, and the library subclasses' constructors
def _may_write():
    return _drawn(MFGProblem)[1] | {"StochasticMFGProblem.__init__", "MultiPopulationMFGProblem.__init__"}


def _writers(sources):
    """Each function in ``sources`` that calls the writer, `._hold(...)`, or writes a table name by
    `object.__setattr__` or ``setattr`` with a literal name, by ``x.__dict__[...] =`` or ``vars(x)[...] =``, or by
    ``x.__dict__.update(...)`` with a table name among its literal keys or its keywords, as (path, qualified name). It
    cannot read a name computed at run time, nor a writer reached by ``getattr`` (the PR body's Known pin gaps)."""
    table = _own_table(MFGProblem) | _own_table(StochasticMFGProblem) | _own_table(MultiPopulationMFGProblem)

    def literal(arg):
        return arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None

    def a_dict_of(node):
        """Whether ``node`` is ``x.__dict__`` or ``vars(x)``."""
        return (isinstance(node, ast.Attribute) and node.attr == "__dict__") or (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars"
        )

    found = set()
    for path, src in sources.items():
        tree = ast.parse(src)
        for cls in [None, *[n for n in tree.body if isinstance(n, ast.ClassDef)]]:
            body = tree.body if cls is None else cls.body
            for fn in (n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
                qualified = fn.name if cls is None else f"{cls.name}.{fn.name}"
                for n in ast.walk(fn):
                    writes = False
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                        writes |= n.func.attr == "_hold" and fn.name != "_hold"
                        writes |= (
                            n.func.attr == "__setattr__"
                            and getattr(n.func.value, "id", "") == "object"
                            and len(n.args) > 1
                            and literal(n.args[1]) in table
                        )
                        if n.func.attr == "update" and a_dict_of(n.func.value):
                            keys = [literal(k) for arg in n.args if isinstance(arg, ast.Dict) for k in arg.keys if k]
                            keys += [k.arg for k in n.keywords]
                            writes |= any(k in table for k in keys)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "setattr":
                        writes |= len(n.args) > 1 and literal(n.args[1]) in table
                    if isinstance(n, ast.Assign):
                        writes |= any(
                            isinstance(t, ast.Subscript) and a_dict_of(t.value) and literal(t.slice) in table
                            for t in n.targets
                        )
                    if writes:
                        found.add((path, qualified))
    return found


def test_only_the_constructors_call_the_writer():
    """Line 66 and review 3's MF-3: a table name is written only through the writer, `MFGProblem._hold`, and only by
    MFGProblem.__init__, the functions it calls and the library subclasses' constructors: no other function under
    mfgarchon/ calls it, or writes a table name by `object.__setattr__`, ``setattr``, ``__dict__``, ``vars()`` or
    ``__dict__.update``. Mutant: a call of the writer planted in a route."""
    outside = {(path, fn) for path, fn in _writers(_package_sources()) if fn not in _may_write()}
    assert outside == set()


def test_the_writer_check_flags_a_planted_writer():
    """The check above fails on a function outside the constructors that calls the writer, or writes a table name
    through `object.__setattr__`, through ``vars(self)[...]``, through ``__dict__[...]`` or through
    ``__dict__.update(...)`` (review 3's planted writers among them)."""
    planted = {
        "planted.py": "def a_route(problem):\n    problem._hold('T', 0.6)\n\n"
        "class Solver:\n    def solve(self):\n        object.__setattr__(self.problem, 'dt', 1.0)\n\n"
        "    def by_vars(self):\n        vars(self.problem)['T'] = 0.6\n\n"
        "    def by_dict(self):\n        self.problem.__dict__['Nt'] = 8\n\n"
        "    def by_update(self):\n        self.problem.__dict__.update({'T': 0.6})\n\n"
        "    def an_own_name(self):\n        self.__dict__.update({'mine': 1})\n"
    }
    assert {fn for _, fn in _writers(planted)} == {
        "a_route",
        "Solver.solve",
        "Solver.by_vars",
        "Solver.by_dict",
        "Solver.by_update",
    }


def _refused_as_a_table_name(holder, owner, name, advice):
    return (
        rf"^{holder}\.{name} assigned: {owner}\.__init__ writes it, and only there, since the problem is built from it "
        rf"there\. {re.escape(advice)} \(#3018\)\.$"
    )


def _assigned_after(holder, name, advice):
    advice = advice[0].upper() + advice[1:]
    return (
        rf"^{holder}\.{name} assigned after MFGProblem\.__init__ returned: a name is assigned on a problem only "
        rf"before MFGProblem\.__init__ returns\. {re.escape(advice)} \(#3018, #3092\)\.$"
    )


def _sets_it_first(name):
    def init(self, **kwargs):
        setattr(self, name, 0.6)
        MFGProblem.__init__(self, **kwargs)

    return type("SetsItFirst", (MFGProblem,), {"__init__": init})


def _sets_it_in_a_hook(name):
    def _detect_solver_compatibility(self):
        MFGProblem._detect_solver_compatibility(self)
        setattr(self, name, 0.6)

    return type("SetsItInAHook", (MFGProblem,), {"_detect_solver_compatibility": _detect_solver_compatibility})


@pytest.mark.parametrize("name", sorted(MFGProblem._assigned_by_the_constructor))
def test_a_name_the_constructor_writes_is_refused_at_any_time(name):
    """Line 66, and the approver's ruling 15: each name of MFGProblem's table, public or private, assigned on a built
    problem in either form, in a subclass's constructor before super().__init__(), or in a hook MFGProblem.__init__
    calls while it runs, is refused at its own line with its advice (line 68), and the problem keeps what its
    constructor wrote. Mutants: the owner's check removed; a private table name passed as private."""
    advice = MFGProblem._assigned_by_the_constructor[name]
    for problem in (_plain(), _in_the_model_form_plain()):
        held = problem.__dict__.get(name, _ABSENT)
        with pytest.raises(
            NotImplementedError, match=_refused_as_a_table_name("MFGProblem", "MFGProblem", name, advice)
        ):
            setattr(problem, name, 0.6)
        assert problem.__dict__.get(name, _ABSENT) is held
    for cls in (_sets_it_first(name), _sets_it_in_a_hook(name)):
        with pytest.raises(
            NotImplementedError, match=_refused_as_a_table_name(cls.__name__, "MFGProblem", name, advice)
        ):
            _plain(cls=cls)


@pytest.mark.parametrize(
    ("cls", "name"),
    [(StochasticMFGProblem, name) for name in sorted(_own_table(StochasticMFGProblem))]
    + [(MultiPopulationMFGProblem, name) for name in sorted(_own_table(MultiPopulationMFGProblem))],
)
def test_a_name_a_library_subclass_writes_is_refused_at_any_time(cls, name):
    """Line 66, and the approver's ruling 6: a name a library subclass's constructor writes, on a built problem or in a
    user subclass before super().__init__(), is refused at its own line with that class's advice, rather than
    overwritten. Mutant: a subclass's table dropped."""
    advice = cls._assigned_by_the_constructor[name]
    built = _stochastic() if cls is StochasticMFGProblem else _multi()
    with pytest.raises(NotImplementedError, match=_refused_as_a_table_name(cls.__name__, cls.__name__, name, advice)):
        setattr(built, name, 0.6)

    def init(self, **kwargs):
        setattr(self, name, 0.6)
        cls.__init__(self, **kwargs)

    first = type(f"My{cls.__name__}", (cls,), {"__init__": init})
    with pytest.raises(NotImplementedError, match=_refused_as_a_table_name(first.__name__, cls.__name__, name, advice)):
        _stochastic(cls=first) if cls is StochasticMFGProblem else first(
            num_populations=2, volatility=0.3, geometry=_grid(), components=_components(), T=0.3, Nt=NT
        )


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_a_library_subclass_s_names_run_as_worded():
    """Line 68, run: each library subclass's advice, given as it words it, builds a problem holding it:
    StochasticMFGProblem(xmin=, xmax=, Nx=), its grid on [0, 2] with 30 intervals, and StochasticMFGProblem(
    noise_process=, conditional_hamiltonian=, conditional_terminal_cost=, theta_initial=), its own
    problem_type, and its _terminal_cost_normalized from the components' u_terminal; MultiPopulationMFGProblem(
    num_populations=, population_labels=, coupling_matrix=) and its volatility_vec from volatility=."""
    on_its_grid = StochasticMFGProblem(xmin=0.0, xmax=2.0, Nx=30, T=0.3, Nt=NT, components=_components())
    assert on_its_grid.geometry.get_grid_shape() == (31,)
    assert on_its_grid.spatial_bounds[0][1] == pytest.approx(2.0)
    noise = _noise()
    given = _stochastic(
        noise_process=noise,
        conditional_hamiltonian=_conditional_hamiltonian,
        conditional_terminal_cost=_conditional_terminal_cost,
        theta_initial=0.5,
        components=_components(u_terminal=_seven),
    )
    assert given.noise_process is noise
    assert given.conditional_terminal_cost is _conditional_terminal_cost
    assert (given.theta_initial, given.problem_type) == (0.5, "stochastic_mfg")
    assert given._terminal_cost_normalized is _seven
    multi = MultiPopulationMFGProblem(
        num_populations=2, population_labels=["a", "b"], coupling_matrix=[[0.2, 0.0], [0.0, 0.2]], volatility=0.4,
        geometry=_grid(), components=_components(), T=0.3, Nt=NT,
    )  # fmt: skip
    assert (multi.num_populations, multi.population_labels) == (2, ["a", "b"])
    np.testing.assert_array_equal(multi.coupling_matrix, [[0.2, 0.0], [0.0, 0.2]])
    np.testing.assert_array_equal(multi.volatility_vec, [0.4, 0.4])


def test_a_declared_cache_is_written_and_another_private_name_is_refused():
    """Line 66: a cache `bound_attribute` writes, `_<name>_binding`, is written after construction by its one writer:
    `g_conditional` binds `_terminal_cost_normalized_binding` at a common-noise solve, which the problem did not hold
    when built. A private name outside the table is refused once the build has marked the problem, with the new-name
    advice (#3092, R-d); `_volatility`, a private table name, is refused as one (item 8). Mutant: a private name not
    judged after the build."""
    problem = _plain()
    with pytest.raises(NotImplementedError, match=_assigned_after("MFGProblem", "_mine", _NEW_NAME_ADVICE)):
        problem._mine = 1
    with pytest.raises(NotImplementedError, match=r"^MFGProblem\._volatility assigned: MFGProblem\.__init__ writes it"):
        problem._volatility = 0.5
    with_noise = _with_noise()
    assert "_terminal_cost_normalized_binding" not in vars(with_noise)
    assert np.all(np.isfinite(_common_noise(with_noise).solve(verbose=False).u_mean))
    assert "_terminal_cost_normalized_binding" in vars(with_noise)


class _LabelBeforeTheBase(MFGProblem):
    def __init__(self, **kwargs):
        self.label = "mine"
        super().__init__(**kwargs)


class _LabelAfterTheBase(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = "mine"


class _OwnInfo(MFGProblem):
    def get_problem_info(self):
        return {"mine": True}


def test_a_public_name_outside_the_table_is_allowed_until_the_constructor_returns():
    """Line 66: a public name outside the table, set before MFGProblem.__init__ returns, in a subclass's constructor
    ahead of super().__init__(), is held, and the problem solves; set once it has returned, by a subclass's constructor
    or on a built problem in either form, it is refused at its own line, with the advice for what the class defines it
    as (line 68): a name nothing defines, the new-name advice; an input, its kind's; a retired name, its kind's; an
    accessor, to define it on a subclass; a read-only property, what it derives from. Mutant: the built mark not
    read."""
    first = _plain(cls=_LabelBeforeTheBase)
    assert first.label == "mine"
    assert _finite(_solve(first))
    with pytest.raises(NotImplementedError, match=_assigned_after("_LabelAfterTheBase", "label", _NEW_NAME_ADVICE)):
        _plain(cls=_LabelAfterTheBase)
    for problem in (_plain(), _in_the_model_form_plain()):
        for name, advice in (
            ("label", _NEW_NAME_ADVICE),
            ("H", _input_advice("H")),
            ("sigma", _retired_advice("sigma")),
            ("get_problem_info", "Define it on a subclass"),
            ("Nt_points", _READ_ONLY_ADVICE["Nt_points"]),
        ):
            with pytest.raises(NotImplementedError, match=_assigned_after("MFGProblem", name, advice)):
                setattr(problem, name, 0.6)


def test_the_advice_for_a_public_name_run_as_worded():
    """Line 68, run: data of your own set before super().__init__() is held, and solves (above); given as
    MFGComponents(parameters=) in the components= form it is read back, and the problem solves. A built problem holds
    its components' parameters as a read-only mapping, in either form, so an update in place is refused and leaves them
    as they were (#3092, N3). An accessor defined on a subclass is the subclass's, and the problem solves (the
    approver's S2). A read-only property follows what it derives from: Nt_points is Nt + 1. Mutant: the parameters held
    as the caller's dict."""
    mine = _plain(components=_components(parameters={"mine": 3}))
    assert mine.components.parameters["mine"] == 3
    assert _finite(_solve(mine))
    for problem in (mine, _in_the_model_form_plain()):
        with pytest.raises(TypeError, match=r"'mappingproxy' object does not support item assignment"):
            problem.components.parameters["more"] = 4
        assert "more" not in problem.components.parameters
    own = _plain(cls=_OwnInfo)
    assert own.get_problem_info() == {"mine": True}
    assert _finite(_solve(own))
    assert _plain(Nt=8).Nt_points == 9


def test_an_augmented_assignment_of_a_held_array_changes_nothing():
    """Line 65, item 11, and #3092: a built problem holds its arrays read-only, so an augmented assignment of one is
    refused in place, before the assignment's own refusal could run, and `problem.m_initial *= 2` leaves the array as it
    was. At 7dc81679d it left the array doubled. Mutant: the build's arrays left writeable."""
    problem = _plain()
    before = np.array(problem.m_initial, copy=True)
    with pytest.raises(ValueError, match=r"read-only"):
        problem.m_initial *= 2
    np.testing.assert_array_equal(problem.m_initial, before)


def _with_density(m_initial):
    from mfgarchon.core.mfg_components import MFGComponents

    return MFGComponents(hamiltonian=_components().hamiltonian, m_initial=m_initial, u_terminal=_zero)


@pytest.mark.parametrize("field", sorted({**_FIELD_ADVICE, "data_of_my_own": None}))
def test_a_field_of_the_problems_own_components_is_refused_once_the_constructor_has_returned(field):
    """Line 66, and the approver's rulings 1 and 14: a field of a built problem's own components, private ones included,
    or a name of one's own on them, assigned in either form, is refused at its own line, with the field's advice (line
    68). The components the caller gave, and a copy of the problem's (`copy.copy`, `copy.deepcopy`,
    `dataclasses.replace`), are ordinary components objects. Mutants: the components' check removed; a private field
    passed; the mark carried by a copy."""
    advice = re.escape(_FIELD_ADVICE.get(field, _OWN_DATA_ADVICE))
    given = _components()
    for problem in (_plain(components=given), _in_the_model_form_plain()):
        with pytest.raises(
            NotImplementedError,
            match=rf"^MFGComponents\.{field} assigned on a problem's own components after MFGProblem\.__init__ "
            rf"returned: .* {advice} \(#3018\)\.$",
        ):
            setattr(problem.components, field, None)
        for copied in (copy.copy(problem.components), copy.deepcopy(problem.components)):
            setattr(copied, field, None)
        setattr(dataclasses.replace(problem.components), field, None)
    setattr(given, field, None)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_field_of_the_components_run_as_worded():
    """Line 58, run: each field's advice, given as it words it in each form it names, builds a problem whose own
    components hold it: MFGComponents(hamiltonian=, lagrangian=, m_initial=, u_terminal=, parameters=, description=,
    problem_type=) in the components= form, and Model(hamiltonian=), Conditions(m_initial=) and Conditions(u_terminal=)
    in the model/domain/conditions form, each problem solving; and Model(lagrangian=), which the advice says cannot
    yet be assembled, is refused (#2429)."""
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian, SeparableLagrangian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.model import Model

    def hamiltonian():
        return SeparableHamiltonian(QuadraticControlCost(control_cost=2.0))

    H, L = hamiltonian(), SeparableLagrangian(QuadraticControlCost(control_cost=2.0))
    components_form = {
        "hamiltonian": (_plain(components=MFGComponents(hamiltonian=H, m_initial=_uniform, u_terminal=_zero)), H),
        "lagrangian": (_plain(components=MFGComponents(lagrangian=L, m_initial=_uniform, u_terminal=_zero)), L),
        "m_initial": (_plain(components=_with_density(_two)), _two),
        "u_terminal": (_plain(components=_components(u_terminal=_half_square)), _half_square),
        "description": (_plain(components=_components(description="mine")), "mine"),
        "problem_type": (_plain(components=_components(problem_type="mine")), "mine"),
    }
    H2 = hamiltonian()
    model_form = {
        "hamiltonian": (_in_the_model_form_plain(model=Model(hamiltonian=H2, volatility=0.3)), H2),
        "m_initial": (_in_the_model_form_plain(conditions=_conditions(m_initial=_two)), _two),
        "u_terminal": (_in_the_model_form_plain(conditions=_conditions(u_terminal=_half_square)), _half_square),
    }
    for field, (problem, value) in {**components_form, **{f"model: {k}": v for k, v in model_form.items()}}.items():
        assert getattr(problem.components, field.removeprefix("model: ")) is value, field
        assert _finite(_solve(problem)), field
    with pytest.raises(NotImplementedError, match=r"Automatic Legendre transform from Lagrangian to Hamiltonian"):
        _in_the_model_form_plain(model=Model(lagrangian=L, volatility=0.3))
    assert _plain(components=_components(parameters={"mine": 3})).components.parameters == {"mine": 3}


def _model_form(model=None, domain=None, conditions=None, **kw):
    return _in_the_model_form_plain(model=model, domain=domain, conditions=conditions, **kw)


def _zeros_source(t, x, m):
    return np.zeros(np.shape(m))


def _ones(v):
    return np.full(np.shape(v), 1.0)


def _operator():
    from scipy.sparse.linalg import LinearOperator

    return LinearOperator((11, 11), matvec=_ones, dtype=float)


def _soft_wall(x):
    return 0.0 * np.asarray(x[0], dtype=float)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_parameter_run_as_worded():
    """Line 58, run: each parameter's advice, given as it words it in each form it names, builds a problem holding what
    it was given, or is refused where the advice says the constructor refuses it. The model/domain/conditions form is
    given model=, domain=, conditions= and Nt=; the components= form geometry=, spatial_bounds= with
    spatial_discretization=, hjb_geometry= with fp_geometry=, T=, Nt=, time_domain=, diffusion=, volatility=,
    volatility_kind= and components=; either form the sources, the operator and the state penalty."""
    # model=, and in the components= form the Hamiltonian in components= and the volatility in volatility=
    model = _model(cost=2.0, volatility=0.2)
    assert _model_form(model=model)._v1_model is model
    by_components = _plain(components=_components(cost=2.0), volatility=0.2)
    assert by_components.volatility == pytest.approx(0.2)
    # domain= or geometry=; conditions=, or T= with the components' densities
    domain = _grid()
    assert _model_form(domain=domain).geometry is domain
    assert _plain(geometry=domain).geometry is domain
    conditions = _conditions(T=0.6, u_terminal=_half_square)
    assert _model_form(conditions=conditions)._v1_conditions is conditions
    assert pytest.approx(0.6) == _plain(T=0.6, components=_components(u_terminal=_half_square)).T
    # refused in either form
    for name, value, refusal in (
        ("constraints", [_soft_wall], r"MFGProblem\(constraints=\.\.\.\) is refused"),
        ("drift", _zeros_source, r"MFGProblem\(drift=\.\.\.\) is refused"),
    ):
        for build in (_plain, _model_form):
            with pytest.raises(ValueError, match=refusal):
                build(**{name: value})
    # spatial_bounds= with spatial_discretization=, and suppress_warnings= with them; domain= in the other form
    on_bounds = _plain(geometry=None, spatial_bounds=[(0.0, 1.0)], spatial_discretization=[10])
    assert on_bounds.spatial_shape == (11,)
    _plain(geometry=None, spatial_bounds=[(0.0, 1.0)], spatial_discretization=[10], suppress_warnings=True)
    for build in (_plain, _model_form):
        with pytest.raises(ValueError, match=r"MFGProblem\(suppress_warnings=True\) is refused on a geometry"):
            build(suppress_warnings=True)
    # hjb_geometry= with fp_geometry= the same object, in place of geometry=; the other form takes neither
    shared = _grid()
    dual = _plain(geometry=None, hjb_geometry=shared, fp_geometry=shared)
    assert dual.hjb_geometry is shared
    assert dual.fp_geometry is shared
    with pytest.raises(ValueError, match=r"not both"):
        _model_form(hjb_geometry=shared, fp_geometry=shared)
    # T=, or Conditions(T=); Nt=; time_domain=, or Conditions(T=) and Nt=
    for problem in (_plain(T=0.6), _model_form(conditions=_conditions(T=0.6))):
        assert (problem.T, problem.dt) == (pytest.approx(0.6), pytest.approx(0.6 / NT))
    for problem in (_plain(Nt=8), _in_the_model_form_plain_nt(8)):
        assert problem.Nt == 8
    timed = _plain(T=None, Nt=None, time_domain=(0.6, 8))
    assert (timed.T, timed.Nt) == (pytest.approx(0.6), 8)
    # diffusion=, or Model(volatility=) at sqrt(2 * diffusion); volatility= and volatility_kind=, or in Model
    by_diffusion = _plain(volatility=None, diffusion=0.045)
    by_volatility = _model_form(model=_model(volatility=0.3))
    assert by_diffusion.diffusion == pytest.approx(by_volatility.diffusion)
    for problem in (_plain(volatility=0.2), _model_form(model=_model(volatility=0.2))):
        assert problem.volatility == pytest.approx(0.2)
    field = np.full(11, 0.3)
    for problem in (
        _plain(volatility=field, volatility_kind="field"),
        _model_form(model=_model(volatility=field, volatility_kind="field")),
    ):
        assert problem.volatility_kind == "field"
    # components=, or model=, domain= and conditions=
    assert _finite(_solve(_plain(components=_components())))
    assert _finite(_solve(_model_form()))
    # the sources, the operator and the state penalty, in either form
    operator = _operator()
    for name, value in (
        ("source_term_hjb", _zeros_source),
        ("source_term_fp", _zeros_source),
        ("nonlocal_operator", operator),
        ("state_penalty", _soft_wall),
    ):
        for build in (_plain, _model_form):
            assert getattr(build(**{name: value}), name) is value, name
    for build in (_plain, _model_form):
        assert build(state_penalty=_soft_wall, state_penalty_scale=2.0).state_penalty_scale == 2.0


def _in_the_model_form_plain_nt(Nt):
    from mfgarchon import MFGProblem

    return MFGProblem(model=_model(), domain=_grid(), conditions=_conditions(), Nt=Nt)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_derived_value_run_as_worded():
    """Line 58, run: each derived value's advice names the inputs it derives from, and each moves with them as
    MFGProblem.__init__ derives it: `dt` and `tSpace` with T and Nt; `m_initial` and `initial_mass` with the initial
    density, in either form; `u_terminal` with the terminal condition, in either form; `initial_mass_measure`,
    `dimension`, `spatial_shape`, `num_spatial_points`, `solver_compatible` and `solver_recommendations` with the
    geometry; `mesh_data` on a mesh, `collocation_points` off a grid and `graph_data` on a maze; `geometry_projector`
    with hjb_geometry= and fp_geometry=; `is_custom` in either form."""
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import no_flux_bc
    from mfgarchon.geometry.graph.maze_generator import MazeGeometry

    timed = _plain(T=0.6, Nt=8)
    assert timed.dt == pytest.approx(0.075)
    np.testing.assert_allclose(timed.tSpace, np.linspace(0.0, 0.6, 9))
    for problem in (_plain(components=_with_density(_two)), _model_form(conditions=_conditions(m_initial=_two))):
        np.testing.assert_allclose(problem.m_initial, 2.0)
        assert problem.initial_mass == pytest.approx(2.0)
    for problem in (
        _plain(components=_components(u_terminal=_half_square)),
        _model_form(conditions=_conditions(u_terminal=_half_square)),
    ):
        np.testing.assert_allclose(problem.u_terminal, 0.5 * np.linspace(0.0, 1.0, 11) ** 2)
    on_a_grid, on_a_cloud, on_a_mesh = _plain(), _model_form(domain=_cloud()), _model_form(domain=_mesh())
    assert (on_a_grid.initial_mass_measure, on_a_cloud.initial_mass_measure) == ("grid", "uniform-cell")
    assert on_a_grid.solver_compatible != on_a_cloud.solver_compatible
    assert on_a_grid.solver_recommendations != on_a_cloud.solver_recommendations
    assert np.shape(on_a_cloud.collocation_points) == (21, 1)
    assert on_a_mesh.mesh_data is not None
    plane = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[5, 7], boundary_conditions=no_flux_bc(dimension=2)
    )
    in_the_plane = _model_form(domain=plane, conditions=_conditions(m_initial=_uniform, u_terminal=_zero))
    assert (in_the_plane.dimension, in_the_plane.spatial_shape, in_the_plane.num_spatial_points) == (2, (5, 7), 35)
    maze = _plain(
        geometry=MazeGeometry(rows=3, cols=3, seed=1),
        components=MFGComponents(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)),
            m_initial=_uniform,
            u_terminal=_zero,
        ),
    )
    assert set(maze.graph_data) >= {"adjacency_matrix", "node_positions"}
    shared = _grid()
    assert _plain(geometry=None, hjb_geometry=shared, fp_geometry=shared).geometry_projector is not None
    assert on_a_grid.geometry_projector is None
    assert on_a_grid.is_custom
    assert _model_form().is_custom


# ---- stage 2: each class shape beside its base case (line 60; the census's part 3, 7278491963) -----------------------


class _SetsT(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


class _QuietParent(MFGProblem):
    def __init_subclass__(cls, **kwargs):  # does not call super().__init_subclass__()
        pass


class _QuietLabel(_QuietParent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = "mine"


class _QuietT(_QuietParent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


class _BuildsOneFirst(MFGProblem):
    def __init__(self, **kwargs):
        self.inner = _plain()
        super().__init__(**kwargs)


class _BuildsAStaleOne(MFGProblem):
    def __init__(self, **kwargs):
        self.inner = _plain(cls=_SetsT)
        super().__init__(**kwargs)


class _HookSetsALabel(MFGProblem):
    """A method MFGProblem.__init__ calls, overridden to set a new public name while it runs (review 3's MF-1)."""

    def _detect_solver_compatibility(self):
        MFGProblem._detect_solver_compatibility(self)
        self.label = "mine"


class _EqualT(MFGProblem):
    def __init__(self, value, **kwargs):
        super().__init__(**kwargs)
        self.T = value


class _KeepsComponents(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.components = kwargs["components"]


class _LabelsIt:
    """A mixin whose constructor sets an attribute of its own after super().__init__()."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = "mine"


class _ChangesT:
    """A mixin whose constructor changes T after super().__init__()."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


class _TBeforeTheBase(MFGProblem):
    def __init__(self, **kwargs):
        self.T = 0.6
        super().__init__(**kwargs)


class _SubA(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = 1


class _SubB(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.b = 2


class _Diamond(_SubA, _SubB):
    pass


class _FirstA(MFGProblem):
    def __init__(self, **kwargs):
        self.a = 1
        super().__init__(**kwargs)


class _FirstB(MFGProblem):
    def __init__(self, **kwargs):
        self.b = 2
        super().__init__(**kwargs)


class _DiamondFirst(_FirstA, _FirstB):
    pass


class _Meta(type):
    pass


class _MetaMixin(metaclass=_Meta):
    pass


class _OwnNew(MFGProblem):
    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj.created = True
        return obj


class _ByName(MFGProblem):
    def __init__(self, **kwargs):
        MFGProblem.__init__(self, **kwargs)
        self.label = "mine"


class _BuiltTwice(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        super().__init__(**{**kwargs, "T": 0.6})


SOLVED: list = []


class _SolvesInside(MFGProblem):
    def __init__(self, change_first, keep, **kwargs):
        super().__init__(**kwargs)
        if change_first:
            self.T = 0.6
        SOLVED.append(self)
        result = _solve(self)
        if keep == "attribute":
            self.result = result
        else:
            self.components.parameters["result"] = result


class _Cached(MFGProblem):
    @functools.cached_property
    def spread(self):
        return float(self.T) * 2


class _PrivateSetter(MFGProblem):
    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, value):
        self._label = value


class _ParameterSetter(MFGProblem):
    @property
    def horizon(self):
        return self.T

    @horizon.setter
    def horizon(self, value):
        self.T = value


class _MultiPopT(MultiPopulationMFGProblem):
    def __init__(self, **kwargs):
        super().__init__(num_populations=2, **kwargs)
        self.T = 0.6


RAISED: list = []


class _RaisesAfter(MFGProblem):
    def __init__(self, **kwargs):
        RAISED.append(self)
        super().__init__(**kwargs)
        raise RuntimeError("the subclass's constructor fails after the base is built")


class _RaisesInside(MFGProblem):
    def __init__(self, **kwargs):
        RAISED.append(self)
        super().__init__(**{**kwargs, "constraints": [_soft_wall]})


@dataclasses.dataclass(eq=False)
class _DataclassFieldT(MFGProblem):
    T: float = 0.6

    def __post_init__(self):
        super().__init__(geometry=_grid(), components=_components(), Nt=NT, volatility=0.3)


@dataclasses.dataclass(eq=False)
class _DataclassRenamed(MFGProblem):
    """Ruling 4's advice, run as worded: the field renamed, and its value passed to super().__init__()."""

    horizon: float = 0.6

    def __post_init__(self):
        super().__init__(geometry=_grid(), components=_components(), T=self.horizon, Nt=NT, volatility=0.3)


class _PropertyT(MFGProblem):
    @property
    def T(self):
        return self.__dict__.get("_t", 0.3)

    @T.setter
    def T(self, value):
        self.__dict__["_t"] = value


class _ReadOnlyT(MFGProblem):
    @property
    def T(self):
        return 0.3


class _RestoresBySetattr(MFGProblem):
    def __setstate__(self, state):
        for name, value in state.items():
            setattr(self, name, value)


class _KeepsTheBasesState(MFGProblem):
    def __setstate__(self, state):
        super().__setstate__(state)


_DESCRIPTOR = (
    r"^{holder} defines T as a property or another data descriptor, and the problem's constructor writes T, since it "
    r"builds the problem from it\. Remove it from the class, and pass the value to the constructor \(#3018\)\.$"
)


def _dataclass_problem(then):
    @dataclasses.dataclass(eq=False)
    class DataclassProblem(MFGProblem):
        label: str = "mine"

        def __post_init__(self):
            MFGProblem.__init__(self, geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)
            then(self)

    return DataclassProblem()


def _decorated(name, value):
    def decorate(cls):
        inner = cls.__init__

        def init(self, **kwargs):
            inner(self, **kwargs)
            setattr(self, name, value)

        cls.__init__ = init
        return cls

    @decorate
    class Decorated(MFGProblem):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    return _plain(cls=Decorated)


def _label_init(self, **kwargs):
    MFGProblem.__init__(self, **kwargs)
    self.label = "mine"


def _set(problem, name, value):
    setattr(problem, name, value)
    return problem


def _via_new():
    problem = MFGProblem.__new__(MFGProblem)
    MFGProblem.__init__(problem, geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)
    return problem


class _NoiseFirst(StochasticMFGProblem):
    def __init__(self, **kwargs):
        self.noise_process = None
        super().__init__(**kwargs)


class _Declares(typing.Protocol):
    def label(self) -> str: ...


class _AnABC(abc.ABC):  # noqa: B024
    pass


_NEW = _NEW_NAME_ADVICE
_T_ADVICE = _PARAMETER_ADVICE["T"]
_COMPONENTS_ADVICE = _PARAMETER_ADVICE["components"]

# Each class shape lines 60 and 70 name, with the outcome line 66 owes: None where the problem builds, and solves at the T
# it holds, else the refusal it raises at its own line: a NotImplementedError's pattern, or an exception class and its
# pattern
SHAPES = {
    "base: MFGProblem": (lambda: _plain(), None),
    "base: a subclass's own attribute after super()": (lambda: _plain(cls=_LabelAfterTheBase), _assigned_after("_LabelAfterTheBase", "label", _NEW)),
    "base: a subclass's T after super()": (lambda: _plain(cls=_SetsT), _refused_as_a_table_name("_SetsT", "MFGProblem", "T", _T_ADVICE)),
    "A: an __init_subclass__ without super, label": (lambda: _plain(cls=_QuietLabel), _assigned_after("_QuietLabel", "label", _NEW)),
    "A: an __init_subclass__ without super, T": (lambda: _plain(cls=_QuietT), _refused_as_a_table_name("_QuietT", "MFGProblem", "T", _T_ADVICE)),
    "B: a problem built in another's constructor": (lambda: _plain(cls=_BuildsOneFirst), None),
    "B: a stale one built in another's constructor": (lambda: _plain(cls=_BuildsAStaleOne), _refused_as_a_table_name("_SetsT", "MFGProblem", "T", _T_ADVICE)),
    "D: a pickle": (lambda: pickle.loads(pickle.dumps(_plain())), None),
    "D: a copy": (lambda: copy.copy(_plain()), None),
    "D: a deep copy": (lambda: copy.deepcopy(_plain()), None),
    "D: a pickle, then T": (lambda: _set(pickle.loads(pickle.dumps(_plain())), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "D: a copy, then T": (lambda: _set(copy.copy(_plain()), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "D: a deep copy, then T": (lambda: _set(copy.deepcopy(_plain()), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "E: __new__, MFGProblem.__init__, then T": (lambda: _set(_via_new(), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "F: a user subclass of StochasticMFGProblem, T after super()": (
        lambda: _stochastic(cls=type("MyStochastic", (_ChangesT, StochasticMFGProblem), {})),
        _refused_as_a_table_name("MyStochastic", "MFGProblem", "T", _T_ADVICE),
    ),
    "F: StochasticMFGProblem": (lambda: _stochastic(), None),
    "G: T again, an equal np.float64": (lambda: _plain(cls=_EqualT, value=np.float64(0.3)), _refused_as_a_table_name("_EqualT", "MFGProblem", "T", _T_ADVICE)),
    "G: T again, the same float": (lambda: _plain(cls=_EqualT, value=0.3), _refused_as_a_table_name("_EqualT", "MFGProblem", "T", _T_ADVICE)),
    "G: components again, the object passed": (
        lambda: _plain(cls=_KeepsComponents), _refused_as_a_table_name("_KeepsComponents", "MFGProblem", "components", _COMPONENTS_ADVICE)
    ),
    "H: a dataclass field whose name is not a table name": (lambda: _dataclass_problem(lambda self: None), None),
    "H: a dataclass field named T": (
        lambda: _DataclassFieldT(),
        _refused_as_a_table_name(
            "_DataclassFieldT", "MFGProblem", "T",
            "It is a field of the dataclass _DataclassFieldT: rename the field, and pass the value to super().__init__()",
        ),
    ),
    "H: the advice, a renamed field passed to super().__init__()": (lambda: _DataclassRenamed(), None),
    "5: a property T with a setter": (lambda: _plain(cls=_PropertyT), _DESCRIPTOR.format(holder="_PropertyT")),
    "5: a property T without one": (lambda: _plain(cls=_ReadOnlyT), _DESCRIPTOR.format(holder="_ReadOnlyT")),
    "6: a __setstate__ that restores by setattr": (
        lambda: pickle.loads(pickle.dumps(_plain(cls=_RestoresBySetattr))),
        r"^_RestoresBySetattr\.\w+ assigned: MFGProblem\.__init__ writes it, and only there, since the problem is built from "
        r"it there\. Restore the state with super\(\)\.__setstate__\(state\), which restores it without assignment "
        r"\(#3018\)\.$",
    ),
    "6: a __setstate__ that keeps the base's": (lambda: pickle.loads(pickle.dumps(_plain(cls=_KeepsTheBasesState))), None),
    "H: a dataclass's __post_init__, an attribute of its own": (
        lambda: _dataclass_problem(lambda self: setattr(self, "extra", 1)), _assigned_after("DataclassProblem", "extra", _NEW)
    ),
    "H: a dataclass's __post_init__, T": (
        lambda: _dataclass_problem(lambda self: setattr(self, "T", 0.6)), _refused_as_a_table_name("DataclassProblem", "MFGProblem", "T", _T_ADVICE)
    ),
    "I: a protocol listed last": (lambda: _plain(cls=type("Last", (MFGProblem, _Declares), {})), None),
    "I: a protocol listed first": (lambda: _plain(cls=type("First", (_Declares, MFGProblem), {})), None),
    "I: an ABC listed first": (lambda: _plain(cls=type("AfterAnABC", (_AnABC, MFGProblem), {})), None),
    "J: a class decorator, label": (lambda: _decorated("label", "mine"), _assigned_after("Decorated", "label", _NEW)),
    "J: a class decorator, T": (lambda: _decorated("T", 0.6), _refused_as_a_table_name("Decorated", "MFGProblem", "T", _T_ADVICE)),
    "K: a mixin, label": (lambda: _plain(cls=type("WithALabel", (_LabelsIt, MFGProblem), {})), _assigned_after("WithALabel", "label", _NEW)),
    "K: a mixin, T": (lambda: _plain(cls=type("WithANewT", (_ChangesT, MFGProblem), {})), _refused_as_a_table_name("WithANewT", "MFGProblem", "T", _T_ADVICE)),
    "L: label before super()": (lambda: _plain(cls=_LabelBeforeTheBase), None),
    "MF-1: a hook MFGProblem.__init__ calls sets a new public name": (lambda: _plain(cls=_HookSetsALabel), None),
    "L: T before super()": (
        lambda: _plain(cls=_TBeforeTheBase), _refused_as_a_table_name("_TBeforeTheBase", "MFGProblem", "T", _T_ADVICE)
    ),
    "15: a hook MFGProblem.__init__ calls, writing T": (
        lambda: _plain(cls=_sets_it_in_a_hook("T")), _refused_as_a_table_name("SetsItInAHook", "MFGProblem", "T", _T_ADVICE)
    ),
    "6: a user subclass of StochasticMFGProblem, noise_process before super()": (
        lambda: _stochastic(cls=_NoiseFirst),
        _refused_as_a_table_name(
            "_NoiseFirst", "StochasticMFGProblem", "noise_process",
            StochasticMFGProblem._assigned_by_the_constructor["noise_process"],
        ),
    ),
    "M: a diamond, its own attributes after super()": (lambda: _plain(cls=_Diamond), _assigned_after("_Diamond", "b", _NEW)),
    "M: a diamond, its own attributes before super()": (lambda: _plain(cls=_DiamondFirst), None),
    "N: a mixin with a metaclass of its own": (lambda: _plain(cls=type("WithAMeta", (_MetaMixin, MFGProblem), {})), None),
    "O: a __new__ that sets an attribute": (lambda: _plain(cls=_OwnNew), None),
    "P: MFGProblem.__init__ by name, then label": (lambda: _plain(cls=_ByName), _assigned_after("_ByName", "label", _NEW)),
    "R: a solve inside the constructor, its result in the components' parameters": (
        lambda: _plain(cls=_SolvesInside, change_first=False, keep="parameters"),
        (TypeError, r"^'mappingproxy' object does not support item assignment$"),
    ),
    "R: a solve inside the constructor, its result kept as an attribute": (
        lambda: _plain(cls=_SolvesInside, change_first=False, keep="attribute"), _assigned_after("_SolvesInside", "result", _NEW)
    ),
    "S: a functools.cached_property": (lambda: _plain(cls=_Cached), None),
    "T: a property setter that writes a private name": (
        lambda: _set(_plain(cls=_PrivateSetter), "label", "mine"), _assigned_after("_PrivateSetter", "_label", _NEW)
    ),
    "T: a property setter that writes a parameter's name": (
        lambda: _set(_plain(cls=_ParameterSetter), "horizon", 0.6), _refused_as_a_table_name("_ParameterSetter", "MFGProblem", "T", _T_ADVICE)
    ),
    "U: a user subclass of MultiPopulationMFGProblem, T after super()": (
        lambda: _plain(cls=_MultiPopT), _refused_as_a_table_name("_MultiPopT", "MFGProblem", "T", _T_ADVICE)
    ),
    "V: a class built with type(), label": (
        lambda: _plain(cls=type("Typed", (MFGProblem,), {"__init__": _label_init})), _assigned_after("Typed", "label", _NEW)
    ),
}  # fmt: skip


@MASS_IS_NOT_THE_SUBJECT
@pytest.mark.parametrize("shape", list(SHAPES))
def test_each_class_shape_is_judged_at_the_assignment(shape):
    """Lines 60 and 70: each class shape the censuses drew (7278491963, part 3; 7280183547), beside its base case, with
    the outcome line 66 owes. A problem that builds holds the T and the time grid it was built with, and solves to what a
    plain problem of that T solves to; a refused assignment raises at its own line, naming its holder, its name and its
    advice (R2-B3's re-set cases, G, among them). At 6d7ac116 each shape that changes T after MFGProblem.__init__
    returned solved at the T it had passed, and so did a hook MFGProblem.__init__ calls that changes it. Mutants: the
    owner's check removed; the built mark not read; a property setter's own assignments not judged; the parameters held
    as the caller's dict (#3092)."""
    build, refused = SHAPES[shape]
    if refused is None:
        problem = build()
        assert problem.Nt * problem.dt == pytest.approx(problem.T)
        np.testing.assert_array_equal(np.asarray(_solve(problem).U), np.asarray(_solve(_plain(T=problem.T)).U))
        return
    raised, pattern = refused if isinstance(refused, tuple) else (NotImplementedError, refused)
    with pytest.raises(raised, match=pattern):
        build()


@MASS_IS_NOT_THE_SUBJECT
def test_the_shapes_whose_outcome_is_more_than_a_build():
    """Line 70's shapes whose outcome a build does not show. C: a constructor that raises after MFGProblem.__init__
    returned, or inside it, leaves an object that refuses T. D: a pickle, a copy and a deep copy keep their components
    held (item 14). O: an attribute a __new__ sets is held. Q: MFGProblem.__init__ run a second time is refused at its
    first write, since the first run marked the problem (#3092). R: T changed before a solve inside the constructor is
    refused before the solve runs. S: the cached property reads the T the problem was built with. Mutants: the
    components' mark dropped from a pickle; T judged only after MFGProblem.__init__ returned; a write by MFGProblem's
    constructor accepted on a built problem."""
    RAISED.clear()
    with pytest.raises(RuntimeError, match=r"fails after the base is built"):
        _plain(cls=_RaisesAfter)
    with pytest.raises(
        NotImplementedError, match=_refused_as_a_table_name("_RaisesAfter", "MFGProblem", "T", _T_ADVICE)
    ):
        RAISED[-1].T = 0.6
    with pytest.raises(ValueError, match=r"MFGProblem\(constraints=\.\.\.\) is refused"):
        _plain(cls=_RaisesInside)
    with pytest.raises(
        NotImplementedError, match=_refused_as_a_table_name("_RaisesInside", "MFGProblem", "T", _T_ADVICE)
    ):
        RAISED[-1].T = 0.6
    for carried in (pickle.loads(pickle.dumps(_plain())), copy.copy(_plain()), copy.deepcopy(_plain())):
        with pytest.raises(NotImplementedError, match=r"^MFGComponents\.u_terminal assigned on a problem's own"):
            carried.components.u_terminal = _seven
    assert _plain(cls=_OwnNew).created
    assert (
        _plain(cls=_HookSetsALabel).label == "mine"
    )  # review 3's MF-1: the mark is set as MFGProblem.__init__ returns
    with pytest.raises(NotImplementedError, match=r"^_BuiltTwice\.\w+ written after MFGProblem\.__init__ returned"):
        _plain(cls=_BuiltTwice)
    SOLVED.clear()
    with pytest.raises(
        NotImplementedError, match=_refused_as_a_table_name("_SolvesInside", "MFGProblem", "T", _T_ADVICE)
    ):
        _plain(cls=_SolvesInside, change_first=True, keep="parameters")
    assert SOLVED == []
    assert _plain(cls=_Cached).spread == pytest.approx(0.6)


def test_a_problem_pickled_before_stage_2_loads_built():
    """Line 57's pickle sentence, and review 3: a problem pickled before #3018's stage 2 holds neither the built mark
    nor the boundary conditions as built, and its components no mark. `MFGProblem.__setstate__`, which unpickling calls
    on a new instance, sets the three: the loaded problem refuses `T`, a new public name and a field of its
    components, and solves. Mutant: the built mark not set on such a load (`old-pickle-not-built`)."""
    from mfgarchon.core.mfg_problem import _BOUNDARY_CONDITIONS_AS_BUILT

    problem = _plain()
    state = problem.__getstate__()  # carries no mark (#3092)
    del state[_BOUNDARY_CONDITIONS_AS_BUILT]
    state["components"] = copy.copy(problem.components)  # a copy carries no mark, as a pickle written then did not
    loaded = MFGProblem.__new__(MFGProblem)
    loaded.__setstate__(state)
    with pytest.raises(NotImplementedError, match=r"^MFGProblem\.T assigned: MFGProblem\.__init__ writes it"):
        loaded.T = 0.6
    with pytest.raises(NotImplementedError, match=r"^MFGProblem\.label assigned after MFGProblem\.__init__ returned"):
        loaded.label = "mine"
    with pytest.raises(NotImplementedError, match=r"^MFGComponents\.u_terminal assigned on a problem's own components"):
        loaded.components.u_terminal = _seven
    assert _finite(_solve(loaded))


@MASS_IS_NOT_THE_SUBJECT
def test_a_model_and_its_conditions_are_frozen():
    """Line 67, item 9 and the user's ruling of 2026-11-30 (#2745): a field write to a `Model` or a `Conditions` raises
    at its own line. `dataclasses.replace` gives a varied copy, and `with_model` and `with_conditions` build from it a
    problem that solves as one built from it directly; `solve(Nt=)` solves as a problem built with that Nt. At 6d7ac116
    a write after construction was dropped by `solve()` and read by `solve(Nt=20)` (7280183547). Mutants: `Model` not
    frozen; `Conditions` not frozen."""
    from mfgarchon import MFGProblem

    model, conditions = _model(), _conditions()
    for obj, field, value in ((model, "volatility", 0.5), (model, "terminal_coupling", None), (conditions, "T", 2.0)):
        with pytest.raises(dataclasses.FrozenInstanceError, match=rf"cannot assign to field '{field}'"):
            setattr(obj, field, value)
    problem = _in_the_model_form_plain(model=model, conditions=conditions)
    louder, longer = dataclasses.replace(model, volatility=0.5), dataclasses.replace(conditions, T=0.6)
    for varied, direct in (
        (problem.with_model(louder), _in_the_model_form_plain(model=louder, conditions=conditions)),
        (problem.with_conditions(longer), _in_the_model_form_plain(model=model, conditions=longer)),
    ):
        np.testing.assert_array_equal(np.asarray(_solve(varied).U), np.asarray(_solve(direct).U))
    finer = MFGProblem(model=model, domain=_grid(), conditions=conditions, Nt=2 * NT)
    np.testing.assert_array_equal(np.asarray(_solve(problem, Nt=2 * NT).U), np.asarray(_solve(finer).U))


# ---- line 49: a problem's own is decided against the nearest library MFGProblem class -------------------------------


def test_a_user_subclass_of_a_library_problem_is_compared_with_that_library_class():
    """Line 49 (the approver's notes): a problem's own of an input is decided against the nearest class of its MRO
    that is an MFGProblem the library defines. A user subclass of StochasticMFGProblem that defines nothing holds
    nothing of its own, so `CommonNoiseMFGSolver` solves it, as it solves StochasticMFGProblem itself; one that
    defines its own `H` is refused. Mutant: the comparison against MFGProblem, under which StochasticMFGProblem's own
    `sample_noise_path` and `create_conditional_problem` read as the user's."""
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


@pytest.mark.parametrize("first", ["LoggingMixin", "MFGProblemProtocol", "CartesianGridMFGProtocol"])
def test_a_library_class_listed_before_mfgproblem_leaves_the_problem_its_inputs(first):
    """Line 49, and review 3's B-1: the library class an input is compared with is the nearest class of the MRO that is
    an MFGProblem and that the library defines. A class that lists before MFGProblem one of these three, a library
    mixin or Protocol that defines none of the names a route asks about, and that defines nothing of its own, holds no
    input of its own: `problem.solve()` solves as MFGProblem's does, and `HJBFDMSolver` builds. At 3b7b74a3 every
    route refused every input as its own. A library base listed first that defines such a name gives it to the
    problem, refused as its own (#3030). Beside it, a subclass's own `H` is still refused. Mutant: the library class
    taken by its module alone."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.core import base_problem
    from mfgarchon.utils.mfg_logging import decorators

    base = getattr(base_problem, first, None) or getattr(decorators, first)
    listed = _plain(cls=type("Listed", (base, MFGProblem), {}))
    np.testing.assert_array_equal(np.asarray(_solve(listed).U), np.asarray(_solve(_plain()).U))
    HJBFDMSolver(listed)
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) refuses its own H, which this Own_H holds"):
        _solve(_plain(cls=_overriding("H", MFGProblem)))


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


def _on_a_domain_that_holds_none(domain, cls=None):
    """The model/domain/conditions form on a domain built without boundary conditions, which #2684 gives no input."""
    return _in_the_model_form_plain(cls=cls, domain=domain, conditions=_conditions(m_initial=_bump, u_terminal=_away))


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
