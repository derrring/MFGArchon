"""#3018: which route reads a problem's inputs has one owner, the problem's declaration.

`MFGProblem._inputs_read_by_one_route` maps each input a problem holds that only one route reads, or none, to that
route or to None, from the problem's state when a route is built. `refuse_what_this_route_does_not_read` reads it at
every route's entry. Before, an input a `StochasticMFGProblem` or a `MultiPopulationMFGProblem` accepts and no solver on
the route reads was dropped with no error: common noise, a conditional input given without noise, a second population.

Admission (AGENTS.md § Admission): class 1, the mutants in #3018's PR body. The structural test is item 4's check: it
fails on a planted class that takes a problem and reaches no refusal.
"""

from __future__ import annotations

import ast
import pickle
import warnings
from pathlib import Path

import pytest

import numpy as np

import mfgarchon

PACKAGE = Path(mfgarchon.__file__).resolve().parent
REFUSAL = "refuse_what_this_route_does_not_read"
PROBLEM_PARAMETERS = ("problem", "problems", "multi_problem")


# ---- the structural check -------------------------------------------------------------------------------------------


def _sources() -> dict[str, str]:
    roots = [PACKAGE / "alg", PACKAGE / "backends" / "strategies"]
    return {str(p.relative_to(PACKAGE)): p.read_text() for root in roots for p in sorted(root.rglob("*.py"))}


def _calls(fn: ast.FunctionDef, name: str) -> bool:
    return any(
        isinstance(c, ast.Call)
        and (
            (isinstance(c.func, ast.Name) and c.func.id == name)
            or (isinstance(c.func, ast.Attribute) and c.func.attr == name)
        )
        for c in ast.walk(fn)
    )


def classes_that_skip_the_refusal(sources: dict[str, str]) -> list[str]:
    """Each class in ``sources`` whose name says it is a route (Solver, Iterator, Strategy, Residual) and that takes a
    problem, by its constructor or, for a particle strategy, its ``solve``, but reaches no call of the refusal: neither
    its own method nor, through the parent constructor it calls, a base's. A class whose constructor reaches no parent's
    must call the refusal itself."""
    classes: dict[str, ast.ClassDef] = {}
    for src in sources.values():
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ClassDef):
                classes.setdefault(node.name, node)

    def method(node: ast.ClassDef, name: str) -> ast.FunctionDef | None:
        return next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == name), None)

    def bases(node: ast.ClassDef) -> list[ast.ClassDef]:
        return [classes[ast.unparse(b).split(".")[-1]] for b in node.bases if ast.unparse(b).split(".")[-1] in classes]

    def entry(node: ast.ClassDef) -> str:
        return "solve" if node.name.endswith("Strategy") else "__init__"

    def takes_a_problem(node: ast.ClassDef, seen: frozenset = frozenset()) -> bool:
        fn = method(node, entry(node))
        if fn is not None:
            a = fn.args
            return any(x.arg in PROBLEM_PARAMETERS for x in a.posonlyargs + a.args + a.kwonlyargs)
        return any(takes_a_problem(b, seen | {node.name}) for b in bases(node) if b.name not in seen)

    def reaches(node: ast.ClassDef, seen: frozenset = frozenset()) -> bool:
        fn = method(node, entry(node))
        if fn is not None:
            if _calls(fn, REFUSAL):
                return True
            if not _calls(fn, entry(node)):  # reaches no parent's
                return False
        return any(reaches(b, seen | {node.name}) for b in bases(node) if b.name not in seen)

    route = ("Solver", "Iterator", "Strategy", "Residual")
    return sorted(
        name
        for name, node in classes.items()
        if any(word in name for word in route)
        and not any(ast.unparse(b) in ("Protocol", "ABC") and name.endswith("Strategy") for b in node.bases)
        and not any(ast.unparse(b) == "Protocol" for b in node.bases)
        and takes_a_problem(node)
        and not reaches(node)
    )


def test_every_route_that_takes_a_problem_reaches_the_refusal():
    assert classes_that_skip_the_refusal(_sources()) == []


@pytest.mark.parametrize(
    "planted",
    [
        "class PlantedIterator(BaseCouplingIterator):\n    def __init__(self, problem):\n        self.problem = problem\n",
        "class PlantedSolver:\n    def __init__(self, problem, grid):\n        self.problem = problem\n",
        "class PlantedStrategy(ParticleStrategy):\n    def solve(self, m_initial, U_drift, problem):\n        return m_initial\n",
    ],
    ids=["a subclass whose constructor reaches no parent's", "a class with no base", "a particle strategy"],
)
def test_the_structural_check_flags_a_planted_route(planted):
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


def _with_noise():
    return _stochastic(noise_process=_noise(), conditional_hamiltonian=_conditional_hamiltonian)


def _multi():
    from mfgarchon.extensions.multi_population import MultiPopulationMFGProblem

    return MultiPopulationMFGProblem(
        num_populations=2, volatility=0.3, geometry=_grid(), components=_components(), T=0.3, Nt=NT
    )


def _solve(problem):
    # the Picard tolerance equal to the HJB's Newton default, 1e-6, which a tighter one warns about (#1081)
    return problem.solve(max_iterations=2, tolerance=1e-6, verbose=False)


def test_problem_solve_refuses_common_noise_by_name_naming_the_route_that_reads_it():
    """Q1 (the user's ruling of 2026-11-29): `problem.solve()` refuses a common-noise problem by name and names
    `CommonNoiseMFGSolver`, which solves it, the advice followed. Mutants: the refusal removed from `solve()`; the
    declaration empty; the reader renamed."""
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver

    problem = _with_noise()
    with pytest.raises(
        NotImplementedError,
        match=r"problem\.solve\(\) does not read noise_process= \(read by CommonNoiseMFGSolver\), conditional_hamiltonian= "
        r"\(read by CommonNoiseMFGSolver\).*Solve it with CommonNoiseMFGSolver \(#3018\)",
    ):
        _solve(problem)
    result = CommonNoiseMFGSolver(problem, num_noise_samples=2, parallel=False, seed=1).solve()
    assert np.all(np.isfinite(result.u_mean))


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
    grid solver and `CommonNoiseMFGSolver` each refuse it by name; removed, as the advice says, the problem solves.
    Mutants: the declaration empty; `CommonNoiseMFGSolver`'s refusal removed (it then refuses for want of noise)."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver

    pattern = (
        rf"{named} \(no route reads it, as #3018's census found\), which this StochasticMFGProblem holds.*Remove them"
    )
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) does not read " + pattern):
        _solve(_stochastic(**given))
    with pytest.raises(NotImplementedError, match=r"HJBFDMSolver does not read " + pattern):
        HJBFDMSolver(_stochastic(**given))
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver does not read " + pattern):
        CommonNoiseMFGSolver(_stochastic(**given), num_noise_samples=2, parallel=False)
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


def test_a_stochastic_problems_own_terminal_method_is_declared_with_the_noise():
    """Item 8 of #3018's census amendment: a `StochasticMFGProblem` subclass's own `terminal_cost`, which only the
    common-noise route reads, is refused by every other route. Mutant: the flag never set."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    class OwnTerminal(StochasticMFGProblem):
        def terminal_cost(self, x):
            return 7.0

    with pytest.raises(
        NotImplementedError,
        match=r"a terminal_cost or g method of its own \(no route reads it, as #3018's census found\)",
    ):
        _solve(_stochastic(cls=OwnTerminal))


def test_a_multi_population_problem_is_refused_on_every_route():
    """Q2 (the user's ruling of 2026-11-29): no route reads a `MultiPopulationMFGProblem`'s populations, so each refuses
    it by name. Mutant: its declaration empty."""
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver

    pattern = r"does not read num_populations=2, with its coupling_matrix, population_labels and per-population methods \(no route reads it, as #3018's census found\)"
    with pytest.raises(NotImplementedError, match=r"problem\.solve\(\) " + pattern):
        _solve(_multi())
    with pytest.raises(NotImplementedError, match=r"FPFDMSolver " + pattern):
        FPFDMSolver(_multi())
    with pytest.raises(NotImplementedError, match=r"CommonNoiseMFGSolver " + pattern):
        CommonNoiseMFGSolver(_multi(), num_noise_samples=2, parallel=False)


@pytest.mark.parametrize(
    "route",
    [
        "HJBHowardSolver",
        "MultiPopulationIterator",
        "MFGResidual",
        "CPUParticleStrategy",
        "GraphMFGSolver, its second problem",
        "RegimeSwitchingIterator, its second problem",
        "FixedPointIterator over pairs on another problem",
    ],
)
def test_each_route_reaching_no_base_reads_the_declaration_of_the_problem_it_is_handed(route):
    """Items 1, 2, 4 and 5 of #3018's census amendment: a route whose constructor reaches no base, a particle strategy,
    the problems past the first that a multi-problem coupler holds, and a coupler handed solvers built on another
    problem, each refuse the problem they are handed. Mutants: each route's call removed."""
    from mfgarchon import MFGProblem
    from mfgarchon.alg.numerical.coupling import FixedPointIterator
    from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
    from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
    from mfgarchon.alg.numerical.coupling.mfg_residual import MFGResidual
    from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
    from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.backends.strategies.particle_strategies import CPUParticleStrategy
    from mfgarchon.core.multi_population import MultiPopulationProblem
    from mfgarchon.core.regime_switching import RegimeSwitchingConfig

    plain = MFGProblem(geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)
    noisy = _with_noise()
    hjb, fp = HJBFDMSolver(plain), FPFDMSolver(plain)
    pattern = rf"{route.split(',')[0].split(' over')[0]} does not read noise_process= \(read by CommonNoiseMFGSolver\)"
    from mfgarchon.alg.numerical.hjb_solvers.hjb_howard import HJBHowardSolver

    Q = np.array([[-0.5, 0.5], [0.5, -0.5]])
    build = {
        "HJBHowardSolver": lambda: HJBHowardSolver(noisy, stencil_provider=None),
        "MultiPopulationIterator": lambda: MultiPopulationIterator(
            MultiPopulationProblem(populations=[plain, noisy]), [hjb, hjb], [fp, fp]
        ),
        "MFGResidual": lambda: MFGResidual(noisy, hjb, fp),
        "CPUParticleStrategy": lambda: CPUParticleStrategy().solve(
            np.ones(11), np.zeros((NT + 1, 11)), noisy, 100, 0.1, False, None, None
        ),
        "GraphMFGSolver, its second problem": lambda: GraphMFGSolver(
            [plain, noisy], AdjacencyCoupling(np.array([[0.0, 1.0], [1.0, 0.0]])), [hjb, hjb], [fp, fp]
        ),
        "RegimeSwitchingIterator, its second problem": lambda: RegimeSwitchingIterator(
            [plain, noisy], RegimeSwitchingConfig(transition_matrix=Q), [hjb, hjb], [fp, fp]
        ),
        "FixedPointIterator over pairs on another problem": lambda: FixedPointIterator(noisy, hjb, fp),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError, match=pattern):
            build[route]()


def test_a_stochastic_problem_refuses_its_grid_parameters_beside_a_geometry():
    """Item 7 of #3018's census amendment: `xmin=`, `xmax=` and `Nx=` set the domain only where no geometry is given, so
    beside `geometry=` they are refused; alone they build the grid. Mutant: the refusal removed."""
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    with pytest.raises(ValueError, match=r"given xmin=, Nx= beside geometry=, which sets the domain"):
        _stochastic(xmin=5.0, Nx=99)
    built = StochasticMFGProblem(xmin=2.0, xmax=3.0, Nx=10, components=_components(), T=0.3, Nt=NT, volatility=0.3)
    assert built.geometry.get_bounds()[0][0] == pytest.approx(2.0)
