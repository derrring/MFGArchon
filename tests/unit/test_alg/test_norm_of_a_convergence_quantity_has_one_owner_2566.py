"""The norm of a convergence quantity has one owner: `SpatialMeasure`'s `l1_norm`, `l2_norm` and `linf_norm` (#2566).

CONVENTIONS.md § *What a tolerance bounds*.

- **The owner, called directly,** on a measure of each name `spatial_measure()` gives, with random weights:
  - `l1_norm`, `l2_norm` and `linf_norm` of a ``(time, *spatial)`` history give one value per time row, each equal to
    the weights' sum of |f|, the root of their sum of f², and max |f| over the row's nodes;
  - each refuses a field whose trailing axes are not the weights' shape, with the measure's own message, whether or
    not numpy could broadcast it, and so does `integrate_on_weights` itself.
- **The pins.** The coupled routes take the norms as capabilities.
  - Four problems run through `problem.solve()`'s Auto Mode pairing: a 1-D grid and a 2-D grid (FDM_UPWIND), and a
    `Mesh1D` and a `Mesh2D` (FEM_P1).
  - `GraphMFGSolver` and `RegimeSwitchingIterator` run on two components on [0, 1] and [0, 2], and
    `MultiPopulationIterator`, which refuses populations off one grid, on two on [0, 1] whose data differ and whose
    measures differ: population 1's weights are doubled on its own geometry. Each component test asserts that a route
    handing every component component 0's measure would miss each value a pin reads by more than its bound.
  - On each, every absolute change `sweep_change` returned equals sqrt(dt Σ_n Σ_i w_i d_{n,i}²) on its component's
    weights w, and every `FPOutputRule` figure equals max_n Σ_i w_i |M_{n,i}|, per component under ``EACH`` and of
    the sum over components under ``TOTAL``. The same rule's figure on that output with every other node's sign
    flipped must equal it too, which an integral of M in place of the L1 norm would not, nor its absolute value.
  - Each expected value is computed from the weights, never through `l1_norm` or `l2_norm`, so a mutant of the
    owner moves one side only. A ratio must be 1 within n·ε for a sum of n terms (`_assert_within_reordering`).
  - Two mutants run in the suite: the owner's `l2_norm` scaled by 1.1, and the route handing `measure.l2_norm` to
    `FPOutputRule` in place of `l1_norm`.
- **The network.** No coupled route accepts a network: the iterators refuse it by name (#2923), and `problem.solve()`
  has no FDM route there. So its pins hold the owner on the node-sum branch, called directly, and not a route.
- **The blow-up stop.** On all five problems, the rule is handed m(0) at every t, then a spike on one node scaled so
  that its figure is 10, 100, 1e3, 5e3, 2e4 and 1e6 times the first. It stops at 2e4, the first output whose L1
  figure passes `FP_MASS_BLOWUP_FACTOR` (1e4) times the first output's, and at every output after it. The spike's L2
  passes that factor at an earlier output, which the test asserts, so a rule reading L2 fails it.
"""

from __future__ import annotations

import logging
import warnings

import pytest

import numpy as np

import mfgarchon.alg.numerical.coupling.coupled_driver as coupled_driver
import mfgarchon.alg.numerical.coupling.graph_mfg_solver as graph_mfg_solver
import mfgarchon.alg.numerical.coupling.regime_switching_iterator as regime_switching_iterator
import mfgarchon.utils.convergence as convergence
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.coupled_result import MassInvariant
from mfgarchon.alg.numerical.coupling.fixed_point_utils import FP_MASS_BLOWUP_FACTOR, FPOutputRule
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_problem import SpatialMeasure
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.utils.convergence import sweep_change
from mfgarchon.utils.numerical.quadrature import integrate_on_weights
from tests.conftest import NETWORK_VOLATILITY, network_model_form

# --- The pins -------------------------------------------------------------------------------------------------------


def _model() -> Model:
    return Model(
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
        ),
        volatility=0.3,
    )


def _coordinates(x) -> list[np.ndarray]:
    return [np.asarray(c, dtype=float) for c in (x if isinstance(x, (tuple, list)) else [x])]


def _mesh_1d():
    pytest.importorskip("skfem")  # FEM_P1's modules import it
    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=12)
    mesh.generate_mesh()
    mesh.boundary_conditions = no_flux_bc(dimension=1)
    return mesh


def _mesh_2d():
    skfem = pytest.importorskip("skfem")
    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
    from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

    mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    mesh.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_sqsymmetric().refined(2))
    mesh.boundary_conditions = no_flux_bc(dimension=2)
    return mesh


#: Each route's geometry: the 2-D grid's extent is [0, 1] x [0, 2], so a first axis's spacing alone is not its cell.
ROUTES = {
    "1-D grid": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[13], boundary_conditions=no_flux_bc(dimension=1)
    ),
    "2-D grid": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[7, 9], boundary_conditions=no_flux_bc(dimension=2)
    ),
    "Mesh1D": _mesh_1d,
    "Mesh2D": _mesh_2d,
}


def _built(name: str) -> MFGProblem:
    if name == "network":
        network = GridNetwork(width=3, height=3)
        network.create_network()
        return network_model_form(
            network,
            T=0.2,
            Nt=5,
            volatility=NETWORK_VOLATILITY,
            m_initial=lambda x: 1.0 + 0.1 * float(np.sum(np.asarray(x, dtype=float))),
        )
    return MFGProblem(
        model=_model(),
        domain=ROUTES[name](),
        conditions=Conditions(
            m_initial=lambda x: np.exp(-10 * sum((c - 0.3) ** 2 for c in _coordinates(x))),
            u_terminal=lambda x: sum((c - 0.7) ** 2 for c in _coordinates(x)),
            T=0.2,
        ),
        Nt=5,
    )


def _problem(name: str) -> MFGProblem:
    """``name``'s problem, built with its warnings off: its initial mass is not 1, which these pins do not read."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            return _built(name)
        finally:
            logging.disable(logging.NOTSET)


def _weights(problem: MFGProblem) -> np.ndarray:
    return np.asarray(problem.spatial_measure().weights, dtype=float)


def _space_time_l2(w: np.ndarray, d: np.ndarray, dt: float) -> float:
    return float(np.sqrt(dt * np.sum(w * d**2)))


def _largest_level_mass(w: np.ndarray, M: np.ndarray) -> float:
    return float(np.max(np.sum(w * np.abs(M), axis=tuple(range(1, M.ndim)))))


def _signed(M: np.ndarray) -> np.ndarray:
    """``M`` with every other node's sign flipped: its level masses of |M| are ``M``'s, and its signed integral is not."""
    M = np.asarray(M, dtype=float)
    return M * np.where(np.arange(M[0].size) % 2, -1.0, 1.0).reshape(M.shape[1:])


def _flipped_margins(w: list[np.ndarray], M_new: list[np.ndarray], total: bool) -> list[tuple[float, float]]:
    """The signed fixture's premise, per figure the rule reads: `_signed` leaves |M| as it was, and the figure a rule
    integrating M itself would read, the max over t of the weights' sum of the signed field, misses the expected figure
    by more than the pin's bound, n·ε, and so does the figure a rule reading that sum's absolute value would read.
    Returns each figure's smaller relative miss beside that bound."""
    for M in M_new:
        assert np.array_equal(np.abs(_signed(M)), np.abs(M)), "flipping signs changed |M|"
    absolute = [np.sum(wk * np.abs(M), axis=tuple(range(1, M.ndim))) for wk, M in zip(w, M_new, strict=True)]
    signed = [np.sum(wk * _signed(M), axis=tuple(range(1, M.ndim))) for wk, M in zip(w, M_new, strict=True)]
    if total:
        read = [(np.sum(signed, axis=0), np.sum(np.abs(signed), axis=0))]
        absolute, terms = [np.sum(absolute, axis=0)], [sum(M[0].size for M in M_new)]
    else:
        read, terms = [(s, np.abs(s)) for s in signed], [M[0].size for M in M_new]
    margins = [
        (float(min(abs(np.max(s) / np.max(a) - 1.0), abs(np.max(r) / np.max(a) - 1.0))), n * float(np.finfo(float).eps))
        for (s, r), a, n in zip(read, absolute, terms, strict=True)
    ]
    assert all(miss > bound for miss, bound in margins), f"the signed fixture does not discriminate: {margins}"
    return margins


def _solve(name: str, monkeypatch) -> tuple[MFGProblem, list, list]:
    """Three sweeps of ``name``'s problem through `problem.solve()`: each sweep's `sweep_change` arguments and result,
    and each FP output `FPOutputRule` read with the figures it read, and the figures the same rule gives on that output
    with every other node's sign flipped (`_signed`), where an integral of M and the L1 norm differ."""
    sweeps, outputs = [], []
    measured, figures = coupled_driver.sweep_change, FPOutputRule._figures

    def recording_change(U_map, U_old, M_map, M_old, dt, *, l2):
        got = measured(U_map, U_old, M_map, M_old, dt, l2=l2)
        sweeps.append(([np.array(a, copy=True) for a in (U_map, U_old, M_map, M_old)], dt, got))
        return got

    def recording_figures(self, M_new):
        got = figures(self, M_new)
        outputs.append(([np.array(M, copy=True) for M in M_new], got, figures(self, [_signed(M) for M in M_new])))
        return got

    monkeypatch.setattr(coupled_driver, "sweep_change", recording_change)
    monkeypatch.setattr(FPOutputRule, "_figures", recording_figures)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            problem = _problem(name)
            problem.solve(max_iterations=3, tolerance=1e-12, verbose=False)
        finally:
            logging.disable(logging.NOTSET)
    assert len(sweeps) == 3
    assert len(outputs) == 3
    return problem, sweeps, outputs


def _change_ratios(problem: MFGProblem, sweeps: list) -> tuple[np.ndarray, np.ndarray]:
    """Each sweep's absolute change in u and in m, as `sweep_change` returned it, over the weights' space-time L2; and
    the number of terms each change sums, every time row's nodes."""
    w = _weights(problem)
    ratios, terms = [], []
    for (U_map, U_old, M_map, M_old), dt, got in sweeps:
        ratios.append(got["l2distu_abs"] / _space_time_l2(w, U_map - U_old, dt))
        ratios.append(got["l2distm_abs"] / _space_time_l2(w, M_map - M_old, dt))
        terms += [np.size(U_map), np.size(M_map)]
    return np.asarray(ratios), np.asarray(terms)


def _figure_ratios(problem: MFGProblem, outputs: list) -> tuple[np.ndarray, np.ndarray]:
    """Each figure `FPOutputRule` read, and the same rule's on that output signed, over the weights' largest level mass
    of |M|; and the number of terms one level's mass sums, its nodes. The max over levels adds no rounding."""
    w = _weights(problem)
    for M_new, *_ in outputs:
        _flipped_margins([w], M_new, total=False)
    ratios = [figures[0] / _largest_level_mass(w, M_new[0]) for M_new, *pair in outputs for figures in pair]
    return np.asarray(ratios), np.asarray([np.size(M_new[0][0]) for M_new, *pair in outputs for _ in pair])


def _assert_within_reordering(ratios, target: float, terms) -> None:
    """Each ratio equals ``target`` up to the rounding of its sums, n·ε for a sum of n terms (#2566).

    The two sides sum the same n nonnegative terms in different orders, which differ by at most about (n − 1)·ε; the
    products, ``dt`` and the square root add a few ε more, and the root halves the L2 value's relative error.
    """
    ratios, terms = np.asarray(ratios, dtype=float), np.asarray(terms, dtype=float)
    bound = terms * np.finfo(float).eps
    assert np.all(np.abs(ratios / target - 1.0) <= bound), (ratios / target - 1.0, bound)


def _owner_l2_times_1_1(monkeypatch) -> None:
    l2 = SpatialMeasure.l2_norm
    monkeypatch.setattr(SpatialMeasure, "l2_norm", lambda self, field: 1.1 * l2(self, field))


def _rule_handed_l2(monkeypatch) -> None:
    init = FPOutputRule.__init__

    def handed_l2(self, l1s, invariant):
        init(self, [l1.__self__.l2_norm for l1 in l1s], invariant)

    monkeypatch.setattr(FPOutputRule, "__init__", handed_l2)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_outer_change_is_the_owners_space_time_l2(name, monkeypatch):
    problem, sweeps, _ = _solve(name, monkeypatch)
    ratios, terms = _change_ratios(problem, sweeps)
    _assert_within_reordering(ratios, 1.0, terms)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_owners_l2_scaled_by_1_1_moves_the_outer_change(name, monkeypatch):
    _owner_l2_times_1_1(monkeypatch)
    problem, sweeps, _ = _solve(name, monkeypatch)
    ratios, terms = _change_ratios(problem, sweeps)
    _assert_within_reordering(ratios, 1.1, terms)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_fp_output_rules_figure_is_the_owners_l1(name, monkeypatch):
    problem, _, outputs = _solve(name, monkeypatch)
    ratios, terms = _figure_ratios(problem, outputs)
    _assert_within_reordering(ratios, 1.0, terms)


@pytest.mark.parametrize("name", list(ROUTES))
def test_a_route_handing_the_rule_l2_moves_its_figure(name, monkeypatch):
    _rule_handed_l2(monkeypatch)
    problem, _, outputs = _solve(name, monkeypatch)
    ratios, _ = _figure_ratios(problem, outputs)
    assert np.all(np.abs(ratios - 1.0) > 1e-3), ratios


def _network_fields(problem: MFGProblem) -> list[np.ndarray]:
    rng = np.random.default_rng(2566)
    shape = (problem.Nt + 1, len(_weights(problem)))
    return [rng.uniform(0.5, 1.5, shape) for _ in range(4)]


def test_on_a_network_the_owners_node_sum_norms_are_the_weights(monkeypatch):
    """The owner on the node-sum branch, called directly: no coupled route accepts a network (#2923)."""
    problem = _problem("network")
    measure = problem.spatial_measure()
    assert measure.name == "node-sum"
    w = _weights(problem)
    U_map, U_old, M_map, M_old = _network_fields(problem)

    def ratios():
        got = sweep_change(U_map, U_old, M_map, M_old, problem.dt, l2=problem.spatial_measure().l2_norm)
        figure = FPOutputRule([problem.spatial_measure().l1_norm], MassInvariant.EACH)._figures([M_map])[0]
        return (
            got["l2distu_abs"] / _space_time_l2(w, U_map - U_old, problem.dt),
            got["l2distm_abs"] / _space_time_l2(w, M_map - M_old, problem.dt),
            figure / _largest_level_mass(w, M_map),
        )

    terms = (np.size(U_map), np.size(M_map), np.size(M_map[0]))
    _assert_within_reordering(ratios(), 1.0, terms)
    with monkeypatch.context() as mutant:
        _owner_l2_times_1_1(mutant)
        _assert_within_reordering(ratios()[:2], 1.1, terms[:2])
    with monkeypatch.context() as mutant:
        _rule_handed_l2(mutant)
        assert abs(ratios()[2] - 1.0) > 1e-3


#: Each component route, the module whose `sweep_change` it calls, its two components' grid extents, and the factor on
#: component 1's measure weights. The two components' measures differ on every route, so a route that measured one
#: component with the other's measure is seen: by their extents on Graph and RegimeSwitching, and on MultiPopulation,
#: which refuses populations off one grid, by component 1's weights doubled on its own geometry.
COMPONENT_ROUTES = {
    "GraphMFGSolver": (graph_mfg_solver, (1.0, 2.0), 1.0),
    "RegimeSwitchingIterator": (regime_switching_iterator, (1.0, 2.0), 1.0),
    "MultiPopulationIterator": (convergence, (1.0, 1.0), 2.0),
}


def _scaled_grid(scale: float) -> type[TensorProductGrid]:
    """A grid whose measure is ``scale`` times the plain grid's, defined before a problem holds it (#3092)."""

    class _ScaledGrid(TensorProductGrid):
        def measure_weights(self):
            return scale * super().measure_weights()

    return _ScaledGrid


def _component_problem(right: float, centre: float, scale: float = 1.0) -> MFGProblem:
    """A bump at ``centre`` of [0, ``right``] on 13 nodes, built with its warnings off as `_problem` is."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            return MFGProblem(
                model=_model(),
                domain=(TensorProductGrid if scale == 1.0 else _scaled_grid(scale))(
                    bounds=[(0.0, right)], Nx_points=[13], boundary_conditions=no_flux_bc(dimension=1)
                ),
                conditions=Conditions(
                    m_initial=lambda x: np.exp(-10 * (_coordinates(x)[0] / right - centre) ** 2),
                    u_terminal=lambda x: (_coordinates(x)[0] / right - 0.7) ** 2,
                    T=0.2,
                ),
                Nt=5,
            )
        finally:
            logging.disable(logging.NOTSET)


def _component_solve(route: str, monkeypatch) -> tuple[list[MFGProblem], list, list]:
    """Three sweeps of ``route`` on two components: each `sweep_change` call's arguments and result, in the order the
    route makes them (every component, in order, per sweep), and each FP output `FPOutputRule` read, with the figures
    it read and those the same rule gives on that output signed (`_signed`)."""
    module, (right_0, right_1), scale = COMPONENT_ROUTES[route]
    problems = [_component_problem(right_0, 0.3), _component_problem(right_1, 0.6, scale=scale)]
    sweeps, outputs = [], []
    measured, figures = module.sweep_change, FPOutputRule._figures

    def recording_change(U_map, U_old, M_map, M_old, dt, *, l2):
        got = measured(U_map, U_old, M_map, M_old, dt, l2=l2)
        sweeps.append(([np.array(a, copy=True) for a in (U_map, U_old, M_map, M_old)], dt, got))
        return got

    def recording_figures(self, M_new):
        got = figures(self, M_new)
        outputs.append(([np.array(M, copy=True) for M in M_new], got, figures(self, [_signed(M) for M in M_new])))
        return got

    monkeypatch.setattr(module, "sweep_change", recording_change)
    monkeypatch.setattr(FPOutputRule, "_figures", recording_figures)
    hjbs, fps = [HJBFDMSolver(p) for p in problems], [FPFDMSolver(p) for p in problems]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            if route == "GraphMFGSolver":
                coupling = AdjacencyCoupling(np.ones((2, 2)) - np.eye(2), alpha=0.05, beta=0.02)
                graph_mfg_solver.GraphMFGSolver(
                    problems, coupling, hjbs, fps, max_iterations=3, tolerance=1e-12
                ).solve()
            elif route == "RegimeSwitchingIterator":
                config = RegimeSwitchingConfig(transition_matrix=np.array([[-0.6, 0.6], [0.4, -0.4]]))
                regime_switching_iterator.RegimeSwitchingIterator(
                    problems, config, hjbs, fps, max_iterations=3, tolerance=1e-12
                ).solve()
            else:
                populations = MultiPopulationProblem(populations=problems, population_names=["a", "b"])
                MultiPopulationIterator(populations, hjbs, fps).solve(max_iterations=3, tolerance=1e-12)
        finally:
            logging.disable(logging.NOTSET)
    assert len(sweeps) == 3 * len(problems)
    assert len(outputs) == 3
    return problems, sweeps, outputs


def _component_zero_change_margins(w: list[np.ndarray], sweeps: list) -> list[tuple[float, float]]:
    """The component change pin's premise: on each change a component k ≥ 1 reads, the space-time L2 on component 0's
    weights misses the one on k's own by more than the pin's bound, n·ε, so a route measuring every component on
    component 0's measure is seen. Returns each change's relative miss beside that bound."""
    margins = []
    for i, ((U_map, U_old, M_map, M_old), dt, _) in enumerate(sweeps):
        if i % len(w):
            for change in (U_map - U_old, M_map - M_old):
                own = _space_time_l2(w[i % len(w)], change, dt)
                miss = abs(_space_time_l2(w[0], change, dt) / own - 1.0)
                margins.append((float(miss), np.size(change) * float(np.finfo(float).eps)))
    assert margins, "no component k ≥ 1 was read"
    assert all(m > b for m, b in margins), f"the components' measures do not discriminate: {margins}"
    return margins


def _component_zero_figure_margins(
    w: list[np.ndarray], M_new: list[np.ndarray], total: bool
) -> list[tuple[float, float]]:
    """The component figure pin's premise: the figure a rule handed component 0's L1 for every component would read
    misses each expected figure by more than the pin's bound, n·ε: under ``EACH`` each component k ≥ 1's, under
    ``TOTAL`` the sum's. Returns each figure's relative miss beside that bound."""
    own = [np.sum(wk * np.abs(M), axis=tuple(range(1, M.ndim))) for wk, M in zip(w, M_new, strict=True)]
    zero = [np.sum(w[0] * np.abs(M), axis=tuple(range(1, M.ndim))) for M in M_new]
    if total:
        figures = [(np.sum(zero, axis=0), np.sum(own, axis=0), sum(M[0].size for M in M_new))]
    else:
        figures = list(zip(zero[1:], own[1:], [M[0].size for M in M_new[1:]], strict=True))
    margins = [(float(abs(np.max(z) / np.max(o) - 1.0)), n * float(np.finfo(float).eps)) for z, o, n in figures]
    assert margins, "no component k ≥ 1 was read"
    assert all(m > b for m, b in margins), f"the components' measures do not discriminate: {margins}"
    return margins


@pytest.mark.parametrize("route", list(COMPONENT_ROUTES))
def test_each_component_routes_change_is_its_own_measures_space_time_l2(route, monkeypatch):
    """Each component's absolute change in u and in m, as its route's `sweep_change` returned it, equals the space-time
    L2 on that component's own weights, computed here from the weights alone."""
    problems, sweeps, _ = _component_solve(route, monkeypatch)
    w = [_weights(p) for p in problems]
    _component_zero_change_margins(w, sweeps)
    ratios, terms = [], []
    for i, ((U_map, U_old, M_map, M_old), dt, got) in enumerate(sweeps):
        k = i % len(problems)
        ratios += [
            got["l2distu_abs"] / _space_time_l2(w[k], U_map - U_old, dt),
            got["l2distm_abs"] / _space_time_l2(w[k], M_map - M_old, dt),
        ]
        terms += [np.size(U_map), np.size(M_map)]
    _assert_within_reordering(ratios, 1.0, terms)


@pytest.mark.parametrize("route", list(COMPONENT_ROUTES))
def test_each_component_routes_blow_up_figure_is_the_weights_level_mass(route, monkeypatch):
    """`FPOutputRule`'s figures on each component route: each component's largest level mass of |M| on its own weights
    under EACH (MultiPopulation), and the largest over t of their sum under TOTAL (Graph, RegimeSwitching), each
    computed here from the weights alone; on each output the route handed the rule, and on that output signed."""
    problems, _, outputs = _component_solve(route, monkeypatch)
    w = [_weights(p) for p in problems]
    ratios, terms = [], []
    for M_new, *pair in outputs:
        _flipped_margins(w, M_new, total=len(pair[0]) != len(problems))
        _component_zero_figure_margins(w, M_new, total=len(pair[0]) != len(problems))
        levels = [np.sum(w[k] * np.abs(M), axis=tuple(range(1, M.ndim))) for k, M in enumerate(M_new)]
        for figures in pair:
            if len(figures) == len(problems):
                ratios += [g / float(np.max(level)) for g, level in zip(figures, levels, strict=True)]
                terms += [np.size(M[0]) for M in M_new]
            else:
                ratios.append(figures[0] / float(np.max(np.sum(levels, axis=0))))
                terms.append(sum(np.size(M[0]) for M in M_new))
    assert len(ratios) == 2 * 3 * (len(problems) if route == "MultiPopulationIterator" else 1), ratios
    _assert_within_reordering(ratios, 1.0, terms)


#: A measure of each name `spatial_measure()` gives, on 1-D and on 2-D weights that are not uniform.
_MEASURES = [
    SpatialMeasure(np.random.default_rng(1).uniform(0.01, 0.2, shape), name)
    for shape in ((13,), (7, 9))
    for name in ("grid", "mesh", "uniform-cell", "point-average", "node-sum")
]


@pytest.mark.parametrize("measure", _MEASURES, ids=lambda m: f"{m.name}-{m.weights.ndim}d")
def test_the_owners_norms_of_a_history_are_its_weights_per_time_row(measure):
    """`l1_norm`, `l2_norm` and `linf_norm` of a ``(time, *spatial)`` history give one value per time row: the weights'
    sum of |f| and the root of their sum of f², and max |f| over the row's nodes, each computed here from the weights alone."""
    w = measure.weights
    f = np.random.default_rng(2).normal(size=(6, *w.shape))
    rows = tuple(range(1, f.ndim))
    nodes = np.full(f.shape[0], w.size)
    _assert_within_reordering(measure.l1_norm(f) / np.sum(w * np.abs(f), axis=rows), 1.0, nodes)
    _assert_within_reordering(measure.l2_norm(f) / np.sqrt(np.sum(w * f**2, axis=rows)), 1.0, nodes)
    np.testing.assert_array_equal(measure.linf_norm(f), np.max(np.abs(f), axis=rows))


@pytest.mark.parametrize("measure", _MEASURES[::5], ids=lambda m: f"{m.weights.ndim}d")
@pytest.mark.parametrize("how", ["broadcasts", "does not broadcast"])
@pytest.mark.parametrize("norm", ["integrate", "l1_norm", "l2_norm", "linf_norm"])
def test_each_owner_norm_refuses_a_field_not_shaped_like_its_weights(measure, how, norm):
    """A field whose trailing axes are not the weights' shape is refused with the measure's own message, whether or
    not numpy could broadcast it against the weights. A ``(4, *shape[:-1], 1)`` field broadcasts; one with the trailing
    axes one node longer does not."""
    shape = measure.weights.shape
    field = np.ones((4, *shape[:-1], 1) if how == "broadcasts" else (4, *shape[:-1], shape[-1] + 1))
    try:
        np.broadcast_shapes(field.shape, shape)
        broadcasts = True
    except ValueError:
        broadcasts = False
    assert broadcasts == (how == "broadcasts"), (
        f"numpy's broadcasting of {field.shape} against {shape} is not the case's"
    )
    with pytest.raises(ValueError, match="do not match the grid measure's weights"):
        getattr(measure, norm)(field)


@pytest.mark.parametrize("shape", [(6, 14), (14,), (9, 7)])
def test_integrate_on_weights_refuses_before_it_multiplies(shape):
    """Every caller of `integrate_on_weights` (a grid's ``integrate``, the flux diagnostics, the mass checks) gets its
    refusal, not numpy's broadcast error, for a field numpy cannot broadcast against the weights."""
    weights = np.ones((13,)) if len(shape) < 2 or shape[-1] != 7 else np.ones((7, 9))
    with pytest.raises(ValueError, match="shape mismatch"):
        np.broadcast_shapes(shape, weights.shape)
    with pytest.raises(ValueError, match="do not match the weights"):
        integrate_on_weights(np.ones(shape), weights)


#: Each output's figure as a multiple of the first's; 5e3 and 2e4 sit either side of `FP_MASS_BLOWUP_FACTOR`, 1e4.
_SCALES = (1.0, 10.0, 100.0, 1e3, 5e3, 2e4, 1e6)


def _largest_level_l2(w: np.ndarray, M: np.ndarray) -> float:
    return float(np.max(np.sqrt(np.sum(w * M**2, axis=tuple(range(1, M.ndim))))))


def _first_past_the_factor(figures: list[float]) -> int:
    return next(k for k in range(1, len(figures)) if figures[k] > FP_MASS_BLOWUP_FACTOR * figures[0])


@pytest.mark.parametrize("name", [*ROUTES, "network"])
def test_the_blow_up_stop_fires_where_the_weights_l1_passes_its_factor(name):
    """External oracle: the first output is m(0) at every t; each later one is a spike on the node of least weight,
    scaled so that its largest level mass of |M| on the weights is `_SCALES` times the first output's. A spike's L2
    grows against a spread density's faster than its L1 does, so the outputs pass the factor at different indices by
    the two norms, both computed here from the weights alone; the stop fires where the L1 passes it."""
    problem = _problem(name)
    w = _weights(problem)
    first = np.broadcast_to(np.asarray(problem.m_initial, dtype=float), (problem.Nt + 1, *w.shape)).copy()
    spike = np.zeros_like(first)
    spike[(slice(None), *np.unravel_index(np.argmin(w), w.shape))] = 1.0
    unit = _largest_level_mass(w, first) / _largest_level_mass(w, spike)
    outputs = [first] + [scale * unit * spike for scale in _SCALES[1:]]
    expected = _first_past_the_factor([_largest_level_mass(w, M) for M in outputs])
    assert expected == 5
    assert _first_past_the_factor([_largest_level_l2(w, M) for M in outputs]) < expected
    rule = FPOutputRule([problem.spatial_measure().l1_norm], MassInvariant.EACH)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            stops = [rule.stop([M], [first], site="test", iteration=k) for k, M in enumerate(outputs)]
        finally:
            logging.disable(logging.NOTSET)
    assert stops == [None] * expected + ["diverged_mass_blowup"] * (len(outputs) - expected), stops
