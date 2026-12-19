"""#3033: where a user callable's batch and point reads have been compared, and agreed, has one owner: `BoundCallable.check_on`
with the record its `CheckState` keeps (plan v3, #3033 comment 7367284023, approved in 7367315520).

The rule: every row is compared at the first read of points that stay, by a body that reads only its own point. Everywhere
else, at points that move (`moving_points`), at a later time on points already compared, and for a body that takes a whole
field or measure, a few samples and the re-reads with other rows moved are compared. The record is kept by the points and,
for a body that reads the time, the time; a read it holds is not compared again. Before, one agreement on a first batch
stood for every later read, on any points, at any time and in any other problem.

The pins kill the mutants the plan names (#3033 plan v3, § 6, and plan v2, § 8); the edge-by-edge geodesic is an oracle
written apart from the code. The structural check reads ``mfgarchon/`` outside the owner, by AST, for a name of the record
or of what writes it. It cannot follow a ``getattr`` or ``setattr`` by string.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import pickle
import re
from pathlib import Path

import pytest

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import mfgarchon
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver
from mfgarchon.alg.numerical.meshless_galerkin.voronoi_cells import clipped_voronoi_cells
from mfgarchon.alg.optimization.variational_problem import VariationalMFGComponents, VariationalMFGProblem
from mfgarchon.core import hamiltonian as hm
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid, cloud_geodesic
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.boundary.applicator_meshfree import SDFParticleBCHandler
from mfgarchon.geometry.cloud_geodesic import compute_geodesic_distance
from mfgarchon.geometry.implicit.sdf_utils import sdf_gradient
from mfgarchon.geometry.visibility import segments_clear
from mfgarchon.operators.differential.function_gradient import outward_normal_from_sdf
from mfgarchon.types import callable_protocols as cp
from mfgarchon.types.callable_protocols import ReadsDisagreeError
from mfgarchon.utils.numerical.particle.sampling import sample_from_density

PACKAGE = Path(mfgarchon.__file__).resolve().parent
OWNER = "types/callable_protocols.py"
pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")


def _grid(lo=0.0, hi=1.0, n=21, dimension=1):
    return TensorProductGrid(
        bounds=[(lo, hi)] * dimension, Nx_points=[n] * dimension, boundary_conditions=no_flux_bc(dimension=dimension)
    )


def _record_of(fn, slots):
    """The comparisons kept for ``fn`` under ``slots`` by a door that binds it per read (`_remembered`)."""
    return cp._SOURCE_PLANS[(id(fn), slots)][1].compared


# Module-level, so a holder of one pickles by reference. On 21 nodes of [0, 2] the batch read adds 0.7 at node 14, x = 1.4,
# where the point read does not: the issue's case. A problem's samples of 21 nodes, and the Hamiltonian check's probe
# nodes there (1.0, 0.9, 1.1, then 1.2, 0.4, 1.7), all miss it.
def _off_at_node_14(x):
    xs = np.asarray(x[0], dtype=float)
    base = np.exp(-8 * (xs - 0.4) ** 2)
    return np.where(np.abs(xs - 1.4) < 1e-9, base + 0.7, base) if xs.ndim and xs.size > 1 else base


def _potential_off_at_node_14(t, x):
    return _off_at_node_14(x)


def _hamiltonian(potential=None):
    return SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), potential=potential)


def _problem(hi, *, m_initial=lambda x: 1.0 + 0.0 * np.asarray(x[0]), model=None, **kwargs):
    """A problem on [0, ``hi``], 21 nodes: the issue's grids."""
    return MFGProblem(
        model=model or Model(hamiltonian=_hamiltonian(), volatility=0.3),
        domain=_grid(0.0, hi),
        conditions=Conditions(m_initial=m_initial, u_terminal=lambda x: 0.0 * np.asarray(x[0]), T=0.5),
        Nt=10,
        **kwargs,
    )


# -------------------------------------------------------------------------------------- the record is by the points


@pytest.mark.parametrize("node", [12, 14, 17])
def test_a_condition_accepted_on_one_grid_is_compared_on_another(node):
    """The issue's case: an ``m_initial`` whose batch read differs at one node of [0, 2] only, accepted on [0, 1], was read
    on [0, 2] with no comparison, and node 14 was accepted there even fresh, since the samples missed it. Both are
    refused now: the record holds [0, 1]'s points, and [0, 2]'s are compared at every row."""
    at = np.linspace(0.0, 2.0, 21)[node]

    def off(x):
        xs = np.asarray(x[0], dtype=float)
        base = np.exp(-8 * (xs - 0.4) ** 2)
        return np.where(np.abs(xs - at) < 1e-9, base + 0.7, base) if xs.ndim and xs.size > 1 else base

    _problem(1.0, m_initial=off)
    with pytest.raises(
        ReadsDisagreeError, match=rf"m_initial .*reads differently .*{re.escape(f'x=({float(at)!r},)')}"
    ):
        _problem(2.0, m_initial=off)


def test_a_binding_reused_on_new_points_compares_them_and_not_points_it_compared():
    """One `BoundCallable` read on two sets of points, the second holding a row it misreads; and the first set again, which
    the record holds, read with no comparison."""
    calls = []

    def body(x):
        calls.append(np.ndim(x[0]))
        return _off_at_node_14(x)

    bound = cp.bind_user_callable(body, cp.REGION_SLOTS, role="r")
    bound(x=(np.linspace(0.0, 1.0, 21),))
    before = len(calls)
    bound(x=(np.linspace(0.0, 1.0, 21),))
    assert len(calls) == before + 1, "the same points, read once"
    with pytest.raises(ReadsDisagreeError, match=r"at 1 of 21 rows compared"):
        bound(x=(np.linspace(0.0, 2.0, 21),))


def test_points_written_in_place_are_compared_again():
    """The record is of the points' values, not of the array that held them: an array written in place between two reads
    holds other points."""
    points = np.linspace(0.0, 1.0, 21)
    bound = cp.bind_user_callable(_off_at_node_14, cp.REGION_SLOTS, role="r")
    bound(x=(points,))
    points[3] = 1.4
    with pytest.raises(ReadsDisagreeError, match=r"x=\(1\.4,\)"):
        bound(x=(points,))


HANDED_ON = {
    "the same object": lambda h: h,
    "copy.copy": copy.copy,
    "copy.deepcopy": copy.deepcopy,
    "pickle": lambda h: pickle.loads(pickle.dumps(h)),
}


def _solve(problem):
    return problem.solve(max_iterations=1, tolerance=1e-6, verbose=False)


AT_NODE_14 = r"x=\(1\.4\d*,\)"


@pytest.mark.parametrize("handed", list(HANDED_ON))
def test_a_hamiltonians_potential_carried_to_another_problem_is_compared_there(handed):
    """A Hamiltonian keeps its potential's binding (`bound_attribute`), and its copies and pickles carry it. What it carries
    is the record of the points a solve compared it on, so a solve on other points compares them. The construction's
    Hamiltonian check reads its probe nodes, which miss node 14: the potential's own door, in the solve, refuses it."""
    hamiltonian = _hamiltonian(_potential_off_at_node_14)
    _solve(_problem(1.0, model=Model(hamiltonian=hamiltonian, volatility=0.3)))
    assert hamiltonian._potential_binding.state.compared, "the solve on [0, 1] kept its points"
    with pytest.raises(ReadsDisagreeError, match=rf"potential .*reads differently .*{AT_NODE_14}"):
        _solve(_problem(2.0, model=Model(hamiltonian=HANDED_ON[handed](hamiltonian), volatility=0.3)))


def test_a_model_replaced_carries_its_hamiltonian_and_the_new_points_are_compared():
    model = Model(hamiltonian=_hamiltonian(_potential_off_at_node_14), volatility=0.3)
    _solve(_problem(1.0, model=model))
    with pytest.raises(ReadsDisagreeError, match=rf"potential .*reads differently .*{AT_NODE_14}"):
        _solve(_problem(2.0, model=dataclasses.replace(model, volatility=0.25)))


def test_the_potential_a_state_penalty_is_composed_with_is_compared_at_the_new_points():
    """The library composes a state penalty into the potential, in a closure it wrote and does not compare; the user's
    potential it wraps is compared through its own binding at each set of points. On [0, 2] the construction's
    Hamiltonian check reads the potential at the largest wall node, among the new nodes, before the soft-wall witness
    does, and the refusal reaches the caller there as itself: no clause takes a refusal of a callable (#3052)."""
    hamiltonian = _hamiltonian(_potential_off_at_node_14)
    penalty = lambda x: 0.1 * np.asarray(x[0], dtype=float) ** 2  # noqa: E731
    _solve(_problem(1.0, model=Model(hamiltonian=hamiltonian, volatility=0.3), state_penalty=penalty))
    with pytest.raises(ReadsDisagreeError, match=rf"potential .*reads differently .*{AT_NODE_14}"):
        _problem(2.0, model=Model(hamiltonian=hamiltonian, volatility=0.3), state_penalty=penalty)


def _spike(x):
    return 0.05 / (np.abs(np.asarray(x[0], dtype=float) - 0.5) + 0.02)


@pytest.mark.parametrize("clipped", ["at its batch's two sigma", "at the grid's two sigma, a control"])
def test_a_source_read_on_two_sets_of_points_is_compared_on_each(clipped):
    """Case G (plan v2): HJB-GFDM on 21 collocation points moved off the grid by 0.012, with FP-FDM on the grid. The
    construction reads the HJB source at probe nodes of the grid, where this one reads each node alone; off the nodes it
    clips its spike at its batch's mean plus two standard deviations, and at the collocation points its row at 0.512 reads
    that cap. At 126d0f46 the probe nodes' agreement stood for the collocation points and the solve ran with no error.
    The control clips at the grid's cap, a number, and solves."""
    grid = np.linspace(0.0, 1.0, 21)
    collocation = grid.copy()
    collocation[1:-1] += 0.012
    on_the_grid = float(np.mean(_spike((grid,))) + 2 * np.std(_spike((grid,))))

    def source(x, t):
        xs = np.asarray(x[0], dtype=float)
        cap = np.mean(_spike(x)) + 2 * np.std(_spike(x)) if clipped.startswith("at its batch") else on_the_grid
        return np.where(np.isclose(xs * 20, np.round(xs * 20)), _spike(x), np.minimum(_spike(x), cap))

    def solve():
        problem = _problem(1.0, source_term_hjb=source)
        hjb_solver = HJBGFDMSolver(problem, collocation_points=collocation.reshape(-1, 1), monotonicity_scheme="none")
        with pytest.warns(UserWarning, match="DUALITY MISMATCH"):  # the case's pair: GFDM and FDM, by design
            return problem.solve(
                hjb_solver=hjb_solver, fp_solver=FPFDMSolver(problem), max_iterations=1, tolerance=1e-6, verbose=False
            )

    if clipped.startswith("at its batch"):
        with pytest.raises(ReadsDisagreeError, match=r"reads differently .*x=\(0\.512,\)"):
            solve()
    else:
        solve()


def _lagrangian(t, x, v, m):
    xs = np.asarray(x[0], dtype=float)
    out = 0.5 * np.asarray(v, dtype=float) ** 2 + 0.0 * xs
    return np.where(xs > 1.2, out + 0.5, out) if xs.ndim and xs.size > 1 else out


def test_variational_components_on_a_second_problem_are_compared_there():
    """`VariationalMFGProblem` compared its Lagrangian on its grid and wrote the mark itself; the comparison now makes the
    record, so the same components on [0, 2] are compared there. With jax the problem compares at construction, where it
    compiles the Lagrangian; without jax, at the Lagrangian's first read on the grid, so there each problem reads it once
    and the components hold a record of [0, 1] on either install."""
    components = VariationalMFGComponents(
        lagrangian_func=_lagrangian,
        terminal_cost_func=lambda x: 0.0 * np.asarray(x[0]),
        m_initial=lambda x: 1.0 + 0.0 * np.asarray(x),
    )

    def read_on_its_grid(problem):
        if not problem.use_jax:
            problem.evaluate_lagrangian(0.0, problem.x, np.zeros_like(problem.x), np.ones_like(problem.x))

    read_on_its_grid(VariationalMFGProblem(xmin=0.0, xmax=1.0, Nx=20, components=components))
    with pytest.raises(ReadsDisagreeError, match=r"lagrangian_func .*reads differently"):
        read_on_its_grid(VariationalMFGProblem(xmin=0.0, xmax=2.0, Nx=20, components=components))


def test_a_binding_pickled_before_the_record_existed_is_compared_at_its_next_batch():
    """The fixture of `test_a_problems_derived_state_has_one_owner_3028.py`, pickled at 8be0c154, holds a potential binding
    whose state is a flag and no record. It loads with an empty record, so its next batch is compared."""
    from tests.unit.test_core import test_a_problems_derived_state_has_one_owner_3028 as fixture

    problem = pickle.loads(fixture.PICKLED_AT_8BE0C154.read_bytes())
    binding = problem._components_inputs["components"].hamiltonian._potential_binding
    assert binding.state.compared == ()
    binding(t=0.0, x=(np.linspace(0.0, 1.0, 7),))
    (kept,) = binding.state.compared
    np.testing.assert_array_equal(kept.points[0], np.linspace(0.0, 1.0, 7))


def test_at_most_32_sets_of_points_are_kept_and_one_dropped_is_compared_again():
    calls = []

    def body(x):
        calls.append(np.ndim(x[0]))
        return x[0]

    bound = cp.bind_user_callable(body, cp.REGION_SLOTS, role="r")
    sets = [np.linspace(0.0, 1.0 + k, 5) for k in range(33)]
    for points in sets:
        bound(x=(points,))
    assert len(bound.state.compared) == 32
    before = len(calls)
    bound(x=(sets[-1],))
    assert len(calls) == before + 1, "a set the record holds"
    bound(x=(sets[0],))
    assert len(calls) == before + 1 + (1 + 5 + 1), "the oldest, dropped: compared again at every row, then read"


# --------------------------------------------------------------------------------------------------- a later time


T = 0.2


def _distance_to_a_well(x):
    return 0.2 / (np.abs(np.asarray(x[0], dtype=float) - 0.37) + 0.05)


def _caps_a_core(agrees):
    """later_in_time.py's body: its own value where ``agrees(t)``, and elsewhere capped by the largest value its batch
    holds outside a core of 19 nodes around 0.37, which a point read inside the core does not have."""

    def body(t, x):
        V = _distance_to_a_well(x)
        if agrees(t):
            return V
        outside = np.abs(np.asarray(x[0], dtype=float) - 0.37) > 0.095
        return np.minimum(V, np.max(V, where=outside, initial=0.0))

    return body


@pytest.mark.parametrize(
    ("agrees", "times"),
    [
        (lambda t: t < 0.45 * T, [k * T / 20 for k in range(21)]),
        (lambda t: t >= 0.45 * T, [T - k * T / 20 for k in range(21)]),
    ],
    ids=["misreads late, read forward", "misreads early, read backward"],
)
def test_a_body_that_misreads_only_at_other_times_is_refused_at_one_of_them(agrees, times):
    """A body that reads the time is compared again at each later time on points already compared, by the samples and the
    re-reads. On 101 nodes, 19 of them misread, so the samples at a time can miss them; at the next times they do not.
    Read as a solve on 20 steps reads it, forward and backward, the body is refused at a time it misreads, at most three
    steps after the first."""
    bound = cp.bind_user_callable(_caps_a_core(agrees), cp.POTENTIAL_SLOTS, role="source")
    x = (np.linspace(0.0, 1.0, 101),)
    misreads = [k for k, t in enumerate(times) if not agrees(t)]
    refused_at = message = None
    for k, t in enumerate(times):
        try:
            bound(t=t, x=x)
        except ReadsDisagreeError as refused:
            refused_at, message = k, str(refused)
            break
    assert refused_at is not None, "accepted at every time"
    assert "reads differently" in message
    assert misreads[0] <= refused_at <= misreads[0] + 3, (misreads[0], refused_at)


def test_a_misread_the_samples_miss_at_a_later_time_is_refused_by_a_re_read():
    """At t = 0.5 the samples of 101 nodes are rows 17, 40 and 79, and the body misreads at row 37 alone, where it reads the
    sum of its batch. A re-read that keeps row 37 moves the other rows, which changes that sum, and refuses it."""

    def body(t, x):
        xs = np.asarray(x[0], dtype=float)
        if t == 0.0:
            return xs.copy()
        return np.where(np.abs(xs - 0.37) < 0.005, np.sum(xs), xs)

    x = (np.linspace(0.0, 1.0, 101),)
    assert 37 not in cp.spread_samples(101, cp._sample_count(1), cp._turn(np.float64(0.5).tobytes()))
    bound = cp.bind_user_callable(body, cp.POTENTIAL_SLOTS, role="potential")
    bound(t=0.0, x=x)
    with pytest.raises(
        ReadsDisagreeError, match=r"with other points moved and as handed at 1 of \d+ rows compared.*x=\(0\.37,\)"
    ):
        bound(t=0.5, x=x)


def test_a_default_solve_refuses_an_hjb_source_that_misreads_at_early_times():
    """A source that agrees at T, where a solve reads it first, and misreads at early times. Compared at its first time
    alone it was accepted, and the solve was 0.026 of U's range away from its row-by-row twin's (plan v3, #3033 comment
    7367284023)."""
    body = _caps_a_core(lambda t: t >= 0.45 * T)
    problem = MFGProblem(
        model=Model(hamiltonian=_hamiltonian(), volatility=0.3),
        domain=_grid(n=101),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.3 * np.cos(np.pi * x[0]), T=T),
        Nt=20,
        source_term_hjb=lambda x, t: 0.2 * body(t, x),
    )
    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        problem.solve(max_iterations=2, tolerance=1e-6, verbose=False)


def _wall_at_half_again_the_largest_inside(x):
    """sink_the_swap_v2.py's tied body: past 0.95 the value is 1.5 times the batch's largest inside, which ties between the
    two halves of a split that does not turn."""
    r = np.abs(np.asarray(x[0], dtype=float) - 0.5)
    wall = np.asarray(x[0], dtype=float) > 0.95
    return np.where(wall, 1.5 * np.max(r, where=~wall, initial=0.0), r)


def test_a_tied_body_is_refused_at_the_first_later_time_since_the_split_turns_with_the_time():
    """On 11 nodes a split that starts at the same place each time leaves the tie in both parts: 20 later times all agree.
    The samples and the split start where the time puts them (`_turn`), and the first later time refuses it."""
    nodes = np.linspace(0.0, 1.0, 11)
    alone = np.array([float(_wall_at_half_again_the_largest_inside((a,))) for a in nodes])

    def agrees_at_zero(t, x):
        if t == 0.0 and np.ndim(x[0]):
            return alone.copy()
        return _wall_at_half_again_the_largest_inside(x)

    bound = cp.bind_user_callable(agrees_at_zero, cp.POTENTIAL_SLOTS, role="potential")
    bound(t=0.0, x=(nodes,))
    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        bound(t=1 / 20, x=(nodes,))


def test_the_rows_a_later_time_compares_are_a_function_of_the_time_alone():
    """Two bodies read at the same times compare the same rows: no seed and no count of reads decides them. Two times
    compare different rows."""

    def rows_compared(times):
        logged = {}

        def body(t, x):
            if np.ndim(x[0]) == 0:
                logged.setdefault(t, []).append(float(x[0]))
            return np.asarray(x[0], dtype=float) + t

        bound = cp.bind_user_callable(body, cp.POTENTIAL_SLOTS, role="potential")
        for t in times:
            bound(t=t, x=(np.linspace(0.0, 1.0, 41),))
        return logged

    first, second = rows_compared([0.0, 0.3, 0.6]), rows_compared([0.0, 0.3, 0.6])
    assert len(first[0.0]) == 41
    assert len(first[0.3]) == 3
    assert first == second
    assert first[0.3] != first[0.6]


@pytest.mark.parametrize("door_time", [{}, {"t": 0.0}], ids=["the door hands t_idx", "the door hands t and t_idx"])
def test_a_time_index_is_a_time(door_time):
    """Howard's ``alpha_star`` reads the time index ``t_idx``: a later index on points already compared is compared. The
    record keeps the time the body reads, so a door that also hands a `t` the body does not read does not hide the index
    (review 1's S2). At 34f5cd55 the record kept no time for such a body, so a later index was not compared."""
    times = []

    def alpha_star(t_idx, x, p, m):
        if np.ndim(x[0]):
            times.append(t_idx)
        return -np.asarray(p, dtype=float)[..., 0]

    bound = cp.bind_user_callable(alpha_star, cp.ALPHA_STAR_SLOTS, role="alpha_star")
    x, p, m = (np.linspace(0.0, 1.0, 11),), np.ones((11, 1)), np.ones(11)
    bound(t_idx=3, x=x, p=p, m=m, **door_time)
    reads = len(times)
    bound(t_idx=3, x=x, p=p, m=m, **door_time)
    assert len(times) == reads + 1, "the same index: read once"
    bound(t_idx=2, x=x, p=p, m=m, **door_time)
    assert len(times) == reads + 1 + 1 + 1 + cp._PARTS, "another index: the read, the batch compared and the re-reads"


# ---------------------------------------------------------------------------------------- a body that takes a field


def _with_the_field(body):
    def field_body(t, x, m):
        return np.asarray(body(x), dtype=float) * (np.mean(m) / np.mean(m))

    return field_body


def test_a_field_body_that_reads_its_batch_is_refused_at_its_first_read_in_eight_parts():
    """A body that takes a whole field is compared by the samples and the re-reads at its first read too, since each row
    alone would cost a read of the field. In two parts the tie survives the split on 11 nodes; in eight it does not."""
    bound = cp.bind_user_callable(
        _with_the_field(_wall_at_half_again_the_largest_inside), cp.COEFFICIENT_SLOTS, role="volatility"
    )
    with pytest.raises(ReadsDisagreeError, match="with other points moved"):
        bound(t=0.0, x=(np.linspace(0.0, 1.0, 11),), m=np.ones(11))


X101 = np.linspace(0.0, 1.0, 101)
_TABLE = np.sin(3 * X101) + 0.1 * ((X101 > 0.39) & (X101 < 0.45))


def _stored_table(x):
    """A table returned whenever the batch has its length, a value by position."""
    return _TABLE.copy() if np.shape(x[0]) == (101,) else np.sin(3 * np.asarray(x[0], dtype=float))


def _node_14_in_a_batch(x):
    v = np.array(np.sin(3 * np.asarray(x[0], dtype=float)))
    if v.ndim:
        v[14] += 0.1
    return v


FIELD_DOORS = {
    "a coefficient's m": (cp.COEFFICIENT_SLOTS, "m", np.linspace(1.0, 2.0, 101)),
    "a source's v": (cp.SOURCE_TERM_SLOTS, "v", np.linspace(1.0, 2.0, 101)),
    "a measure field's mu": (cp.MEASURE_FIELD_SLOTS, "mu", np.array([1.0, 2.0, 1.5])),
}


@pytest.mark.parametrize("door", list(FIELD_DOORS))
@pytest.mark.parametrize("body", [_stored_table, _node_14_in_a_batch], ids=["a stored table", "node 14 in a batch"])
def test_a_field_body_that_differs_by_position_is_accepted_and_refused_at_a_door_without_one(door, body):
    """The limit CONVENTIONS names: compared by samples and re-reads, a body that returns a value by position, or changes
    one node only in a batch, is accepted where it takes a field whole. Without the field, every row is compared."""
    slots, name, value = FIELD_DOORS[door]
    taking = {"m": lambda t, x, m: body(x), "v": lambda t, x, v: body(x), "mu": lambda t, x, mu: body(x)}[name]
    cp.bind_user_callable(taking, slots, role="field")(t=0.0, x=(X101,), **{name: value})
    with pytest.raises(ReadsDisagreeError, match=r"reads differently together and one at a time"):
        cp.bind_user_callable(lambda t, x: body(x), cp.POTENTIAL_SLOTS, role="potential")(t=0.0, x=(X101,))


@pytest.mark.parametrize("door", list(FIELD_DOORS))
def test_a_field_body_that_reads_the_field_and_its_own_point_is_accepted(door):
    """A body that reads its own point and the whole field, which varies, reads the same in each of the eight parts: the
    re-reads hand the field whole, and move the rows alone."""
    slots, name, value = FIELD_DOORS[door]
    taking = {
        "m": lambda t, x, m: x[0] / np.max(m),
        "v": lambda t, x, v: x[0] / np.max(v),
        "mu": lambda t, x, mu: x[0] / np.max(mu),
    }[name]
    bound = cp.bind_user_callable(taking, slots, role="field")
    np.testing.assert_allclose(bound(t=0.0, x=(X101,), **{name: value}), X101 / 2.0, rtol=0, atol=0)


# ------------------------------------------------------------------------------------------------ points that move


def _disc(x):
    return np.hypot(np.asarray(x[0], dtype=float) - 0.5, np.asarray(x[1], dtype=float) - 0.5) - 0.25


def _cloud(n=60, seed=0):
    return np.random.default_rng(seed).random((n, 2))


def _particle_solve(drift, volatility=None):
    problem = MFGProblem(
        model=Model(hamiltonian=_hamiltonian(), volatility=0.3),
        domain=_grid(n=11),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=4,
    )
    FPParticleSolver(problem, num_particles=40, seed=0).solve_fp_system(
        initial_particles=np.random.default_rng(0).uniform(0.1, 0.9, (40, 1)),
        drift_field=drift,
        drift_needs_density=False,
        show_progress=False,
        **({} if volatility is None else {"volatility": volatility}),
    )


def _drift(t, x, m):
    return -0.1 * np.asarray(x[0], dtype=float)


def _volatility(t, x, m):
    return 0.2 + 0.0 * np.asarray(x[0], dtype=float)


MOVING_DOORS = {
    "the particle solver's drift": (
        lambda body: _particle_solve(body),
        _drift,
        cp.COEFFICIENT_SLOTS,
    ),
    "the particle solver's volatility": (
        lambda body: _particle_solve(_drift, volatility=body),
        _volatility,
        cp.VOLATILITY_SLOTS,
    ),
    "segments_clear": (lambda sdf: segments_clear(_cloud()[:30], _cloud()[30:], sdf), _disc, cp.REGION_SLOTS),
    "cloud_geodesic": (lambda sdf: compute_geodesic_distance(_cloud(), 0, obstacles_sdf=sdf), _disc, cp.REGION_SLOTS),
    "Voronoi cells": (
        lambda sdf: clipped_voronoi_cells(_cloud(200)[np.hypot(*(_cloud(200) - 0.5).T) < 0.2], [(0.0, 1.0)] * 2, sdf),
        _disc,
        cp.REGION_SLOTS,
    ),
    "sampling's redraw": (
        lambda region: sample_from_density(
            (np.hypot(*np.meshgrid(*[np.linspace(0, 1, 11) - 0.5] * 2, indexing="ij")) > 0.28).astype(float),
            [np.linspace(0, 1, 11)] * 2,
            50,
            seed=0,
            navigable=region,
        ),
        lambda x: _disc(x) > 0.0,
        cp.REGION_SLOTS,
    ),
    "the meshfree particle handler": (
        lambda sdf: SDFParticleBCHandler(sdf, dimension=2).apply_bc(_cloud() * 0.2 + 0.4, _cloud() * 0.8 + 0.1),
        _disc,
        cp.REGION_SLOTS,
    ),
    "sdf_gradient": (lambda sdf: sdf_gradient(_cloud(), sdf), _disc, cp.REGION_SLOTS),
    "outward_normal_from_sdf": (lambda sdf: outward_normal_from_sdf(sdf, _cloud()), _disc, cp.REGION_SLOTS),
}


@pytest.mark.parametrize("door", list(MOVING_DOORS))
def test_a_door_whose_points_move_compares_each_batch_and_keeps_no_record(door):
    """Each of these reads other points at each read, so its batches are compared by the samples and the re-reads, and a
    record of them would only grow: none is kept (plan v3, § 3). A copy of the body is bound, so no other test's record is
    read. The comparisons happened: the body was read one point at a time. Sampling also reads the region at its density's
    nodes, which stay, and keeps that read: the control that the record is written at a door that also moves."""
    read, body, slots = MOVING_DOORS[door]
    points, handed = [], set()

    def counted(**values):
        handed.add(type(values["x"]))
        if np.ndim(values["x"][0]) == 0:
            points.append(1)
        return body(**values)

    names = list(body.__code__.co_varnames[: body.__code__.co_argcount])
    namespace = {"counted": counted}
    exec(
        f"def copy_of_body({', '.join(names)}):\n    return counted({', '.join(f'{n}={n}' for n in names)})", namespace
    )
    copy_of_body = namespace["copy_of_body"]
    read(copy_of_body)
    assert points, "the body was compared one point at a time"
    assert handed == {tuple}, "the mark is the library's: a body is handed a plain tuple"
    record = _record_of(copy_of_body, slots)
    at_nodes = [kept for kept in record if all(np.allclose(e * 10, np.round(e * 10)) for e in kept.points)]
    assert len(record) == len(at_nodes) == (door == "sampling's redraw")


def test_a_particle_drift_that_reads_its_cloud_is_refused_as_the_cloud_moves():
    """A drift that reads the cloud's mean reads each particle's own point when the cloud holds one particle: the samples
    and the re-reads of each step's cloud refuse it."""
    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        _particle_solve(lambda t, x, m: np.asarray(x[0], dtype=float) - np.mean(x[0]))


# ------------------------------------------------------------------------------- the geodesic reads batches of edges


def _geodesic_edge_by_edge(points, source, sdf, k=12, samples=8):
    """compute_geodesic_distance as written before #3033, one read of the obstacle per edge: the k nearest neighbours, an
    edge kept unless it is longer than three times the mean nearest distance or one of its samples is inside."""
    n = len(points)
    effective = min(k + 1, n)
    distances, indices = cKDTree(points).query(points, k=np.arange(1, effective + 1))
    cap = 3.0 * float(np.mean(distances[:, 1])) if effective >= 2 else np.inf
    s = np.linspace(0.05, 0.95, samples)
    rows, cols, data = [], [], []
    for i in range(n):
        for j_at in range(1, effective):
            j, d = int(indices[i, j_at]), float(distances[i, j_at])
            if d > cap:
                continue
            segment = points[i] + s[:, None] * (points[j] - points[i])
            if sdf is not None and np.any(sdf(tuple(segment.T)) <= 0.0):
                continue
            rows.append(i)
            cols.append(j)
            data.append(d)
    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    return dijkstra(graph.maximum(graph.T), indices=[source], min_only=True)


def _ball(x):
    return np.sqrt(sum((np.asarray(xi, dtype=float) - 0.5) ** 2 for xi in x)) - 0.2


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [1, 2, 200])
def test_the_geodesic_read_in_batches_of_edges_is_the_edge_by_edge_one(dimension, seed, n, monkeypatch):
    """The geodesic reads its edges' samples in batches of whole edges, where it read one batch per edge (plan v3, § 3): a
    read per edge cost a comparison per edge. Its distances are the edge-by-edge ones, entry by entry, with an obstacle and
    without, on seeded clouds; a cloud of one point included, whose neighbour query has no column past the point itself.
    A batch holds 7 edges of 8 samples here, so a cloud of 200 points spans many of them."""
    monkeypatch.setattr(cloud_geodesic, "_SAMPLE_ROWS_PER_READ", 60)
    points = np.random.default_rng(seed).random((n, dimension))
    for sdf in (None, _ball):
        got = compute_geodesic_distance(points, 0, obstacles_sdf=sdf, k_neighbors=12)
        np.testing.assert_array_equal(got, _geodesic_edge_by_edge(points, 0, sdf))
    if n == 200:
        assert np.isfinite(got).sum() > n // 2, "the obstacle leaves most of the cloud reachable"


def test_the_geodesic_reads_at_most_65536_sample_rows_at_once():
    """One batch of every edge's samples held them all at once, with the comparison's copies of them: a traced peak of
    135 MB at 20,000 points in 2-D, where reading per edge held 27 MB and batches of 65,536 rows hold 23 MB (#3033's
    evidence). On 1200 points, 25 neighbours, the edges hold more than 65,536 samples: the obstacle is read on full
    batches of 65,536 rows and a last, shorter one."""
    sizes = []

    def sdf(x):
        sizes.append(np.asarray(x[0]).size)
        return _ball(x)

    compute_geodesic_distance(np.random.default_rng(0).random((1200, 2)), 0, obstacles_sdf=sdf)
    assert max(sizes) == 65_536, sorted(set(sizes))
    assert any(1 < size < 65_536 and size % 8 == 0 for size in sizes), sorted(set(sizes))


# -------------------------------------------------------------------------------------------------------- margins


def _interpolant(seed=6, off=0.0):
    """scipy's cubic RBFInterpolator of 60 random values at random points of the unit square. On 21 x 21 nodes at seed 6 its
    batch and row reads are up to 6.0e-10 apart, 1.2e-10 of its largest value (`seed6_interpolant.py`, #3033's evidence):
    past the margin at a point, inside the margin on a batch. ``off`` scales the batch read alone by 1 + ``off``."""
    r = np.random.default_rng(seed)
    f = RBFInterpolator(r.random((60, 2)), r.random(60), kernel="cubic")

    def body(t, x):
        e = np.broadcast_arrays(*(np.asarray(xi, dtype=float) for xi in x))
        value = f(np.stack([np.ravel(a) for a in e], axis=-1)).reshape(e[0].shape)
        return value * (1.0 + off) if np.ndim(x[0]) else value

    return body


X21 = tuple(np.meshgrid(*[np.linspace(0.0, 1.0, 21)] * 2, indexing="ij"))


def test_an_interpolant_is_accepted_on_a_batch_at_its_first_read_and_one_off_by_1e_6_is_refused():
    cp.bind_user_callable(_interpolant(), cp.POTENTIAL_SLOTS, role="volatility")(t=0.0, x=X21)
    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        cp.bind_user_callable(_interpolant(off=1e-6), cp.POTENTIAL_SLOTS, role="volatility")(t=0.0, x=X21)


def test_an_interpolant_is_accepted_at_a_later_time():
    bound = cp.bind_user_callable(_interpolant(), cp.POTENTIAL_SLOTS, role="volatility")
    bound(t=0.0, x=X21)
    bound(t=0.5, x=X21)


def test_a_body_whose_round_off_follows_its_batch_is_accepted_with_its_rows_moved():
    """A body that reads its own point, with round-off that depends on the rest of its batch: ``(x + s) - s`` is ``x``
    rounded to the spacing of the doubles near ``s``. With ``s`` = 2**24 / 1.99 times the batch's largest value, on 41
    points of [1, 2] the batch puts ``s`` just above 2**24, and a re-read whose kept rows do not hold 2 puts it below, at
    half that spacing: with 1.975 the largest kept, the reads differ by up to 1.9e-9. A re-read with other rows moved is
    compared within the margin on a batch, as the batch against its rows is. The interpolant's re-reads above leave each
    row's instructions as they were, so they cannot tell the two margins apart."""

    def body(t, x):
        xs = np.asarray(x[0], dtype=float)
        s = 2.0**24 / 1.99 * np.max(xs)
        return (xs + s) - s

    bound = cp.bind_user_callable(body, cp.POTENTIAL_SLOTS, role="potential")
    for t in (0.0, 0.25, 0.5, 0.75):
        bound(t=t, x=(np.linspace(1.0, 2.0, 41),))


def test_an_interpolant_is_accepted_as_a_hamiltonians_potential():
    """The Hamiltonian check compares a door on a batch with its method at each row, on the batch margin."""
    MFGProblem(
        model=Model(hamiltonian=_hamiltonian(_interpolant()), volatility=0.3),
        domain=_grid(n=21, dimension=2),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=4,
    )


def test_the_margins_are_one_hundred_times_apart_and_the_point_margin_is_the_hamiltonian_checks_at_a_point():
    assert (cp.MARGIN_ON_A_BATCH.relative, cp.MARGIN_ON_A_BATCH.of_the_largest) == (1e-8, 1e-10)
    assert (cp.MARGIN_AT_A_POINT.relative, cp.MARGIN_AT_A_POINT.of_the_largest) == (1e-10, 1e-12)
    assert hm.MARGIN_AT_A_POINT is cp.MARGIN_AT_A_POINT


@pytest.mark.parametrize("scale", [1e-6, 1e-10])
def test_a_body_of_small_values_that_reads_its_batch_is_refused(scale):
    """The approver's case (7367315520): ``V / max(V)`` is 86 % off at its worst row. The absolute part of the margin is
    1e-10 of the largest value and never under 1e-12, with no floor of 1 on that value, so values near 1e-10 keep the
    reach the margin at a point has."""

    def normalised(x):
        V = 0.1 + np.abs(np.asarray(x[0], dtype=float) - 0.37)
        return scale * V / np.max(V)

    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        cp.read_region(normalised, np.linspace(0.0, 1.0, 101).reshape(-1, 1))


def test_the_refusal_states_the_largest_difference_and_what_was_allowed_there():
    with pytest.raises(ReadsDisagreeError) as refused:
        cp.bind_user_callable(lambda x: x[0] * (1.0 + 1e-5 * (np.ndim(x[0]) > 0)), cp.REGION_SLOTS, role="r")(
            x=(np.linspace(1.0, 2.0, 5),)
        )
    gap, allowed = (float(v) for v in re.search(r"by up to (\S+) where (\S+) is allowed", str(refused.value)).groups())
    assert gap == pytest.approx(2.0e-5, rel=1e-3)
    assert allowed == pytest.approx(1e-8 * 2.0 + 1e-10 * 2.0, rel=1e-3)
    assert "at 5 of 5 rows compared" in str(refused.value)


_NOT_FINITE = "at a value not finite in at least one of the two reads"


@pytest.mark.parametrize(
    ("together", "alone", "says"),
    [
        ([[1.0], [2.0], [np.inf]], [[1.0], [2.0], [3.0]], _NOT_FINITE),
        ([[1.0], [2.0], [np.nan]], [[1.0], [2.0], [3.0]], _NOT_FINITE),
        ([[1.0], [-np.inf]], [[1.0], [np.inf]], _NOT_FINITE),
        ([[1.0], [2.0]], [[np.inf], [np.nan]], _NOT_FINITE),
        ([[1.0], [1e308]], [[1.0], [-1e308]], "by more than 1.8e+308 where 1.01e+300 is allowed"),
    ],
    ids=[
        "inf in the batch",
        "nan in the batch",
        "-inf against inf",
        "none finite alone",
        "finite, further apart than a float",
    ],
)
def test_the_refusal_states_no_false_number_where_the_difference_is_not_finite(together, alone, says):
    """Review 1's M3: an infinite difference was stated as 1.8e+308, the largest float, and what is allowed at a value that
    is not finite as inf or nan. Where a value furthest apart is not finite in a read, the refusal says so, with no number;
    the rows it shows hold the values. Review 2's S-a: two finite values further apart than the largest float were stated
    as differing by up to inf; the refusal says by more than the largest float."""
    with pytest.raises(ReadsDisagreeError) as refused:
        cp._refuse_unless_equal(np.array(together), np.array(alone), "d", "g", margin=cp.MARGIN_ON_A_BATCH)
    message = str(refused.value)
    assert says in message, message
    assert "by up to" not in message, message
    if says == _NOT_FINITE:
        assert "is allowed" not in message, message


# ------------------------------------------------------------------------------------------------- a jax tracer


@pytest.mark.parametrize("every_read", ["0", "1"])
def test_a_tracer_stands_on_the_record_and_is_refused_without_one(monkeypatch, every_read):
    """With `MFGARCHON_COMPARE_EVERY_READ` at 1 too, a comparison writes the record a traced read stands on (#3047; the
    mutant that writes no record with the variable at 1)."""
    jax = pytest.importorskip("jax")
    monkeypatch.setenv(_EVERY_READ, every_read)
    bound = cp.bind_user_callable(lambda x: x[0] ** 2, cp.REGION_SLOTS, role="r")
    traced = jax.jit(lambda a: bound(x=(a,)))
    with pytest.raises(TypeError):
        traced(np.linspace(0.0, 1.0, 5))
    bound(x=(np.linspace(0.0, 1.0, 5),))
    np.testing.assert_allclose(np.asarray(traced(np.linspace(0.0, 1.0, 5))), np.linspace(0.0, 1.0, 5) ** 2)


# ------------------------------------------------------------------------------------- the remaining member, #3044


def _capped_spike(x, *, of_its_batch):
    """A spike at 0.37, capped at its largest value outside |x - 0.37| < 0.06: within the batch read, or on 101 nodes."""
    xs = np.asarray(x[0], dtype=float)
    spike = 0.2 / (np.abs(xs - 0.37) + 2e-2)
    on = xs if of_its_batch else np.linspace(0.0, 1.0, 101)
    return np.minimum(spike, np.max(0.2 / (np.abs(on - 0.37) + 2e-2), where=np.abs(on - 0.37) > 0.06, initial=0.0))


class _Misread:
    """The count, in a plain object the Hamiltonian holds: a Hamiltonian a built problem holds refuses a write to itself
    (#3092), and an object with no library class is not held."""

    def __init__(self):
        self.n = 0


class _ClassHamiltonian(hm.HamiltonianBase):
    """H = |p|^2 / 2 + 0.3 m + V(x), written as a class. With ``of_its_batch`` its V reads the batch it is handed: a point
    read inside the core has nothing outside it, so its cap there is 0. The core holds none of the nodes a problem compares
    a Hamiltonian at. ``misread.n`` counts the batch reads whose V differs from its reads of their rows one at a time."""

    def __init__(self, of_its_batch):
        super().__init__()
        self.of_its_batch = of_its_batch
        self.misread = _Misread()

    def __call__(self, t, x, p, m):
        V = _capped_spike(x, of_its_batch=self.of_its_batch)
        xs = np.asarray(x[0], dtype=float)
        if xs.size > 1:
            rows = [_capped_spike((row,), of_its_batch=self.of_its_batch) for row in xs.ravel()]
            self.misread.n += not np.allclose(V, np.reshape(rows, np.shape(V)))
        return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + 0.3 * np.asarray(m) + V

    def dp(self, t, x, p, m):
        return np.asarray(p)


def _solve_with(hamiltonian):
    MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=0.3),
        domain=_grid(0.0, 1.0, n=101),
        conditions=Conditions(
            m_initial=lambda x: 1.0 + 0.0 * np.asarray(x[0]),
            u_terminal=lambda x: np.cos(np.pi * np.asarray(x[0])),
            T=0.2,
        ),
        Nt=10,
    ).solve(max_iterations=2, tolerance=1e-6, verbose=False)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#3044: a Hamiltonian written as a class is not read through BoundCallable, so its batch and point reads are "
    "not compared. When this passes, #3044 compares them: remove this mark.",
)
def test_a_hamiltonian_class_whose_potential_reads_its_batch_is_refused():
    """The class line's remaining member (#3044). A Hamiltonian written as a class, whose V reads its batch, is solved with
    no refusal: #3044's script measures U 0.131 from the same class reading each row alone. Strict, so the day #3044
    refuses it the XPASS is red. Only a refusal for reads that differ passes; any other error fails as itself, and so does
    a solve that reads the class at no batch whose V differs from its rows, so the mark cannot hold on a case the
    comparison could not see."""
    _solve_with(_ClassHamiltonian(of_its_batch=False))  # control: the class whose V reads no batch solves
    hamiltonian = _ClassHamiltonian(of_its_batch=True)
    try:
        _solve_with(hamiltonian)
    except ValueError as refusal:
        if "reads differently" not in str(refusal):
            raise
        return
    if not hamiltonian.misread.n:
        raise RuntimeError(
            "the solve read the class at no batch whose V differs from its rows: it does not reach #3044"
        )
    raise AssertionError(
        f"#3044: a Hamiltonian class whose V reads its batch was solved, not refused, at {hamiltonian.misread.n} batch reads "
        "that differ from their rows"
    )


# ----------------------------------------------------------------------------------- every read compared, #3047

_EVERY_READ = "MFGARCHON_COMPARE_EVERY_READ"
_ELEVEN = (np.linspace(0.0, 1.0, 11),)
_ROW = 7  # outside the samples at each turn these pins read, which each asserts as its control


def _outside_the_samples(t):
    turn = cp._turn(None if t is None else np.asarray(t, dtype=float).tobytes())
    assert _ROW not in cp.spread_samples(11, cp._sample_count(1), turn), (
        "the row is a sample, so this case reads nothing"
    )


def _comparisons(monkeypatch):
    made, original = [], cp._compare_reads
    monkeypatch.setattr(cp, "_compare_reads", lambda *args, **how: made.append(how) or original(*args, **how))
    return made


def test_with_every_read_compared_a_volatility_that_misreads_at_another_density_is_refused(monkeypatch):
    """#3047's reproduction, on `problem.solve()`'s default scheme: a volatility `(x, m)` whose batch read agrees at the
    density of its first read on the grid and is reversed at any other. The default reads it at the others on the record
    and the solve returns (`docs/user/CONVENTIONS.md`, *What this does not catch*). With every read compared, the solve
    is refused, at a density other than the first (the mutant whose `check_on` ignores the switch solves it)."""
    monkeypatch.setenv(_EVERY_READ, "1")
    first, other = [], []

    def volatility(x, m):
        xs = np.asarray(x[0], dtype=float)
        density = np.asarray(m, dtype=float)
        if xs.ndim == 0 or xs.size != 21:  # a read off the grid's 21 nodes agrees
            return 0.2 + 0.1 * xs
        if not first:
            first.append(density.copy())
        if density.shape == first[0].shape and np.array_equal(density, first[0]):
            return 0.2 + 0.1 * xs
        other.append(density.copy())
        return 0.2 + 0.1 * xs[::-1]

    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=volatility),
        domain=_grid(0.0, 1.0, n=21),
        conditions=Conditions(
            m_initial=lambda x: 1.0 + 0.5 * np.cos(np.pi * np.asarray(x[0])),
            u_terminal=lambda x: 0.0 * np.asarray(x[0]),
            T=0.5,
        ),
        Nt=10,
    )
    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        problem.solve(max_iterations=5, verbose=False)
    assert other, "the refusal came at the density of the first read, which the body reads the same"


@pytest.mark.parametrize("when", ["at its first read", "at a density after its first"])
def test_with_every_read_compared_a_body_that_takes_a_field_whole_is_compared_at_every_row(monkeypatch, when):
    """A volatility `(x, m)` takes the density whole, so a row alone costs a read of all of it. With every read compared it
    is still compared at every row: misreading one row on a batch, it is refused at its first read, where the default
    gives such a body the samples and eight re-reads, and at a density after its first, which the default does not
    compare. The row is not a sample at that read's turn, and the re-reads read it at its position in each batch, so the
    default accepts the first read, this case's control (#3047; the mutants that give such a body the samples and the
    re-reads, at every read and at its first)."""
    _outside_the_samples(0.5)
    first = np.linspace(1.0, 2.0, 11)

    def volatility(x, m):
        xs = np.asarray(x[0], dtype=float)
        out = 0.2 + 0.1 * xs
        if xs.ndim and (when == "at its first read" or not np.array_equal(m, first)):
            out[_ROW] += 0.05
        return out

    if when == "at its first read":
        monkeypatch.setenv(_EVERY_READ, "0")
        cp.bind_user_callable(lambda x, m: volatility(x, m), cp.VOLATILITY_SLOTS, role="volatility")(
            t=0.5, x=_ELEVEN, m=first
        )
        monkeypatch.setenv(_EVERY_READ, "1")
        bound = cp.bind_user_callable(volatility, cp.VOLATILITY_SLOTS, role="volatility")
        read = lambda: bound(t=0.5, x=_ELEVEN, m=first)  # noqa: E731
    else:
        monkeypatch.setenv(_EVERY_READ, "1")
        bound = cp.bind_user_callable(volatility, cp.VOLATILITY_SLOTS, role="volatility")
        bound(t=0.5, x=_ELEVEN, m=first)
        read = lambda: bound(t=0.5, x=_ELEVEN, m=2.0 * first)  # noqa: E731
    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        read()


def _off_at_a_later_time(t, x):
    xs = np.asarray(x[0], dtype=float)
    out = 0.2 + 0.1 * xs
    if xs.ndim and t > 0.0:
        out[_ROW] += 0.05
    return out


def _off_at_another_p(x, p):
    xs, ps = np.asarray(x[0], dtype=float), np.asarray(p, dtype=float)
    out = 0.5 * ps**2 + 0.1 * xs
    if xs.ndim and ps[0] != 0.0:
        out[_ROW] += 0.05
    return out


@pytest.mark.parametrize(
    "case",
    ["at a later time", "at another value of a per-point slot", "at moving points"],
)
def test_with_every_read_compared_a_read_the_record_skips_is_compared_at_every_row(monkeypatch, case):
    """With every read compared, a body that takes no field whole and misreads one row is refused at a read the default
    compares by the samples and the re-reads, at a later time or at moving points, or does not compare, at another value
    on points and a time the record holds. The row is not a sample at that read's turn (#3047; the mutants that give it
    the samples and the re-reads, and that leave moving points out)."""
    monkeypatch.setenv(_EVERY_READ, "1")
    if case == "at a later time":
        _outside_the_samples(0.5)
        bound = cp.bind_user_callable(_off_at_a_later_time, cp.POTENTIAL_SLOTS, role="potential")
        bound(t=0.0, x=_ELEVEN)
        read = lambda: bound(t=0.5, x=_ELEVEN)  # noqa: E731
    elif case == "at another value of a per-point slot":
        _outside_the_samples(0.5)
        bound = cp.bind_user_callable(_off_at_another_p, cp.HAMILTONIAN_SLOTS, role="hamiltonian")
        bound(t=0.5, x=_ELEVEN, p=np.zeros(11))
        read = lambda: bound(t=0.5, x=_ELEVEN, p=np.ones(11))  # noqa: E731
    else:
        _outside_the_samples(0.5)
        bound = cp.bind_user_callable(_off_at_a_later_time, cp.POTENTIAL_SLOTS, role="potential")
        read = lambda: bound(t=0.5, x=cp.moving_points(_ELEVEN[0], 1))  # noqa: E731
    with pytest.raises(ReadsDisagreeError, match="reads differently"):
        read()


def test_by_default_points_that_move_are_compared_by_the_samples_and_the_re_reads():
    """With the variable unset, a batch at points that move is compared by the samples and the re-reads at every batch,
    and not row by row as a first read at points that stay: a body that takes no field whole reads alone only the
    samples at that read's turn (#3047; the mutant that takes the first read's branch at points that move)."""
    read_alone = []

    def potential(t, x):
        xs = np.asarray(x[0], dtype=float)
        if not xs.ndim:
            read_alone.append(float(xs))
        return 0.1 * xs

    cp.bind_user_callable(potential, cp.POTENTIAL_SLOTS, role="potential")(t=0.5, x=cp.moving_points(_ELEVEN[0], 1))
    turn = cp._turn(np.asarray(0.5, dtype=float).tobytes())
    assert sorted(read_alone) == sorted(_ELEVEN[0][cp.spread_samples(11, cp._sample_count(1), turn)])


@pytest.mark.parametrize(("value", "compared"), [("0", 1), ("1", 2), ("yes", None)])
def test_every_read_is_compared_when_the_variable_is_1_and_not_when_it_is_0(monkeypatch, value, compared):
    """`MFGARCHON_COMPARE_EVERY_READ`: 1 compares a second read at one set of points and time at another density, 0
    leaves the default, which compares the first alone, and any other value is refused with the variable named, at a
    batch and not at one point or an empty batch, which `check_on` returns from before it reads the variable (#3047;
    the mutants that read any value but 1 as off, and that read the variable before those returns)."""
    monkeypatch.setenv(_EVERY_READ, value)
    made = _comparisons(monkeypatch)
    bound = cp.bind_user_callable(lambda t, x, m: 0.2 + 0.1 * np.asarray(x[0]), cp.COEFFICIENT_SLOTS, role="drift")
    if compared is None:
        bound(t=0.5, x=(0.3,), m=np.ones(11))
        bound(t=0.5, x=(np.zeros(0),), m=np.ones(11))
        with pytest.raises(ValueError, match=_EVERY_READ):
            bound(t=0.5, x=_ELEVEN, m=np.ones(11))
        return
    bound(t=0.5, x=_ELEVEN, m=np.ones(11))
    bound(t=0.5, x=_ELEVEN, m=2.0 * np.ones(11))
    assert len(made) == compared


# ------------------------------------------------------------------------------------------------------ structural

_RECORD_NAMES = {"CheckState", "ComparedPoints", "_SOURCE_PLANS", "_KEPT_SETS"}
_RECORD_ATTRIBUTES = {"compared", "checked"}


def _sites(source: str, path: str) -> list[str]:
    """Each place in ``source`` that names the record or what writes it: one of `_RECORD_NAMES`, an attribute in
    `_RECORD_ATTRIBUTES`, or a method called on a ``.state``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in _RECORD_NAMES:
            found.append(f"{path}:{node.lineno}: {node.id}")
        elif isinstance(node, ast.alias) and node.name in _RECORD_NAMES:
            found.append(f"{path}: imports {node.name}")
        elif isinstance(node, ast.Attribute) and (
            node.attr in _RECORD_NAMES | _RECORD_ATTRIBUTES
            or (isinstance(node.value, ast.Attribute) and node.value.attr == "state" and node.attr in {"record", "at"})
        ):
            found.append(f"{path}:{node.lineno}: .{node.attr}")
    return found


@pytest.mark.parametrize(
    "planted",
    [
        "lagrangian.checked = True",
        "bound.state.compared = ()",
        "bound.state.record(entries)",
        "if bound.state.at(entries) is None:\n    pass",
        "from mfgarchon.types.callable_protocols import CheckState",
        "cp._SOURCE_PLANS.clear()",
    ],
)
def test_the_scan_flags_a_planted_write(planted):
    assert len(_sites(planted, "a/door.py")) == 1, _sites(planted, "a/door.py")


def test_only_the_owner_keeps_where_a_body_was_compared():
    sources = {str(p.relative_to(PACKAGE)): p.read_text() for p in sorted(PACKAGE.rglob("*.py"))}
    assert _sites(sources[OWNER], OWNER), "control: the scan finds the owner's own record"
    found = [site for path, source in sources.items() if path != OWNER for site in _sites(source, path)]
    assert found == [], "\n".join(found)
