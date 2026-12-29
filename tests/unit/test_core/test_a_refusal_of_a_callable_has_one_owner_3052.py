"""#3052: a refusal the library makes of a callable it was handed reaches the caller as that refusal, which derives from
`CallableRefusedError` and is taken by no guard for a value that could not be computed.

The pins are the plan's: each row its table changes, by value and by shape, at the stage the plan's "after" names, with
its honest body as control (version 1's numbering, #3052 comment 7459451411); section 2's rows; and a source that reads
its field whole. A held return at each source door, skipped at the probe and accepted by the solve, is pinned by #2875's
`test_a_field_door_reads_the_entries_of_a_return_with_the_grids_shape`; the Hamiltonian check's largest wall node by
`test_a_hamiltonian_that_drops_the_composed_wall_is_refused` and
`test_the_potential_a_state_penalty_is_composed_with_is_compared_at_the_new_points`.
"""

from __future__ import annotations

import pickle
import re
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver
from mfgarchon.core import hamiltonian as hm
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.types import callable_protocols as cp
from mfgarchon.types.callable_protocols import CallableRefusedError, NoEntryPerPointError, ReadsDisagreeError
from mfgarchon.utils.validation.functions import _EVALUATION_ERRORS, SourceShapeError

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
    """A process pool hands a worker's exception back pickled. The round trip here is in-process: no worker runs."""
    refused = member("potential 'V', on a batch of 5 points, reads differently")
    again = pickle.loads(pickle.dumps(refused))
    assert type(again) is member
    assert str(again) == str(refused)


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


@pytest.mark.parametrize("name", ["dp", "dm"])
def test_the_default_dp_and_dm_do_not_loop_over_the_points_past_a_refusal(name):
    """`HamiltonianBase.dp` and ``dm`` go to one point at a time where a batch ``self(...)`` cannot be read. A refusal of
    a callable the Hamiltonian holds is not such a batch: the loop would return numbers for a potential whose reads
    disagree."""
    on = [True]
    flip = _flipped_after(on)

    class _NoDerivativesOfItsOwn(hm.HamiltonianBase):
        inner = hm.SeparableHamiltonian(
            hm.QuadraticControlCost(control_cost=1.0), potential=lambda x: flip(0.3 * _at(x))
        )

        def __call__(self, t, x, p, m):
            return self.inner(t=t, x=x, p=p, m=m)

    x = np.linspace(0.1, 0.9, 5)
    with pytest.raises(ReadsDisagreeError, match=re.escape("potential")):
        getattr(_NoDerivativesOfItsOwn(), name)(t=0.25, x=(x,), p=2.0 * x[:, None], m=0.5 + x)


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
