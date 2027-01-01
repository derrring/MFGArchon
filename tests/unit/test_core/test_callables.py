"""A function that a user hands over (docs/user/CONVENTIONS.md, *Callable signatures*): it is given each slot by the name
it declares; ``x`` is a tuple with one entry per coordinate; and one that reads a batch and a point differently is refused,
since the library reads either and would solve another problem with no error. Where the library reads such functions is
`test_callable_doors.py`."""

from __future__ import annotations

import functools
import itertools
from types import SimpleNamespace

import pytest

import numpy as np

from mfgarchon.types import callable_protocols as cp
from mfgarchon.types.callable_protocols import NoEntryPerPointError, ReadsDisagreeError

TABLES = {name: slots for name, slots in vars(cp).items() if isinstance(slots, cp.Slots)}
A, B = np.array([0.1, 0.35, 0.8, 0.95, 0.2]), np.array([0.6, 0.15, 0.4, 0.05, 0.9])
M = np.array([0.5, 2.0, 1.0, 0.25, 0.75])
ELEVEN, HUNDRED = np.linspace(0.0, 1.0, 11), np.linspace(0.0, 1.0, 101)


def bind(function, slots=cp.REGION_SLOTS):
    return cp.bind_user_callable(function, slots, role="door")


# ------------------------------------------------------------------------------------------------ each slot by its name


def returns_what_it_is_given(names):
    return eval(f"lambda {', '.join(names)}: dict({', '.join(f'{n}={n}' for n in names)})")


@pytest.mark.parametrize("table", TABLES)
def test_a_function_is_given_each_slot_by_its_name(table):
    """Any of the slots, in any order; a slot that it does not name is not passed."""
    slots = TABLES[table]
    values = {slot: (2.0 + i,) if slot == "x" else 2.0 + i for i, slot in enumerate(slots.order)}
    for count in range(1, len(slots.order) + 1):
        for names in itertools.permutations(slots.order, count):
            if set(slots.required) <= set(names):
                assert bind(returns_what_it_is_given(names), slots)(**values) == {n: values[n] for n in names}


@pytest.mark.parametrize(
    ("function", "given"),
    [
        (lambda c=0.7, x=0.0: (c, x), (0.7, (3.0,))),
        (lambda x, *, t=0.0: (t, x), (2.0, (3.0,))),
        (functools.partial(lambda a, t, x: (a, t, x), 9.0), (9.0, 2.0, (3.0,))),
        (functools.partial(lambda t, x: (t, x), 9.0), (9.0, (3.0,))),
        (functools.partial(lambda x, gain=1.0: (gain, x), gain=5.0), (5.0, (3.0,))),
        (functools.wraps(lambda t, x: None)(lambda x: x), (3.0,)),
    ],
    ids=[
        "a default ahead of a slot",
        "a slot by keyword only, with a default",
        "a value frozen ahead of the slots",
        "a slot frozen by position",
        "a value of its own frozen by keyword",
        "a wrapper, by its own names",
    ],
)
def test_what_a_function_holds_beside_its_slots_stands(function, given):
    assert bind(function, cp.CONDITION_SLOTS)(t=2.0, x=(3.0,)) == given


def frozen_twice(**values):
    """`functools.partial` folds a partial of a partial into one, unless the inner one carries an attribute."""
    inner = functools.partial(lambda t, x: t + x[0], **values)
    inner.note = "a level of its own"
    return functools.partial(inner)


def starred(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)

    return wrapper


class Callable:
    def __call__(self, x):
        return x[0]


UNREADABLE = {
    "a name that no slot has": (lambda x, tau: x[0] + tau, TypeError),
    "one parameter per coordinate": (lambda x, y: x + y, TypeError),
    "stars": (lambda *x: x[0], TypeError),
    "keyword stars": (lambda **x: 0.0, TypeError),
    "by position only": (lambda x, /: x[0], TypeError),
    "no slot at all": (lambda gain=2.0: gain, TypeError),
    "an object": (Callable(), TypeError),
    "a cached function": (functools.lru_cache(lambda x: x[0]), TypeError),
    "a vectorized function": (np.vectorize(lambda x: x), TypeError),
    "a class, frozen": (functools.partial(dict, t=0.5), TypeError),
    "a slot frozen by keyword": (functools.partial(lambda t, x: t + x[0], t=0.5), cp.FrozenSlotError),
    "a slot frozen by keyword at an inner level": (frozen_twice(t=0.5), cp.FrozenSlotError),
    "a starred wrapper of a frozen one": (starred(functools.partial(lambda t, x: t + x[0], t=0.5)), TypeError),
}


@pytest.mark.parametrize("name", UNREADABLE)
def test_a_function_that_cannot_be_read_by_name_is_refused(name):
    """Called by name, a slot frozen by keyword would be overridden, and the function solved unfrozen (#2869)."""
    function, error = UNREADABLE[name]
    with pytest.raises(error, match=r"door .*(lambda|Callable|dict|vectorize|lru_cache|partial|wrapper)"):
        bind(function, cp.CONDITION_SLOTS)


def test_a_hamiltonian_that_does_not_read_p_is_refused():
    with pytest.raises(TypeError, match=r"\bp\b"):
        bind(lambda t, x, m: m, cp.HAMILTONIAN_SLOTS)


# ------------------------------------------------------------------------------------------------- x is a tuple of axes


@pytest.mark.parametrize(
    ("points", "dimension", "axes"),
    [
        (A, 1, (A,)),
        (A[:, None], 1, (A,)),
        (np.array(0.3), 1, (np.array(0.3),)),
        (np.stack([A, B], axis=-1), 2, (A, B)),
        (np.stack([A[:2], B[:2]], axis=-1), 2, (A[:2], B[:2])),
        (np.array([0.1, 0.6]), 2, (np.array(0.1), np.array(0.6))),
        (
            np.arange(12.0).reshape(3, 2, 2),
            2,
            (np.arange(12.0).reshape(3, 2, 2)[..., 0], np.arange(12.0).reshape(3, 2, 2)[..., 1]),
        ),
        ((A, B), 2, (A, B)),
    ],
    ids=[
        "a line",
        "a column",
        "one number",
        "rows of points",
        "two points",
        "one point",
        "a grid of points",
        "a tuple",
    ],
)
def test_points_become_one_entry_per_coordinate(points, dimension, axes):
    got = cp.coordinate_tuple(points, dimension)
    assert [np.shape(entry) for entry in got] == [np.shape(entry) for entry in axes]
    np.testing.assert_array_equal(got, axes)


@pytest.mark.parametrize(
    "read",
    [
        lambda: cp.coordinate_tuple(np.zeros((3, 2)), 3),
        lambda: cp.coordinate_tuple(np.array(1.0), 2),
        lambda: cp.line_coordinates((A, B)),
        lambda: bind(lambda x: x[0])(x=np.stack([A, B])),
        lambda: bind(lambda x: x[0])(x=[A, B]),
        lambda: bind(lambda t, node: node, cp.NODE_VALUE_SLOTS).at_a_node(t=0.0, x=(1.0,)),
        lambda: cp.read_region(lambda x: x[0], ELEVEN),
        lambda: cp.read_region(lambda x: x[0], np.zeros((3, 2)), one_point=True),
    ],
    ids=[
        "no axis of three",
        "no axis",
        "a line from a tuple",
        "an array for x",
        "a list for x",
        "a coordinate for a node",
        "a region at a row of numbers",
        "a region at three points for one",
    ],
)
def test_points_that_could_be_read_two_ways_are_refused(read):
    with pytest.raises((TypeError, ValueError), match=r"\(3, 2\)|shape \(\)|tuple|ndarray|list|\(11,\)"):
        read()


# --------------------------------------------------------------------------------------- a batch as its points one by one


READ_ALIKE = {
    "a coordinate": (lambda x: x[0], A),
    "two coordinates": (lambda x: x[0] + 2.0 * x[1], A + 2.0 * B),
    "np.hypot": (lambda x: np.hypot(*x), np.hypot(A, B)),
    "a squared norm": (lambda x: sum(xi**2 for xi in x), A**2 + B**2),
    "a norm over the coordinates": (lambda x: np.linalg.norm(x, axis=0), np.hypot(A, B)),
    "one number": (lambda x: 3.0, 3.0),
    "a vector at each point": (lambda x: np.stack([x[1], x[0]], axis=-1), np.stack([B, A], axis=-1)),
    "a vector at each point, its axis first": (lambda x: np.stack([x[1], x[0]]), np.stack([B, A])),
}

READ_APART = {
    # The body's own error comes back as a ValueError
    "a power of the tuple": (lambda x: x**2, ValueError),
    "a column": (lambda x: x[:, 0], ValueError),
    "an attribute of an array": (lambda x: np.zeros(x.shape[:1]), ValueError),
    "the first node": (lambda x: x[0][0], ValueError),
    "a number of a batch": (lambda x: float(x[0]), ValueError),
    # Nothing to compare at a point
    "an array's column": (lambda x: np.asarray(x)[:, 0], NoEntryPerPointError),
    "a table by position": (lambda x: np.linspace(0.1, 0.9, 5), NoEntryPerPointError),
    "a matrix": (lambda x: np.eye(2), NoEntryPerPointError),
    "an axis of its own at a point": (
        lambda x: np.zeros((1, 2, 2) if np.ndim(x[0]) == 0 else (5, 2, 2)),
        NoEntryPerPointError,
    ),
    # Another value
    "a norm over the batch": (lambda x: np.linalg.norm(x), ReadsDisagreeError),
    "a sum over the batch": (lambda x: np.sum(x), ReadsDisagreeError),
    "the batch's largest": (lambda x: np.max(x[0]), ReadsDisagreeError),
    "one row of the batch": (lambda x: x[0] + (np.ndim(x[0]) > 0) * (x[0] == 0.95), ReadsDisagreeError),
    "infinite on a batch": (lambda x: np.where((np.ndim(x[0]) > 0) & (x[0] == 0.95), np.inf, x[0]), ReadsDisagreeError),
    "not a number on a batch": (
        lambda x: np.where((np.ndim(x[0]) > 0) & (x[0] == 0.95), np.nan, x[0]),
        ReadsDisagreeError,
    ),
    "of the other sign, further apart than a float": (
        lambda x: (1.0 - 2.0 * (np.ndim(x[0]) > 0)) * 1e308 * np.ones_like(x[0]),
        ReadsDisagreeError,
    ),
}


@pytest.mark.parametrize("name", READ_ALIKE)
def test_a_body_that_reads_a_batch_as_its_points_is_read(name):
    body, value = READ_ALIKE[name]
    np.testing.assert_array_equal(bind(body)(x=(A, B)), value)


@pytest.mark.parametrize("name", READ_APART)
def test_a_body_that_reads_a_batch_otherwise_is_refused(name):
    body, error = READ_APART[name]
    with pytest.raises(error, match=r"door .*lambda") as refused:
        bind(body)(x=(A, B))
    assert type(refused.value) is error


@pytest.mark.parametrize("d", [1, 2, 3])
def test_a_batch_as_small_as_a_point_is_compared_too(d):
    """One point alone; and as many points as coordinates, chosen so that a body that reads along the points gives what a
    right one does, entry by entry."""
    square = np.random.default_rng(d).random((d, d))
    for x in (tuple(square[:, :1]), tuple(square + square.T)):
        np.testing.assert_allclose(bind(lambda x: sum(x))(x=x), sum(x), rtol=0, atol=1e-15)
        with pytest.raises((ReadsDisagreeError, NoEntryPerPointError), match="door"):
            bind(lambda x: np.linalg.norm(np.atleast_2d(x), axis=-1))(x=x)


def test_a_grid_shaped_batch_is_read_at_its_own_indices():
    x = tuple(np.meshgrid(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 2.0, 4), indexing="ij"))
    np.testing.assert_array_equal(bind(lambda x: x[0] + x[1])(x=x), x[0] + x[1])
    with pytest.raises(ReadsDisagreeError, match="door"):
        bind(lambda x: x[0] + (np.flip(x[1]) if np.ndim(x[1]) else x[1]))(x=x)


# -------------------------------------------------------------------------------------------- what a return stands for


WITH_X = {name: slots for name, slots in TABLES.items() if "x" in slots.order}


@pytest.mark.parametrize("table", WITH_X)
def test_an_array_of_another_meaning_is_read_only_where_the_library_says_so(table):
    """A fixed matrix is a volatility's. A table with a value for each node is read where the function is also handed a
    field of that shape, and refused elsewhere, since nothing says which node a point is."""
    slots = WITH_X[table]
    names = ", ".join({"x": None} | dict.fromkeys(slots.required))
    values = {slot: M for slot in slots.order if slot not in ("t", "t_idx", "x")} | {"x": (A, B)}
    values |= {slot: 0.5 for slot in ("t", "t_idx") if slot in slots.order}
    matrix, by_node = np.array([[0.3, 0.1], [0.1, 0.2]]), np.linspace(0.1, 0.9, 5)
    for held, readers in (
        (matrix, {"VOLATILITY_SLOTS"}),
        (by_node, {"VOLATILITY_SLOTS", "COEFFICIENT_SLOTS", "SOURCE_TERM_SLOTS"}),
    ):
        read = bind(eval(f"lambda {names}: held", {"held": held}), slots)
        if table in readers:
            np.testing.assert_array_equal(read(**values), held)
        else:
            with pytest.raises(NoEntryPerPointError, match="door"):
                read(**values)


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (lambda x: np.array([1.0, 2.0, 3.0]) * (1.0 if np.ndim(x[0]) else 2.0), ReadsDisagreeError),
        (lambda x: np.zeros(3) if np.ndim(x[0]) == 0 else np.zeros(7), NoEntryPerPointError),
    ],
    ids=["other values", "another shape"],
)
def test_a_fixed_array_that_is_another_at_a_point_is_refused(body, error):
    with pytest.raises(error, match="door"):
        bind(body, cp.VOLATILITY_SLOTS)(x=(A, B))


def test_one_number_holds_at_every_point():
    points = np.random.default_rng(0).random((4, 3, 2))
    source = cp.evaluate_solver_source(lambda t, x: 0.5, t=0.0, x=points, dimension=2)
    region = cp.read_region(lambda x: 0.5, points)
    np.testing.assert_array_equal([source, region], np.full((2, 4, 3), 0.5))


@pytest.mark.parametrize(
    "body",
    [
        lambda x, m: np.zeros((5, 2)) if np.ndim(x[0]) else np.zeros((np.size(m), 3)),
        lambda x, m: np.ones((np.size(x[0]), np.unique(x[0]).size)) if np.ndim(x[0]) else 1.0,
    ],
    ids=["two on a batch and three at a point", "as many as the batch has different points"],
)
def test_vectors_of_two_lengths_are_refused(body):
    with pytest.raises(ReadsDisagreeError, match="door"):
        bind(body, cp.COEFFICIENT_SLOTS)(x=(A,), m=M)


# -------------------------------------------------------------------------------------------- what stands beside x


@pytest.mark.parametrize("x", [(A,), (A, B), (A[:2], B[:2]), (A[:1],)], ids=["1-D", "2-D", "two in 2-D", "one"])
def test_a_field_is_handed_whole_and_a_points_own_value_is_cut_with_it(x):
    n = x[0].size
    m, p = M[:n], np.stack([A, B], axis=-1)[:n]
    field = bind(lambda x, m: x[0] * np.max(m), cp.COEFFICIENT_SLOTS)
    np.testing.assert_array_equal(field(t=0.0, x=x, m=m), x[0] * np.max(m))
    aligned = bind(lambda x, m: x[0] + m, cp.COEFFICIENT_SLOTS)
    np.testing.assert_array_equal(aligned(t=0.0, x=x, m=m), x[0] + m)
    own = bind(lambda x, p, m: x[0] + np.sum(p**2, axis=-1) * m, cp.HAMILTONIAN_SLOTS)
    for t in (0.0, 1.0):  # the rows compared are chosen otherwise at a later time
        np.testing.assert_allclose(own(t=t, x=x, p=p, m=m), x[0] + np.sum(p**2, axis=-1) * m, rtol=0, atol=1e-15)
    if n > 1:
        with pytest.raises(ReadsDisagreeError, match="door"):
            bind(lambda x, p, m: x[0] + np.max(m), cp.HAMILTONIAN_SLOTS)(t=0.0, x=x, p=p, m=m)


def test_a_function_replaced_on_its_holder_is_the_one_read():
    holder = SimpleNamespace(f=lambda x: x[0])
    read = functools.partial(cp.bound_attribute, holder, "f", cp.REGION_SLOTS, role="door")
    np.testing.assert_array_equal(read()(x=(A,)), A)
    holder.f = lambda x: 7.0 * x[0]
    np.testing.assert_array_equal(read()(x=(A,)), 7.0 * A)


def test_what_a_body_is_handed_cannot_be_written_through():
    """The library goes on with its own array. A write that asks numpy is refused; one through the array's memory, as
    compiled code makes it, stays in the body's copy."""

    def through_memory(x, m):
        for array in (x[0], m):
            if np.ndim(array):
                memory = array.__array_interface__
                raw = type("Raw", (), {"__array_interface__": {**memory, "data": (memory["data"][0], False)}})()
                np.asarray(raw)[...] = -1.0
        return 0.0

    def in_place(x, m):
        m *= 0.5
        return 0.0

    a, m = A.copy(), M.copy()
    bind(through_memory, cp.COEFFICIENT_SLOTS)(t=0.0, x=(a,), m=m)
    np.testing.assert_array_equal([a, m], [A, M])
    with pytest.raises(ValueError, match="read-only"):
        bind(in_place, cp.COEFFICIENT_SLOTS)(t=0.0, x=(a,), m=m)
    masked = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False])
    assert bind(lambda t, mu: np.sum(mu.mask), cp.MEASURE_FIELD_SLOTS)(t=0.0, mu=masked) == 1


# ------------------------------------------------------------------------------------------------- which reads are compared


def off_at(node):
    """x, and x + 0.7 at one node of a batch."""
    return lambda x: np.asarray(x[0]) + 0.7 * ((np.ndim(x[0]) > 0) & (np.abs(x[0] - node) < 1e-9))


@pytest.mark.parametrize("n", [5, 21, 101])
def test_every_row_of_the_first_batch_is_compared(n):
    for node in np.linspace(0.0, 1.0, n):
        with pytest.raises(ReadsDisagreeError, match="door"):
            bind(off_at(node))(x=(np.linspace(0.0, 1.0, n),))


@pytest.mark.parametrize("then", ["another grid", "one point moved", "one point written over"])
def test_points_not_read_before_are_compared(then):
    """Those with one point moved share their ends and their middle with those read before."""
    grid = np.linspace(0.0, 1.0, 21)
    read = bind(off_at(1.4 if then == "another grid" else 0.17))
    read(x=(grid,))
    if then == "another grid":
        points = np.linspace(0.0, 2.0, 21)
    else:
        points = grid if then == "one point written over" else grid.copy()
        points[3] = 0.17
    with pytest.raises(ReadsDisagreeError, match="door"):
        read(x=(points,))


def test_a_refused_body_is_refused_again():
    read = bind(off_at(0.2))
    for _ in range(2):
        with pytest.raises(ReadsDisagreeError, match="door"):
            read(x=(ELEVEN,))


def test_points_read_with_one_point_or_none_leave_the_next_batch_to_compare():
    for first in (np.zeros(0), np.array(0.2)):
        read = bind(off_at(0.2))
        read(x=(first,))
        with pytest.raises(ReadsDisagreeError, match="door"):
            read(x=(ELEVEN,))


def test_a_later_time_is_compared_at_points_read_before():
    """A few rows are, and the others moved: a row that reads the whole batch, of x or of what is cut with it, is found
    whichever row it is."""
    for row in range(0, 101, 5):

        def body(now, x, read, row=row):
            return np.where(np.abs(x[0] - HUNDRED[row]) < 1e-9, np.sum(read), x[0]) if now else 1.0 * x[0]

        for slots, batch in ((cp.POTENTIAL_SLOTS, {}), (cp.HAMILTONIAN_SLOTS, {"p": HUNDRED, "m": HUNDRED})):
            if batch:
                read = bind(lambda t, x, p, body=body: body(t, x, p), slots)
            else:
                read = bind(lambda t, x, body=body: body(t, x, x[0]), slots)
            read(t=0, x=(HUNDRED,), **batch)
            with pytest.raises(ReadsDisagreeError, match="door"):
                read(t=3, x=(HUNDRED,), **batch)


def tied(x):
    """Past 0.95, half again the largest |x - 0.5| of the rest: the two halves of a batch can hold the same largest."""
    r = np.abs(np.asarray(x[0]) - 0.5)
    wall = np.asarray(x[0]) > 0.95
    return np.where(wall, 1.5 * np.max(r, where=~wall, initial=0.0), r)


def test_the_rows_compared_change_with_the_time():
    """Whichever rows one time compares, a body that they miss is found at another."""
    alone = np.array([tied((a,)) for a in ELEVEN])
    read = bind(lambda t, x: alone.copy() if t == 0.0 and np.ndim(x[0]) else tied(x), cp.POTENTIAL_SLOTS)
    read(t=0.0, x=(ELEVEN,))
    later = [functools.partial(read, t=k / 20, x=(ELEVEN,)) for k in range(1, 21)]
    with pytest.raises(ReadsDisagreeError, match="door"):
        [again() for again in later]


@pytest.mark.parametrize("field", ["m", "v", "mu"])
def test_a_body_that_takes_a_field_whole_is_compared_too(field):
    slots = {"m": cp.COEFFICIENT_SLOTS, "v": cp.SOURCE_TERM_SLOTS, "mu": cp.MEASURE_FIELD_SLOTS}[field]
    held = np.linspace(1.0, 2.0, 11)

    def read(body):
        return bind(eval(f"lambda t, x, {field}: body(x) * np.max({field})", {"body": body, "np": np}), slots)(
            t=0.0, x=(ELEVEN,), **{field: held}
        )

    np.testing.assert_array_equal(read(lambda x: 1.0 * x[0]), 2.0 * ELEVEN)
    for body in (tied, lambda x: x[0] - np.mean(x[0])):
        with pytest.raises(ReadsDisagreeError, match="door"):
            read(body)


def test_points_that_move_are_compared_at_each_read():
    """A cloud whose first points all read alike says nothing of the next."""
    read = bind(lambda x: np.maximum(np.abs(np.max(x[0])) - 0.5, 0.0) * np.ones_like(x[0]))
    read(x=cp.moving_points(np.linspace(0.1, 0.4, 40), 1))
    with pytest.raises(ReadsDisagreeError, match="door"):
        read(x=cp.moving_points(np.linspace(0.3, 0.9, 40), 1))


# ---------------------------------------------------------------------------------------------- every read, when asked


SWITCH = "MFGARCHON_COMPARE_EVERY_READ"


def misreads_one_row(row, x, at_first):
    return x[0] + 0.05 * (0 if at_first or np.ndim(x[0]) == 0 else np.arange(11) == row)


#: What changes between two reads: the slots, a body of them, and the two reads.
LATER = {
    "another density": (
        cp.VOLATILITY_SLOTS,
        lambda row: lambda x, m: misreads_one_row(row, x, m[0] == 1.0),
        [{"x": (ELEVEN,), "m": np.full(11, v)} for v in (1.0, 2.0)],
    ),
    "another momentum": (
        cp.HAMILTONIAN_SLOTS,
        lambda row: lambda x, p: misreads_one_row(row, x, np.all(p == 0.0)),
        [{"x": (ELEVEN,), "p": np.full(11, v)} for v in (0.0, 1.0)],
    ),
    "another time": (
        cp.POTENTIAL_SLOTS,
        lambda row: lambda t, x: misreads_one_row(row, x, t == 0.0),
        [{"x": (ELEVEN,), "t": v} for v in (0.0, 0.5)],
    ),
    "a cloud": (
        cp.POTENTIAL_SLOTS,
        lambda row: lambda t, x: misreads_one_row(row, x, t == 0.0),
        [{"x": cp.moving_points(ELEVEN, 1), "t": v} for v in (0.0, 0.5)],
    ),
}


@pytest.mark.parametrize("what", LATER)
def test_every_read_is_compared_at_every_row_when_asked(what, monkeypatch):
    """By default a value of ``m`` or ``p`` at points already read is not compared, and a few rows of the others are."""
    slots, body, (first, then) = LATER[what]
    missed = 0
    for row in range(11):
        monkeypatch.setenv(SWITCH, "1")
        read = bind(body(row), slots)
        read(**first)
        with pytest.raises(ReadsDisagreeError, match="door"):
            read(**then)
        monkeypatch.setenv(SWITCH, "0")
        read = bind(body(row), slots)
        read(**first)
        try:
            read(**then)
            missed += 1
        except ReadsDisagreeError:
            pass
    assert missed, "the default misses none of these rows, so the switch is not seen"


def test_a_switch_that_is_neither_on_nor_off_is_refused(monkeypatch):
    monkeypatch.setenv(SWITCH, "yes")
    with pytest.raises(ValueError, match=SWITCH):
        bind(lambda x: x[0])(x=(A,))


# ---------------------------------------------------------------------------------------------------- how close is the same


@pytest.mark.parametrize(
    ("values", "off", "same"),
    [
        ([1.0, 1.0], 0.9e-8, True),
        ([1.0, 1.0], 1.2e-8, False),
        ([1.0, 0.0], 0.9e-10, True),
        ([1.0, 0.0], 1.2e-10, False),
        ([1e-9, 0.0], 0.9e-12, True),
        ([1e-9, 0.0], 1.2e-12, False),
        ([np.nan, np.inf], 1.0, True),
    ],
    ids=[
        "1e-8 of the value",
        "past it",
        "1e-10 of the largest",
        "past it, at 0",
        "1e-12",
        "past it, small",
        "not finite in both",
    ],
)
def test_two_reads_agree_to_round_off(values, off, same):
    """The bounds that CONVENTIONS.md states. ``off`` is added to the last value on a batch."""
    held = dict(zip([0.0, 1.0], values, strict=True))

    def body(x):
        return np.vectorize(held.get)(x[0]) + off * (np.ndim(x[0]) > 0) * (np.asarray(x[0]) == 1.0)

    read = bind(body)
    x = (np.array([0.0, 1.0, 0.0, 1.0]),)
    if same:
        read(x=x)
    else:
        with pytest.raises(ReadsDisagreeError, match="door"):
            read(x=x)


# --------------------------------------------------------------------------------------------------- a function traced by jax


def test_a_traced_read_stands_on_a_comparison_made_before():
    """A tracer holds no value to compare."""
    jax = pytest.importorskip("jax")
    read = bind(lambda x: x[0] ** 2)
    traced = jax.jit(lambda a: read(x=(a,)))
    with pytest.raises(TypeError):
        traced(ELEVEN)
    read(x=(ELEVEN,))
    np.testing.assert_allclose(traced(ELEVEN), ELEVEN**2, rtol=1e-6)
