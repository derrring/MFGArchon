"""
Type protocols for callable signatures in MFGarchon.

This module defines Protocol classes for callable objects used throughout the framework,
enabling precise type checking and better IDE support.

Usage:
    from mfgarchon.types.callable_protocols import DriftFieldCallable, DiffusionFieldCallable

    def solve_fp_system(
        self,
        drift_field: np.ndarray | DriftFieldCallable | None = None,
        volatility: float | np.ndarray | DiffusionFieldCallable | None = None,
    ) -> np.ndarray:
        ...
"""

from __future__ import annotations

import functools
import inspect
import os
import types
import weakref
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from mfgarchon.types.held import _RefusesWritesOnceBuilt, fill_cache

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence


@dataclass(frozen=True)
class Slots:
    """What one kind of user callable may read. A callable is read by the names it declares (#2875), so ``order`` says
    which names there are, and the order the operator family's methods keep them in (`refuse_methods_out_of_order`).
    ``required`` are slots it must declare to be read at all: a raw Hamiltonian reads ``p``, and may read nothing else.

    What the slots beside ``x`` hold is stated, and `BoundCallable.check_on` reads the statement. ``fields`` hold a field
    over the points ``x`` holds, such as the density: a body may read one whole, ``np.max(m)``, so a point read gets it
    whole too. ``per_point`` hold one value per point, in step with ``x``: a point read gets that point's. Any other slot
    is one value for the whole call, such as ``t``. ``measures`` are those whose value is a measure, which each read takes
    whole, as it does a field.

    What a body may return is stated too. An array with an entry per point, or a constant, at every door. ``fixed_return``
    says this door also reads one array that holds for every point, such as a noise matrix. And a point read returning an
    array with the batch's shape holds its entry there only at a door with ``fields``, since a body reads a field whole.
    """

    order: tuple[str, ...]
    required: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    per_point: tuple[str, ...] = ()
    fixed_return: bool = False
    measures: tuple[str, ...] = ()


# What each user callable the library invokes may read: time, then space, then the u-derivative family, then the
# measure, then further parameters (#2375 ruling 8). These are the one statement of it. `DualLagrangian` and the
# validators' reading of a family's method call a callable by name with no binding, and read `refuse_overridden`
# (#2869).
POTENTIAL_SLOTS = Slots(("t", "x"))
# A density term reads the own density, and every population's if it declares `cross_density` (#2335).
DENSITY_SLOTS = Slots(("m", "cross_density"))
# `u_terminal` / `m_initial`: read at T and at 0 when they declare time (#2431).
CONDITION_SLOTS = Slots(("t", "x"))
BOUNDARY_VALUE_SLOTS = Slots(("t", "x"))
SOURCE_TERM_SLOTS = Slots(("t", "x", "v", "m"), fields=("v", "m"))
MEASURE_FIELD_SLOTS = Slots(("t", "x", "mu"), measures=("mu",))
COEFFICIENT_SLOTS = Slots(("t", "x", "m"), fields=("m",))
# A volatility or a diffusion may return one noise matrix for every point, read under `volatility_kind`.
VOLATILITY_SLOTS = Slots(("t", "x", "m"), fields=("m",), fixed_return=True)
HAMILTONIAN_SLOTS = Slots(("t", "x", "p", "m"), required=("p",), per_point=("p", "m"))
CONDITIONAL_HAMILTONIAN_SLOTS = Slots(("t", "x", "p", "m", "theta"), per_point=("p", "m"))
CONDITIONAL_TERMINAL_SLOTS = Slots(("x", "theta"))
# Howard's policy update reads the time index, not a time: its own slot (user ruling, 2026-11-04).
ALPHA_STAR_SLOTS = Slots(("t_idx", "x", "p", "m"), per_point=("p", "m"))
HOWARD_RUNNING_COST_SLOTS = Slots(("t_idx",))
CONTROL_LAGRANGIAN_SLOTS = Slots(("alpha",))
# A graph's node plays x; its adjacency stays with it (user ruling 2026-09-25).
NETWORK_HAMILTONIAN_SLOTS = Slots(("t", "node", "neighbors", "p", "m"))
NODE_POTENTIAL_SLOTS = Slots(("t", "node"))
NODE_INTERACTION_SLOTS = Slots(("t", "node", "m"))
# A graph node's boundary value, and a CUSTOM node's rule, which also reads the field it is applied to (#2296).
NODE_VALUE_SLOTS = Slots(("t", "node"))
NODE_RULE_SLOTS = Slots(("t", "node", "field"))
NODE_SELECTOR_SLOTS = Slots(("num_nodes",))
SOLVER_SOURCE_SLOTS = Slots(("t", "x"))
VARIATIONAL_LAGRANGIAN_SLOTS = Slots(("t", "x", "v", "m"), per_point=("v", "m"))
STATE_CONSTRAINT_SLOTS = Slots(("t", "x"))
VELOCITY_CONSTRAINT_SLOTS = Slots(("t", "x", "v"))
GRAPH_COUPLING_SLOTS = Slots(("t", "i", "j", "v_j", "m_j"))
# A region's signed distance or predicate, and an exact solution's fields, read what they name.
REGION_SLOTS = Slots(("x",))
EXACT_SOLUTION_SLOTS = Slots(("t", "x"))


def coordinate_tuple(points: Any, dimension: int, *, shape: tuple[int, ...] | None = None) -> tuple[Any, ...]:
    """``points`` in the form every user callable reads ``x``: one entry per coordinate, each a scalar or an array, with
    the coordinate axis first (user ruling, 2026-11-04). ``dimension`` is what tells ``(N,)`` apart, N points on a line or
    one point in N dimensions, so the door that holds the points states it. A tuple is taken as already in that form.
    ``shape``, where the door states one, is the shape each entry is given, such as the density's grid shape.
    """
    if isinstance(points, tuple):
        coordinates = points
    else:
        array = np.asarray(points, dtype=float)
        if dimension == 1:
            coordinates = (array[..., 0] if array.ndim >= 2 and array.shape[-1] == 1 else array,)
        elif array.ndim == 0 or array.shape[-1] != dimension:
            raise ValueError(f"points of shape {array.shape} hold no coordinate axis of length {dimension}")
        else:
            coordinates = tuple(np.moveaxis(array, -1, 0))
    if shape is None:
        return coordinates
    return tuple(np.reshape(entry, shape) for entry in coordinates)


class MovingPoints(tuple):
    """A coordinate tuple whose points change from one read to the next, so no read of them is recorded (#3033). Only
    `moving_points` makes one. A library closure that hands ``x`` on carries it, and a body the user wrote is handed a plain
    tuple."""

    __slots__ = ()


def moving_points(points: Any, dimension: int) -> MovingPoints:
    """``points`` as `coordinate_tuple` gives them, by a door whose points move between its reads, such as particles."""
    return MovingPoints(coordinate_tuple(points, dimension))


def grid_coordinates(axes: Sequence[Any]) -> tuple[Any, ...]:
    """The points of the tensor grid that ``axes``, one 1-D array of nodes per coordinate, span, in the form a body reads
    ``x``: one entry per coordinate, each of the grid's shape (``np.meshgrid`` with ``indexing="ij"``)."""
    return tuple(np.meshgrid(*axes, indexing="ij"))


def line_coordinates(x: Any) -> tuple[Any, ...]:
    """Points on a line, ``d = 1``: ``x`` a scalar for one point or an array of the points, as the one-entry coordinate
    tuple, the entry as it is, so an array library's own array (jax's, under ``jit``) stays one. A tuple is refused: it
    is in a form already, and the door that holds it states which."""
    if isinstance(x, tuple):
        raise TypeError(
            f"line_coordinates takes one coordinate, a scalar or an array, and was handed a tuple of {len(x)}"
        )
    return (x,)


def point_tuple(point: Any) -> tuple[Any, ...]:
    """One point in the form a body reads it, a tuple of scalars: ``point`` is a scalar or of shape ``(d,)``, ``d = 1``
    included, where `coordinate_tuple` would read ``(1,)`` as a batch of one point on a line. A door that holds one
    point hands it so, and a body reading ``x[0]`` gets a number."""
    return tuple(np.atleast_1d(np.asarray(point, dtype=float)))


def point_at(x: tuple[Any, ...], index: int) -> tuple[Any, ...]:
    """Point ``index`` of a batch in coordinate-tuple form, as a tuple of scalars. An entry that is already a scalar holds
    for every point."""
    return tuple(np.ravel(entry)[index] if np.ndim(entry) else entry for entry in x)


# What a refusal advises for a callable that cannot be bound by name. In words, never a lambda: one written from the slots
# passes a slot into a defaulted parameter (#2861).
_WRITE_A_FUNCTION = "a function named for the slots it reads that passes each argument to the parameter that reads it"


def _partial_levels(fn: Any) -> Iterator[functools.partial]:
    """Each ``functools.partial`` in ``fn``, outermost first. Python flattens a partial of a partial only when the inner one
    has no ``__dict__``, so one given an attribute stays a level of its own."""
    while isinstance(fn, functools.partial):
        yield fn
        fn = fn.func


def keeping_what_it_froze(fn: Any, advice: str) -> str:
    """``advice``, unless ``fn`` is a partial that froze by position. Told to name its parameters, ``partial(lambda a, b:
    100*b + a, 9.0)`` becomes ``partial(lambda t, x: 100*t + x, 9.0)``, accepted with the 9.0 moved from x to t (#2869)."""
    if any(level.args for level in _partial_levels(fn)):
        return f"Write {_WRITE_A_FUNCTION}, passing the frozen value by keyword"
    return advice


def frozen_by_keyword(fn: Any, names: Collection[str]) -> dict[str, Any]:
    """Those of ``names`` that a ``functools.partial`` in ``fn`` froze by keyword, with the value each call would see."""
    frozen: dict[str, Any] = {}
    for level in _partial_levels(fn):
        for keyword, value in level.keywords.items():
            if keyword in names:
                frozen.setdefault(keyword, value)
    return frozen


class FrozenSlotError(TypeError):
    """The refusal of a partial the library would override, naming what it froze in ``frozen``."""

    def __init__(self, message: str, frozen: list[str]) -> None:
        super().__init__(message)
        self.frozen = frozen


def refuse_overridden(fn: Any, passes: Collection[str], *, role: str) -> None:
    """Refuse ``fn``, about to be called by name with ``passes``, if that would override what a partial froze (#2869)."""
    frozen = list(frozen_by_keyword(fn, passes))
    if frozen:
        raise FrozenSlotError(
            f"{role} {getattr(fn, '__qualname__', fn)!r} is a functools.partial that freezes {', '.join(frozen)} by keyword: "
            f"called by name, it is passed that slot, so the frozen value would be overridden. Write "
            f"{_WRITE_A_FUNCTION}, passing the frozen value by keyword (#2869).",
            frozen,
        )


def _as_written(fn: Any) -> Any:
    """``fn`` rebuilt from its own code and the partials over it. ``inspect.signature`` follows ``__wrapped__`` and reads
    ``__signature__`` at face value, so a wrapper can show names it does not take (#2871)."""
    if isinstance(fn, functools.partial):
        return functools.partial(_as_written(fn.func), *fn.args, **fn.keywords)
    rebuilt = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    rebuilt.__kwdefaults__ = fn.__kwdefaults__
    return rebuilt


def bind_user_callable(fn: Callable[..., Any], slots: Slots, *, role: str) -> BoundCallable:
    """Bind a user-supplied callable to its slots, once, when the library accepts it (#2875).

    The result is invoked with every slot by keyword, ``bound(x=..., t=...)``, and passes the user's function the slots
    it names. It is a function the user writes, a ``def`` or a ``lambda``, or a ``functools.partial`` of one (user ruling,
    2026-10-11): another callable's parameter names were not written against the slots.

    Refused here, rather than failing or computing at the first call: any other callable, a positional-only parameter, a
    ``*args`` or ``**kwargs`` parameter, which nothing reaches, a parameter with no default named for no slot, a function
    that names no slot or leaves out a required one, and a partial that froze a slot by keyword, which the slot passed by
    name would override. A parameter named for no slot with a default keeps its default.
    """
    name = getattr(fn, "__qualname__", fn)
    target = fn
    while isinstance(target, functools.partial):
        target = target.func
    if not inspect.isfunction(target):
        raise TypeError(
            f"{role} {name!r} is of type {type(fn).__name__}, not a plain def or lambda: a {role} is read by the parameter "
            f"names it declares, and a def that a decorator turned into another object (functools.cache, lru_cache, "
            f"numba.njit) counts as another callable. Wrap it in {_WRITE_A_FUNCTION} (#2875)."
        )
    try:
        declared = list(inspect.signature(_as_written(fn)).parameters.values())
    except (TypeError, ValueError) as unreadable:
        raise TypeError(f"{role} {name!r} has no signature that can be read: {unreadable}") from None
    takes = ", ".join(str(p) for p in declared)
    kinds = inspect.Parameter
    if any(p.kind is kinds.POSITIONAL_ONLY for p in declared):
        raise TypeError(
            f"{role} {name!r} takes ({takes}), with positional-only parameters, so it cannot be called by name. Wrap it in "
            f"{_WRITE_A_FUNCTION} (#2875)."
        )
    if any(p.kind in (kinds.VAR_POSITIONAL, kinds.VAR_KEYWORD) for p in declared):
        advice = keeping_what_it_froze(fn, f"Name each one it reads from ({', '.join(slots.order)})")
        raise TypeError(
            f"{role} {name!r} takes ({takes}): called by name, it is passed only the slots it names, so nothing reaches a "
            f"starred parameter. {advice} (#2875)."
        )
    unnamed = [p.name for p in declared if p.default is kinds.empty and p.name not in slots.order]
    if unnamed:
        raise TypeError(
            f"{role} {name!r} takes ({takes}): {', '.join(unnamed)} has no default and names no slot of "
            f"({', '.join(slots.order)}). {keeping_what_it_froze(fn, 'Name each parameter after what it reads')} (#2875)."
        )
    named = tuple(p.name for p in declared if p.name in slots.order)
    missing = [slot for slot in slots.required if slot not in named]
    if missing or not named:
        needs = ", ".join(missing) if missing else f"one of {', '.join(slots.order)}"
        raise TypeError(
            f"{role} {name!r} takes ({takes}), which does not name {needs}. {keeping_what_it_froze(fn, 'Name it')} (#2875)."
        )
    refuse_overridden(fn, named, role=role)
    return BoundCallable(fn, named, role, slots=slots)


def _out_of_order(names: Sequence[str], slots: Slots) -> bool:
    """Whether a method's positional parameter ``names`` break ``slots``' order: a time parameter anywhere but at the
    ``t`` slot's position, or slot-named parameters out of slot order."""
    ranked = [slots.order.index(name) for name in names if name in slots.order]
    t_at = slots.order.index("t") if "t" in slots.order else None
    return any(name == "t" and i != t_at for i, name in enumerate(names)) or ranked != sorted(ranked)


def refuse_methods_out_of_order(cls: type, table: Mapping[str, Slots | None]) -> None:
    """Refuse, at class creation, a method ``cls`` defines under a name in ``table`` whose
    parameters break that name's slot order (#2375 ruling 8).

    The library calls these methods by keyword, so an out-of-order definition would compute
    correctly from the library and wrongly for anyone calling it positionally. A ``None`` entry
    leaves that name unchecked, for a subclass whose method of the same name is another API.
    """
    for name, slots in table.items():
        if slots is None:  # a subclass whose method of that name has another signature
            continue
        member = cls.__dict__.get(name)
        fn = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
        if not callable(fn):
            continue
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            continue
        kinds = inspect.Parameter
        names = [p.name for p in params if p.kind in (kinds.POSITIONAL_ONLY, kinds.POSITIONAL_OR_KEYWORD)]
        if not isinstance(member, staticmethod) and names:
            names = names[1:]  # self, or cls
        if _out_of_order(names, slots):
            raise TypeError(
                f"{cls.__qualname__}.{name} takes ({', '.join(names)}), which is out of order. Since #2378 phase 5 "
                f"(#2375 ruling 8) it takes ({', '.join(slots.order)}){', time first' if 't' in slots.order else ''}: "
                f"reorder the parameters, and call the method by keyword."
            )


@dataclass(eq=False)
class ComparedPoints:
    """One set of points at which a body's reads have been compared and agreed: a copy of the coordinates, and the times at
    which they were, each as its bytes, or None for a body that reads no time."""

    #: The coordinates, copied at a solve from what the body read: a listed cache, which a problem's build does not hold
    #: (#3092)
    _listed_caches: ClassVar[frozenset[str]] = frozenset({"points"})

    points: tuple[NDArray, ...]
    sketch: tuple[Any, ...]
    times: set[bytes | None] = field(default_factory=set)


def _sketch(entries: Sequence[NDArray]) -> tuple[Any, ...]:
    """The shape and three values of each entry: two sets of points that differ in it are told apart without reading them."""
    return tuple((e.shape, e.item(0), e.item(e.size // 2), e.item(e.size - 1)) for e in entries)


# How many sets of points a body's record keeps. Beyond it the oldest is dropped, and compared again if it comes back.
_KEPT_SETS = 32


@dataclass
class CheckState(_RefusesWritesOnceBuilt):
    """What is kept of a body's comparisons, never the body itself: the slots it binds, and the points and times at which its
    batch and point reads have been compared and agreed. So what a body was accepted on stands for those reads and no others
    (#3033). A refusal is not kept: it raises, and a later read compares again. Every `BoundCallable` reads and writes one,
    kept with its binding, so a door holds no flag of its own (#2875)."""

    #: Written at a solve from what the body returned: listed caches, which a problem's build does not hold (#3092)
    _listed_caches: ClassVar[frozenset[str]] = frozenset({"passes", "compared"})

    passes: tuple[str, ...]
    compared: tuple[ComparedPoints, ...] = ()

    def at(self, entries: Sequence[NDArray]) -> ComparedPoints | None:
        """The record of these points, by their values and not their identity: an array can be written in place."""
        sketch = _sketch(entries)
        for kept in self.compared:
            if kept.sketch == sketch and all(np.array_equal(a, b) for a, b in zip(kept.points, entries, strict=True)):
                return kept
        return None

    def record(self, entries: Sequence[NDArray]) -> ComparedPoints:
        kept = ComparedPoints(tuple(entry.copy() for entry in entries), _sketch(entries))
        fill_cache(self, "compared", (*self.compared, kept)[-_KEPT_SETS:])
        return kept


# How each source callable is bound -- the rule and the slots, never the callable itself -- keyed by
# the callable's identity, with a weak reference that drops the entry when the callable dies. Not by
# the callable: the couplers build a fresh closure per Picard iteration that captures that
# iteration's arrays, and holding it kept every one alive (#2406 review, round 2). Not by equality
# either: two different callables that compare equal would share one plan (round 3).
_SOURCE_PLANS: dict[tuple[int, Slots], tuple[weakref.ref, CheckState]] = {}


def _remembered(fn: Callable[..., Any], slots: Slots, role: str) -> BoundCallable:
    """``fn`` bound to ``slots``, sharing the state kept under ``(id(fn), slots)`` while ``fn`` lives, so a door that binds
    per read or per solve compares a body once at each set of points and each time. Per callable and not on a
    bound object, which held here would keep the callable alive, so a loop inspects the signature once (#2406 review: +7.5%
    on a small FP solve). Whatever `bind_user_callable` accepts, a function or a partial of one, can be weakly referenced."""
    key = (id(fn), slots)
    entry = _SOURCE_PLANS.get(key)
    if entry is None or entry[0]() is not fn:
        bound = bind_user_callable(fn, slots, role=role)
        entry = (weakref.ref(fn, functools.partial(_forget_source, key)), bound.state)
        _SOURCE_PLANS[key] = entry
    state = entry[1]
    return BoundCallable(fn, state.passes, role, slots=slots, state=state)


def evaluate_solver_source(source_term: Callable[..., Any], *, t: Any, x: Any, dimension: int) -> Any:
    """A solver's ``source_term`` at ``(t, x)``: the one place a solver evaluates the source it was handed (#2875).

    A closure the library composed is called with the solver's own ``x``, since it is not a user input: what it wraps reads
    its own door, and it is not checked, so the fresh one a coupler builds per Picard iteration adds no calls. Anything else
    reads ``x`` as a coordinate tuple. A constant holds at every point, so every solver gets one value per point.
    """
    if _defined_by_the_library(source_term):
        result = source_term(t, x)
    else:
        result = _remembered(source_term, SOLVER_SOURCE_SLOTS, "source_term")(t=t, x=coordinate_tuple(x, dimension))
    if np.size(result) == 1:
        entries = coordinate_tuple(x, dimension)
        return np.full(np.broadcast_shapes(*(np.shape(entry) for entry in entries)), float(np.ravel(result)[0]))
    return result


def read_region(
    region: Callable[..., Any], points: Any, *, role: str = "region", one_point: bool = False, moving: bool = False
) -> Any:
    """A region's signed distance or predicate: the one place a door reads one (#2875). A function the user wrote reads
    ``x`` as a coordinate tuple. The library's own region classes are not user callables, and take the points as they are.

    ``points`` is one point of shape ``(d,)`` where the caller reads one and says so with ``one_point``, and otherwise
    points of shape ``(..., d)``, the last axis the coordinates. A 1-D array is refused there by name: it does not say
    whether it is N points on a line or one point in N dimensions. ``moving`` is said by a caller that reads other points
    each time (`moving_points`)."""
    if _defined_by_the_library(region):
        return region(points)
    points = np.asarray(points, dtype=float)
    bound = _remembered(region, REGION_SLOTS, role)
    if one_point:
        if points.ndim > 1:
            raise ValueError(f"read_region was told {role} is read at one point and handed shape {points.shape}")
        return bound(x=point_tuple(points))
    if points.ndim < 2:
        raise ValueError(
            f"{role} {getattr(region, '__qualname__', region)!r} is read at points of shape (N, d), one row per point, "
            f"and was handed an array of shape {points.shape}, which does not say whether it is N points on a line or "
            f"one point in N dimensions: pass points.reshape(-1, 1) for points on a line, or points.reshape(1, -1) "
            f"for one point (#2875)."
        )
    result = bound(x=(moving_points if moving else coordinate_tuple)(points, points.shape[-1]))
    if np.size(result) == 1 and points.ndim > 1:  # a constant holds at every point
        return np.full(points.shape[:-1], np.ravel(result)[0])
    return result


def _forget_source(key: tuple[int, Slots], dead: weakref.ref) -> None:
    entry = _SOURCE_PLANS.get(key)
    if entry is not None and entry[0] is dead:
        del _SOURCE_PLANS[key]


def _defined_by_the_library(fn: Any) -> bool:
    """Whether ``fn`` is a closure the library composed. It is not a user input: what it wraps has its own door, and the
    couplers build one per Picard iteration (#2875). The test is the module that defined it."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return (getattr(fn, "__module__", None) or "").partition(".")[0] == "mfgarchon"


# What a body raises when it cannot read what it is handed: float() of an array (TypeError), the truth of an array or a
# refused shape (ValueError), indexing past a point's components (IndexError), an array's attribute asked of the tuple,
# such as x.shape (AttributeError), or a key looked up in it (KeyError). Anything else propagates as it is.
_UNREADABLE = (TypeError, ValueError, IndexError, ArithmeticError, AttributeError, KeyError)


class CallableRefusedError(Exception):
    """A refusal the library makes of a callable it was handed (#3052). It derives from neither ``ValueError`` nor
    any error a guard for a value that could not be computed takes, so no such guard takes it. A clause that names it
    or a subtype, or takes ``Exception``, still can:
    ``tests/unit/test_core/test_a_refusal_of_a_callable_has_one_owner_3052.py`` lists the one #3052's rule allows, and
    those its later stages remove, as its plan v3 drew them."""


class ReadsDisagreeError(CallableRefusedError):
    """A body read a batch and its points differently: true of the body on any batch, so it is raised wherever the
    comparison is made, a construction probe included (#2875, #3052)."""


class NoEntryPerPointError(ReadsDisagreeError):
    """A return with no entry per point of the batch it was handed, which a door with a field may return on another
    batch: a probe on a batch the library chose and the solve does not hand skips it, and the solve's read of its own
    batch decides (#3052)."""


# The diagnostic of #3047: past `BoundCallable.check_on`'s returns for one point, an empty batch, a jax tracer and a
# closure the library wrote, a batch is compared at every row, with no samples, no re-reads and the record not consulted.
# Read from the environment at each call, so a worker process the library starts, which imports this module afresh, reads
# it as the program does.
_COMPARE_EVERY_READ = "MFGARCHON_COMPARE_EVERY_READ"


def _compare_every_read() -> bool:
    """Whether the diagnostic is on: ``MFGARCHON_COMPARE_EVERY_READ`` set to ``1``. Unset or ``0`` leaves it off, and any
    other value raises. `BoundCallable.check_on` reads it past its returns for one point, an empty batch, a jax tracer
    and a closure the library wrote."""
    value = os.environ.get(_COMPARE_EVERY_READ)
    if value is None or value == "0":
        return False
    if value == "1":
        return True
    raise ValueError(
        f"{_COMPARE_EVERY_READ}={value!r} is neither 1 nor 0: set it to 1 for the diagnostic, or to 0 or unset for the "
        "default comparisons; docs/user/CONVENTIONS.md § A body must read a batch and a point the same, What is "
        "compared, states what each compares."
    )


@dataclass(frozen=True)
class Margin:
    """How far apart two reads of one value may be: ``relative`` of it, plus ``of_the_largest`` of the largest finite value
    among the rows compared, or 1e-12 where that is more."""

    relative: float
    of_the_largest: float


# One door against its method, at one point: the same numbers, so a difference past round-off is another formula (#2901).
MARGIN_AT_A_POINT = Margin(relative=1e-10, of_the_largest=1e-12)
# A batch against its rows, or against itself with other rows moved. A batch runs other instructions than one row does, a
# BLAS product or a sum in another order, and the round-off grows with what is summed: the weights of a cubic
# `RBFInterpolator` on 300 noisy points of a line reach 5.7e10 times its largest value (#3033).
MARGIN_ON_A_BATCH = Margin(relative=1e-8, of_the_largest=1e-10)


def _refuse_unless_equal(
    together: NDArray,
    alone: NDArray,
    described: str,
    guidance: str,
    *,
    margin: Margin,
    first: str = "together",
    second: str = "one at a time",
    atol: NDArray | None = None,
    points: NDArray | None = None,
) -> None:
    """Refuse two reads that differ: ``together`` and ``alone``, one row each per point, or one row, named in the refusal by
    ``first`` and ``second``. NaN only matches NaN, and the margin is scaled by the finite values alone, so one infinite
    value cannot make the comparison vacuous (#2479). ``atol`` replaces the absolute part of ``margin`` where a read carries
    noise of its own, one entry per row (#2901). The refusal states how many rows differ, by how much at most beside what is
    allowed there, or, where a value furthest apart is not finite in a read, that it is not, or, where two finite values
    are further apart than the largest float, that they are; and the three furthest apart, at their ``points``, one row
    each, where the caller gives them."""
    alone = np.atleast_2d(alone)
    if together.size != alone.size:
        raise ReadsDisagreeError(
            f"{described}, reads differently {first} ({together.size} values) and {second} ({alone.size}). {guidance}"
        )
    together = together.reshape(alone.shape)
    finite = np.abs(alone[np.isfinite(alone)])
    absolute = max(1e-12, margin.of_the_largest * float(finite.max(initial=0.0))) if atol is None else atol
    with np.errstate(over="ignore"):  # two finite values further apart than the largest float
        same = np.isclose(together, alone, rtol=margin.relative, atol=absolute, equal_nan=True)
    if same.all():
        return
    with np.errstate(invalid="ignore", over="ignore"):  # inf - inf; two finite values past the largest float apart
        apart = np.where(same, 0.0, np.nan_to_num(np.abs(together - alone), nan=np.inf, posinf=np.inf))
    differ = np.flatnonzero(~same.all(axis=1))
    worst = differ[np.argsort(-apart[differ].max(axis=1), kind="stable")]
    entry = (worst[0], int(np.argmax(apart[worst[0]])))
    if np.isfinite(together[entry]) and np.isfinite(alone[entry]):
        allowed = np.broadcast_to(absolute + margin.relative * np.abs(alone), alone.shape)[entry]
        gap = f"up to {apart[entry]:.3g}" if np.isfinite(apart[entry]) else f"more than {np.finfo(float).max:.3g}"
        how_far = f"by {gap} where {allowed:.3g} is allowed"
    else:
        how_far = "at a value not finite in at least one of the two reads"
    shown = "; ".join(
        f"{np.squeeze(together[i])} and {np.squeeze(alone[i])} at {f'row {i}' if points is None else f'x={tuple(points[i].tolist())}'}"
        for i in worst[:3]
    )
    raise ReadsDisagreeError(
        f"{described}, reads differently {first} and {second} at {differ.size} of {len(alone)} rows compared, "
        f"{how_far}: {shown}. {guidance}"
    )


def _sample_count(dimension: int) -> int:
    """How many points to compare: never one, which reads the same in either form, and never ``d``, where a coordinate
    axis passes as a batch."""
    return 4 if dimension == 3 else 3


def _golden_multiples(count: int, turn: float) -> NDArray:
    """The golden ratio's first ``count`` multiples in [0, 1), started at ``turn``."""
    return np.mod((np.arange(count) + 1) * 0.6180339887498949 + turn, 1.0)


def spread_samples(count: int, samples: int, turn: float = 0.0) -> NDArray:
    """Which of ``count`` points to compare. Not the ends and the middle: on a uniform grid a term such as sin(2 pi x) is
    the same at all three, so a body that misread x would read the same both ways. The golden ratio's multiples fall on
    no such symmetry."""
    return np.floor(_golden_multiples(samples, turn) * count).astype(int)


def _turn(time: bytes | None) -> float:
    """Where a comparison's samples and its split start, in [0, 1), from the value of the time alone: a later time compares
    other rows, and two solves of one problem compare the same ones (#3033). 0 at a door with no time."""
    return 0.0 if time is None else zlib.crc32(time) / 2.0**32


def _entry_at(
    result: NDArray, batch_shape: tuple[int, ...], own: tuple[int, ...], index: tuple[int, ...], slots: Slots
) -> NDArray | None:
    """A read's value at ``index``, by the form it returned: a scalar holds at every point, a result with the batch's shape
    leading holds its entry there at a door with a field, and a result of one point's own shape ``own`` holds as it is.
    Anything else has no entry to compare, which is None."""
    if result.ndim == 0 or result.size == 1:
        return result.reshape(-1)
    if slots.fields and result.shape[: len(batch_shape)] == batch_shape:
        return np.ravel(result[index])
    if result.shape == own:
        return np.ravel(result)
    return None


def _copies(values: Mapping[str, Any]) -> dict[str, Any]:
    """``values`` with every array copied, the coordinates in ``x`` too, as the type it was handed, so a body that writes into
    one is read on what the door handed it each time, and one that reads a masked array's mask still finds it."""

    def copied(value: Any) -> Any:
        return value.copy() if isinstance(value, np.ndarray) else value

    return {slot: tuple(map(copied, value)) if slot == "x" else copied(value) for slot, value in values.items()}


def _coordinates_last(result: NDArray, shape: tuple[int, ...], d: int) -> NDArray:
    """A read that returns one value per coordinate with the coordinate axis first, as FP-FDM's drift does, with it last."""
    if result.ndim == len(shape) + 1 and result.shape == (d, *shape):
        return np.moveaxis(result, 0, -1)
    return result


def _rows_of(entries: Sequence[NDArray], rows: NDArray) -> NDArray:
    """The points ``rows`` of a batch, one row each, the coordinates last."""
    return np.stack([np.ravel(entry)[rows] for entry in entries], axis=-1)


# How many parts the re-reads take a batch's rows in. Two cover every row. In two, a batch whose extreme is tied between
# them reads the same each time; at later reads the turn puts the tie elsewhere. A body that takes a whole field has one
# first read of its points and no row alone, so it gets eight there (#3033).
_PARTS, _PARTS_OF_A_FIELDS_FIRST_READ = 2, 8


def _compare_reads(
    read: Callable[..., Any],
    values: Mapping[str, Any],
    slots: Slots,
    name: str,
    guidance: str,
    *,
    every_row: bool,
    parts: int = _PARTS,
    turn: float = 0.0,
) -> None:
    """Compare a body's read of the batch ``values`` holds with its read of those points one at a time (#2875): of every
    point with ``every_row``, and otherwise of a few, spread across the batch, and then every row against the batch with
    other rows moved (`_compare_with_others_moved`, #3033).

    A point read gets one point's ``x`` and each ``per_point`` slot's value there, and every other slot as the batch read
    gets it: so a body may read a field whole. A batch too small to compare, of fewer than two points or of exactly ``d``,
    is cycled to a count that is neither and holds each point, ``x`` and the slots stated to run with it together.

    A return that does not lead with the batch's shape is refused, unless ``slots`` states that this door reads one, and
    then every point's read must return that array too: a constant noise matrix does, and a body that read a coordinate
    axis as points does not.
    """
    entries = [np.asarray(entry, dtype=float) for entry in np.broadcast_arrays(*values["x"])]
    shape = entries[0].shape
    d = len(entries)
    samples = _sample_count(d)
    count = int(np.prod(shape))
    batch = dict(values)
    if count < 2 or count == d:
        cycled = np.resize(np.arange(count), max(samples, count + 1))
        entries = [np.ravel(entry)[cycled] for entry in entries]
        for slot in (*slots.fields, *slots.per_point):
            if np.ndim(batch.get(slot)) > 0:
                batch[slot] = (
                    np.asarray(batch[slot])[cycled] if slot in slots.per_point else np.ravel(batch[slot])[cycled]
                )
        shape = entries[0].shape
        count = cycled.size
    batch["x"] = tuple(entries)
    described = f"{name}, on a batch of {count} points"
    try:
        # Copies, since a body may write into x or into a field it is handed, and the door reads it once more.
        together = np.asarray(read(**_copies(batch)), dtype=float)
    except _UNREADABLE as e:
        raise ValueError(f"{described}, raised {type(e).__name__}: {e}. {guidance}") from e
    together = _coordinates_last(together, shape, d)
    fixed = together.ndim > 0 and together.size != 1 and together.shape[: len(shape)] != shape
    if fixed and not slots.fixed_return:
        raise NoEntryPerPointError(
            f"{described}: a return of shape {together.shape} has no entry per point. {guidance}"
        )
    rows_together, rows_alone = [], []
    picked = np.arange(count) if every_row else spread_samples(count, samples, turn)
    for flat in picked:
        index = tuple(int(i) for i in np.unravel_index(int(flat), shape))
        point = dict(batch)
        point["x"] = tuple(entry[index] for entry in entries)
        for slot in slots.per_point:
            if np.ndim(batch.get(slot)) > 0:
                point[slot] = np.asarray(batch[slot])[index]
        try:
            alone = np.asarray(read(**_copies(point)), dtype=float)
        except _UNREADABLE as e:
            raise ValueError(f"{described}, one point at a time, raised {type(e).__name__}: {e}. {guidance}") from e
        alone = _coordinates_last(alone, shape, d)  # as a batch read may return it
        if fixed and alone.shape != together.shape:
            raise NoEntryPerPointError(
                f"{described}: a return of shape {together.shape} has no entry per point. {guidance}"
            )
        own = together.shape if fixed else together.shape[len(shape) :]
        entry = np.ravel(alone) if fixed else _entry_at(alone, shape, own, index, slots)
        if entry is None:
            raise NoEntryPerPointError(
                f"{described}: one point's read returned shape {alone.shape}, which has no entry per point to compare "
                f"with a batch's {together.shape}. {guidance}"
            )
        rows_alone.append(entry)
        rows_together.append(np.ravel(together) if fixed or together.size == 1 else np.ravel(together[index]))
    sizes = sorted({row.size for row in (*rows_together, *rows_alone)})
    width = sizes[-1]
    if not set(sizes) <= {1, width}:
        raise ReadsDisagreeError(
            f"{described}, reads differently together and one at a time: rows of {sizes} values, where each row is "
            f"one value or {width}. {guidance}"
        )
    _refuse_unless_equal(
        np.vstack([np.broadcast_to(row, (width,)) for row in rows_together]),
        np.vstack([np.broadcast_to(row, (width,)) for row in rows_alone]),
        described,
        guidance,
        margin=MARGIN_ON_A_BATCH,
        points=_rows_of(entries, picked),
    )
    if not every_row:
        _compare_with_others_moved(read, batch, together, fixed, slots, described, guidance, parts, turn)


def _compare_with_others_moved(
    read: Callable[..., Any],
    batch: Mapping[str, Any],
    together: NDArray,
    fixed: bool,
    slots: Slots,
    described: str,
    guidance: str,
    parts: int,
    turn: float,
) -> None:
    """Compare every row of ``together``, a body's read of ``batch``, in ``parts`` further reads of a batch of that shape
    (#3033). Each keeps one part of the rows and puts every other row at one of the points kept, with its ``per_point``
    values, and hands a field whole. A kept row that reads its own point reads the same; one that reads the rest of its
    batch changes with it, unless what it reads there is tied between the parts, such as an extreme at two points."""
    entries = batch["x"]
    shape, count = entries[0].shape, entries[0].size
    rows = np.arange(count)
    part = np.floor(_golden_multiples(count, turn) * parts).astype(int)
    for number in range(parts):
        kept = rows[part == number]
        if kept.size == 0:
            continue
        source = np.where(part == number, rows, kept[spread_samples(kept.size, 1)[0]])
        moved = dict(batch)
        moved["x"] = tuple(np.ravel(entry)[source].reshape(shape) for entry in entries)
        for slot in slots.per_point:
            if np.ndim(batch.get(slot)) > 0:
                own = np.asarray(batch[slot])
                moved[slot] = own.reshape(count, *own.shape[len(shape) :])[source].reshape(own.shape)
        others = f"{described}, with other points moved"
        try:
            again = np.asarray(read(**_copies(moved)), dtype=float)
        except _UNREADABLE as e:
            raise ValueError(f"{others}, raised {type(e).__name__}: {e}. {guidance}") from e
        again = _coordinates_last(again, shape, len(entries))
        if again.shape != together.shape:
            raise ReadsDisagreeError(
                f"{others}, returned shape {again.shape}, and {together.shape} as handed. {guidance}"
            )
        whole = fixed or together.size == 1  # one value, or one array, for every point
        _refuse_unless_equal(
            np.ravel(again) if whole else again.reshape(count, -1)[kept],
            np.ravel(together) if whole else together.reshape(count, -1)[kept],
            described,
            guidance,
            margin=MARGIN_ON_A_BATCH,
            first="with other points moved",
            second="as handed",
            points=None if whole else _rows_of(entries, kept),
        )


class BoundCallable(_RefusesWritesOnceBuilt):
    """A user callable and the slots it reads, by name, and where the library has compared its batch and point reads. A
    class, not a closure, so an object holding one still pickles. Its sixth slot holds the mark of a problem that holds
    it (#3092)."""

    __slots__ = ("_writes_refused", "fn", "passes", "role", "slots", "state")

    def __init__(
        self,
        fn: Callable[..., Any],
        passes: tuple[str, ...],
        role: str = "callable",
        *,
        slots: Slots | None = None,
        state: CheckState | None = None,
    ):
        self.fn = fn
        self.passes = passes
        self.role = role
        self.slots = Slots(passes) if slots is None else slots
        self.state = CheckState(passes) if state is None else state

    def _read(self, **values: Any) -> Any:
        if isinstance(values.get("x"), MovingPoints) and not _defined_by_the_library(self.fn):
            values["x"] = tuple(values["x"])
        return self.fn(**{slot: values[slot] for slot in self.passes})

    def check_on(self, values: Mapping[str, Any]) -> None:
        """Compare this body's batch and point reads on what ``values`` holds, unless they agreed there before (#2875, #3033). A
        door with samples when it accepts the callable calls this there; any other is compared in `__call__`.

        - A point, an empty batch, or a closure the library wrote has nothing to compare.
        - Points that stay: at their first read, every row against its point read alone. At a later time, for a body that
          reads the time, the samples and the re-reads of `_compare_reads`. So at the first read too, in more parts, for a
          body that takes a field or a measure whole, where each row alone would cost a read of all of it.
        - `MovingPoints`: the samples and the re-reads, at each batch, and no record.
        - With ``MFGARCHON_COMPARE_EVERY_READ=1`` (`_compare_every_read`), a batch past those returns and a jax tracer's
          at every row, whatever the record holds: the diagnostic of #3047, which docs/user/CONVENTIONS.md § A body must
          read a batch and a point the same, *What is compared*, states.

        A difference is refused as `ReadsDisagreeError`, a return with no entry per point of the batch as its subtype
        `NoEntryPerPointError`, and one of `_UNREADABLE`'s raises as a ``ValueError`` holding it (#3052). A refusal is
        not remembered: a later read compares again.
        """
        x = values["x"]
        if all(np.ndim(entry) == 0 for entry in x) or _defined_by_the_library(self.fn):
            return
        # The turn is the door's time; the record keeps the time the body reads, `t` or `t_idx`.
        clock = next((slot for slot in ("t", "t_idx") if values.get(slot) is not None), None)
        reads = next((slot for slot in ("t", "t_idx") if slot in self.passes and values.get(slot) is not None), None)
        try:
            entries = [np.asarray(entry, dtype=float) for entry in x]
            time = None if clock is None else np.asarray(values[clock], dtype=float).tobytes()
            read_at = None if reads is None else np.asarray(values[reads], dtype=float).tobytes()
        except TypeError:
            # A jax tracer holds no values to compare, and stands on what its door compared before tracing.
            if self.state.compared:
                return
            raise
        if any(entry.size == 0 for entry in entries):
            return
        every_row, parts, kept = False, _PARTS, None
        if not isinstance(x, MovingPoints):
            kept = self.state.at(entries)
        if _compare_every_read():
            every_row = True
        elif kept is None and not isinstance(x, MovingPoints):
            takes_it_whole = any(slot in self.passes for slot in (*self.slots.fields, *self.slots.measures))
            every_row, parts = not takes_it_whole, _PARTS_OF_A_FIELDS_FIRST_READ
        elif kept is not None and read_at in kept.times:
            return
        guidance = (
            "x is a tuple with one entry per coordinate, each a scalar or an array, and the library may hand either: "
            "write the body to read both the same way, such as x[0] for a coordinate and sum(xi**2 for xi in x) for a "
            "squared norm (#2875)."
        )
        name = f"{self.role} {getattr(self.fn, '__qualname__', self.fn)!r}"
        _compare_reads(
            self._read, values, self.slots, name, guidance, every_row=every_row, parts=parts, turn=_turn(time)
        )
        if not isinstance(x, MovingPoints):
            (kept or self.state.record(entries)).times.add(read_at)

    def __call__(self, **values: Any) -> Any:
        if "x" in values:
            if not isinstance(values["x"], tuple):
                raise TypeError(
                    f"the library handed {getattr(self.fn, '__qualname__', self.fn)!r} x as "
                    f"{type(values['x']).__name__}, and x is a coordinate tuple: this is a defect in the door that "
                    f"called it (#2875)."
                )
            self.check_on(values)
        return self._read(**values)

    def at_a_node(self, **values: Any) -> Any:
        """A read on a network, where ``x`` is a node, an `int` that the network geometry's ``node_x`` builds (#1472, the
        user's ruling of 2026-11-28). A node is neither a coordinate tuple nor a batch, so neither is checked here."""
        if "x" in values and (isinstance(values["x"], bool) or not isinstance(values["x"], int)):
            raise TypeError(
                f"the library handed {getattr(self.fn, '__qualname__', self.fn)!r} x as {type(values['x']).__name__}, "
                f"and on a network x is a node, an int: this is a defect in the door that called it (#1472)."
            )
        return self._read(**values)


def bound_attribute(owner: Any, attr: str, slots: Slots, *, role: str) -> BoundCallable:
    """``getattr(owner, attr)`` bound to ``slots``, cached on ``owner`` and keyed on the callable.

    Keyed on identity rather than bound once at construction, because the attribute can be
    replaced afterwards (a problem's soft wall is composed into a copy's ``_potential`` by
    ``derive_the_hamiltonian_and_lagrangian``), and a binding cached earlier would silently keep
    evaluating the old callable. The cache is written into ``owner.__dict__``, past an owner's
    write refusal (#3092): it is not a value the owner was given.
    """
    fn = getattr(owner, attr)
    key = f"_{attr.lstrip('_')}_binding"
    cached = owner.__dict__.get(key)
    if cached is None or cached.fn is not fn:
        cached = bind_user_callable(fn, slots, role=role)
        owner.__dict__[key] = cached
    return cached


@runtime_checkable
class DriftFieldCallable(Protocol):
    """
    Protocol for callable drift field α(t, x, m).

    A drift field specifies the velocity field for Fokker-Planck evolution:
        ∂m/∂t + ∇·(α m) = (σ²/2) Δm

    Signature:
        α(t, x, m) -> drift vector

    Args:
        t: Current time (float)
        x: Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        m: Density field (ndarray)

    Returns:
        Drift vector (ndarray of shape (d,) or (N, d))

    Examples:
        >>> # Constant wind
        >>> def wind_drift(t: float, x: tuple, m: np.ndarray) -> np.ndarray:
        ...     return np.stack([np.full_like(x[0], 1.0), np.full_like(x[0], 0.5)])

        >>> # State-dependent drift
        >>> def density_drift(t: float, x: tuple, m: np.ndarray) -> np.ndarray:
        ...     return -grad(m) / (m + 1e-10)  # Diffusion approximation

        >>> # Optimal control drift (MFG)
        >>> def control_drift(t: float, x: tuple, m: np.ndarray) -> np.ndarray:
        ...     return -grad_U / sigma_sq
    """

    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        m: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """Evaluate drift field at (t, x, m)."""
        ...


@runtime_checkable
class DiffusionFieldCallable(Protocol):
    """
    Protocol for callable diffusion field σ(t, x, m).

    A diffusion field specifies spatially/temporally/state-varying diffusion coefficient, in Itô form (#2841):
        ∂m/∂t + ∇·(α m) = ∂ᵢ∂ⱼ(Dᵢⱼ m),   Δ((1/2) σ(t,x,m)² m) for an isotropic σ

    Signature:
        σ(t, x, m) -> diffusion coefficient(s)

    Args:
        t: Current time (float)
        x: Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        m: Density field (ndarray)

    Returns:
        - Scalar: an isotropic volatility σ (the diffusion is σ²/2)
        - Array of the density's shape: a spatially varying isotropic volatility σ(x); any other shape is refused
        - With volatility_kind="tensor", the callable is read per point and returns the (d, d) volatility matrix
          Σ(t, x, m), whose diffusion is ΣΣᵀ/2

    Examples:
        >>> # Spatially varying diffusion
        >>> def varying_diffusion(t: float, x: tuple, m: np.ndarray) -> np.ndarray:
        ...     return 0.1 + 0.05 * np.linalg.norm(x, axis=0)

        >>> # Density-dependent diffusion
        >>> def density_diffusion(t: float, x: tuple, m: np.ndarray) -> np.ndarray:
        ...     return 0.1 * (1 + m)  # Higher diffusion in dense regions

        >>> # Anisotropic diffusion: one noise matrix for every point, read under volatility_kind="tensor"
        >>> def anisotropic_diffusion(t: float, x: tuple, m: np.ndarray) -> np.ndarray:
        ...     return np.diag([0.1, 0.05])  # Different diffusion in x and y
    """

    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        m: NDArray[np.floating],
    ) -> float | NDArray[np.floating]:
        """Evaluate diffusion field at (t, x, m)."""
        ...


@runtime_checkable
class HamiltonianCallable(Protocol):
    """
    Protocol for the per-point Hamiltonian API, H(t, x, p, m) at one grid point.

    The Hamiltonian appears in the HJB equation:
        -∂u/∂t + H(x, m, ∇u, t) - (σ²/2) Δu = 0

    Signature:
        H(x_idx, m_at_x, derivs, **kwargs) -> float

    Args:
        x_idx: Grid index (int)
        m_at_x: Density at x (float)
        derivs: Derivatives in tuple notation:
                - 1D: {(0,): u, (1,): ∂u/∂x}
                - 2D: {(0,0): u, (1,0): ∂u/∂x, (0,1): ∂u/∂y}
        t_idx: Time index (optional, int)
        x_position: Actual spatial coordinate (optional, ndarray)
        current_time: Actual time value (optional, float)
        problem: Problem instance (optional)

    Returns:
        Hamiltonian value H(t, x, p, m)

    Examples:
        >>> # Quadratic Hamiltonian (LQ control)
        >>> def lq_hamiltonian(x_idx, m_at_x, derivs, **kwargs):
        ...     p = derivs[(1,)]
        ...     return 0.5 * p**2 - V[x_idx] - m_at_x**2

        >>> # Non-quadratic Hamiltonian
        >>> def custom_hamiltonian(x_idx, m_at_x, derivs, **kwargs):
        ...     p = derivs[(1,)]
        ...     return np.sqrt(1 + p**2) - np.log(1 + m_at_x)
    """

    def __call__(
        self,
        x_idx: int,
        m_at_x: float,
        derivs: dict[tuple[int, ...], float],
        t_idx: int | None = None,
        x_position: NDArray[np.floating] | None = None,
        current_time: float | None = None,
        problem: object | None = None,
    ) -> float:
        """Evaluate the Hamiltonian at one grid point."""
        ...


@runtime_checkable
class HamiltonianDerivativeCallable(Protocol):
    """
    Protocol for the per-point Hamiltonian derivative dH/dm, at one grid point.

    The derivative dH/dm appears in the Fokker-Planck coupling term:
        ∂m/∂t + ∇·(α m) = (σ²/2) Δm - ∇·(m ∇(dH/dm))

    Signature:
        dH/dm(x_idx, m_at_x, derivs, **kwargs) -> float

    Args:
        (Same as HamiltonianCallable)

    Returns:
        Derivative dH/dm at (t, x, p, m)

    Examples:
        >>> # For H = 0.5 p² - V - m²
        >>> def hamiltonian_dm(x_idx, m_at_x, derivs, **kwargs):
        ...     return -2 * m_at_x

        >>> # For H = 0.5 p² - V - log(m)
        >>> def hamiltonian_dm(x_idx, m_at_x, derivs, **kwargs):
        ...     return -1 / (m_at_x + 1e-10)
    """

    def __call__(
        self,
        x_idx: int,
        m_at_x: float,
        derivs: dict[tuple[int, ...], float],
        t_idx: int | None = None,
        x_position: NDArray[np.floating] | None = None,
        current_time: float | None = None,
        problem: object | None = None,
    ) -> float:
        """Evaluate dH/dm at one grid point."""
        ...


@runtime_checkable
class PotentialCallable(Protocol):
    """
    Protocol for potential function V(t, x) (#2375 ruling 8: time first).

    The potential appears in the running cost:
        Running cost = ∫ V(t, x) m(t, x) dx

    Signature:
        V(t, x) -> float

    Args:
        t: Time (float)
        x: Position, a coordinate tuple: one entry per coordinate, each a scalar or an array

    Returns:
        Potential value V(t, x)

    Examples:
        >>> # Time-independent potential
        >>> def quadratic_potential(x):
        ...     return 0.5 * sum(xi**2 for xi in x)

        >>> # Time-dependent potential
        >>> def moving_well(t, x):
        ...     center = np.sin(t)
        ...     return 0.5 * (x[0] - center)**2
    """

    def __call__(self, t: float, x: tuple[Any, ...]) -> float:
        """Evaluate potential at (t, x)."""
        ...


@runtime_checkable
class InitialDensityCallable(Protocol):
    """
    Protocol for initial density function m₀(x).

    Signature:
        m₀(x) -> density

    Args:
        x: Position, a coordinate tuple: one entry per coordinate, each a scalar or an array

    Returns:
        Initial density m₀(x) ≥ 0

    Examples:
        >>> # Gaussian density
        >>> def gaussian_initial(x):
        ...     return np.exp(-100 * (x[0] - 0.5)**2)

        >>> # Multi-modal density
        >>> def bimodal_initial(x):
        ...     return np.exp(-200 * (x[0] - 0.2)**2) + np.exp(-200 * (x[0] - 0.8)**2)
    """

    def __call__(self, x: tuple[Any, ...]) -> float:
        """Evaluate initial density at x."""
        ...


@runtime_checkable
class FinalValueCallable(Protocol):
    """
    Protocol for terminal value function u_T(x).

    The terminal condition for the HJB equation:
        u(T, x) = u_T(x)

    Signature:
        u_T(x) -> value

    Args:
        x: Position, a coordinate tuple: one entry per coordinate, each a scalar or an array

    Returns:
        Terminal value u_T(x)

    Examples:
        >>> # Quadratic terminal cost
        >>> def quadratic_terminal(x):
        ...     return 0.5 * (x[0] - 0.5)**2

        >>> # Indicator terminal cost
        >>> def indicator_terminal(x):
        ...     return np.where((x[0] >= 0.4) & (x[0] <= 0.6), 0.0, 1000.0)
    """

    def __call__(self, x: tuple[Any, ...]) -> float:
        """Evaluate terminal value at x."""
        ...


# Type aliases for convenience
CoefficientFieldType = float | NDArray[np.floating] | DriftFieldCallable | DiffusionFieldCallable | None
"""Type alias for coefficient fields (scalar | array | callable | None)."""
