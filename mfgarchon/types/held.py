"""The one refusal of a write to an object a built problem holds, and its mark (#3092).

`HeldList`, `HeldDict` and `HeldSet` are what a problem's build holds in place of each list, dict and set it meets:
each refuses every in-place change, and its copies are the plain type (`held_container`).

`_RefusesWritesOnceBuilt` refuses an attribute write or delete, private names and ``__dict__`` included, on an
instance that carries the mark `_WRITES_REFUSED`. Two places set it:

- the constructor of a class the library seals as it builds it (`_RefusesWritesOnceBuilt._seal`), on an instance of
  exactly that class;
- a problem's build and its load, which mark each object the problem holds whose class takes this mixin, a user's
  subclass included (`mfgarchon.core.build_walk`).

No clone carries the mark: ``__getstate__`` drops it, so ``pickle``, ``copy.copy`` and ``copy.deepcopy`` give an object
that accepts writes until a problem holds it. The mark is read and written past the class, through
``object.__getattribute__`` and ``object.__setattr__``, so it lives in the ``__dict__`` of a class that has one and in
the slot ``_writes_refused`` of a class that declares it.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

#: The mark: the attribute a marked instance holds, with the reason its writes are refused as its value.
_WRITES_REFUSED = "_writes_refused"
#: The mark's value on an instance its own constructor sealed.
_SEALED = "sealed at its construction"
#: The mark's value on an object a problem's build or load marked.
_HELD = "held by a built problem"


def as_handed(value: Any) -> Any:
    """``value`` as a body the user wrote is handed it: an array as a read-only copy, a tuple's entries too. A body that
    writes into one raises at its own line, and a write that does not ask numpy's flag, as compiled code's through the
    array's memory, stays in the copy, so no body changes an array the solve goes on with. An array that is read-only
    already is copied too, since two bodies may read it."""
    if isinstance(value, tuple):
        entries = tuple(map(as_handed, value))
        return (
            value
            if all(new is old for new, old in zip(entries, value, strict=True))
            else tuple.__new__(type(value), entries)
        )
    if isinstance(value, np.ndarray):
        value = value.copy(order="K")
        value.flags.writeable = False
    return value


def call_handed(body: Callable[..., Any], /, **arguments: Any) -> Any:
    """``body(**arguments)``, each argument as `as_handed` gives it. A library method that goes on with an array after a
    body that may be the user's, or gives it to a second one, calls the body through this."""
    return body(**{name: as_handed(value) for name, value in arguments.items()})


def _mark(obj: Any) -> str | None:
    try:
        return object.__getattribute__(obj, _WRITES_REFUSED)
    except AttributeError:
        return None


def writes_refused(obj: Any) -> bool:
    """Whether ``obj`` carries the mark."""
    return _mark(obj) is not None


def mark_held(obj: Any) -> None:
    """Mark ``obj`` as held by a built problem."""
    object.__setattr__(obj, _WRITES_REFUSED, _HELD)


def hold(holder: Any, name: str, value: Any) -> None:
    """Write ``value`` to ``holder.<name>`` as a problem's build does: the one writer of what the build replaces on an
    object it holds, before the build marks it. Refused on an object a built problem holds already; an object its own
    constructor sealed is not yet held, and the build that adopts it writes it."""
    if _mark(holder) == _HELD:
        raise TypeError(_refusal(holder, name))
    object.__setattr__(holder, name, value)


def fill_cache(holder: Any, name: str, value: Any) -> None:
    """Write ``value`` to ``holder.<name>``, an attribute its class names in ``_listed_caches``: a cache whose one writer
    fills it after the build, from what the build holds fixed (R-c). Written past the refusal, as `bound_attribute`
    writes a binding."""
    if not any(name in vars(base).get("_listed_caches", ()) for base in type(holder).__mro__):
        raise TypeError(f"{type(holder).__name__}.{name} is not a listed cache (#3092)")
    object.__setattr__(holder, name, value)


def _refusal(obj: Any, name: str) -> str:
    cls = type(obj).__name__
    when = "after its construction" if _mark(obj) == _SEALED else "once a built problem holds it"
    return (
        f"{cls} refuses a write to {name} {when} (#3092): build a new {cls} with the value you want, and a new problem "
        "from it."
    )


def _refuse(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Refuse an in-place change of a held list, dict or set, naming where the build met it."""
    kind = type(self).__mro__[1].__name__
    where = getattr(self, "_where", f"a held {kind}")
    raise TypeError(
        f"{where} refuses an in-place change once a built problem holds it (#3092). A copy, {kind}(...), accepts "
        "one; to solve with other values, build a new object and a new problem from it."
    )


class HeldList(list):
    """A list a built problem holds: equal to, and an instance of, the list it was built from, refusing every in-place
    change (#3092). A copy, by ``copy``, ``deepcopy``, ``pickle``, a slice or ``.copy()``, is a plain list."""

    __slots__ = ("_where",)
    __init__ = __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse
    append = extend = insert = pop = remove = clear = sort = reverse = _refuse

    def __reduce_ex__(self, protocol: Any) -> Any:
        return (list, (list(self),))


class HeldDict(dict):
    """A dict a built problem holds: equal to, and an instance of, the dict it was built from, refusing every in-place
    change (#3092). A copy, by ``copy``, ``deepcopy``, ``pickle``, ``.copy()`` or ``|``, is a plain dict."""

    __slots__ = ("_where",)
    __init__ = __setitem__ = __delitem__ = __ior__ = _refuse
    update = setdefault = pop = popitem = clear = _refuse

    def __reduce_ex__(self, protocol: Any) -> Any:
        return (dict, (dict(self),))


class HeldSet(set):
    """A set a built problem holds: equal to, and an instance of, the set it was built from, refusing every in-place
    change (#3092). A copy, by ``copy``, ``deepcopy``, ``pickle``, ``.copy()`` or an operator, is a plain set."""

    __slots__ = ("_where",)
    __init__ = __ior__ = __iand__ = __isub__ = __ixor__ = _refuse
    add = discard = remove = pop = clear = update = _refuse
    difference_update = intersection_update = symmetric_difference_update = _refuse

    def __reduce_ex__(self, protocol: Any) -> Any:
        return (set, (set(self),))


_HELD_TYPES: dict[type, type] = {list: HeldList, dict: HeldDict, set: HeldSet}


def held_container(value: list | dict | set, where: str) -> HeldList | HeldDict | HeldSet:
    """``value``, a list, dict or set of exactly that type, as what a problem's build holds in its place: a copy of its
    items that refuses every in-place change, naming ``where``."""
    held_type = _HELD_TYPES[type(value)]
    held: HeldList | HeldDict | HeldSet = type(value).__new__(held_type)
    type(value).__init__(held, value)  # a held type's own __init__ refuses: re-running it would change it in place
    object.__setattr__(held, "_where", where)
    return held


def is_held_container(value: Any) -> bool:
    return type(value) in (HeldList, HeldDict, HeldSet)


def _without_the_mark(state: Any) -> Any:
    """``state`` without the mark, and with each ``mappingproxy`` the instance holds as a ``dict``, which pickles."""
    if not isinstance(state, dict):
        return state
    return {
        key: dict(value) if isinstance(value, MappingProxyType) else value
        for key, value in state.items()
        if key != _WRITES_REFUSED
    }


class _RefusesWritesOnceBuilt:
    """Refuses every attribute write or delete, private names and ``__dict__`` included, on an instance that carries
    the mark (#3092).

    - **Who sets the mark.** The constructor of ``SeparableHamiltonian``, ``QuadraticMFGHamiltonian``,
      ``SeparableLagrangian`` and ``DualHamiltonian``, on an instance of exactly that class (`_seal`). And a problem's
      build and its load, on each object the problem holds whose class takes this mixin, a user's subclass included.
    - **Why.** A route of a built problem reads what the build made. A write to an object the problem holds afterwards
      would change what some routes read and not others, so they would solve different games with no error.
    - **No clone carries the mark.** ``__getstate__`` drops it, so a pickle, a copy or a deepcopy accepts writes until a
      problem holds it. A class with a ``__getstate__`` of its own builds on this one with ``super()``.

    Not refused: ``object.__setattr__``, an item of ``vars(obj)``, a write to the class, and a value the object does not
    hold, such as a global a callable reads. To change a held object, build a new one, and a new problem from it.
    """

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        if writes_refused(self):
            raise TypeError(_refusal(self, name))
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if writes_refused(self):
            raise TypeError(_refusal(self, name))
        object.__delattr__(self, name)

    def __getstate__(self) -> Any:
        state = super().__getstate__()
        if isinstance(state, tuple) and len(state) == 2:
            return (_without_the_mark(state[0]), _without_the_mark(state[1]))
        return _without_the_mark(state)

    def _seal(self, cls: type) -> None:
        """Mark this instance as built, where its type is exactly ``cls``, the class whose constructor is returning."""
        if type(self) is cls:
            object.__setattr__(self, _WRITES_REFUSED, _SEALED)
