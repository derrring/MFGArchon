"""What a problem's build holds, and the one walk that holds it (#3092 stage 1b).

At the end of ``MFGProblem.__init__``, and of ``MFGProblem.__setstate__`` on a problem being loaded, `hold_what_it_holds`
walks every object the problem holds and:

- replaces each ndarray it meets by a copy that owns its data and is read-only, and each ``scipy.sparse`` matrix by a
  canonical copy (duplicates summed, indices sorted) whose arrays are read-only. The caller's own array is left as it
  was, and nothing the problem holds refers to it;
- holds each list, dict and set it meets as a `HeldList`, `HeldDict` or `HeldSet`, of the same items, which refuses
  every in-place change and names where the walk met it. It refuses, naming the path, a mutable container of any other
  type: a subclass of list, dict or set, a ``deque``, a ``bytearray``, an ``array.array``;
- marks each library object whose class takes `_RefusesWritesOnceBuilt`, which then refuses every attribute write or
  delete. A frozen dataclass refuses them already. It refuses, naming the class and the path, a library object whose
  class does neither.

Each write goes through `mfgarchon.types.held.hold`, the one writer, before the holder is marked. A container is
rebuilt, never changed in place, so a container the caller holds is left as it was.

**The edges.** An attribute (``__dict__`` or a slot) of an object whose class has a ``mfgarchon`` class in its MRO; an
item of a list, tuple, dict (its values), set, frozenset or ``mappingproxy``; and, of a callable the library composed
(`_defined_by_the_library`), a function's closure cells, its ``__dict__`` values, its defaults and keyword defaults, a
bound method's ``__self__`` and ``__func__``, and a ``functools.partial``'s function, arguments, keywords and
``__dict__``.

**The stops.** A module, a class, a module's namespace and the logging objects, which are the process's; a callable the
library did not compose, whose reads are its own; an object of a class with no ``mfgarchon`` class in its MRO; an enum
member, which every object in the process that names it shares; and the attributes a class names in ``_listed_caches``,
each written by its one writer after the build.

**The record.** Each library object the walk visits, marked or not, is recorded for the problem
(`visited_by_the_build`). A walk over a problem whose objects another problem already holds writes nothing on them:
each array it meets there is a copy a build made, which it keeps.
"""

from __future__ import annotations

import array
import collections
import copyreg
import enum
import functools
import logging
import sys
import types
import weakref
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import scipy.sparse as sp

from mfgarchon.types.callable_protocols import _defined_by_the_library
from mfgarchon.types.held import _RefusesWritesOnceBuilt, held_container, hold, is_held_container, mark_held

#: The containers the walk enters
_CONTAINERS = (list, tuple, dict, set, frozenset, MappingProxyType)
#: The mutable containers the walk refuses: what a held type does not stand in for
_REFUSED_CONTAINERS = (collections.deque, bytearray, array.array)
#: The callables the walk enters when the library composed them
_CALLABLES = (types.FunctionType, types.MethodType, functools.partial)
#: The logging objects, which are the process's (X5)
_LOGGING = (logging.Filterer, logging.Manager, logging.PlaceHolder, logging.LoggerAdapter)

#: Each array or sparse matrix a build made, by id, so that a later walk keeps it rather than copying it again
_BUILD_COPIES: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
#: The ids of the library objects each problem's build visited
_VISITED: weakref.WeakKeyDictionary[Any, frozenset[int]] = weakref.WeakKeyDictionary()


def defines_a_library_class(obj: Any) -> bool:
    """Whether ``obj``'s class has a ``mfgarchon`` class in its MRO: a class a test defines on a library base counts."""
    return any((getattr(k, "__module__", None) or "").partition(".")[0] == "mfgarchon" for k in type(obj).__mro__)


def is_a_namespace(obj: Any) -> bool:
    """Whether ``obj`` is a module's namespace, which is every function's ``__globals__``."""
    if not isinstance(obj, dict):
        return False
    name = obj.get("__name__")
    module = sys.modules.get(name) if isinstance(name, str) else None
    return module is not None and getattr(module, "__dict__", None) is obj


def is_a_stop(obj: Any) -> bool:
    """A module, a class, a module's namespace, a logging object, or an enum member: the walk does not enter it."""
    return isinstance(obj, (types.ModuleType, type, enum.Enum, *_LOGGING)) or is_a_namespace(obj)


def listed_caches(cls: type) -> frozenset[str]:
    """The attributes ``cls`` and its bases name in ``_listed_caches``: each one's one writer writes it after the build,
    so the walk does not enter it (R-c)."""
    names: set[str] = set()
    for base in cls.__mro__:
        names.update(vars(base).get("_listed_caches", ()))
    return frozenset(names)


def is_a_build_copy(value: Any) -> bool:
    return _BUILD_COPIES.get(id(value)) is value


def _read_only_copy(array: np.ndarray) -> np.ndarray:
    if is_a_build_copy(array):
        return array
    held = array.copy(order="K")
    held.setflags(write=False)
    _BUILD_COPIES[id(held)] = held
    return held


def _read_only_sparse(matrix: Any) -> Any:
    if is_a_build_copy(matrix):
        return matrix
    held = matrix.copy()
    canonicalise = getattr(held, "sum_duplicates", None)  # the compressed and coordinate formats carry it
    if canonicalise is not None:
        canonicalise()
    for value in vars(held).values():
        for part in value if isinstance(value, tuple) else (value,):
            if isinstance(part, np.ndarray):
                part.setflags(write=False)
    _BUILD_COPIES[id(held)] = held
    return held


def refuses_writes_once_held(cls: type) -> bool:
    """Whether an object of ``cls`` refuses an attribute write once a built problem holds it: its class takes
    `_RefusesWritesOnceBuilt`, which the build marks, or it is a frozen dataclass."""
    params = getattr(cls, "__dataclass_params__", None)
    return issubclass(cls, _RefusesWritesOnceBuilt) or (params is not None and params.frozen)


def _refused(where: str, what: str) -> TypeError:
    return TypeError(
        f"a built problem holds {where}, {what}, so a write to it after the build would change what some routes read "
        "and not others (#3092)."
    )


def _slot_names(cls: type) -> list[str]:
    return [name for name in copyreg._slotnames(cls) if name != "_writes_refused"]  # type: ignore[attr-defined]


class _Walk:
    """One walk over what a problem holds: `held` returns what to hold in a value's place."""

    def __init__(self) -> None:
        self.visited: set[int] = set()
        # id -> (the value, what is held in its place): one copy per array, and each container rebuilt once
        self.done: dict[int, tuple[Any, Any]] = {}

    def held(self, value: Any, where: str) -> Any:
        """What to hold in ``value``'s place, ``where`` naming the path the walk met it on."""
        if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
            return value
        key = id(value)
        if key in self.done:
            return self.done[key][1]
        self.done[key] = (value, value)  # a cycle returns the value itself
        replacement = self._held(value, where)
        self.done[key] = (value, replacement)
        return replacement

    def _held(self, value: Any, where: str) -> Any:
        if isinstance(value, np.ndarray):
            return _read_only_copy(value)
        if sp.issparse(value):
            return _read_only_sparse(value)
        if is_a_stop(value):
            if defines_a_library_class(value):
                self.visited.add(id(value))
            return value
        if isinstance(value, _CALLABLES):
            if _defined_by_the_library(value):
                self._enter_a_callable(value, where)
            return value
        if isinstance(value, _CONTAINERS):
            if (
                isinstance(value, (list, dict, set))
                and type(value) not in (list, dict, set)
                and not is_held_container(value)
            ):
                raise _refused(where, f"a {type(value).__qualname__}, which no held type stands in for")
            rebuilt = self._rebuilt(value, where)
            if defines_a_library_class(rebuilt):  # a library NamedTuple, or a tuple subclass such as MovingPoints
                self.visited.add(id(rebuilt))
            return rebuilt
        if isinstance(value, _REFUSED_CONTAINERS):
            raise _refused(where, f"a {type(value).__qualname__}, which no held type stands in for")
        if defines_a_library_class(value):
            self._enter(value, where)
        return value

    def _rebuilt(self, container: Any, where: str) -> Any:
        """``container`` with each item held: a list, dict or set as its held type, any other as it was when no item
        changed."""
        inner = f"{where}[]"
        if isinstance(container, (set, frozenset)):
            for item in container:
                self.held(item, inner)
            return held_container(container, where) if type(container) is set else container
        if isinstance(container, (dict, MappingProxyType)):
            values = {k: self.held(v, inner) for k, v in container.items()}
            if type(container) is dict:
                return held_container(values, where)
            if all(values[k] is v for k, v in container.items()):
                return container
            return (
                MappingProxyType(values) if isinstance(container, MappingProxyType) else held_container(values, where)
            )
        items = [self.held(item, inner) for item in container]
        if type(container) is list:
            return held_container(items, where)
        if all(new is old for new, old in zip(items, container, strict=True)):
            return container
        if isinstance(container, list):
            return held_container(items, where)
        make = getattr(type(container), "_make", None)
        return make(items) if make is not None else type(container)(items)

    def _enter_a_callable(self, fn: Any, where: str) -> None:
        if isinstance(fn, types.MethodType):
            self.held(fn.__self__, where)
            self.held(fn.__func__, where)
            return
        inner = f"{where}.<{getattr(fn, '__qualname__', type(fn).__qualname__)}>"
        if isinstance(fn, functools.partial):
            func = self.held(fn.func, inner)
            args = tuple(self.held(a, inner) for a in fn.args)
            keywords = {k: self.held(v, inner) for k, v in fn.keywords.items()}
            extra = {k: self.held(v, inner) for k, v in vars(fn).items()}
            if (
                func is not fn.func
                or any(a is not b for a, b in zip(args, fn.args, strict=True))
                or any(keywords[k] is not v for k, v in fn.keywords.items())
                or any(extra[k] is not v for k, v in vars(fn).items())
            ):
                cast("Any", fn).__setstate__((func, args, keywords, extra or None))  # typeshed lists no __setstate__
            return
        for cell in fn.__closure__ or ():
            try:
                old = cell.cell_contents
            except ValueError:  # an empty cell
                continue
            new = self.held(old, inner)
            if new is not old:
                cell.cell_contents = new
        for name, old in list(vars(fn).items()):
            new = self.held(old, inner)
            if new is not old:
                setattr(fn, name, new)
        if fn.__defaults__:
            defaults = tuple(self.held(d, inner) for d in fn.__defaults__)
            if any(a is not b for a, b in zip(defaults, fn.__defaults__, strict=True)):
                fn.__defaults__ = defaults
        if fn.__kwdefaults__:
            kwdefaults = {k: self.held(v, inner) for k, v in fn.__kwdefaults__.items()}
            if any(kwdefaults[k] is not v for k, v in fn.__kwdefaults__.items()):
                fn.__kwdefaults__ = kwdefaults

    def _enter(self, obj: Any, where: str) -> None:
        self.visited.add(id(obj))
        cls = type(obj)
        if not refuses_writes_once_held(cls):
            raise _refused(where, f"a {cls.__qualname__}, whose class neither refuses writes once held nor is frozen")
        skip = listed_caches(cls)
        attributes = getattr(obj, "__dict__", None)
        names = list(attributes) if attributes is not None else []
        names += [name for name in _slot_names(cls) if name not in names]
        for name in names:
            if name in skip:
                continue
            try:
                old = object.__getattribute__(obj, name)
            except AttributeError:  # an unset slot
                continue
            new = self.held(old, f"{cls.__qualname__}.{name}")
            if new is not old:
                hold(obj, name, new)
        if isinstance(obj, _RefusesWritesOnceBuilt):
            mark_held(obj)


def hold_what_it_holds(problem: Any) -> None:
    """Hold what ``problem`` holds, and mark it (#3092 stage 1b): the walk this module's docstring states, from the
    problem. Its own attributes are written by the same rule, and the problem is marked last."""
    walk = _Walk()
    walk.held(problem, type(problem).__qualname__)
    _VISITED[problem] = frozenset(walk.visited)


def visited_by_the_build(problem: Any) -> frozenset[int]:
    """The ids of the library objects ``problem``'s build, or its load, visited."""
    return _VISITED[problem]
