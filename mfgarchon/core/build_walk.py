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
  delete. A frozen dataclass refuses them already. A library object whose class does neither is sealed by
  construction: its class is swapped for a subclass that takes the mixin (`_sealed_class`), and it is marked. It is
  an instance of its class still, its name is unchanged, and its copies and pickles are of its class, unmarked. The
  build refuses, naming the class, the reason and the path, one it cannot seal (`_why_it_cannot_be_sealed`).

Each write goes through `mfgarchon.types.held.hold`, the one writer, before the holder is marked. A container is
rebuilt, never changed in place, so a container the caller holds is left as it was.

**The edges.** An attribute (``__dict__`` or a slot) of a library object: one whose own class ``mfgarchon`` defines, or
whose class has a ``mfgarchon`` class in its MRO and refuses writes once held; an item of a list, tuple, dict (its
values), set, frozenset or ``mappingproxy``; and, of a callable the library composed
(`_defined_by_the_library`), a function's closure cells, its ``__dict__`` values, its defaults and keyword defaults, a
bound method's ``__self__`` and ``__func__``, and a ``functools.partial``'s function, arguments, keywords and
``__dict__``.

**The stops.** A module, a class, a module's namespace and the logging objects, which are the process's; a callable the
library did not compose, whose reads are its own; the caller's object, whose own class ``mfgarchon`` does not define
and which does not refuse writes once held, a subclass the caller defines on a library protocol or base included; an
enum member, which every object in the process that names it shares; and the attributes a class names in
``_listed_caches``, each written by its one writer after the build.

**A second build.** A walk over a problem whose objects another problem already holds writes nothing on them: each
array it meets there is a copy a build made, which it keeps.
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
from mfgarchon.types.held import (
    _refusal,
    _RefusesWritesOnceBuilt,
    _without_the_mark,
    held_container,
    hold,
    is_held_container,
    mark_held,
    writes_refused,
)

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


def _the_library_defines(cls: type) -> bool:
    """Whether ``mfgarchon`` defines ``cls`` itself: its own module, whatever its bases are. A subclass the caller defines
    on a library protocol or base is the caller's."""
    return (getattr(cls, "__module__", None) or "").partition(".")[0] == "mfgarchon"


def _new_object(cls: type, *args: Any) -> Any:
    """``copyreg.__newobj__`` under another name. A sealed object's reduction names the class it seals, and pickle
    refuses ``copyreg.__newobj__`` for a class that is not the object's own."""
    return cls.__new__(cls, *args)


def _new_object_ex(cls: type, args: Any, kwargs: Any) -> Any:
    """``copyreg.__newobj_ex__`` under another name, as `_new_object`."""
    return cls.__new__(cls, *args, **kwargs)


#: Each sealed class the build made, by the library class it seals
_SEALED_CLASSES: dict[type, type] = {}


def _why_it_cannot_be_sealed(obj: Any) -> str | None:
    """Why the build cannot seal ``obj`` by swapping its class, or None where it can. Each reason is a kind whose
    behaviour the swap would change: equality, copies, or what construction returns."""
    cls = type(obj)
    params = getattr(cls, "__dataclass_params__", None)
    if params is not None and params.eq:
        return "a dataclass whose generated __eq__ compares classes, so a sealed one would not equal an equal one"
    if any((getattr(k, "__module__", None) or "").partition(".")[0] == "pydantic" for k in cls.__mro__):
        return "a pydantic model, which compares classes and whose own copies would keep the seal"
    if any("__new__" in vars(k) and _the_library_defines(k) for k in cls.__mro__):
        return "a class whose own __new__ decides what is constructed"
    if getattr(obj, "__dict__", None) is None and "_writes_refused" not in copyreg._slotnames(cls):  # type: ignore[attr-defined]
        return "an object with no __dict__ to carry the mark"
    return None


def _sealed_class(cls: type) -> type:
    """The subclass of ``cls`` a held object of ``cls`` is swapped to. Its layout is ``cls``'s, so the swap is allowed;
    the refusal is its own, ahead of ``cls`` in the MRO; its name and module are ``cls``'s; and its copies and pickles
    are objects of ``cls``. Made once per class."""
    sealed = _SEALED_CLASSES.get(cls)
    if sealed is not None:
        return sealed

    def setattr_refused_once_held(self: Any, name: str, value: Any) -> None:
        if writes_refused(self):
            raise TypeError(_refusal(self, name))
        super(made, self).__setattr__(name, value)

    def delattr_refused_once_held(self: Any, name: str) -> None:
        if writes_refused(self):
            raise TypeError(_refusal(self, name))
        super(made, self).__delattr__(name)

    def state_without_the_mark(self: Any) -> Any:
        state = super(made, self).__getstate__()
        if isinstance(state, tuple) and len(state) == 2:
            return (_without_the_mark(state[0]), _without_the_mark(state[1]))
        return _without_the_mark(state)

    def reduced_to_the_class(self: Any, protocol: Any) -> Any:
        reduced = super(made, self).__reduce_ex__(protocol)
        if isinstance(reduced, str):
            return reduced
        parts = list(reduced)
        if parts[0] is made:
            parts[0] = cls
        if len(parts) > 1 and parts[1] and parts[1][0] is made:
            parts[1] = (cls, *parts[1][1:])
        newobj = {copyreg.__newobj__: _new_object, copyreg.__newobj_ex__: _new_object_ex}  # type: ignore[attr-defined]
        parts[0] = newobj.get(parts[0], parts[0])
        return tuple(parts)

    namespace = {
        "__slots__": (),
        "__module__": cls.__module__,
        "__qualname__": cls.__qualname__,
        "__doc__": cls.__doc__,
        "__setattr__": setattr_refused_once_held,
        "__delattr__": delattr_refused_once_held,
        "__getstate__": state_without_the_mark,
        "__reduce_ex__": reduced_to_the_class,
    }
    made: type[Any] = type(cls)(cls.__name__, (cls, _RefusesWritesOnceBuilt), namespace)
    _SEALED_CLASSES[cls] = made
    return made


def _the_seal_for(obj: Any, where: str) -> type:
    """The sealed class ``obj`` is swapped to once the walk has held what it holds, or the build's refusal, naming its
    class, why it cannot be sealed and ``where``."""
    cls = type(obj)
    why = _why_it_cannot_be_sealed(obj)
    if why is None:
        try:
            return _sealed_class(cls)
        except TypeError as refusal:  # a class that refuses a subclass, as GridPointMeasure does
            why = f"a class that refuses a subclass ({refusal})"
    raise _refused(
        where, f"a {cls.__qualname__}, whose class neither refuses writes once held nor is frozen, and {why}"
    )


class _Walk:
    """One walk over what a problem holds: `held` returns what to hold in a value's place."""

    def __init__(self) -> None:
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
            return self._rebuilt(value, where)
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
        cls = type(obj)
        sealed = None
        if not refuses_writes_once_held(cls):
            if not _the_library_defines(cls):
                return  # the caller's object
            sealed = _the_seal_for(obj, where)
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
        if sealed is not None:
            object.__setattr__(obj, "__class__", sealed)  # past a class's own __setattr__
        if isinstance(obj, _RefusesWritesOnceBuilt):
            mark_held(obj)


def hold_what_it_holds(problem: Any) -> None:
    """Hold what ``problem`` holds, and mark it (#3092 stage 1b): the walk this module's docstring states, from the
    problem. Its own attributes are written by the same rule, and the problem is marked last."""
    _Walk().held(problem, type(problem).__qualname__)
