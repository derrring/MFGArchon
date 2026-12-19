- **Every object a built problem holds refuses writes** (Issue #3092, stage 1b). As `MFGProblem.__init__` returns, and
  as a pickled problem is loaded, the build walks what the problem holds: its components, the Hamiltonian and Lagrangian
  its routes read and what they hold, its geometry with its boundary conditions, and a user's subclass of any of these
  whose class refuses writes once held. Each such object then refuses every attribute write and delete, private names
  and `__dict__` included, with a `TypeError` naming its class and the attribute; the problem and its components refuse
  an assignment with the `NotImplementedError` they raised before. Each list, dict or set such an object holds refuses
  every in-place change, with a `TypeError` naming the holder's class and the attribute: a grid's `bounds` and
  `spacing`, a boundary condition's `segments`, a segment's `region`, the components' `parameters` and
  `solver_recommendations` among them. Except the components, which are the problem's own, and the arrays, these are the
  caller's own objects, not copies: to change anything, build a new object and a new problem from it. A copy of a held
  object accepts writes until a problem holds it. See `docs/user/CONVENTIONS.md`, "After the build, every object a
  problem holds refuses writes".
  - **The geometry and its boundary conditions are held** (user ruling, 2026-12-17). `set_boundary_conditions`, an
    assignment to `boundary_conditions`, `mark_region`, a graph geometry's node conditions, and on a network
    geometry an assignment to `network_data` and `create_network()`, are refused on a geometry a built problem holds.
    The components' `boundary_conditions`, read on a geometry that declares none, stays (#3018).
  - **Arrays are copied read-only.** After the build, `model.volatility` is the problem's read-only copy, not the
    array passed. `problem.m_initial *= 2` raises numpy's `ValueError: output array is read-only` and changes
    nothing, where it doubled the problem's array in place and then raised the assignment's `NotImplementedError`.
  - **Containers keep their type.** A held list, dict or set is a `HeldList`, `HeldDict` or `HeldSet`: an instance of
    the plain type, equal to it, refusing in-place changes; a copy is the plain type. `spatial_bounds` is a tuple of
    pairs where it was the list given.
  - **A held object of a library class that does not refuse writes is sealed.** The build swaps its class for a
    subclass with the same name and module that refuses writes, so `type(held) is C` is False while
    `isinstance(held, C)` holds; a copy or a pickle of it is of `C` and accepts writes. A noise process a
    `StochasticMFGProblem` holds is one, and a write to its `sigma` is refused. A held object of a library class that
    writes its own state after the build refuses that write, naming the class and the attribute.
  - **The build refuses what it cannot hold,** with a `TypeError` naming the class, the reason and the path: a library
    object it cannot seal (a dataclass with a generated `__eq__`, a pydantic model, a class that defines `__new__`, or
    derives it from a library class, such as `MFGLogger`, an object with no `__dict__`, a class that refuses a
    subclass), and a mutable container no held type stands in for (a subclass of list, dict or set, a `deque`, a
    `bytearray`, an `array.array`). A point cloud, a geometry projector, a network's backend manager and backends, a
    maze's grid and cells, the finite-difference functional derivative and the check state of a bound callable now
    refuse writes once held, where a write to them was accepted.
  - **`BoundaryConditions` sorts its segments into a new list,** so the list you pass keeps your order, where it was
    sorted in place.
  - **A held sparse matrix is stored canonically:** duplicates summed and indices sorted, so its `nnz` and the order
    of its `data` and `indices` can differ from the matrix passed. Its values are the same.
  - **A built problem refuses an assignment to a private name, or to `__dict__`,** with the `NotImplementedError`
    of any other name; both were accepted, except a private name its constructor writes. **A delete on a built
    problem, or on its components, raises the `TypeError`,** where it was accepted.
  - **A library mixin's method that writes on a built problem is refused,** `enable_logging()` and `enable_timing()`
    included, where it was accepted.
